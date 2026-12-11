"""
Machine-learned tight-binding model.

An invariant message-passing network (inputs: species + interatomic distances) predicts, for every
atom, one on-site energy per shell, and for every bond within the cutoff, the two-centre bond
integrals of every shell pair. These are assembled into an orthogonal tight-binding Bloch
Hamiltonian

    H_{ia,jb}(k) = delta_ij delta_ab e_{i,a} + sum_n [D V_ij(n) D^T]_{ab} exp(2 pi i k.n) + h.c.

(k fractional, n integer lattice translations), whose eigenvalues are the predicted bands.
Only geometry enters through invariants and the orbital rotations D, so H is exactly
rotation-equivariant and the band structure has the full symmetry of the crystal.
"""

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from gpuq.orbitals import Basis, bond_rotations, orbital_rotations

PAD_ENERGY = 100.0  # eV, diagonal of padded orbitals (well outside any fitting window)


@dataclass
class ModelConfig:
    basis: str = "spd"
    cutoff: float = 5.0  # Angstrom, for both message passing and hopping range
    hidden: int = 128
    n_rbf: int = 32
    n_layers: int = 4
    max_z: int = 100
    avg_neighbors: float = 30.0

    def to_dict(self) -> dict:
        return asdict(self)


def cosine_cutoff(d: torch.Tensor, rc: float) -> torch.Tensor:
    return torch.where(d < rc, 0.5 * (torch.cos(math.pi * d / rc) + 1.0), torch.zeros_like(d))


class RadialBasis(nn.Module):
    """Bessel radial basis sin(n pi d / rc) / d, as in DimeNet."""

    def __init__(self, n: int, rc: float):
        super().__init__()
        self.rc = rc
        self.register_buffer("freq", torch.arange(1, n + 1, dtype=torch.float32) * math.pi / rc)

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        d = d.unsqueeze(-1)
        return math.sqrt(2.0 / self.rc) * torch.sin(self.freq * d) / d


def mlp(*sizes: int, final_act: bool = False) -> nn.Sequential:
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.SiLU()]
    if not final_act:
        layers.pop()
    return nn.Sequential(*layers)


class Interaction(nn.Module):
    """Continuous-filter convolution (SchNet-style) with a residual update."""

    def __init__(self, hidden: int, n_rbf: int, avg_neighbors: float):
        super().__init__()
        self.filter = mlp(n_rbf, hidden, hidden)
        self.lin_in = nn.Linear(hidden, hidden, bias=False)
        self.update = mlp(2 * hidden, hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.scale = 1.0 / avg_neighbors

    def forward(self, h, rbf, fc, src, dst):
        msg = self.filter(rbf) * fc.unsqueeze(-1) * self.lin_in(h)[src]
        agg = torch.zeros_like(h).index_add_(0, dst, msg) * self.scale
        return h + self.update(torch.cat([self.norm(h), agg], dim=-1))


class TightBindingModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.basis = Basis(cfg.basis)
        H = cfg.hidden
        self.embed = nn.Embedding(cfg.max_z + 1, H)
        self.rbf = RadialBasis(cfg.n_rbf, cfg.cutoff)
        self.layers = nn.ModuleList(
            Interaction(H, cfg.n_rbf, cfg.avg_neighbors) for _ in range(cfg.n_layers)
        )
        self.onsite_head = mlp(H, H, self.basis.n_shells)
        self.bond_head = mlp(2 * H + cfg.n_rbf, H, H, self.basis.n_bond_params)
        pos, idx = self.basis.bond_frame_index()
        self.register_buffer("bond_pos", pos, persistent=False)
        self.register_buffer("bond_idx", idx, persistent=False)
        perm, sign = self.basis.bond_param_transpose()
        self.register_buffer("bond_perm", perm, persistent=False)
        self.register_buffer("bond_sign", sign, persistent=False)
        self.register_buffer("orbital_shell", self.basis.orbital_shell, persistent=False)

    # -----------------------------------------------------------------------------------------
    def tb_parameters(self, batch: dict) -> dict:
        """On-site energies per orbital (N_atoms, n_orb) and lab-frame hopping blocks."""
        z, src, dst = batch["z"], batch["edge_j"], batch["edge_i"]
        vec = batch["edge_vec"]
        d = vec.norm(dim=-1)
        rbf = self.rbf(d)
        fc = cosine_cutoff(d, self.cfg.cutoff)

        h = self.embed(z)
        for layer in self.layers:
            h = layer(h, rbf, fc, src, dst)

        onsite = self.onsite_head(h)[:, self.orbital_shell]  # (N_atoms, n_orb)

        c = batch["edge_canonical"]
        i, j = batch["edge_i"][c], batch["edge_j"][c]
        p_ij = self.bond_head(torch.cat([h[i], h[j], rbf[c]], dim=-1))
        p_ji = self.bond_head(torch.cat([h[j], h[i], rbf[c]], dim=-1))
        # enforce V_ji = parity-transpose(V_ij) exactly (see Basis.bond_param_transpose)
        params = 0.5 * (p_ij + self.bond_sign * p_ji[:, self.bond_perm])
        params = params * fc[c].unsqueeze(-1)  # smooth decay to the cutoff

        no = self.basis.n_orb
        V = params.new_zeros(len(params), no * no)
        V[:, self.bond_pos] = params[:, self.bond_idx]
        V = V.view(-1, no, no)
        D = orbital_rotations(bond_rotations(vec[c] / d[c].unsqueeze(-1)), self.basis)
        blocks = D @ V @ D.transpose(1, 2)
        return {"onsite": onsite, "blocks": blocks, "edge_mask": c}

    # -----------------------------------------------------------------------------------------
    def hamiltonian(self, batch: dict, tb: dict, kfrac: torch.Tensor | None = None) -> torch.Tensor:
        """
        Bloch Hamiltonians (S, K, N, N), N = max_atoms * n_orb, zero-padded atoms pushed to
        PAD_ENERGY. kfrac (S, K, 3) defaults to the batch's DFT k-points.
        """
        kfrac = batch["kfrac"] if kfrac is None else kfrac
        S, K = kfrac.shape[:2]
        A = int(batch["n_atoms"].max())
        no = self.basis.n_orb
        N = A * no
        c = tb["edge_mask"]
        es = batch["edge_struct"][c]
        li = batch["atom_local"][batch["edge_i"][c]]
        lj = batch["atom_local"][batch["edge_j"][c]]

        theta = 2 * math.pi * (kfrac[es] * batch["edge_n"][c].unsqueeze(1)).sum(-1)  # (E, K)
        phase = torch.polar(torch.ones_like(theta), theta)
        contrib = phase[:, :, None, None] * tb["blocks"].to(phase.dtype)[:, None]  # (E,K,no,no)

        Hb = contrib.new_zeros(S * A * A, K, no, no)
        Hb.index_add_(0, (es * A + li) * A + lj, contrib)
        Hk = Hb.view(S, A, A, K, no, no).permute(0, 3, 1, 4, 2, 5).reshape(S, K, N, N)
        Hk = Hk + Hk.conj().transpose(-1, -2)

        diag = tb["onsite"].new_full((S, A, no), PAD_ENERGY)
        diag[batch["atom_struct"], batch["atom_local"]] = tb["onsite"]
        return Hk + torch.diag_embed(diag.view(S, 1, N).expand(S, K, N).to(Hk.dtype))

    def forward(self, batch: dict, kfrac: torch.Tensor | None = None) -> torch.Tensor:
        """Predicted band energies (S, K, N), sorted, in eV relative to the DFT Fermi level."""
        tb = self.tb_parameters(batch)
        return torch.linalg.eigvalsh(self.hamiltonian(batch, tb, kfrac))
