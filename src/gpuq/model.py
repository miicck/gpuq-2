"""
Machine-learned tight-binding model.

An invariant message-passing network (inputs: species + interatomic distances) predicts, for every
atom, one on-site energy per shell, and for every bond (adaptive range, see NeighborConfig), the
two-centre bond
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

from gpuq.data import NeighborConfig
from gpuq.orbitals import ElementBasis, bond_rotations, orbital_rotations

PAD_ENERGY = 100.0  # eV, diagonal of padded orbitals (well outside any fitting window)


@dataclass
class ModelConfig:
    basis: str = "auto"  # see ElementBasis: "auto", "spd", "auto,Li:spd", ...
    # Bonds (for both message passing and hopping): see NeighborConfig
    n_neighbors: int = 24
    neighbor_margin: float = 1.2
    max_cutoff: float = 10.0  # Angstrom; also the range of the radial basis
    hidden: int = 320
    n_rbf: int = 32
    n_layers: int = 7
    max_z: int = 100
    avg_neighbors: float = 46.0  # typical directed bonds per atom (message normalisation)
    # Per-structure rigid energy shift from mean-pooled atom features. Targets are relative to
    # E_F, a global property that purely local on-site energies struggle to place.
    global_shift: bool = True
    # Non-orthogonal TB: also predict overlap integrals and solve H c = e S c. An orthogonal
    # model splits bonding/antibonding states symmetrically, pushing antibonding bands too low.
    overlap: bool = True
    overlap_floor: float = 0.1  # smallest allowed eigenvalue of S (see generalized_eigvalsh)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def neighbors(self) -> NeighborConfig:
        return NeighborConfig(self.n_neighbors, self.neighbor_margin, self.max_cutoff)


def generalized_eigvalsh(
    H: torch.Tensor, S: torch.Tensor, floor: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Eigenvalues of H c = e S c for batches of Hermitian H and overlap S (..., N, N).

    Reduces to a standard problem with the Cholesky factor S = L L^H: H' = L^-1 H L^-H, whose
    gradient is stable (unlike a full eigendecomposition of S, whose eigenvector derivatives blow
    up at the degeneracies symmetric crystals are full of). Any S whose smallest eigenvalue is
    below `floor` is shifted by a (detached) multiple of the identity up to it, so the
    factorisation cannot fail; train with a penalty on the returned smallest eigenvalues to keep
    that from being needed.

    Returns (eigenvalues (..., N), smallest eigenvalue of each S (...)).
    """
    lam_min = torch.linalg.eigvalsh(S)[..., 0]
    shift = (floor - lam_min).clamp(min=0).detach()
    eye = torch.eye(S.shape[-1], dtype=S.dtype, device=S.device)
    L = torch.linalg.cholesky(S + shift[..., None, None] * eye)
    Y = torch.linalg.solve_triangular(L, H, upper=False)  # L^-1 H
    Hp = torch.linalg.solve_triangular(L, Y.conj().transpose(-1, -2), upper=False)  # L^-1 H L^-H
    Hp = 0.5 * (Hp + Hp.conj().transpose(-1, -2))
    return torch.linalg.eigvalsh(Hp), lam_min


def cosine_cutoff(d: torch.Tensor, rc: torch.Tensor | float) -> torch.Tensor:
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
        self.element_basis = ElementBasis(cfg.basis)
        self.basis = self.element_basis.padded  # per-atom layout used during assembly
        H = cfg.hidden
        self.embed = nn.Embedding(cfg.max_z + 1, H)
        self.rbf = RadialBasis(cfg.n_rbf, cfg.max_cutoff)
        self.layers = nn.ModuleList(
            Interaction(H, cfg.n_rbf, cfg.avg_neighbors) for _ in range(cfg.n_layers)
        )
        self.onsite_head = mlp(H, H, self.basis.n_shells)
        self.shift_head = mlp(H, H, 1) if cfg.global_shift else None
        self.bond_head = mlp(2 * H + cfg.n_rbf, H, H, self.basis.n_bond_params)
        self.overlap_head = None
        if cfg.overlap:
            self.overlap_head = mlp(2 * H + cfg.n_rbf, H, H, self.basis.n_bond_params)
            with torch.no_grad():  # start close to the orthogonal model (S = I)
                self.overlap_head[-1].weight.mul_(0.1)
                self.overlap_head[-1].bias.zero_()
        pos, idx = self.basis.bond_frame_index()
        self.register_buffer("bond_pos", pos, persistent=False)
        self.register_buffer("bond_idx", idx, persistent=False)
        perm, sign = self.basis.bond_param_transpose()
        self.register_buffer("bond_perm", perm, persistent=False)
        self.register_buffer("bond_sign", sign, persistent=False)
        self.register_buffer("orbital_shell", self.basis.orbital_shell, persistent=False)
        self.register_buffer(
            "orbital_mask", self.element_basis.orbital_mask(cfg.max_z), persistent=False
        )
        self.register_buffer(
            "valence", self.element_basis.valence_table(cfg.max_z), persistent=False
        )

    def valence_electrons(self, batch: dict) -> torch.Tensor:
        """(S,) electrons the TB basis describes in each structure; -1 if any element's is unknown."""
        z = batch["z"].to(self.valence.device)
        per_atom = self.valence[z]
        struct = batch["atom_struct"].to(self.valence.device)
        S = len(batch["n_atoms"])
        total = torch.zeros(S, dtype=torch.int64, device=z.device).index_add_(0, struct, per_atom)
        unknown = torch.zeros(S, dtype=torch.int64, device=z.device).index_add_(
            0, struct, (per_atom < 0).long()
        )
        return torch.where(unknown > 0, -1, total)

    # -----------------------------------------------------------------------------------------
    def tb_parameters(self, batch: dict) -> dict:
        """On-site energies per orbital (N_atoms, n_orb) and lab-frame hopping blocks."""
        z, src, dst = batch["z"], batch["edge_j"], batch["edge_i"]
        vec = batch["edge_vec"]
        d = vec.norm(dim=-1)
        rbf = self.rbf(d)
        fc = cosine_cutoff(d, batch["edge_rc"])  # vanishes at each bond's adaptive range

        h = self.embed(z)
        for layer in self.layers:
            h = layer(h, rbf, fc, src, dst)

        onsite = self.onsite_head(h)[:, self.orbital_shell]  # (N_atoms, n_orb)
        if self.shift_head is not None:
            S = len(batch["n_atoms"])
            pooled = h.new_zeros(S, h.shape[1]).index_add_(0, batch["atom_struct"], h)
            pooled = pooled / batch["n_atoms"].unsqueeze(-1).to(h.dtype)
            onsite = onsite + self.shift_head(pooled)[batch["atom_struct"]]  # rigid shift

        c = batch["edge_canonical"]
        i, j = batch["edge_i"][c], batch["edge_j"][c]
        pair_in = (torch.cat([h[i], h[j], rbf[c]], -1), torch.cat([h[j], h[i], rbf[c]], -1))
        D = orbital_rotations(bond_rotations(vec[c] / d[c].unsqueeze(-1)), self.basis)
        out = {"onsite": onsite, "edge_mask": c}
        out["blocks"] = self._bond_blocks(self.bond_head, pair_in, fc[c], D)
        if self.overlap_head is not None:
            out["overlap_blocks"] = self._bond_blocks(self.overlap_head, pair_in, fc[c], D)
        return out

    def _bond_blocks(self, head, pair_in, fc, D) -> torch.Tensor:
        """Lab-frame two-centre blocks for each canonical bond, from a bond-integral head."""
        p_ij, p_ji = head(pair_in[0]), head(pair_in[1])
        # enforce V_ji = parity-transpose(V_ij) exactly (see Basis.bond_param_transpose)
        params = 0.5 * (p_ij + self.bond_sign * p_ji[:, self.bond_perm])
        params = params * fc.unsqueeze(-1)  # smooth decay to the bond's range
        no = self.basis.n_orb
        V = params.new_zeros(len(params), no * no)
        V[:, self.bond_pos] = params[:, self.bond_idx]
        return D @ V.view(-1, no, no) @ D.transpose(1, 2)

    # -----------------------------------------------------------------------------------------
    def padded_bloch(
        self,
        batch: dict,
        edge_mask: torch.Tensor,
        blocks: torch.Tensor,
        diag: torch.Tensor,
        kfrac: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Bloch sum M(k) = diag + sum_bonds [B e^{2 pi i k.n} + h.c.] in the padded per-atom layout,
        (S, K, A * n_orb, A * n_orb). `blocks` are the canonical bonds' lab-frame blocks and
        `diag` (S, A, n_orb) the diagonal, padded atoms included. kfrac (S, K, 3) defaults to the
        batch's k-points.
        """
        kfrac = batch["kfrac"] if kfrac is None else kfrac
        S, K = kfrac.shape[:2]
        A = int(batch["n_atoms"].max())
        no = self.basis.n_orb
        N = A * no
        es = batch["edge_struct"][edge_mask]
        li = batch["atom_local"][batch["edge_i"][edge_mask]]
        lj = batch["atom_local"][batch["edge_j"][edge_mask]]

        theta = 2 * math.pi * (kfrac[es] * batch["edge_n"][edge_mask].unsqueeze(1)).sum(-1)
        phase = torch.polar(torch.ones_like(theta), theta)  # (E, K)
        contrib = phase[:, :, None, None] * blocks.to(phase.dtype)[:, None]  # (E, K, no, no)

        Mb = contrib.new_zeros(S * A * A, K, no, no)
        Mb.index_add_(0, (es * A + li) * A + lj, contrib)
        Mk = Mb.view(S, A, A, K, no, no).permute(0, 3, 1, 4, 2, 5).reshape(S, K, N, N)
        Mk = Mk + Mk.conj().transpose(-1, -2)
        return Mk + torch.diag_embed(diag.reshape(S, 1, N).expand(S, K, N).to(Mk.dtype))

    def padded_hamiltonian(
        self, batch: dict, tb: dict, kfrac: torch.Tensor | None = None
    ) -> torch.Tensor:
        """H(k) in the padded layout, padded atoms on the diagonal at PAD_ENERGY."""
        S, A = len(batch["n_atoms"]), int(batch["n_atoms"].max())
        diag = tb["onsite"].new_full((S, A, self.basis.n_orb), PAD_ENERGY)
        diag[batch["atom_struct"], batch["atom_local"]] = tb["onsite"]
        return self.padded_bloch(batch, tb["edge_mask"], tb["blocks"], diag, kfrac)

    def compact_index(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        For each structure, the padded-layout indices of the orbitals its atoms really have,
        padded to the batch maximum: (idx (S, Nc), valid (S, Nc)).
        """
        S, A, no = len(batch["n_atoms"]), int(batch["n_atoms"].max()), self.basis.n_orb
        has = torch.zeros(S, A, no, dtype=torch.bool, device=batch["z"].device)
        has[batch["atom_struct"], batch["atom_local"]] = self.orbital_mask[batch["z"]]
        has = has.view(S, A * no)
        n = has.sum(-1)
        order = torch.sort((~has).to(torch.uint8), dim=-1, stable=True).indices
        idx = order[:, : int(n.max())]
        valid = torch.arange(idx.shape[1], device=idx.device) < n.unsqueeze(-1)
        return idx, valid

    def compact(self, batch: dict, M: torch.Tensor, pad_diag: float) -> torch.Tensor:
        """
        Reduce padded-layout matrices (S, K, N, N) to each structure's real orbitals,
        (S, K, Nc, Nc). Structures with fewer orbitals than the batch maximum are padded with
        decoupled states whose diagonal is `pad_diag`.
        """
        idx, valid = self.compact_index(batch)
        S, K, N = M.shape[:3]
        Nc = idx.shape[1]
        M = torch.gather(M, 2, idx[:, None, :, None].expand(S, K, Nc, N))
        M = torch.gather(M, 3, idx[:, None, None, :].expand(S, K, Nc, Nc))
        pair = (valid.unsqueeze(-1) & valid.unsqueeze(-2))[:, None]
        M = torch.where(pair, M, torch.zeros((), dtype=M.dtype, device=M.device))
        pad = torch.where(valid, 0.0, pad_diag).to(M.dtype)
        return M + torch.diag_embed(pad[:, None].expand(S, K, Nc))

    def hamiltonian(self, batch: dict, tb: dict, kfrac: torch.Tensor | None = None) -> torch.Tensor:
        """
        Bloch Hamiltonians (S, K, Nc, Nc) on each structure's real orbitals only (per-element
        basis), padded with decoupled states at PAD_ENERGY.
        """
        return self.compact(batch, self.padded_hamiltonian(batch, tb, kfrac), PAD_ENERGY)

    def overlap(self, batch: dict, tb: dict, kfrac: torch.Tensor | None = None) -> torch.Tensor:
        """Overlap matrices S(k) (S, K, Nc, Nc): identity on-site, padding included."""
        n_s, A = len(batch["n_atoms"]), int(batch["n_atoms"].max())
        diag = tb["onsite"].new_ones((n_s, A, self.basis.n_orb))
        Sp = self.padded_bloch(batch, tb["edge_mask"], tb["overlap_blocks"], diag, kfrac)
        return self.compact(batch, Sp, 1.0)

    def forward(self, batch: dict, kfrac: torch.Tensor | None = None, return_aux: bool = False):
        """
        Predicted band energies (S, K, N), sorted, in eV relative to the DFT Fermi level.

        With return_aux, also a dict of auxiliary outputs: for the non-orthogonal model,
        "overlap_min_eig" (S, K), the smallest eigenvalue of each overlap matrix.
        """
        tb = self.tb_parameters(batch)
        H = self.hamiltonian(batch, tb, kfrac)
        aux = {}
        if self.overlap_head is None:
            eps = torch.linalg.eigvalsh(H)
        else:
            Smat = self.overlap(batch, tb, kfrac)
            eps, aux["overlap_min_eig"] = generalized_eigvalsh(H, Smat, self.cfg.overlap_floor)
        return (eps, aux) if return_aux else eps
