"""
Electron-phonon coupling of the tight-binding model.

A phonon of wavevector q displaces atom kappa in cell l by u e_kappa exp(2 pi i q.l) (q and l
fractional). Every TB parameter depends on the whole environment through the GNN, so its first-
order change is found exactly by forward-mode differentiation of the model on a q-commensurate
supercell: two real displacement patterns, cos and sin of 2 pi q.l, give the real and imaginary
parts of the complex response. The response of the parameters of the home cell (on-site energies
of its atoms, blocks of the bonds leaving them) then fixes the perturbation for every cell, and
its matrix between Bloch sums is

    dH(k+q, k)_{ia,jb} = delta_ij delta_ab d e_{i,a} + sum_n dB_{i0,jn} exp(2 pi i k.n),

summed over the bonds (i in cell 0) -> (j in cell n). Likewise dS (no on-site part). The
adaptive bonding range of each bond (NeighborConfig) is held fixed: it depends on neighbour
distances through a sort, and has no derivative in a degenerate neighbour shell.
"""

import itertools
import math

import numpy as np
import torch

from gpuq.data import collate


def supercell_size(q: np.ndarray, max_n: int = 12, tol: float = 1e-5) -> np.ndarray:
    """Smallest diagonal supercell (3,) int on which exp(2 pi i q.l) is periodic."""
    q = np.asarray(q, dtype=np.float64)
    out = []
    for qa in q:
        for n in range(1, max_n + 1):
            if abs(n * qa - round(n * qa)) < tol:
                out.append(n)
                break
        else:
            raise ValueError(f"q = {q} is not commensurate with a supercell of <= {max_n}")
    return np.array(out)


def _sample(frac, lattice, z) -> dict:
    return {
        "id": "",
        "z": np.asarray(z, dtype=np.int64),
        "frac": np.asarray(frac, dtype=np.float64),
        "lattice": np.asarray(lattice, dtype=np.float64),
        "kfrac": np.zeros((1, 3), np.float32),
        "kw": np.ones(1, np.float32),
        "eig": np.zeros((1, 1), np.float32),
        "e_max": np.float32(0.0),
    }


def structure_batch(model, frac, lattice, z, dtype=None, device=None) -> dict:
    """A single-structure batch (no k-points of interest) in the model's dtype and device."""
    p = next(model.parameters())
    dtype, device = dtype or p.dtype, device or p.device
    b = collate([_sample(frac, lattice, z)], model.cfg.neighbors)
    return {
        k: (v.to(device, dtype) if v.is_floating_point() else v.to(device))
        if torch.is_tensor(v)
        else v
        for k, v in b.items()
    }


def build_supercell(frac, lattice, z, ncell):
    """
    Diagonal supercell: cells l in C order of (l1, l2, l3), the primitive atoms within each.

    frac must be in [0, 1). Returns (frac_sc, lattice_sc, z_sc, cell (n_sc, 3) int).
    """
    frac, lattice, z = np.asarray(frac), np.asarray(lattice), np.asarray(z)
    ncell = np.asarray(ncell)
    cells = np.array(list(itertools.product(*[range(n) for n in ncell])), dtype=np.int64)
    cell = np.repeat(cells, len(z), axis=0)
    frac_sc = (np.tile(frac, (len(cells), 1)) + cell) / ncell
    return frac_sc, lattice * ncell[:, None], np.tile(z, len(cells)), cell


@torch.no_grad()
def parameter_response(model, frac, lattice, z, q) -> dict:
    """
    First-order change of the TB parameters under the Bloch displacement patterns of q.

    Pattern p = 3 kappa + alpha moves atom kappa along cartesian alpha by exp(2 pi i q.l) (Angstrom)
    in every cell l. frac is wrapped into [0, 1) first, which sets the cell each atom is in (so
    a phonon eigenvector for other coordinates needs the matching phase, see wrap_phase).

    Returns, as complex tensors over patterns P = 3 n_atoms:
      "onsite" (P, n_atoms, n_orb): d e_{i,a};
      "blocks", "overlap_blocks" (P, E, n_orb, n_orb): dB, dS of the E bonds leaving the home
          cell, whose atoms are "i", "j" (E,) and cell offset "n" (E, 3) (float);
    in the per-atom (padded) orbital layout.
    """
    frac = np.asarray(frac, dtype=np.float64) % 1.0
    z = np.asarray(z)
    nat = len(z)
    ncell = supercell_size(q)
    frac_sc, lat_sc, z_sc, cell = build_supercell(frac, lattice, z, ncell)
    b = structure_batch(model, frac_sc, lat_sc, z_sc)
    dev, dt = b["edge_vec"].device, b["edge_vec"].dtype
    b["edge_canonical"] = torch.ones_like(b["edge_canonical"])  # blocks of every directed bond
    home = (b["edge_i"] < nat).nonzero().squeeze(-1)  # bonds leaving cell 0 (its atoms come first)
    src, dst = b["edge_j"], b["edge_i"]
    vec0 = b["edge_vec"]

    def params(u):
        bb = dict(b, edge_vec=vec0 + u[src] - u[dst])
        tb = model.tb_parameters(bb)
        out = [tb["onsite"][:nat], tb["blocks"][home]]
        if "overlap_blocks" in tb:
            out.append(tb["overlap_blocks"][home])
        return tuple(out)

    theta = 2 * math.pi * torch.as_tensor(cell @ np.asarray(q, dtype=np.float64), device=dev)
    kappa = torch.arange(len(z_sc), device=dev) % nat
    u0 = torch.zeros(len(z_sc), 3, dtype=dt, device=dev)
    resp = []
    for p in range(3 * nat):
        parts = []
        for wave in (torch.cos(theta), torch.sin(theta)):
            t = torch.zeros_like(u0)
            sel = kappa == p // 3
            t[sel, p % 3] = wave[sel].to(dt)
            parts.append(torch.func.jvp(params, (u0,), (t,))[1])
        resp.append([torch.complex(re, im) for re, im in zip(*parts)])
    resp = [torch.stack(r) for r in zip(*resp)]

    # bond (i in cell 0) -> (j in cell l_j, supercell offset m): primitive offset l_j + N m
    j_sc = b["edge_j"][home]
    n = torch.as_tensor(cell, device=dev)[j_sc] + b["edge_n"][home].long() * torch.as_tensor(
        ncell, device=dev
    )
    out = {
        "onsite": resp[0],
        "blocks": resp[1],
        "i": b["edge_i"][home],
        "j": j_sc % nat,
        "n": n.to(dt),
    }
    if len(resp) > 2:
        out["overlap_blocks"] = resp[2]
    return out


@torch.no_grad()
def perturbation_matrices(
    model, batch: dict, resp: dict, kfrac: torch.Tensor, key: str = "blocks"
) -> torch.Tensor:
    """
    dH(k+q, k) (P, K, N, N) on the structure's real orbitals, for the single-structure `batch`
    (structure_batch of the primitive cell). key="overlap_blocks" gives dS(k+q, k) instead.
    """
    layout = model.layout(batch)
    N, mask, row = layout["N"], layout["mask"], layout["row"]
    i, j = resp["i"], resp["j"]
    blocks = resp[key]
    P, K = blocks.shape[0], kfrac.shape[0]
    e, a, bb = (mask[i].unsqueeze(-1) & mask[j].unsqueeze(-2)).nonzero(as_tuple=True)
    target = row[i[e], a] * N + row[j[e], bb]
    theta = 2 * math.pi * (kfrac.to(resp["n"].dtype) @ resp["n"].T)  # (K, E)
    phase = torch.polar(torch.ones_like(theta), theta)
    contrib = blocks[:, e, a, bb].unsqueeze(1) * phase[:, e]  # (P, K, pairs)
    M = contrib.new_zeros(P, K, N * N).index_add_(2, target, contrib).view(P, K, N, N)
    if key == "blocks":
        ia, oa = mask.nonzero(as_tuple=True)
        d = resp["onsite"][:, ia, oa]  # (P, real orbitals)
        diag = torch.diagonal(M, dim1=-2, dim2=-1)
        diag[..., row[ia, oa]] += d.unsqueeze(1)
    return M
