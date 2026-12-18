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

import contextlib
import itertools
import math

import numpy as np
import torch

from gpuq.data import collate
from gpuq.model import generalized_eigvalsh, lowdin_reduce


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


def structure_batch(model, frac, lattice, z, dtype=None) -> dict:
    """A single-structure batch (no k-points of interest) in the model's dtype and device."""
    return to_model(model, collate([_sample(frac, lattice, z)], model.cfg.neighbors), dtype)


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


def supercell(frac, lattice, z, q, neighbors) -> dict:
    """
    The q-commensurate supercell of parameter_response, as a numpy-collated batch (it needs no
    model, so a data-loader worker can build it). frac is wrapped into [0, 1) first.
    """
    frac = np.asarray(frac, dtype=np.float64) % 1.0
    ncell = supercell_size(q)
    frac_sc, lat_sc, z_sc, cell = build_supercell(frac, lattice, z, ncell)
    return {
        "batch": collate([_sample(frac_sc, lat_sc, z_sc)], neighbors),
        "cell": cell,
        "ncell": ncell,
        "n_atoms": len(z),
    }


def to_model(model, batch: dict, dtype=None) -> dict:
    """A collated batch on the model's device, floats in its dtype (or `dtype`)."""
    p = next(model.parameters())
    dtype = dtype or p.dtype
    return {
        k: (v.to(p.device, dtype) if v.is_floating_point() else v.to(p.device))
        if torch.is_tensor(v)
        else v
        for k, v in batch.items()
    }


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
    in the per-atom (padded) orbital layout. Differentiable (with respect to the model) as
    response(model, supercell(...), q).
    """
    return response(model, supercell(frac, lattice, z, q, model.cfg.neighbors), q)


def response(model, sc: dict, q, coeffs=None, checkpoint: bool = False, chunk: int = 8) -> dict:
    """
    parameter_response on a prebuilt `supercell`, differentiable with respect to the model.

    coeffs (V, P) complex: the response to V combinations of the patterns instead (e.g. phonon
    modes, see mode_coefficients), in place of the P patterns; it is linear, but this needs
    2 V rather than 2 P forward-mode passes. checkpoint: recompute each pass in the backward
    pass rather than keep its graph (whose memory would otherwise grow with V). The passes are
    vectorised, `chunk` at a time.
    """
    nat, ncell, cell = sc["n_atoms"], sc["ncell"], sc["cell"]
    b = to_model(model, sc["batch"])
    n_sc = len(b["z"])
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

    def derivatives(t):  # (n, n_sc, 3) tangents -> their derivatives, all at once
        return torch.func.vmap(lambda x: torch.func.jvp(params, (torch.zeros_like(x),), (x,))[1])(t)

    if checkpoint:
        from torch.utils.checkpoint import checkpoint as ckpt

        def jvps(t):
            return ckpt(derivatives, t, use_reentrant=False)
    else:
        jvps = derivatives

    # tangent of direction v in cell l: T = sum_p coeffs_vp exp(i theta_l) along p; its complex
    # response is J Re T + i J Im T
    theta = 2 * math.pi * cell @ np.asarray(q, dtype=np.float64)  # (n_sc,)
    P = 3 * nat
    coeffs = np.eye(P) if coeffs is None else np.asarray(coeffs).reshape(-1, P)
    kappa = np.arange(n_sc) % nat
    T = coeffs.reshape(-1, nat, 3)[:, kappa] * np.exp(1j * theta)[None, :, None]  # (V, n_sc, 3)
    parts = np.concatenate([T.real, T.imag])  # (2 V, n_sc, 3)
    nonzero = np.abs(parts).reshape(len(parts), -1).max(-1) > 1e-14  # Im T = 0 at q = 0, ...
    if not nonzero.any():
        raise ValueError("zero displacement directions")
    t = torch.as_tensor(parts[nonzero], dtype=dt, device=dev)
    d = [jvps(c) for c in t.split(chunk)]
    d = [torch.cat(x) for x in zip(*d)]
    where = torch.as_tensor(np.flatnonzero(nonzero), device=dev)
    V = len(T)
    resp = []
    for x in d:
        full = x.new_zeros(2 * V, *x.shape[1:]).index_copy(0, where, x)
        resp.append(torch.complex(full[:V], full[V:]))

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


# ---------------------------------------------------------------------------------------------
# Coupling matrix elements and lambda
# ---------------------------------------------------------------------------------------------

# hbar^2 / (amu Angstrom^2) in eV: sqrt(HBAR2_AMU_A2 / (2 M hbar w)) is the zero-point amplitude
HBAR2_AMU_A2 = 4.180159e-3
CM1_EV = 1.239841984e-4  # 1 cm^-1 as an energy (eV)
RY_EV = 13.605693122994
CM1_K = 1.438776877  # 1 cm^-1 as a temperature (K)


def generalized_eigh(H: torch.Tensor, S: torch.Tensor | None, floor: float = 0.1):
    """
    Eigenpairs of H c = e S c: (e (..., N), c (..., N, N)) with c^H S c = 1 (columns). S as
    in model.generalized_eigvalsh: shifted up to `floor` if its smallest eigenvalue is below.
    """
    if S is None:
        return torch.linalg.eigh(H)
    Hp, L, _ = lowdin_reduce(H, S, floor)
    e, y = torch.linalg.eigh(Hp)
    c = torch.linalg.solve_triangular(L.conj().transpose(-1, -2), y, upper=True)  # L^-H y
    return e, c


@torch.no_grad()
def bloch_eigh(model, batch: dict, tb: dict, kfrac: torch.Tensor):
    """Bands and S-orthonormal eigenvectors at kfrac (K, 3) of the single-structure batch."""
    layout = model.layout(batch)
    kf = kfrac.to(batch["edge_vec"].dtype).unsqueeze(0)
    H = model.hamiltonian(batch, tb, kf, layout)[0]
    S = model.overlap(batch, tb, kf, layout)[0] if "overlap_blocks" in tb else None
    return generalized_eigh(H, S, model.cfg.overlap_floor)


def gaussian(x: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.exp(-((x / sigma) ** 2)) / (math.sqrt(math.pi) * sigma)


@torch.no_grad()
def coupling(model, batch, tb, resp, k: torch.Tensor, q) -> dict:
    """
    Bare matrix elements g_p(k, q)_{mn} = <m, k+q| dH_p - eps dS_p |n, k> (P, K, N, N) of the
    displacement patterns p (eV / Angstrom), with eps the mean of the two band energies (both
    are at E_F where it matters). Also the bands "e_k", "e_kq" (K, N).
    """
    kq = k + torch.as_tensor(q, dtype=k.dtype, device=k.device)
    e_k, c_k = bloch_eigh(model, batch, tb, k)
    e_kq, c_kq = bloch_eigh(model, batch, tb, kq)
    M = perturbation_matrices(model, batch, resp, k, "blocks")
    if "overlap_blocks" in resp:
        dS = perturbation_matrices(model, batch, resp, k, "overlap_blocks")
        g_H = c_kq.conj().transpose(-1, -2) @ M @ c_k
        g_S = c_kq.conj().transpose(-1, -2) @ dS @ c_k
        eps = 0.5 * (e_kq.unsqueeze(-1) + e_k.unsqueeze(-2))
        g = g_H - eps * g_S
    else:
        g = c_kq.conj().transpose(-1, -2) @ M @ c_k
    return {"g": g, "e_k": e_k, "e_kq": e_kq}


def monkhorst_pack(mesh) -> np.ndarray:
    """Gamma-centred uniform mesh (prod(mesh), 3) of fractional k-points."""
    grids = np.meshgrid(*[np.arange(m) / m for m in mesh], indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=1)


def atomic_masses(z) -> np.ndarray:
    from ase.data import atomic_masses as table

    return table[np.asarray(z)]


def modes_from_displacements(u: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """
    Dynamical-matrix eigenvectors e (n_modes, n_atoms, 3), unit norm, from displacement
    patterns u (as matdyn writes them): e_kappa is proportional to sqrt(M_kappa) u_kappa.
    """
    e = np.asarray(u) * np.sqrt(np.asarray(masses))[None, :, None]
    return e / np.linalg.norm(e.reshape(len(e), -1), axis=1)[:, None, None]


def smeared_fermi_level(
    e: torch.Tensor, n_electrons: float, sigma: float, tol: float = 1e-10
) -> float:
    """
    The Fermi level (eV) at which Gaussian-smeared occupations 0.5 erfc((e - E_F) / sigma) of
    the bands e (K, N), on a uniform mesh, hold n_electrons per cell (2 per state), as Quantum
    ESPRESSO's efermig sets it. Found by bisection.
    """
    n_k = e.shape[0]
    e = e.flatten().double()

    def count(ef):
        return 2.0 * float(0.5 * torch.erfc((e - ef) / sigma).sum()) / n_k

    lo, hi = float(e.min()) - 10 * sigma, float(e.max()) + 10 * sigma
    if not count(lo) <= n_electrons <= count(hi):
        raise ValueError(f"{n_electrons} electrons don't fit in {e.numel() // n_k} bands")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if count(mid) < n_electrons else (lo, mid)
    return 0.5 * (lo + hi)


@torch.no_grad()
def self_consistent_fermi_level(model, frac, lattice, z, mesh, sigma: float) -> float:
    """
    The TB model's own Fermi level (eV, relative to the DFT one, its energy zero): Gaussian-
    smeared (width sigma, eV) on the Gamma-centred k `mesh`, holding the valence electrons its
    basis describes. Quantum ESPRESSO's elphsum likewise sets E_F for each double-delta smearing
    on its dense mesh. Raises ValueError if the basis's electron count is unknown.
    """
    frac = np.asarray(frac, dtype=np.float64) % 1.0
    batch = structure_batch(model, frac, lattice, z)
    n_el = int(model.valence_electrons(batch)[0])
    if n_el < 0:
        raise ValueError("the basis's valence electron count is unknown for this structure")
    tb = model.tb_parameters(batch)
    k = torch.as_tensor(monkhorst_pack(mesh), dtype=batch["edge_vec"].dtype)
    e = torch.cat(
        [
            bloch_eigh(model, batch, tb, kc.to(batch["edge_vec"].device))[0].cpu()
            for kc in k.split(256)
        ]
    )
    return smeared_fermi_level(e, n_el, sigma)


def mode_coefficients(frac, z, q, freqs_cm, modes, masses=None, min_freq_cm: float = 20.0):
    """
    The phonon modes as combinations of parameter_response's displacement patterns.

    frac is wrapped into [0, 1), and the modes' phases moved with the atoms (see epc_lambda for
    the conventions). Returns (wrapped frac, a (n_modes, 3 n_atoms) complex: the amplitude
    sqrt(hbar / 2 M_kappa w) e_{kappa alpha} of pattern p = 3 kappa + alpha in mode nu (Angstrom;
    0 for modes below min_freq_cm), hbar w (n_modes,) (eV), and which modes are kept).
    """
    frac = np.asarray(frac, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    masses = atomic_masses(z) if masses is None else np.asarray(masses)
    shift = np.floor(frac)
    modes = np.asarray(modes) * np.exp(-2j * np.pi * (shift @ q))[None, :, None]
    w = np.asarray(freqs_cm, dtype=np.float64) * CM1_EV  # hbar w, eV
    ok = w > min_freq_cm * CM1_EV
    amp = np.zeros(len(w))
    amp[ok] = np.sqrt(HBAR2_AMU_A2 / (2 * w[ok]))  # sqrt(hbar^2 / 2 hbar w), sqrt(eV) Angstrom
    a = (modes / np.sqrt(masses)[None, :, None]).reshape(len(w), -1) * amp[:, None]
    return frac - shift, a, w, ok


@torch.no_grad()
def epc_lambda(
    model,
    frac,
    lattice,
    z,
    q,
    freqs_cm: np.ndarray,
    modes: np.ndarray,
    mesh=(12, 12, 12),
    sigma: float = 0.02 * RY_EV,
    e_fermi: float | None = None,
    masses: np.ndarray | None = None,
    min_freq_cm: float = 20.0,
    chunk: int = 64,
) -> dict:
    """
    Mode-resolved coupling lambda_{q nu} of the TB model:

        lambda_{q nu} = 2 / (N_F w_{q nu}) sum_k w_k sum_mn |g^nu_mn(k, q)|^2
                        delta(e_{n k}) delta(e_{m k+q}),
        g^nu = sum_{kappa alpha} sqrt(hbar / (2 M_kappa w)) e^nu_{kappa alpha} g_{kappa alpha},

    on a Gamma-centred k `mesh`, with Gaussian deltas of width `sigma` (eV) about the Fermi
    level. N_F is the DOS per spin there with the same smearing and mesh, so sum_q w_q sum_nu
    lambda_{q nu} is the lambda of the Eliashberg function, as Quantum ESPRESSO's elphon reports
    it. By default (e_fermi=None) the Fermi level is the model's self-consistent one at this
    smearing and mesh, as elphsum sets it for each smearing (see self_consistent_fermi_level);
    a number fixes it instead (eV relative to the DFT Fermi level, the model's energy zero),
    e.g. to share one across q-points or to separate Fermi-level placement from g.

    q: fractional (reciprocal-lattice) coordinates, commensurate with a small supercell.
    freqs_cm (n_modes,): frequencies in cm^-1. Modes below min_freq_cm (imaginary ones
        included) get lambda = 0; Quantum ESPRESSO's elphsum neglects |w| < 20 cm^-1 too (and
        reports a negative lambda for imaginary modes beyond that).
    modes (n_modes, n_atoms, 3) complex: unit dynamical-matrix eigenvectors for the phase
        convention u_{kappa}(l) = e_kappa exp(2 pi i q.l) of the atoms at `frac` as given (any
        cell; the phases are moved with the atoms when frac is wrapped into the unit cell).
    masses: amu (default: standard atomic masses of z).

    Returns "lambda" (n_modes,), "gamma" (n_modes,) (the linewidth, eV), "dos" (N_F, states per
    eV per spin per cell), "e_fermi" (eV).
    """
    frac, a, w, ok = mode_coefficients(frac, z, q, freqs_cm, modes, masses, min_freq_cm)
    if e_fermi is None:
        e_fermi = self_consistent_fermi_level(model, frac, lattice, z, mesh, sigma)

    batch = structure_batch(model, frac, lattice, z)
    dev, dt = batch["edge_vec"].device, batch["edge_vec"].dtype
    cdt = torch.complex128 if dt == torch.float64 else torch.complex64
    tb = model.tb_parameters(batch)
    resp = parameter_response(model, frac, lattice, z, q)

    a = torch.as_tensor(a, dtype=cdt, device=dev)

    k_all = torch.as_tensor(monkhorst_pack(mesh), dtype=dt, device=dev)
    wk = 1.0 / len(k_all)
    dos = 0.0
    acc = torch.zeros(len(w), dtype=dt, device=dev)
    for s in range(0, len(k_all), chunk):
        k = k_all[s : s + chunk]
        out = coupling(model, batch, tb, resp, k, q)
        d_k = gaussian(out["e_k"] - e_fermi, sigma)  # (K, N)
        d_kq = gaussian(out["e_kq"] - e_fermi, sigma)
        dos += wk * float(d_k.sum())
        g = torch.einsum("vp,pkmn->vkmn", a, out["g"])
        acc += wk * torch.einsum("vkmn,km,kn->v", g.abs() ** 2, d_kq, d_k)
    acc = acc.cpu().numpy()
    lam = np.zeros(len(w))
    lam[ok] = 2.0 * acc[ok] / (dos * w[ok])
    gamma = np.zeros(len(w))
    gamma[ok] = 2 * np.pi * w[ok] * acc[ok]
    return {"lambda": lam, "gamma": gamma, "dos": dos, "e_fermi": float(e_fermi)}


# ---------------------------------------------------------------------------------------------
# Differentiable lambda, for training
# ---------------------------------------------------------------------------------------------


class _SmearedProjector(torch.autograd.Function):
    """P = sum_n delta(e_n) |n><n| of Hermitian H (..., N, N): see smeared_projector."""

    @staticmethod
    def forward(ctx, H, sigma: float):
        e, C = torch.linalg.eigh(H)
        f = gaussian(e, sigma)
        ctx.save_for_backward(e, C, f)
        ctx.sigma = sigma
        return (C * f.unsqueeze(-2).to(C.dtype)) @ C.conj().transpose(-1, -2)

    @staticmethod
    def backward(ctx, G):
        e, C, f = ctx.saved_tensors
        sigma = ctx.sigma
        de = e.unsqueeze(-1) - e.unsqueeze(-2)
        close = de.abs() < 1e-3 * sigma
        mid = 0.5 * (e.unsqueeze(-1) + e.unsqueeze(-2))
        slope = -2 * mid / sigma**2 * gaussian(mid, sigma)  # delta' at the midpoint
        diff = (f.unsqueeze(-1) - f.unsqueeze(-2)) / torch.where(close, 1.0, de)
        gamma = torch.where(close, slope, diff).to(C.dtype)
        Ch = C.conj().transpose(-1, -2)
        return C @ ((Ch @ G @ C) * gamma) @ Ch, None


def smeared_projector(H: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    The projector onto the states at zero energy, P = sum_n delta(e_n) |n><n|, of Hermitian H
    (..., N, N), with Gaussian deltas of width sigma. P is a smooth function of H, and its
    gradient takes divided differences of delta between bands (Daleckii-Krein), so unlike
    eigenvector gradients it stays finite at degeneracies.
    """
    return _SmearedProjector.apply(H, sigma)


def fermi_surface_sum(
    model, batch, tb, resp, k, q, e_fermi, sigma: float, detach_fs: bool = False
) -> torch.Tensor:
    """
    T_v(k) = sum_mn |g^v_mn(k, q)|^2 delta(e_{m k+q} - E_F) delta(e_{n k} - E_F) (V, K) for the
    V perturbations of resp (e.g. response along modes), with g as in `coupling`. Differentiable with
    respect to the model, resp and e_fermi (a scalar tensor or float), as Tr[A P_k A^H P_{k+q}]
    with smeared_projector's P in the Loewdin basis (H' = L^-1 H L^-H), where

        A = L_{k+q}^-1 dH L_k^-H - (H'_{k+q} D + D H'_k) / 2,   D = L_{k+q}^-1 dS L_k^-H,

    whose elements between eigenvectors are g's: eps dS's mean energy is applied by H'.

    detach_fs: don't differentiate through the projectors (the Fermi surface), only through A.
    """
    layout = model.layout(batch)
    kq = k + torch.as_tensor(q, dtype=k.dtype, device=k.device)
    overlap = "overlap_blocks" in tb

    def reduced(kf):
        H = model.hamiltonian(batch, tb, kf.unsqueeze(0), layout)[0]
        if not overlap:
            return H, None
        S = model.overlap(batch, tb, kf.unsqueeze(0), layout)[0]
        Hp, L, _ = lowdin_reduce(H, S, model.cfg.overlap_floor)
        return Hp, L

    H_k, L_k = reduced(k)
    H_kq, L_kq = reduced(kq)
    A = perturbation_matrices(model, batch, resp, k, "blocks")  # (V, K, N, N)
    if overlap:

        def sandwich(M):  # L_kq^-1 M L_k^-H
            Y = torch.linalg.solve_triangular(L_kq, M, upper=False)
            Z = torch.linalg.solve_triangular(L_k, Y.conj().transpose(-1, -2), upper=False)
            return Z.conj().transpose(-1, -2)

        D = sandwich(perturbation_matrices(model, batch, resp, k, "overlap_blocks"))
        A = sandwich(A) - 0.5 * (H_kq @ D + D @ H_k)
    eye = torch.eye(H_k.shape[-1], dtype=H_k.dtype, device=H_k.device)
    Hf_k, Hf_kq = (H_k.detach(), H_kq.detach()) if detach_fs else (H_k, H_kq)
    P_k = smeared_projector(Hf_k - e_fermi * eye, sigma)
    P_kq = smeared_projector(Hf_kq - e_fermi * eye, sigma)
    return ((P_kq @ A) * (A @ P_k).conj()).sum((-2, -1)).real


def mesh_bands(model, batch, tb, k: torch.Tensor) -> torch.Tensor:
    """Bands (K, N) at k (K, 3) of the single-structure batch, differentiable."""
    kf = k.unsqueeze(0)
    layout = model.layout(batch)
    H = model.hamiltonian(batch, tb, kf, layout)[0]
    if "overlap_blocks" not in tb:
        return torch.linalg.eigvalsh(H)
    S = model.overlap(batch, tb, kf, layout)[0]
    return generalized_eigvalsh(H, S, model.cfg.overlap_floor)[0]


def differentiable_fermi_level(e: torch.Tensor, n_electrons: float, sigma: float):
    """
    smeared_fermi_level of the bands e (K, N) as a tensor whose gradient is the implicit one:
    holding the electron count fixed, dE_F = sum delta(e - E_F) de / sum delta(e - E_F).
    """
    ef = smeared_fermi_level(e.detach(), n_electrons, sigma)
    d = gaussian(e.detach() - ef, sigma)
    return ef + (d * (e - e.detach())).sum() / d.sum().clamp(min=1e-30)


def lambda_item(
    frac, lattice, z, q, freqs_cm, modes, mesh, sigma, n_electrons, neighbors, masses=None
) -> dict:
    """
    lambda_estimate's input for one q (as epc_lambda's arguments; only modes above 20 cm^-1
    are kept, "kept" says which). Needs no model, so a data-loader worker can build it.
    """
    frac, a, w, ok = mode_coefficients(frac, z, q, freqs_cm, modes, masses)
    return {
        "batch": collate([_sample(frac, lattice, z)], neighbors),
        "sc": supercell(frac, lattice, z, q, neighbors),
        "q": np.asarray(q, dtype=np.float64),
        "a": a[ok],
        "w": w[ok],
        "kept": ok,
        "mesh": tuple(int(m) for m in mesh),
        "sigma": float(sigma),
        "n_electrons": n_electrons,
    }


def lambda_estimate(
    model,
    item: dict,
    max_k: int | None = None,
    generator: torch.Generator | None = None,
    modes=None,
    chunk: int = 64,
    detach_fs: bool = False,
) -> dict:
    """
    lambda_{q nu} of one q of a structure (see epc_lambda), differentiable with respect to the
    model, including through its self-consistent Fermi level and DOS; with detach_fs, only
    through the electron-phonon matrix (the Fermi surface - bands, E_F, N_F - is held fixed, to
    be trained by the band loss).

    item: see lambda_item. modes: indices into its kept modes, to compute only those (V of
    them; default all it kept).

    E_F and N_F come from the whole mesh. The Fermi-surface sum is over the whole mesh if it
    has at most max_k points (or max_k is None), or else is an unbiased estimate from max_k
    mesh points drawn with probability proportional to their DOS at E_F (plus a tenth of the
    mean, so every point can be drawn), each weighted by 1 / (its probability x max_k).

    Returns "lambda" (V,), "dos" and "e_fermi" (tensors).
    """
    batch = to_model(model, item["batch"])
    dt, dev = batch["edge_vec"].dtype, batch["edge_vec"].device
    sigma = float(item["sigma"])
    tb = model.tb_parameters(batch)
    k_all = torch.as_tensor(monkhorst_pack(item["mesh"]), dtype=dt, device=dev)
    with torch.no_grad() if detach_fs else contextlib.nullcontext():  # no graph to keep
        e = torch.cat([mesh_bands(model, batch, tb, k) for k in k_all.split(4 * chunk)])
    ef = differentiable_fermi_level(e, float(item["n_electrons"]), sigma)
    d = gaussian(e - ef, sigma)
    dos = d.sum(-1).mean()

    a, w = item["a"], item["w"]
    if modes is not None:
        a, w = a[modes], w[modes]
    resp = response(model, item["sc"], item["q"], a, checkpoint=torch.is_grad_enabled())
    if max_k is None or max_k >= len(k_all):
        k, wk = k_all, torch.full((len(k_all),), 1.0 / len(k_all), dtype=dt, device=dev)
    else:
        p = d.detach().sum(-1)
        p = p + 0.1 * p.mean() + 1e-12
        p = p / p.sum()
        idx = torch.multinomial(p.cpu(), max_k, replacement=True, generator=generator).to(dev)
        k, wk = k_all[idx], 1.0 / (p[idx] * max_k * len(k_all))
    acc = sum(
        (fermi_surface_sum(model, batch, tb, resp, kc, item["q"], ef, sigma, detach_fs) * wc).sum(
            -1
        )
        for kc, wc in zip(k.split(chunk), wk.split(chunk))
    )
    w = torch.as_tensor(w, dtype=dt, device=dev)
    return {"lambda": 2.0 * acc / (dos * w), "dos": dos, "e_fermi": ef}


def allen_dynes_tc(
    lam_qnu: np.ndarray,
    freqs_cm: np.ndarray,
    q_weights: np.ndarray,
    mu_star: float = 0.125,
    min_freq_cm: float = 20.0,
) -> dict:
    """
    Allen-Dynes (modified McMillan) Tc from mode-resolved couplings, as QE's lambda.x gives it:

        Tc = (w_log / 1.2) exp(-1.04 (1 + lambda) / (lambda - mu* (1 + 0.62 lambda))),
        lambda = sum_q w_q sum_nu lambda_{q nu},
        w_log = exp(sum_q w_q sum_nu lambda_{q nu} ln w_{q nu} / lambda),

    without the strong-coupling corrections f1 f2. Modes below min_freq_cm (imaginary ones
    included) are left out, as elphsum neglects them. Tc = 0 where the denominator is not
    positive (lambda too small to overcome mu*).

    lam_qnu, freqs_cm (cm^-1): (n_q, n_modes); q_weights (n_q,), normalised here.

    Returns "lambda", "omega_log" (K) and "tc" (K).
    """
    lam = np.asarray(lam_qnu, dtype=np.float64)
    f = np.asarray(freqs_cm, dtype=np.float64)
    w = np.asarray(q_weights, dtype=np.float64)
    w = (w / w.sum())[:, None]
    ok = f > min_freq_cm
    lam_w = np.where(ok, w * lam, 0.0)
    total = float(lam_w.sum())
    if total <= 0:
        return {"lambda": total, "omega_log": float("nan"), "tc": 0.0}
    w_log = float(np.exp((lam_w * np.log(np.where(ok, f, 1.0))).sum() / total)) * CM1_K
    d = total - mu_star * (1 + 0.62 * total)
    tc = w_log / 1.2 * np.exp(-1.04 * (1 + total) / d) if d > 1e-4 else 0.0
    return {"lambda": total, "omega_log": w_log, "tc": float(tc)}
