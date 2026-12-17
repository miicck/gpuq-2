"""
gpuq-epc: compare the TB model's electron-phonon coupling lambda_{q nu} with the DFT (Quantum
ESPRESSO) values stored in epcdata.

The DFT phonons (matdyn frequencies and displacement patterns) are fed to the TB model, so
only the electronic side (bands and dH/du) is compared.
"""

import numpy as np

from gpuq.epc import atomic_masses, modes_from_displacements

EPC_COLUMNS = [
    "id",
    "unique structure index",
    "lattice",
    "atomic numbers",
    "atom fractional coordinates",
    "q points",
    "q point lambdas",
    "frequencies",
    "matdyn q points",
    "matdyn frequencies",
    "matdyn eigenvectors real",
    "matdyn eigenvectors imag",
    "lambda.x q points",
    "lambda.x q weights",
    "smearing (smearing)",
    "lambda (smearing)",
]


def _wrap(x: np.ndarray) -> np.ndarray:
    return (x + 0.5) % 1.0 - 0.5


def epc_record(row: dict, tol: float = 1e-4) -> dict | None:
    """
    The DFT phonons and lambda_{q nu} of one calculation (None if unusable).

    epcdata stores q (both lists) in cartesian units of 2 pi / alat, alat = |a_1|, and the
    matdyn q-points in a different order from the lambdas': matdyn modes are matched to the
    lambdas' q by vector. q-points without a match are dropped. Weights (lambda.x's, in its own
    order) are matched by fractional q modulo G; None if any is missing.

    Returns id, z, frac, lattice, q (nq, 3) fractional, freqs (nq, nm) cm^-1, modes (nq, nm,
    nat, 3) unit dynamical-matrix eigenvectors (standard masses), lam (nq, n_smear, nm),
    weights (nq,) or None, smearings (n_smear,) Ry, lambda_smearing (n_smear,) or None.
    """
    try:
        lam = np.asarray(row["q point lambdas"], dtype=np.float64)
        q_cart = np.asarray(row["q points"], dtype=np.float64)
        freqs = np.asarray(row["frequencies"], dtype=np.float64)
        mq = np.asarray(row["matdyn q points"], dtype=np.float64)
        ev = np.asarray(row["matdyn eigenvectors real"], dtype=np.float64) + 1j * np.asarray(
            row["matdyn eigenvectors imag"], dtype=np.float64
        )
        smear = np.asarray(row["smearing (smearing)"], dtype=np.float64)
    except (TypeError, ValueError):  # missing or ragged (incomplete) data
        return None
    z = np.asarray(row["atomic numbers"], dtype=np.int64)
    frac = np.asarray(row["atom fractional coordinates"], dtype=np.float64)
    lattice = np.asarray(row["lattice"], dtype=np.float64)
    nat = len(z)
    if (
        lam.ndim != 3
        or lam.shape[0] != len(q_cart)
        or lam.shape[1] != len(smear)
        or lam.shape[2] != 3 * nat
        or freqs.shape != (len(q_cart), 3 * nat)
        or ev.ndim != 4
        or ev.shape[1:] != (3 * nat, nat, 3)
        or len(mq) != len(ev)
    ):
        return None

    d = np.linalg.norm(q_cart[:, None] - mq[None], axis=-1)
    keep = d.min(1) < tol
    if not keep.any():
        return None
    match = d.argmin(1)[keep]
    alat = np.linalg.norm(lattice[0])
    q = q_cart[keep] @ lattice.T / alat
    lam, freqs = lam[keep], freqs[keep]
    modes = np.stack([modes_from_displacements(ev[m], atomic_masses(z)) for m in match])

    weights = None
    lq, lw = row.get("lambda.x q points"), row.get("lambda.x q weights")
    if lq is not None and lw is not None and keep.all():
        lq, lw = np.asarray(lq, dtype=np.float64), np.asarray(lw, dtype=np.float64)
        if lq.shape == q.shape and len(lw) == len(lq):
            dd = np.abs(_wrap(q[:, None] - lq[None])).sum(-1)
            m = dd.argmin(1)
            if (dd.min(1) < 1e-3).all() and len(set(m.tolist())) == len(m):
                weights = lw[m] / lw.sum()
    ls = row.get("lambda (smearing)")
    return {
        "id": row["id"],
        "z": z,
        "frac": frac,
        "lattice": lattice,
        "q": q,
        "freqs": freqs,
        "modes": modes,
        "lam": lam,
        "weights": weights,
        "smearings": smear,
        "lambda_smearing": None if ls is None else np.asarray(ls, dtype=np.float64),
    }
