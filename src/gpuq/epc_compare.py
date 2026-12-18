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
    "k grid x",
    "k grid y",
    "k grid z",
]


def _wrap(x: np.ndarray) -> np.ndarray:
    return (x + 0.5) % 1.0 - 0.5


def dft_k_grid(row: dict) -> tuple[int, int, int] | None:
    """
    The calculation's k grid (from its QE input's K_POINTS automatic, the la2F grid that the
    DFT lambdas are summed over; shift dropped), or None if not recorded.
    """
    grid = [row.get(f"k grid {x}") for x in "xyz"]
    if any(n is None or int(n) < 1 for n in grid):
        return None
    return tuple(int(n) for n in grid)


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
        or smear.ndim != 1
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
        "k_grid": dft_k_grid(row),
        "smearings": smear,
        "lambda_smearing": None if ls is None else np.asarray(ls, dtype=np.float64),
    }


# ---------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------


def k_mesh(lattice: np.ndarray, spacing: float) -> tuple[int, int, int]:
    """Uniform mesh with at most `spacing` (1/Angstrom, 2 pi included) between k-points."""
    b = 2 * np.pi * np.linalg.inv(lattice).T
    return tuple(int(max(1, np.ceil(np.linalg.norm(bi) / spacing))) for bi in b)


def load_records(
    bands_path: str,
    split: str | None,
    limit: int | None,
    max_atoms: int,
    exclude_z: frozenset[int] | None,
    seed: int = 0,
) -> list[dict]:
    """
    EPC records of the structures in `split` (None: every split, each record's in its
    "split") of the band data, whose split is per unique structure, so no structure the model
    was fitted to leaks in through another calculation.
    """
    import polars as pl
    from epcdata.paths import load_local_dataset_lazy

    primary = load_local_dataset_lazy()
    bands = pl.scan_parquet(bands_path)
    if split is not None:
        bands = bands.filter(pl.col("split") == split)
    split_structs = (
        bands.select("id", "split")
        .join(primary.select("id", "unique structure index"), on="id")
        .select("unique structure index", "split")
        .unique("unique structure index")
    )
    lf = (
        primary.select(EPC_COLUMNS)
        .filter(
            pl.col("q point lambdas").is_not_null()
            & pl.col("matdyn eigenvectors real").is_not_null()
            & pl.col("atomic numbers").list.len().is_between(1, max_atoms)
        )
        .join(split_structs, on="unique structure index")
    )
    if exclude_z:
        lf = lf.filter(
            ~pl.col("atomic numbers").list.eval(pl.element().is_in(list(exclude_z))).list.any()
        )
    # random, not date, order; sorted first, as the join's row order is not deterministic
    df = lf.collect().sort("id")
    df = df.sample(fraction=1.0, shuffle=True, seed=seed)
    out = []
    for row in df.iter_rows(named=True):
        rec = epc_record(row)
        if rec is not None:
            rec["split"] = row["split"]
            out.append(rec)
            if limit is not None and len(out) >= limit:
                break
    return out


def degenerate_groups(freqs: np.ndarray, tol: float = 1.0) -> np.ndarray:
    """Label (n_modes,) of each mode's group of (near-)degenerate frequencies (cm^-1)."""
    order = np.argsort(freqs)
    labels = np.empty(len(freqs), dtype=np.int64)
    g = 0
    for a, i in enumerate(order):
        if a > 0 and freqs[i] - freqs[order[a - 1]] > tol:
            g += 1
        labels[i] = g
    return labels


def stored_smearing(smearings_ry: np.ndarray, smearing_ev: float, rtol: float = 0.05):
    """
    Index of the stored smearing (Ry) within rtol of smearing_ev (eV), and its value in eV;
    None if there is none. The stored widths (0.005 Ry steps) are >10% apart, so at most one
    matches.
    """
    from gpuq.epc import RY_EV

    stored = np.asarray(smearings_ry, dtype=np.float64) * RY_EV
    i = int(np.argmin(np.abs(stored - smearing_ev)))
    if abs(stored[i] - smearing_ev) > rtol * smearing_ev:
        return None
    return i, float(stored[i])


def compare_record(model, rec: dict, smearing_ev: float, k_spacing: float):
    """
    Rows (one per q, mode) of DFT and TB lambda_{q nu} for one calculation, at the stored
    smearing nearest smearing_ev (see stored_smearing), which the TB sum also uses. No rows if
    the calculation has no such smearing. The TB Fermi level is the model's self-consistent one
    at that smearing and mesh, shared by every q (no rows if its electron count is unknown).
    """
    from gpuq.epc import epc_lambda, self_consistent_fermi_level

    found = stored_smearing(rec["smearings"], smearing_ev)
    if found is None:
        return []
    smearing_index, sigma = found
    mesh = k_mesh(rec["lattice"], k_spacing)
    try:
        e_fermi = self_consistent_fermi_level(
            model, rec["frac"], rec["lattice"], rec["z"], mesh, sigma
        )
    except ValueError:
        return []
    rows = []
    for iq, q in enumerate(rec["q"]):
        out = epc_lambda(
            model,
            rec["frac"],
            rec["lattice"],
            rec["z"],
            q,
            rec["freqs"][iq],
            rec["modes"][iq],
            mesh=mesh,
            sigma=sigma,
            e_fermi=e_fermi,
        )
        groups = degenerate_groups(rec["freqs"][iq])
        for nu in range(len(rec["freqs"][iq])):
            rows.append(
                {
                    "id": rec["id"],
                    "q_index": iq,
                    "q": q.tolist(),
                    "q_weight": np.nan if rec["weights"] is None else rec["weights"][iq],
                    "mode": nu,
                    "group": int(groups[nu]),
                    "freq_cm": rec["freqs"][iq, nu],
                    "smearing_ev": sigma,
                    "lambda_dft": rec["lam"][iq, smearing_index, nu],
                    "lambda_tb": out["lambda"][nu],
                    "dos_tb": out["dos"],
                    "e_fermi_tb": out["e_fermi"],
                }
            )
    return rows


def summarize(df, min_freq_cm: float = 20.0, mu_star: float = 0.125) -> tuple[dict, object, object]:
    """
    Agreement of TB with DFT: per q and group of degenerate modes (whose individual lambdas
    depend on the arbitrary basis of the degenerate subspace), and per structure,
    sum_q w_q sum_nu lambda_{q nu}, with its omega_log and Allen-Dynes Tc (see allen_dynes_tc;
    the DFT Tc is recomputed from the DFT lambda_{q nu} at the same mu*, as the stored one is
    at mu* = 0.1). Modes below min_freq_cm are left out (QE neglects them, or they are
    imaginary, where QE's lambda is negative); structures with imaginary modes beyond
    -min_freq_cm (dynamically unstable) are left out of the per-structure comparison.
    """
    import polars as pl
    from scipy.stats import spearmanr

    from gpuq.epc import allen_dynes_tc

    stable = df.group_by("id").agg((pl.col("freq_cm").min() > -min_freq_cm).alias("stable"))
    real = df.filter(pl.col("freq_cm") > min_freq_cm)
    groups = real.group_by("id", "q_index", "group").agg(
        pl.col("lambda_dft").sum(), pl.col("lambda_tb").sum(), pl.col("freq_cm").mean()
    )
    totals = (
        real.filter(pl.col("q_weight").is_not_nan())
        .group_by("id")
        .agg(
            (pl.col("q_weight") * pl.col("lambda_dft")).sum().alias("lambda_dft"),
            (pl.col("q_weight") * pl.col("lambda_tb")).sum().alias("lambda_tb"),
        )
        .join(stable, on="id")
        .filter(pl.col("stable"))
    )
    tc_rows = []
    for id_ in totals["id"].to_list():
        d = df.filter(pl.col("id") == id_).sort("q_index", "mode")
        nq = d["q_index"].max() + 1
        shape = (nq, len(d) // nq)
        f = d["freq_cm"].to_numpy().reshape(shape)
        qw = d["q_weight"].to_numpy().reshape(shape)[:, 0]
        row = {"id": id_}
        for side in ("dft", "tb"):
            ad = allen_dynes_tc(
                d[f"lambda_{side}"].to_numpy().reshape(shape), f, qw, mu_star, min_freq_cm
            )
            row[f"omega_log_{side}"] = ad["omega_log"]
            row[f"tc_{side}"] = ad["tc"]
        tc_rows.append(row)
    if tc_rows:
        totals = totals.join(pl.DataFrame(tc_rows), on="id")

    def stats(t):
        if len(t) < 2:
            return {"n": len(t)}
        x, y = t["lambda_dft"].to_numpy(), t["lambda_tb"].to_numpy()
        eps = 1e-3
        lr = np.log10((y + eps) / (x + eps))
        return {
            "n": len(t),
            "spearman": float(spearmanr(x, y).statistic),
            "mae": float(np.abs(y - x).mean()),
            "mean_dft": float(x.mean()),
            "mean_tb": float(y.mean()),
            "median_abs_log10_ratio": float(np.median(np.abs(lr))),
            "median_log10_ratio": float(np.median(lr)),
        }

    def tc_stats(t):
        if len(t) < 2:
            return {"n": len(t)}
        x, y = t["tc_dft"].to_numpy(), t["tc_tb"].to_numpy()
        return {
            "n": len(t),
            "mu_star": mu_star,
            "spearman": float(spearmanr(x, y).statistic),
            "mae_K": float(np.abs(y - x).mean()),
            "median_abs_error_K": float(np.median(np.abs(y - x))),
            "mean_dft_K": float(x.mean()),
            "mean_tb_K": float(y.mean()),
        }

    metrics = {
        "mode_groups": stats(groups),
        "structures": stats(totals),
        "tc_allen_dynes": tc_stats(totals),
    }
    return metrics, groups, totals


def plot_comparison(groups, totals, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, t, title in [
        (axes[0], groups, "per q, degenerate mode group"),
        (axes[1], totals, "per structure (sum_q w_q sum_nu)"),
    ]:
        x, y = t["lambda_dft"].to_numpy(), t["lambda_tb"].to_numpy()
        eps = 1e-4
        ax.scatter(x + eps, y + eps, s=6, alpha=0.5)
        if len(x):
            lo = max(eps, min((x + eps).min(), (y + eps).min()))
            hi = max((x + eps).max(), (y + eps).max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("DFT lambda")
        ax.set_ylabel("TB lambda")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    import argparse
    import json
    import os

    import polars as pl
    import torch
    from tqdm import tqdm

    from gpuq.data import F_BLOCK
    from gpuq.train import load_checkpoint, setup_device

    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("checkpoint")
    p.add_argument("--data", default="data/bands.parquet", help="band data (for its split)")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=20, help="calculations to compare")
    p.add_argument("--max-atoms", type=int, default=16)
    p.add_argument(
        "--smearing",
        type=float,
        default=0.272,
        help="double-delta smearing (eV) to compare at: the DFT lambdas are stored at 0.005 Ry "
        "(0.068 eV) steps from 0.005 to 0.05 Ry (0.68 eV), and the one within 5%% of this is "
        "used, by the TB Fermi-surface sum too (default: 0.02 Ry)",
    )
    p.add_argument(
        "--k-spacing",
        type=float,
        default=0.15,
        help="TB k-mesh spacing for the Fermi-surface sum (1/Angstrom, 2 pi included)",
    )
    p.add_argument(
        "--mu-star",
        type=float,
        default=0.125,
        help="Coulomb pseudopotential for the Allen-Dynes Tc of TB and DFT alike (the stored "
        "DFT Tc uses 0.1, so it is recomputed from the DFT lambdas)",
    )
    p.add_argument("--float32", action="store_true", help="run the model in float32")
    p.add_argument("--out", default=None, help="default: <checkpoint dir>/epc")
    p.add_argument("--seed", type=int, default=0, help="which calculations --limit picks")
    a = p.parse_args()
    from gpuq.epc import RY_EV

    available = 0.005 * RY_EV * np.arange(1, 11)
    if stored_smearing(available / RY_EV, a.smearing) is None:
        p.error(
            f"--smearing {a.smearing} eV is not within 5% of a stored one: "
            + ", ".join(f"{v:.3f}" for v in available)
        )

    device = setup_device()
    model, ck = load_checkpoint(a.checkpoint, device)
    model.eval()
    if not a.float32:
        model = model.double()
    args = ck["args"]
    out = a.out or os.path.join(os.path.dirname(a.checkpoint), "epc")
    os.makedirs(out, exist_ok=True)

    recs = load_records(
        a.data,
        a.split,
        a.limit,
        a.max_atoms,
        F_BLOCK if args.get("exclude_f_block") else None,
        a.seed,
    )
    print(f"{len(recs)} calculations")
    rows = []
    for rec in tqdm(recs, desc="EPC", unit="calc"):
        rows += compare_record(model, rec, a.smearing, a.k_spacing)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    df = pl.DataFrame(rows)
    df.write_parquet(os.path.join(out, "lambda_qnu.parquet"))
    metrics, groups, totals = summarize(df, mu_star=a.mu_star)
    metrics.update(
        {
            "split": a.split,
            "smearing_ev": float(df["smearing_ev"][0]) if len(df) else None,
            "k_spacing": a.k_spacing,
        }
    )
    print(json.dumps(metrics, indent=2))
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    totals.write_parquet(os.path.join(out, "structures.parquet"))  # lambda, omega_log, Tc
    plot_comparison(groups, totals, os.path.join(out, "lambda.png"))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
