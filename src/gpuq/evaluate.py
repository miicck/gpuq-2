"""gpuq-eval: test-set metrics and band-structure plots for a trained checkpoint."""

import argparse
import json
import os

import numpy as np
import torch

from gpuq.data import F_BLOCK, BandDataset, collate, make_loader, to_device
from gpuq.loss import WindowedBandLoss
from gpuq.memory import MemoryPlanner
from gpuq.train import eval_chunk, eval_chunks, load_checkpoint, setup_device


@torch.no_grad()
def per_structure_metrics(model, ds, loss_fn, device, mem_fraction, batch_structures, workers):
    """Per-structure metrics over ds, in micro-batches planned to fit mem_fraction of the GPU."""
    model.eval()
    ids, w1, w1f, mae, rmse = [], [], [], [], []
    loader = make_loader(
        ds,
        model.cfg.neighbors,
        model.element_basis,
        shuffle=False,
        batch_structures=batch_structures,
        workers=workers,
    )
    planner = MemoryPlanner(model, device, mem_fraction)

    def run(batch, chunks, on_chunk):
        for idx in chunks:
            eval_chunk(model, batch, idx, loss_fn, device)
            on_chunk(idx)

    planner.probe(loader, run)
    print(planner.summary())
    for chunk, eps, out, bm in eval_chunks(model, loader, loss_fn, device, planner, learn=True):
        ids += chunk["ids"]
        w1 += out["w1"].tolist()
        w1f += out["w1_fermi"].tolist()
        mae += bm["mae"].tolist()
        rmse += bm["rmse"].tolist()
    return np.array(ids), np.array(w1), np.array(w1f), np.array(mae), np.array(rmse)


def dft_on_path(
    path_k: np.ndarray,
    dft_k: np.ndarray,
    dft_eig: np.ndarray,
    lattice: np.ndarray,
    frac: np.ndarray,
    z: np.ndarray,
    tol: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """
    DFT eigenvalues at the band-path points that coincide with a DFT k-point.

    The DFT k-points are an irreducible set, so each is expanded to its star (the crystal's
    point-group rotations, plus time reversal) and periodic images are included. A path point
    takes the eigenvalues of the nearest star point within `tol` (fractional coordinates,
    Euclidean), as in gpuq's band plots.

    Returns (indices of the matched path points, their DFT eigenvalues (n_matched, n_bands)).
    """
    import spglib
    from scipy.spatial import cKDTree

    spglib.error.OLD_ERROR_HANDLING = False  # raise instead of returning None
    try:
        rots = spglib.get_symmetry((lattice, frac, z), symprec=1e-3)["rotations"]
    except spglib.error.SpglibError:
        rots = np.eye(3, dtype=int)[None]  # no symmetry: still match the k-points themselves
    # a real-space rotation R (fractional) maps a reciprocal fractional k to k @ R
    star = np.einsum("kj,rji->rki", dft_k, rots)  # (R, K, 3)
    star = np.concatenate([star, -star])  # time reversal
    owner = np.tile(np.arange(len(dft_k)), len(star))
    tree = cKDTree(np.mod(star.reshape(-1, 3), 1.0) % 1.0, boxsize=1.0)
    dist, j = tree.query(np.mod(path_k, 1.0) % 1.0)
    hit = np.where(dist < tol)[0]
    return hit, dft_eig[owner[j[hit]]]


@torch.no_grad()
def plot_structure(model, sample, device, path, e_lo, e_hi, full_k=None, k_tol=0.01):
    """
    full_k: optional (kfrac, eig) on the structure's whole DFT k-mesh, used to place DFT points
    on the band path (sample's own k-points may be a subset).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ase.cell import Cell

    batch = to_device(collate([sample], model.cfg.neighbors), device)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [2, 1]})

    # Left: TB along a high-symmetry path, with DFT where a DFT k-point lies on the path
    ax = axes[0]
    try:
        bp = Cell(sample["lattice"]).bandpath(npoints=200)
        k = torch.tensor(bp.kpts, dtype=torch.float32, device=device)[None]
        eps = model(batch, kfrac=k)[0].cpu().numpy()
        x, X, labels = bp.get_linear_kpoint_axis()
        ax.plot(x, eps, color="C0", lw=1)
        dk, de = full_k if full_k is not None else (sample["kfrac"], sample["eig"])
        hit, eig = dft_on_path(
            bp.kpts, dk, de, sample["lattice"], sample["frac"], sample["z"], tol=k_tol
        )
        ax.plot(np.repeat(x[hit], eig.shape[1]), eig.ravel(), "k.", ms=3)
        ax.plot([], [], color="C0", label="TB")
        ax.plot([], [], "k.", label=f"DFT (k within {k_tol:g})")
        ax.axhline(sample["e_max"], color="r", lw=0.5, label="DFT bands complete below")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_xticks(X, [lb.replace("G", r"$\Gamma$") for lb in labels])
        for xx in X:
            ax.axvline(xx, color="0.8", lw=0.5)
        ax.set_xlim(x[0], x[-1])
    except Exception as e:  # unusual cells can defeat ase's path finder
        ax.text(0.5, 0.5, f"no band path: {e}", transform=ax.transAxes, ha="center")
    ax.axhline(0, color="k", ls="--", lw=0.5)
    ax.set_ylim(e_lo, e_hi)
    ax.set_ylabel(r"$E - E_F$ (eV)")
    ax.set_title(f"{sample['id']}  (TB along path)")

    # Right: TB vs DFT at the DFT k-points
    ax = axes[1]
    eps = model(batch)[0].cpu().numpy()
    nk = len(sample["kw"])
    for ik in range(nk):
        ax.plot([ik - 0.3, ik + 0.3], np.tile(eps[ik], (2, 1)), color="C0", lw=1)
        ax.plot(np.full(sample["eig"].shape[1], ik), sample["eig"][ik], "k.", ms=3)
    ax.plot([], [], color="C0", label="TB")
    ax.plot([], [], "k.", label="DFT")
    ax.axhline(0, color="k", ls="--", lw=0.5)
    ax.axhline(sample["e_max"], color="r", lw=0.5, label="DFT bands complete below")
    ax.set_ylim(e_lo, e_hi)
    ax.set_xlabel("irreducible k-point")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--data", default="data/bands.parquet")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default=None, help="defaults to <checkpoint dir>/eval")
    p.add_argument("--n-plots", type=int, default=12)
    p.add_argument(
        "--k-tol",
        type=float,
        default=0.01,
        help="plot DFT on the band path where a DFT k-point (or a symmetry image) is within "
        "this fractional-coordinate distance of a path point",
    )
    p.add_argument(
        "--gpu-mem-fraction",
        type=float,
        default=0.35,
        help="GPU memory to plan micro-batches for (a target, not a hard cap)",
    )
    p.add_argument(
        "--batch-structures",
        type=int,
        default=30,
        help="structures loaded per batch (each split into micro-batches that fit memory)",
    )
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()

    device = setup_device()
    model, ck = load_checkpoint(a.checkpoint, device)
    args = ck["args"]
    out = a.out or os.path.join(os.path.dirname(a.checkpoint), "eval")
    os.makedirs(out, exist_ok=True)

    # evaluate on the same population the model was trained on
    ds = BandDataset(
        a.data,
        a.split,
        exclude_z=F_BLOCK if args.get("exclude_f_block") else None,
        max_k=args.get("max_k"),  # fixed subset of large k-meshes, as for validation
        resample_k=False,
    )
    loss_fn = WindowedBandLoss(args["e_lo"], args["e_hi"], fermi_weight=0.0).to(device)
    ids, w1, w1f, mae, rmse = per_structure_metrics(
        model, ds, loss_fn, device, a.gpu_mem_fraction, a.batch_structures, a.workers
    )
    metrics = {
        "split": a.split,
        "n_structures": len(ids),
        "w1_mean_eV_per_state": float(w1.mean()),
        "w1_median_eV_per_state": float(np.median(w1)),
        "w1_p90_eV_per_state": float(np.quantile(w1, 0.9)),
        "w1_fermi_mean": float(w1f.mean()),
        "w1_fermi_median": float(np.median(w1f)),
        # bands matched by index (one offset per structure), k-weighted, eV
        "band_mae_mean_eV": float(np.nanmean(mae)),
        "band_mae_median_eV": float(np.nanmedian(mae)),
        "band_rmse_mean_eV": float(np.nanmean(rmse)),
        "band_rmse_p90_eV": float(np.nanquantile(rmse, 0.9)),
    }
    print(json.dumps(metrics, indent=2))
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    np.savez(
        os.path.join(out, "per_structure.npz"),
        ids=ids,
        w1=w1,
        w1_fermi=w1f,
        band_mae=mae,
        band_rmse=rmse,
    )

    # Plot structures spread across the error distribution (best -> worst)
    order = np.argsort(w1)
    picks = order[np.linspace(0, len(order) - 1, a.n_plots).astype(int)]
    index = {id_: i for i, id_ in enumerate(ds.ids)}
    for rank, i in enumerate(picks):
        j = index[ids[i]]
        smp = ds[j]
        full_k = (ds.kfrac[j], ds.eig[j].reshape(ds.n_k[j], ds.nb[j]))
        plot_structure(
            model,
            smp,
            device,
            os.path.join(out, f"bands_{rank:02d}_w1_{w1[i]:.3f}.png"),
            args["e_lo"],
            args["e_hi"],
            full_k=full_k,
            k_tol=a.k_tol,
        )
    print(f"Wrote metrics and {len(picks)} plots to {out}")


if __name__ == "__main__":
    main()
