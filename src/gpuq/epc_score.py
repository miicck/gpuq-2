"""Score training runs identically, for comparisons between them (issue #9).

For each run directory, from its last.pt (best.pt is chosen by a val EPC loss whose definition
can differ between runs, so would select differently):
  1. lambda and Tc: gpuq-epc's comparison on one fixed set of test calculations (no f-block,
     seed 0, spacing mesh, the same smearing), with summarize's per-structure lambda and
     Allen-Dynes Tc metrics;
  2. the EPC val loss under one fixed definition (epc_loss's defaults: Huber, scale 1, no total
     term; DFT grid, DFT lambda <= 10) on the same val items, whatever loss the run trained on;
  3. bands: the final (full) validation row of log.csv;
  4. cost: wall time per epoch, and peak GPU memory from <run>.out if it exists.
Writes <run>/score/{metrics.json, lambda_qnu.parquet, structures.parquet}; structures.parquet
(per-structure lambda and Tc, TB and DFT) is what a paired bootstrap between runs needs.
"""

import json
import os
import re

import numpy as np


def band_metrics(log_csv: str) -> dict:
    """The last row of log.csv: the final full validation, plus time per epoch."""
    import polars as pl

    last = pl.read_csv(log_csv).row(-1, named=True)
    out = {k: last[k] for k in ("step", "epoch", "val_loss", "val_band_mae", "val_band_rmse")}
    out["val_w1"] = last["val_w1"]
    out["time_s"] = last["time"]
    out["time_per_epoch_s"] = last["time"] / last["epoch"] if last["epoch"] else float("nan")
    return out


def peak_memory_gib(stdout_path: str) -> float | None:
    """The largest 'peak <x>GiB' in a training run's stdout, or None if it has none."""
    if not os.path.exists(stdout_path):
        return None
    with open(stdout_path) as f:
        peaks = [float(m) for m in re.findall(r"peak ([0-9.]+)GiB", f.read())]
    return max(peaks) if peaks else None


def score_run(run: str, model, recs, epc_val, smearing_ev: float, k_spacing: float) -> dict:
    import polars as pl
    import torch

    from gpuq.epc_compare import compare_record, summarize
    from gpuq.train import evaluate_epc

    model.eval()
    val_epc = evaluate_epc(model, epc_val, {})
    model = model.double()
    rows = []
    for rec in recs:
        rows += compare_record(model, rec, smearing_ev, k_spacing)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    df = pl.DataFrame(rows)
    metrics, _, totals = summarize(df)
    out = os.path.join(run, "score")
    os.makedirs(out, exist_ok=True)
    df.write_parquet(os.path.join(out, "lambda_qnu.parquet"))
    totals.write_parquet(os.path.join(out, "structures.parquet"))
    metrics.update(
        {
            "val_epc_loss_fixed": val_epc,
            "n_epc_val_items": len(epc_val),
            "n_calcs": df["id"].n_unique(),
            "bands": band_metrics(os.path.join(run, "log.csv")),
            "peak_memory_gib": peak_memory_gib(run.rstrip("/") + ".out"),
        }
    )
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    import argparse
    import time

    import torch

    from gpuq.data import F_BLOCK
    from gpuq.epc_compare import load_records
    from gpuq.epc_data import EpcDataset
    from gpuq.train import load_checkpoint, setup_device

    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("runs", nargs="+", help="run directories (each with last.pt and log.csv)")
    p.add_argument("--checkpoint", default="last.pt")
    p.add_argument("--data", default="data/bands.parquet")
    p.add_argument("--epc-data", default="data/epc.parquet")
    p.add_argument("--limit", type=int, default=100, help="test calculations for lambda/Tc")
    p.add_argument("--max-atoms", type=int, default=16)
    p.add_argument("--epc-val", type=int, default=300, help="val items for the fixed EPC loss")
    p.add_argument("--smearing", type=float, default=0.272, help="eV (0.02 Ry)")
    p.add_argument("--k-spacing", type=float, default=0.15)
    p.add_argument("--force", action="store_true", help="rescore runs that have a score")
    a = p.parse_args()

    device = setup_device()
    recs = load_records(a.data, "test", a.limit, a.max_atoms, F_BLOCK, 0)
    for run in a.runs:
        if not a.force and os.path.exists(os.path.join(run, "score", "metrics.json")):
            print(f"{run}: already scored (--force to rescore)")
            continue
        t = time.time()
        model, _ = load_checkpoint(os.path.join(run, a.checkpoint), device)
        epc_val = EpcDataset(
            a.epc_data,
            "val",
            model.element_basis,
            model.cfg.neighbors,
            exclude_z=F_BLOCK,
            limit=a.epc_val,
        )
        m = score_run(run, model, recs, epc_val, a.smearing, a.k_spacing)
        s, tc = m["structures"], m["tc_allen_dynes"]
        print(
            f"{run} ({time.time() - t:.0f}s): lambda spearman {s.get('spearman', np.nan):.3f} "
            f"median|log10| {s.get('median_abs_log10_ratio', np.nan):.3f} "
            f"mean {s.get('mean_tb', np.nan):.3f} (DFT {s.get('mean_dft', np.nan):.3f}); "
            f"Tc spearman {tc.get('spearman', np.nan):.3f} MAE {tc.get('mae_K', np.nan):.2f} K; "
            f"val EPC {m['val_epc_loss_fixed']:.4f}; val band {m['bands']['val_loss']:.4f}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
