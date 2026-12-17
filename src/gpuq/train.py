"""gpuq-train: fit the ML tight-binding model to DFT band structures."""

import argparse
import csv
import math
import os
import shutil
import time
from datetime import datetime, timedelta

import numpy as np
import torch

from gpuq.data import F_BLOCK, BandDataset, make_loader, slice_batch, to_device
from gpuq.loss import BandMatchedLoss, WindowedBandLoss, band_matched_error
from gpuq.memory import MemoryPlanner
from gpuq.model import ModelConfig, TightBindingModel

BATCH_LOG = "batches.csv"
BATCH_LOG_COLUMNS = (
    "structures",
    "is_training",
    "loss",
    "w1",
    "w1_fermi",
    "band_mae",
    "band_rmse",
    "lr",
    "time",
)
LOG_COLUMNS = (
    "step",
    "epoch",
    "time",
    "lr",
    "train_loss",
    "train_w1",
    "val_loss",
    "val_w1",
    "val_w1_fermi",
    "train_sps",
    "val_band_mae",
    "val_band_rmse",
)


def previous_run(out: str) -> dict:
    """
    Where an earlier run in `out` stopped, for --append: its last log.csv step, epoch and time,
    the later of that and batches.csv's last time, and its best val loss.
    """
    with open(os.path.join(out, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"--append: {out}/log.csv has no validation rows to continue from")
    last = rows[-1]
    t = float(last["time"])
    with open(os.path.join(out, BATCH_LOG), "rb") as f:
        f.seek(max(0, os.path.getsize(f.name) - 4096))
        tail = [
            ln
            for ln in f.read().decode().splitlines()
            if ln.count(",") == len(BATCH_LOG_COLUMNS) - 1
        ]
    if tail:
        t = max(t, float(tail[-1].split(",")[-1]))
    return {
        "step": int(last["step"]),
        "epoch": float(last["epoch"]),
        "time": t,
        "best": min(float(r["val_loss"]) for r in rows),
    }


def parse_deadline(text: str, now: datetime | None = None) -> datetime:
    """
    A training deadline: "HH:MM" (its next occurrence), an ISO date-time, or a duration from
    now such as "+90s", "+30m" or "+11h".
    """
    now = now or datetime.now()
    if text.startswith("+"):
        units = {"s": 1, "m": 60, "h": 3600}
        return now + timedelta(seconds=float(text[1:-1]) * units[text[-1]])
    if len(text) <= 5 and ":" in text:
        hh, mm = map(int, text.split(":"))
        t = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        return t if t > now else t + timedelta(days=1)
    return datetime.fromisoformat(text)


def _parse_bool(x: str) -> bool:
    if x.lower() in ("1", "true", "yes", "on"):
        return True
    if x.lower() in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {x!r}")


def _cli_type(default):
    """argparse type for a config field (bool('False') would be True)."""
    return _parse_bool if isinstance(default, bool) else type(default)


def setup_device() -> torch.device:
    """
    CUDA if available. Expandable segments reduce fragmentation from the ever-changing batch
    shapes. Call before anything touches CUDA. GPU use is not capped: --gpu-mem-fraction is the
    target batches are split to fit (see MemoryPlanner), not a limit.
    """
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Config fields added after checkpoints already existed, with the values that reproduce how
# those older models were built (their current defaults may differ).
LEGACY_CONFIG = {"global_shift": False, "overlap": False}


def load_checkpoint(path: str, device="cpu") -> tuple[TightBindingModel, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**{**LEGACY_CONFIG, **ck["model_config"]})
    model = TightBindingModel(cfg).to(device)
    model.load_state_dict(ck["model"])
    return model, ck


def eval_chunk(model, batch: dict, idx, loss_fn, device, count_offset: bool = True):
    """Forward pass and metrics (no gradient) for structures idx of a CPU batch."""
    with torch.no_grad():
        S = len(batch["n_atoms"])
        chunk = to_device(batch if len(idx) == S else slice_batch(batch, idx), device)
        if count_offset:
            chunk["n_valence"] = model.valence_electrons(chunk)
        eps = model(chunk)
        out = loss_fn(eps, chunk)
        bm = band_matched_error(eps, chunk, e_lo=loss_fn.e_lo)
        return chunk, eps, out, bm


def eval_chunks(model, loader, loss_fn, device, planner=None, count_offset=True, learn=False):
    """
    eval_chunk on every batch of loader, split into chunks by planner (whole batches without
    one); with learn, each chunk's peak memory trains the planner. Yields (chunk, eps, out, bm).
    """
    for batch in loader:
        st, chunks = planner.plan(batch) if planner else (None, [np.arange(len(batch["ids"]))])
        for idx in chunks:
            if learn:
                planner.begin()
            res = eval_chunk(model, batch, idx, loss_fn, device, count_offset)
            if learn:
                planner.record(st, idx)
            yield res


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, planner=None, count_offset: bool = True) -> dict:
    model.eval()
    tot = {"loss": 0.0, "w1": 0.0, "w1_fermi": 0.0, "band_mae": 0.0, "band_rmse": 0.0}
    tot["counted"] = 0.0
    n = n_bm = 0
    for chunk, eps, out, bm in eval_chunks(model, loader, loss_fn, device, planner, count_offset):
        S = len(chunk["ids"])
        tot["loss"] += out["loss"].item() * S
        tot["w1"] += float(out["w1"].sum())
        tot["w1_fermi"] += float(out["w1_fermi"].sum())
        ok = torch.isfinite(bm["mae"])  # NaN where no band could be matched
        tot["band_mae"] += float(bm["mae"][ok].sum())
        tot["band_rmse"] += float(bm["rmse"][ok].sum())
        tot["counted"] += float(bm["counted"].sum())
        n += S
        n_bm += int(ok.sum())
    model.train()
    res = {k: v / max(n, 1) for k, v in tot.items()}
    for k in ("band_mae", "band_rmse"):
        res[k] = tot[k] / max(n_bm, 1)
    return res


def train_step(
    model,
    loss_fn,
    batch: dict,
    chunks: list,
    device,
    count_offset: bool = True,
    overlap_penalty: float = 0.0,
    on_chunk=None,
) -> dict | None:
    """
    Gradients of one training batch, accumulated over micro-batches: forward and backward on
    each chunk (indices into the CPU batch) in turn. Each chunk's loss, a mean over its
    structures, is weighted by its share of the batch's structures, and the overlap penalty, a
    mean over real k-points, by its share of the batch's real k-points, so the accumulated
    gradient is exactly the full batch's. Grads are zeroed first; the caller clips and steps.

    on_chunk(idx): called after each chunk's backward (e.g. to record its peak memory).

    Returns the batch's loss and per-structure metrics (w1, w1_fermi, band_mae, band_rmse, in
    the order of the chunks' structures) and "shifted", the fraction of real k-points whose
    overlap matrix fell below the floor; None if a chunk failed (an eigensolver error or a
    non-finite loss), in which case the step should be skipped.
    """
    model.zero_grad(set_to_none=True)
    S = len(batch["n_atoms"])
    n_real_k = int(batch["n_k"].sum())
    loss, n_shifted = 0.0, 0
    eps = aux = out = None
    per_s = {k: [] for k in ("w1", "w1_fermi", "band_mae", "band_rmse")}
    for idx in chunks:
        chunk = to_device(batch if len(idx) == S else slice_batch(batch, idx), device)
        if count_offset:
            chunk["n_valence"] = model.valence_electrons(chunk)
        try:
            eps, aux = model(chunk, return_aux=True)
            out = loss_fn(eps, chunk)
            chunk_loss = out["loss"] * (len(idx) / S)
            if "overlap_min_eig" in aux:
                # keep every S comfortably positive definite (2 x the hard floor)
                lam = aux["overlap_min_eig"]
                lam = lam[torch.isfinite(lam)]  # real k-points only
                gap = (2 * model.cfg.overlap_floor - lam).clamp(min=0)
                chunk_loss = chunk_loss + overlap_penalty * gap.sum() / n_real_k
                n_shifted += int((lam < model.cfg.overlap_floor).sum())
        except torch.linalg.LinAlgError:
            return None
        if not torch.isfinite(chunk_loss):
            return None
        chunk_loss.backward()
        if on_chunk is not None:
            on_chunk(idx)
        loss += chunk_loss.item()
        bm = band_matched_error(eps.detach(), chunk, e_lo=loss_fn.e_lo)
        per_s["w1"].append(out["w1"].detach().float().cpu())
        per_s["w1_fermi"].append(out["w1_fermi"].detach().float().cpu())
        per_s["band_mae"].append(bm["mae"])
        per_s["band_rmse"].append(bm["rmse"])
        del chunk, eps, aux, out, chunk_loss, bm  # free before the next chunk's forward
    res = {k: torch.cat(v) for k, v in per_s.items()}
    res["chunks"] = len(chunks)
    res["loss"] = torch.tensor(loss)
    res["shifted"] = n_shifted / max(n_real_k, 1)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/bands.parquet")
    p.add_argument("--out", default="runs/default")
    p.add_argument("--limit", type=int, default=None, help="use only this many train structures")
    p.add_argument(
        "--max-k",
        type=int,
        default=128,
        help="k-points per structure: larger meshes are randomly subsampled (fixed for val)",
    )
    p.add_argument(
        "--gpu-mem-fraction",
        type=float,
        default=0.35,
        help="GPU memory to plan for: batches are split into micro-batches whose peak, predicted "
        "by a model fitted to measured peaks, fits this fraction (a target, not a hard cap)",
    )
    p.add_argument(
        "--exclude-f-block",
        action="store_true",
        help="drop structures containing La-Lu or Ac-Lr (no f orbitals in the basis)",
    )
    p.add_argument("--epochs", type=float, default=50.0)
    p.add_argument(
        "--until",
        default=None,
        help="train until this wall-clock deadline instead of for --epochs: HH:MM (next "
        "occurrence), ISO date-time or +duration (+30m, +11h). The cosine schedule runs on "
        "time, and the final full validation is budgeted to finish by the deadline.",
    )
    p.add_argument(
        "--max-cost",
        type=float,
        default=3e7,
        help="padded-size budget per batch (bounds GPU memory; see SizeBucketBatchSampler)",
    )
    p.add_argument("--max-batch", type=int, default=64, help="max structures per batch")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=1000, help="warm-up steps")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=2000, help="steps between validations")
    p.add_argument(
        "--val-structures",
        type=int,
        default=2000,
        help="fixed random subset of val used for periodic validation (full val at the end)",
    )
    p.add_argument("--e-lo", type=float, default=-8.0)
    p.add_argument("--e-hi", type=float, default=4.0)
    p.add_argument("--fermi-weight", type=float, default=4.0)
    p.add_argument(
        "--loss",
        choices=["w1", "band"],
        default="band",
        help="w1: windowed state-count W1; band: Huber loss on bands matched by index (gpuq-style)",
    )
    p.add_argument(
        "--huber-delta",
        type=float,
        default=1.0,
        help="--loss band: error (eV) above which the per-band loss grows linearly",
    )
    p.add_argument(
        "--band-taper",
        type=float,
        default=1.0,
        help="--loss band: matched pairs outside the window are weighted exp(-(d/taper)^2) at "
        "distance d (eV) from it (0: ignore them)",
    )
    p.add_argument(
        "--band-offset",
        choices=["count", "search"],
        default="count",
        help="band matching (loss and metric): TB/DFT band offset from the electron count where "
        "known (count), or always the best-fitting offset (search)",
    )
    p.add_argument(
        "--overlap-penalty",
        type=float,
        default=10.0,
        help="weight of the penalty keeping overlap eigenvalues above 2 x overlap_floor",
    )
    p.add_argument(
        "--resume",
        default=None,
        help="checkpoint to initialise from (weights only: the optimiser and the warm-up + cosine "
        "schedule start afresh, i.e. a warm restart)",
    )
    p.add_argument(
        "--append",
        action="store_true",
        help="continue the run in --out: a warm restart from its last.pt (or --resume), with "
        "log.csv and batches.csv appended to and step/epoch/time carried on, so the run's "
        "history stays one continuous curve; best.pt is replaced only by a better val loss",
    )
    p.add_argument(
        "--seed", type=int, default=0, help="seed for initialisation and the training batch order"
    )
    for f, v in ModelConfig().to_dict().items():
        p.add_argument(f"--{f.replace('_', '-')}", type=_cli_type(v), default=v)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = setup_device()
    os.makedirs(a.out, exist_ok=True)
    # --append: carry the earlier cycles' counters on (offsets added to everything logged)
    step0, epoch0, time0, best0 = 0, 0.0, 0.0, float("inf")
    if a.append:
        prev = previous_run(a.out)
        step0, epoch0, time0, best0 = prev["step"], prev["epoch"], prev["time"], prev["best"]
        a.resume = a.resume or os.path.join(a.out, "last.pt")
        shutil.copy(a.resume, os.path.join(a.out, f"last_step{step0}.pt"))  # keep each cycle's end
        print(f"Appending to {a.out} after step {step0} (epoch {epoch0:.3f}); from {a.resume}")

    cfg = ModelConfig(**{f: getattr(a, f) for f in ModelConfig().to_dict()})
    if a.resume:
        model, _ = load_checkpoint(a.resume, device)
        cfg = model.cfg
    else:
        model = TightBindingModel(cfg).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters, {cfg}")

    exclude = F_BLOCK if a.exclude_f_block else None
    train_ds = BandDataset(a.data, "train", limit=a.limit, exclude_z=exclude, max_k=a.max_k)
    val_ds = BandDataset(a.data, "val", exclude_z=exclude, max_k=a.max_k, resample_k=False)
    print(f"Data: {len(train_ds)} train / {len(val_ds)} val structures")
    loader_args = dict(
        neighbors=cfg.neighbors,
        basis=model.element_basis,
        max_cost=a.max_cost,
        max_batch=a.max_batch,
        workers=a.workers,
    )
    train_dl = make_loader(train_ds, shuffle=True, seed=a.seed, **loader_args)
    val_dl = make_loader(val_ds, shuffle=False, **loader_args)
    # A random (not size-sorted) subset, so periodic validation represents the whole population
    val_sub = BandDataset(
        a.data, "val", limit=a.val_structures, exclude_z=exclude, max_k=a.max_k, resample_k=False
    )
    val_sub_dl = make_loader(val_sub, shuffle=False, **loader_args)
    print(f"Batches/epoch: {len(train_dl)} (~{len(train_ds) / len(train_dl):.1f} structures each)")

    if a.loss == "band":
        loss_fn = BandMatchedLoss(
            a.e_lo,
            a.e_hi,
            fermi_weight=a.fermi_weight,
            huber_delta=a.huber_delta,
            taper=a.band_taper,
        ).to(device)
    else:
        loss_fn = WindowedBandLoss(a.e_lo, a.e_hi, fermi_weight=a.fermi_weight).to(device)
    count_offset = a.band_offset == "count"

    def run_train(batch, chunks, on_chunk):
        return train_step(
            model,
            loss_fn,
            batch,
            chunks,
            device,
            count_offset=count_offset,
            overlap_penalty=a.overlap_penalty,
            on_chunk=on_chunk,
        )

    # Seed the memory model on validation batches (forward + backward, no step), so the training
    # batch order does not depend on it
    planner = MemoryPlanner(model, device, a.gpu_mem_fraction)
    t_probe = time.time()
    planner.probe(val_sub_dl, run_train)
    model.zero_grad(set_to_none=True)
    print(f"{planner.summary()} (probes {time.time() - t_probe:.0f}s)")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total = int(a.epochs * len(train_dl))
    step, best = 0, best0
    t0 = time.time()
    deadline = parse_deadline(a.until).timestamp() if a.until else None
    if deadline is not None:
        print(f"Training until {datetime.fromtimestamp(deadline):%Y-%m-%d %H:%M}")
    final_val_time = 0.0  # estimate of the final full validation, scaled from the subset

    def progress() -> float:
        """Fraction of training done: by steps, or by wall-clock time with --until."""
        if deadline is None:
            return min(step, total) / total
        return min(1.0, (time.time() - t0) / max(deadline - final_val_time - t0, 1e-9))

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * progress())),
    )

    # Per-batch log for live plotting (gpuq-plot-training): one line per training step, and
    # one per validation pass (is_training=0, structures = size of the validation set).
    # Line-buffered, so readers only ever see whole lines.
    batch_log = open(os.path.join(a.out, BATCH_LOG), "a" if a.append else "w", buffering=1)
    if not a.append:
        batch_log.write(",".join(BATCH_LOG_COLUMNS) + "\n")

    def log_batch(n_structures, is_training, out, lr):
        vals = [float(torch.nanmean(out[k].detach().float())) for k in BATCH_LOG_COLUMNS[2:7]]
        batch_log.write(
            f"{n_structures},{int(is_training)},"
            + ",".join(f"{v:.6g}" for v in vals)
            + f",{lr:.4g},{time0 + time.time() - t0:.2f}\n"
        )

    log_path = os.path.join(a.out, "log.csv")
    log_file = open(log_path, "a" if a.append else "w", newline="")
    log = csv.writer(log_file, lineterminator="\n")
    if not a.append:
        log.writerow(LOG_COLUMNS)

    def save(name, extra=None):
        torch.save(
            {
                "model": model.state_dict(),
                "model_config": cfg.to_dict(),
                "args": vars(a),
                "step": step0 + step,
                **(extra or {}),
            },
            os.path.join(a.out, name),
        )

    run_loss = run_w1 = 0.0
    run_n = n_skipped = 0
    run_shifted = 0.0
    run_chunks = 0
    # throughput in training structures per second, excluding time spent validating:
    # win_* since the last progress line, csv_* since the last log.csv row
    win_structs, win_t0 = 0, time.time()
    csv_structs, csv_time = 0, 0.0
    model.train()
    while progress() < 1:
        for batch in train_dl:
            out = planner.run_chunks(batch, run_train)
            if out is None:
                n_skipped += 1
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            sched.step()
            step += 1
            run_loss += out["loss"].item()
            run_w1 += float(out["w1"].mean())
            run_shifted += out["shifted"]
            run_chunks += out["chunks"]
            run_n += 1
            win_structs += len(batch["n_atoms"])
            log_batch(len(batch["n_atoms"]), True, out, sched.get_last_lr()[0])
            finished = progress() >= 1

            if step % 100 == 0 or step % a.eval_every == 0 or finished:
                dt = time.time() - win_t0
                sps = win_structs / max(dt, 1e-9)
                csv_structs, csv_time = csv_structs + win_structs, csv_time + dt
                win_structs, win_t0 = 0, time.time()
            if step % 100 == 0:
                print(
                    (f"step {step}/{total} " if deadline is None else f"step {step} ")
                    + f"({progress():.1%}) ep {step / len(train_dl):.2f} "
                    f"loss {run_loss / run_n:.4f} w1 {run_w1 / run_n:.4f} eV "
                    f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s sps {sps:.0f} "
                    f"chunks/step {run_chunks / run_n:.1f} "
                    f"peak {planner.take_peak() / 2**30:.1f}GiB"
                    + (f" S<floor {run_shifted / run_n:.1%}" if model.cfg.overlap else "")
                    + (f" (skipped {n_skipped})" if n_skipped else ""),
                    flush=True,
                )
            if step % a.eval_every == 0 or finished:
                t_val = time.time()
                v = evaluate(
                    model,
                    val_dl if finished else val_sub_dl,
                    loss_fn,
                    device,
                    planner,
                    count_offset=count_offset,
                )
                n_val = len(val_ds) if finished else len(val_sub)
                log_batch(n_val, False, {k: torch.tensor(v[k]) for k in v}, sched.get_last_lr()[0])
                if not finished:  # budget the full validation (+20%) before the deadline
                    final_val_time = 1.2 * (time.time() - t_val) * len(val_ds) / len(val_sub)
                print(
                    f"  val: loss {v['loss']:.4f} w1 {v['w1']:.4f} eV/state "
                    f"w1(E_F+-1eV) {v['w1_fermi']:.4f} "
                    f"band mae {v['band_mae']:.4f} rmse {v['band_rmse']:.4f} eV "
                    f"(offset counted {v['counted']:.0%})",
                    flush=True,
                )
                log.writerow(
                    [
                        step0 + step,
                        f"{epoch0 + step / len(train_dl):.3f}",
                        f"{time0 + time.time() - t0:.0f}",
                        f"{sched.get_last_lr()[0]:.3e}",
                        f"{run_loss / run_n:.5f}",
                        f"{run_w1 / run_n:.5f}",
                        f"{v['loss']:.5f}",
                        f"{v['w1']:.5f}",
                        f"{v['w1_fermi']:.5f}",
                        f"{csv_structs / max(csv_time, 1e-9):.1f}",
                        f"{v['band_mae']:.5f}",
                        f"{v['band_rmse']:.5f}",
                    ]
                )
                log_file.flush()
                run_loss = run_w1 = run_shifted = 0.0
                run_n = run_chunks = csv_structs = 0
                csv_time = 0.0
                win_t0 = time.time()  # don't count the validation pass
                save("last.pt", {"val": v})
                if v["loss"] < best:
                    best = v["loss"]
                    save("best.pt", {"val": v})
            if finished:
                break
    batch_log.close()
    print(f"Done: best val loss {best:.4f}; checkpoints in {a.out}")


if __name__ == "__main__":
    main()
