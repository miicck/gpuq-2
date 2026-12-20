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

from gpuq.data import F_BLOCK, BandDataset, make_loader, to_device
from gpuq.loss import BandMatchedLoss, WindowedBandLoss, band_matched_error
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
    "epc_loss",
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
    "val_epc_loss",
)


def previous_run(out: str, epc_weight: float = 0.0) -> dict:
    """
    Where an earlier run in `out` stopped, for --append: its last log.csv step, epoch and time,
    the later of that and batches.csv's last time, and its best val loss (plus epc_weight x its
    EPC loss, where it was logged).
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
        "best": min(float(r["val_loss"]) + epc_weight * _epc(r) for r in rows),
    }


def _epc(row: dict) -> float:
    x = float(row.get("val_epc_loss") or "nan")
    return 0.0 if math.isnan(x) else x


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
    shapes. Call before anything touches CUDA.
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


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, count_offset: bool = True) -> dict:
    model.eval()
    tot = {"loss": 0.0, "w1": 0.0, "w1_fermi": 0.0, "band_mae": 0.0, "band_rmse": 0.0}
    tot["counted"] = 0.0
    n = n_bm = 0
    for batch in loader:
        batch = to_device(batch, device)
        if count_offset:
            batch["n_valence"] = model.valence_electrons(batch)
        eps = model(batch)
        out = loss_fn(eps, batch)
        bm = band_matched_error(eps, batch, e_lo=loss_fn.e_lo)
        S = len(batch["ids"])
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


@torch.no_grad()
def evaluate_epc(model, ds, loss_args: dict) -> float:
    """Mean epc_loss over the EPC dataset, every mode, Fermi-surface sums over the whole mesh."""
    from gpuq.epc import lambda_estimate
    from gpuq.epc_data import epc_loss

    model.eval()
    losses = []
    for item in ds.loader(workers=0, shuffle=False):
        try:
            lam = lambda_estimate(model, item)["lambda"]
        except (torch.linalg.LinAlgError, ValueError):
            continue
        losses.append(float(epc_loss(lam, item["lam_dft"], item["groups"], **loss_args)))
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)

    g = p.add_argument_group("data")
    g.add_argument("--data", default="data/bands.parquet")
    g.add_argument("--limit", type=int, default=None, help="use only this many train structures")
    g.add_argument(
        "--max-k",
        type=int,
        default=128,
        help="k-points per structure: larger meshes are randomly subsampled (fixed for val)",
    )
    g.add_argument(
        "--exclude-f-block",
        action="store_true",
        help="drop structures containing La-Lu or Ac-Lr (no f orbitals in the basis)",
    )
    g.add_argument("--workers", type=int, default=8)

    g = p.add_argument_group("output and checkpoints")
    g.add_argument("--out", default="runs/default")
    g.add_argument(
        "--resume",
        default=None,
        help="checkpoint to initialise from (weights only: the optimiser and the warm-up + cosine "
        "schedule start afresh, i.e. a warm restart)",
    )
    g.add_argument(
        "--append",
        action="store_true",
        help="continue the run in --out: a warm restart from its last.pt (or --resume), with "
        "log.csv and batches.csv appended to and step/epoch/time carried on, so the run's "
        "history stays one continuous curve; best.pt is replaced only by a better val loss",
    )

    g = p.add_argument_group("optimisation and schedule")
    g.add_argument("--epochs", type=float, default=50.0)
    g.add_argument(
        "--until",
        default=None,
        help="train until this wall-clock deadline instead of for --epochs: HH:MM (next "
        "occurrence), ISO date-time or +duration (+30m, +11h). The cosine schedule runs on "
        "time, and the final full validation is budgeted to finish by the deadline.",
    )
    g.add_argument("--batch-size", type=int, default=32, help="structures per batch")
    g.add_argument("--lr", type=float, default=5e-4)
    g.add_argument("--weight-decay", type=float, default=1e-5)
    g.add_argument("--warmup", type=int, default=1000, help="warm-up steps")
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument(
        "--seed", type=int, default=0, help="seed for initialisation and the training batch order"
    )

    g = p.add_argument_group("validation")
    g.add_argument("--eval-every", type=int, default=2000, help="steps between validations")
    g.add_argument(
        "--val-structures",
        type=int,
        default=2000,
        help="fixed random subset of val used for periodic validation (full val at the end)",
    )

    g = p.add_argument_group("band loss")
    g.add_argument("--e-lo", type=float, default=-8.0)
    g.add_argument("--e-hi", type=float, default=4.0)
    g.add_argument("--fermi-weight", type=float, default=4.0)
    g.add_argument(
        "--loss",
        choices=["w1", "band"],
        default="band",
        help="w1: windowed state-count W1; band: Huber loss on bands matched by index (gpuq-style)",
    )
    g.add_argument(
        "--huber-delta",
        type=float,
        default=1.0,
        help="--loss band: error (eV) above which the per-band loss grows linearly",
    )
    g.add_argument(
        "--band-taper",
        type=float,
        default=1.0,
        help="--loss band: matched pairs outside the window are weighted exp(-(d/taper)^2) at "
        "distance d (eV) from it (0: ignore them)",
    )
    g.add_argument(
        "--band-offset",
        choices=["count", "search"],
        default="count",
        help="band matching (loss and metric): TB/DFT band offset from the electron count where "
        "known (count), or always the best-fitting offset (search)",
    )
    g.add_argument(
        "--overlap-penalty",
        type=float,
        default=10.0,
        help="weight of the penalty keeping overlap eigenvalues above 2 x overlap_floor",
    )

    g = p.add_argument_group("electron-phonon coupling (EPC) loss")
    g.add_argument(
        "--epc-weight",
        type=float,
        default=0.0,
        help="weight of the electron-phonon coupling loss (0: bands only). Every --epc-every "
        "steps, one (calculation, q) of --epc-data adds epc-weight x its loss on lambda_qnu",
    )
    g.add_argument("--epc-data", default="data/epc.parquet", help="from gpuq-prepare-epc")
    g.add_argument("--epc-every", type=int, default=8, help="steps between EPC terms")
    g.add_argument(
        "--epc-ramp",
        type=float,
        default=0.0,
        help="ramp the EPC weight linearly up from 0 over this fraction of training (0: off)",
    )
    g.add_argument(
        "--epc-groups",
        type=int,
        default=2,
        help="groups of degenerate modes per EPC term (a random subset, or 0 for all; each "
        "costs two forward-mode passes per mode)",
    )
    g.add_argument(
        "--epc-max-k",
        type=int,
        default=32,
        help="most k-points in an EPC term's Fermi-surface sum: the whole mesh if it has no more, "
        "else this many drawn by their DOS at E_F (0: always the whole mesh)",
    )
    g.add_argument(
        "--epc-smearing",
        type=float,
        default=0.272,
        help="double-delta smearing (eV): DFT lambdas at the stored smearing within 5%% of it",
    )
    g.add_argument(
        "--epc-mesh",
        choices=["dft", "spacing"],
        default="dft",
        help="TB k mesh of the EPC terms: each calculation's DFT grid (the one its lambdas are "
        "summed over), or one by --epc-k-spacing",
    )
    g.add_argument(
        "--epc-k-spacing",
        type=float,
        default=0.2,
        help="k-mesh spacing (1/Angstrom, 2 pi included) with --epc-mesh spacing",
    )
    g.add_argument(
        "--epc-max-sc-atoms",
        type=int,
        default=48,
        help="leave out q-points whose commensurate supercell has more atoms",
    )
    g.add_argument(
        "--epc-q-weighted",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="draw EPC items by their q's Brillouin-zone weight (else uniformly over items)",
    )
    g.add_argument(
        "--epc-max-dft-lambda",
        type=float,
        default=10.0,
        help="leave out groups of degenerate modes with a DFT lambda above this or below 0 "
        "(double-delta noise)",
    )
    g.add_argument(
        "--epc-floor",
        type=float,
        default=0.01,
        help="EPC loss: on log(floor + lambda) of each group of degenerate modes",
    )
    g.add_argument(
        "--epc-robust",
        choices=["cauchy", "huber"],
        default="huber",
        help="EPC loss per group: Huber (gradient constant beyond --epc-robust-scale) or Cauchy "
        "(gradient falls off beyond it; gpuq uses scale 0.5)",
    )
    g.add_argument(
        "--epc-robust-scale",
        type=float,
        default=1.0,
        help="error in log(floor + lambda) beyond which the EPC loss stops being quadratic",
    )
    g.add_argument(
        "--epc-total-weight",
        type=float,
        default=0.0,
        help="EPC loss: weight of the term on the summed lambda of the term's groups (the q's "
        "total lambda only with --epc-groups 0)",
    )
    g.add_argument(
        "--epc-max-lambda",
        type=float,
        default=3.0,
        help="TB lambdas of a group above this are penalised (DFT's reach ~1.5)",
    )
    g.add_argument(
        "--epc-unphysical-weight",
        type=float,
        default=0.3,
        help="weight of the penalty on TB lambdas above --epc-max-lambda (0: off)",
    )
    g.add_argument(
        "--epc-detach-fs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="train lambda only through the electron-phonon matrix, holding the Fermi surface "
        "(bands, E_F, N_F) fixed for the band loss to train",
    )
    g.add_argument(
        "--epc-val",
        type=int,
        default=50,
        help="validation (calculation, q) items for val_epc_loss (whole mesh, every mode)",
    )

    g = p.add_argument_group("model (ignored with --resume / --append: the checkpoint's is used)")
    for f, v in ModelConfig().to_dict().items():
        g.add_argument(f"--{f.replace('_', '-')}", type=_cli_type(v), default=v)
    return p


def main():
    a = build_parser().parse_args()

    torch.manual_seed(a.seed)
    device = setup_device()
    os.makedirs(a.out, exist_ok=True)
    # --append: carry the earlier cycles' counters on (offsets added to everything logged)
    step0, epoch0, time0, best0 = 0, 0.0, 0.0, float("inf")
    if a.append:
        prev = previous_run(a.out, a.epc_weight)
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
        batch_size=a.batch_size,
        workers=a.workers,
    )
    train_dl = make_loader(train_ds, shuffle=True, seed=a.seed, **loader_args)
    val_dl = make_loader(val_ds, shuffle=False, **loader_args)
    # A random (not size-sorted) subset, so periodic validation represents the whole population
    val_sub = BandDataset(
        a.data, "val", limit=a.val_structures, exclude_z=exclude, max_k=a.max_k, resample_k=False
    )
    val_sub_dl = make_loader(val_sub, shuffle=False, **loader_args)
    print(f"Batches/epoch: {len(train_dl)}")

    epc_on = a.epc_weight > 0
    if epc_on:
        from gpuq.epc import lambda_estimate
        from gpuq.epc_data import EpcDataset, epc_loss, sample_groups

        epc_args = dict(
            basis=model.element_basis,
            neighbors=cfg.neighbors,
            smearing_ev=a.epc_smearing,
            mesh=a.epc_mesh,
            k_spacing=a.epc_k_spacing,
            max_sc_atoms=a.epc_max_sc_atoms,
            max_dft_lambda=a.epc_max_dft_lambda,
            exclude_z=exclude,
        )
        epc_train = EpcDataset(a.epc_data, "train", **epc_args)
        epc_val = EpcDataset(a.epc_data, "val", limit=a.epc_val, **epc_args)
        print(f"EPC: {len(epc_train)} train / {len(epc_val)} val (calculation, q) items")
        epc_iter = iter(
            epc_train.loader(workers=min(a.workers, 2), seed=a.seed, q_weighted=a.epc_q_weighted)
        )
        epc_rng = np.random.default_rng(a.seed)
        epc_gen = torch.Generator().manual_seed(a.seed)
    epc_loss_args = dict(
        floor=a.epc_floor,
        robust=a.epc_robust,
        scale=a.epc_robust_scale,
        total_weight=a.epc_total_weight,
        max_lambda=a.epc_max_lambda,
        unphysical_weight=a.epc_unphysical_weight,
    )

    def epc_term():
        """One (calculation, q)'s EPC loss on some of its modes; None if it fails."""
        item = next(epc_iter)
        modes, groups = sample_groups(item["groups"], a.epc_groups, epc_rng)
        try:
            out = lambda_estimate(
                model, item, a.epc_max_k or None, epc_gen, modes, detach_fs=a.epc_detach_fs
            )
            lam = out["lambda"]
        except (torch.linalg.LinAlgError, ValueError):  # e.g. electrons don't fit the bands
            return None
        loss = epc_loss(lam, item["lam_dft"][modes], groups, **epc_loss_args)
        return loss if torch.isfinite(loss) else None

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
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total = int(a.epochs * len(train_dl))
    step, best = 0, best0
    t0 = time.time()
    deadline = parse_deadline(a.until).timestamp() if a.until else None
    if deadline is not None:
        print(f"Training until {datetime.fromtimestamp(deadline):%Y-%m-%d %H:%M}")
    final_val_time = 0.0  # estimate of the final full validation, scaled from the subset

    def epc_weight() -> float:
        """--epc-weight, ramped up linearly over the first --epc-ramp of training."""
        return a.epc_weight * (min(1.0, progress() / a.epc_ramp) if a.epc_ramp > 0 else 1.0)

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
        epc = float(out.get("epc_loss", float("nan")))
        batch_log.write(
            f"{n_structures},{int(is_training)},"
            + ",".join(f"{v:.6g}" for v in vals)
            + f",{lr:.4g},{epc:.6g},{time0 + time.time() - t0:.2f}\n"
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

    run_loss = run_w1 = run_epc = 0.0
    run_n = n_skipped = run_epc_n = 0
    run_shifted = 0.0
    # throughput in training structures per second, excluding time spent validating:
    # win_* since the last progress line, csv_* since the last log.csv row
    win_structs, win_t0 = 0, time.time()
    csv_structs, csv_time = 0, 0.0
    model.train()
    while progress() < 1:
        for batch in train_dl:
            batch = to_device(batch, device)
            if a.band_offset == "count":
                batch["n_valence"] = model.valence_electrons(batch)
            try:
                eps, aux = model(batch, return_aux=True)
                out = loss_fn(eps, batch)
                if "overlap_min_eig" in aux:
                    # keep every S comfortably positive definite (2 x the hard floor)
                    lam = aux["overlap_min_eig"]
                    lam = lam[torch.isfinite(lam)]  # real k-points only
                    gap = (2 * model.cfg.overlap_floor - lam).clamp(min=0)
                    out["loss"] = out["loss"] + a.overlap_penalty * gap.mean()
                    run_shifted += float((lam < model.cfg.overlap_floor).float().mean())
                if epc_on and step % a.epc_every == 0:
                    epc = epc_term()
                    if epc is not None:
                        out["loss"] = out["loss"] + epc_weight() * epc
                        out["epc_loss"] = epc.detach()
            except torch.linalg.LinAlgError:
                n_skipped += 1
                continue
            if not torch.isfinite(out["loss"]):
                n_skipped += 1
                continue
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            sched.step()
            step += 1
            run_loss += out["loss"].item()
            run_w1 += float(out["w1"].mean())
            run_n += 1
            if "epc_loss" in out:
                run_epc += float(out["epc_loss"])
                run_epc_n += 1
            win_structs += len(batch["n_atoms"])
            bm = band_matched_error(eps, batch, e_lo=loss_fn.e_lo)
            out["band_mae"], out["band_rmse"] = bm["mae"], bm["rmse"]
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
                    f"peak {torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0:.1f}GiB"
                    + (f" S<floor {run_shifted / run_n:.1%}" if model.cfg.overlap else "")
                    + (f" epc {run_epc / max(run_epc_n, 1):.4f}" if epc_on else "")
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
                    count_offset=a.band_offset == "count",
                )
                n_val = len(val_ds) if finished else len(val_sub)
                band_val_time = time.time() - t_val
                v["epc_loss"] = evaluate_epc(model, epc_val, epc_loss_args) if epc_on else math.nan
                log_batch(n_val, False, {k: torch.tensor(v[k]) for k in v}, sched.get_last_lr()[0])
                if not finished:  # budget the full validation (+20%) before the deadline
                    final_val_time = 1.2 * (
                        band_val_time * len(val_ds) / len(val_sub)
                        + (time.time() - t_val - band_val_time)
                    )
                print(
                    f"  val: loss {v['loss']:.4f} w1 {v['w1']:.4f} eV/state "
                    f"w1(E_F+-1eV) {v['w1_fermi']:.4f} "
                    f"band mae {v['band_mae']:.4f} rmse {v['band_rmse']:.4f} eV "
                    f"(offset counted {v['counted']:.0%})"
                    + (f" epc {v['epc_loss']:.4f}" if epc_on else ""),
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
                        f"{v['epc_loss']:.5f}",
                    ]
                )
                log_file.flush()
                run_loss = run_w1 = run_shifted = run_epc = 0.0
                run_n = csv_structs = run_epc_n = 0
                csv_time = 0.0
                win_t0 = time.time()  # don't count the validation pass
                save("last.pt", {"val": v})
                total_val = v["loss"] + (a.epc_weight * v["epc_loss"] if epc_on else 0.0)
                if total_val < best:
                    best = total_val
                    save("best.pt", {"val": v})
            if finished:
                break
    batch_log.close()
    print(f"Done: best val loss {best:.4f}; checkpoints in {a.out}")


if __name__ == "__main__":
    main()
