"""gpuq-train: fit the ML tight-binding model to DFT band structures."""

import argparse
import csv
import math
import os
import shutil
import time
from dataclasses import dataclass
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


# Help for the model options, which come from ModelConfig's fields
MODEL_HELP = {
    "basis": 'orbital shells per element: "auto", one shell string for all (e.g. "spd"), '
    'either followed by per-element overrides such as "auto,Li:spd,Cs:sp"',
    "n_neighbors": "bonds: each atom bonds at least to its this-many nearest neighbours "
    "(for message passing and hopping)",
    "neighbor_margin": "bonds: an atom's bonding radius is this x the distance to its "
    "n-neighbors-th nearest neighbour (> 1 lets the envelope vanish smoothly)",
    "max_cutoff": "bonds: largest bonding radius (Angstrom), also the range of the radial basis",
    "hidden": "width of the atom features",
    "n_rbf": "radial basis functions per bond",
    "n_layers": "message-passing layers",
    "max_z": "largest atomic number embedded",
    "avg_neighbors": "typical directed bonds per atom (message normalisation)",
    "global_shift": "predict a rigid energy shift per structure from mean-pooled atom features "
    "(helps place E_F, which local on-site energies struggle to)",
    "overlap": "non-orthogonal TB: also predict overlap integrals and solve H c = e S c",
    "overlap_floor": "smallest allowed eigenvalue of the overlap matrix S",
}

USAGE = """%(prog)s [--data PARQUET] [--out DIR] [--epochs N | --until WHEN]
                  [--resume CHECKPOINT | --append] [--epc-weight W] [option ...]"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gpuq-train",
        usage=USAGE,
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("data")
    g.add_argument(
        "--data", default="data/bands.parquet", help="band structures, from gpuq-prepare"
    )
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
    g.add_argument(
        "--workers", type=int, default=8, help="data-loading worker processes (0: load in-process)"
    )

    g = p.add_argument_group("output and checkpoints")
    g.add_argument(
        "--out",
        default="runs/default",
        help="run directory: log.csv, batches.csv and the checkpoints best.pt and last.pt",
    )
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
    g.add_argument(
        "--epochs", type=float, default=50.0, help="length of training (fractions allowed)"
    )
    g.add_argument(
        "--until",
        default=None,
        help="train until this wall-clock deadline instead of for --epochs: HH:MM (next "
        "occurrence), ISO date-time or +duration (+30m, +11h). The cosine schedule runs on "
        "time, and the final full validation is budgeted to finish by the deadline.",
    )
    g.add_argument("--batch-size", type=int, default=32, help="structures per batch")
    g.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        help="peak AdamW learning rate (warm-up, then a cosine to 0)",
    )
    g.add_argument("--weight-decay", type=float, default=1e-5, help="AdamW weight decay")
    g.add_argument("--warmup", type=int, default=1000, help="warm-up steps")
    g.add_argument("--clip", type=float, default=1.0, help="gradient-norm clipping threshold")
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
    g.add_argument(
        "--e-lo", type=float, default=-8.0, help="bottom of the fitted energy window (eV from E_F)"
    )
    g.add_argument(
        "--e-hi",
        type=float,
        default=4.0,
        help="top of the W1 energy grid (eV from E_F); each structure's window ends at its e_max",
    )
    g.add_argument(
        "--fermi-weight",
        type=float,
        default=4.0,
        help="extra weight on states near E_F: 1 + this x a Gaussian of width 1 eV",
    )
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
        g.add_argument(f"--{f.replace('_', '-')}", type=_cli_type(v), default=v, help=MODEL_HELP[f])
    return p


def make_loss_fn(args, device) -> BandMatchedLoss | WindowedBandLoss:
    if args.loss == "band":
        loss_fn = BandMatchedLoss(
            args.e_lo,
            args.e_hi,
            fermi_weight=args.fermi_weight,
            huber_delta=args.huber_delta,
            taper=args.band_taper,
        )
    else:
        loss_fn = WindowedBandLoss(args.e_lo, args.e_hi, fermi_weight=args.fermi_weight)
    return loss_fn.to(device)


class EpcTraining:
    """The electron-phonon coupling side of training (--epc-weight > 0)."""

    def __init__(self, args, model, exclude_z):
        from gpuq.epc_data import EpcDataset

        self.args = args
        data_args = dict(
            basis=model.element_basis,
            neighbors=model.cfg.neighbors,
            smearing_ev=args.epc_smearing,
            mesh=args.epc_mesh,
            k_spacing=args.epc_k_spacing,
            max_sc_atoms=args.epc_max_sc_atoms,
            max_dft_lambda=args.epc_max_dft_lambda,
            exclude_z=exclude_z,
        )
        train = EpcDataset(args.epc_data, "train", **data_args)
        self.val = EpcDataset(args.epc_data, "val", limit=args.epc_val, **data_args)
        print(f"EPC: {len(train)} train / {len(self.val)} val (calculation, q) items")
        self.items = iter(
            train.loader(
                workers=min(args.workers, 2), seed=args.seed, q_weighted=args.epc_q_weighted
            )
        )
        self.rng = np.random.default_rng(args.seed)
        self.gen = torch.Generator().manual_seed(args.seed)
        self.loss_args = dict(
            floor=args.epc_floor,
            robust=args.epc_robust,
            scale=args.epc_robust_scale,
            total_weight=args.epc_total_weight,
            max_lambda=args.epc_max_lambda,
            unphysical_weight=args.epc_unphysical_weight,
        )

    def weight(self, progress: float) -> float:
        """--epc-weight, ramped up linearly over the first --epc-ramp of training."""
        args = self.args
        return args.epc_weight * (min(1.0, progress / args.epc_ramp) if args.epc_ramp > 0 else 1.0)

    def term(self, model) -> torch.Tensor | None:
        """The next (calculation, q)'s EPC loss on some of its modes; None if it fails."""
        from gpuq.epc import lambda_estimate
        from gpuq.epc_data import epc_loss, sample_groups

        args = self.args
        item = next(self.items)
        modes, groups = sample_groups(item["groups"], args.epc_groups, self.rng)
        try:
            out = lambda_estimate(
                model, item, args.epc_max_k or None, self.gen, modes, detach_fs=args.epc_detach_fs
            )
        except (torch.linalg.LinAlgError, ValueError):  # e.g. electrons don't fit the bands
            return None
        loss = epc_loss(out["lambda"], item["lam_dft"][modes], groups, **self.loss_args)
        return loss if torch.isfinite(loss) else None

    def validate(self, model) -> float:
        return evaluate_epc(model, self.val, self.loss_args)


class Progress:
    """Fraction of training done: by optimiser steps, or by wall-clock time with --until."""

    def __init__(self, total_steps: int, deadline: float | None):
        self.total, self.deadline = total_steps, deadline
        self.step = 0
        self.t0 = time.time()
        self.final_val_time = 0.0  # estimate of the final full validation, kept before deadline

    def elapsed(self) -> float:
        return time.time() - self.t0

    def __call__(self) -> float:
        if self.deadline is None:
            return min(self.step, self.total) / self.total
        budget = max(self.deadline - self.final_val_time - self.t0, 1e-9)
        return min(1.0, self.elapsed() / budget)


class RunLog:
    """
    The run's CSV logs, appended to with --append. batches.csv, for live plotting
    (gpuq-plot-training), has one line per training step and one per validation pass
    (is_training=0, structures = size of the validation set); log.csv one row per validation.
    """

    def __init__(self, out: str, append: bool, time0: float):
        mode = "a" if append else "w"
        self.time0 = time0  # earlier cycles' training time, with --append
        # Line-buffered, so readers only ever see whole lines
        self.batches = open(os.path.join(out, BATCH_LOG), mode, buffering=1)
        self.log_file = open(os.path.join(out, "log.csv"), mode, newline="")
        self.log = csv.writer(self.log_file, lineterminator="\n")
        if not append:
            self.batches.write(",".join(BATCH_LOG_COLUMNS) + "\n")
            self.log.writerow(LOG_COLUMNS)

    def batch(self, n_structures: int, is_training: bool, out: dict, lr: float, elapsed: float):
        vals = [float(torch.nanmean(out[k].detach().float())) for k in BATCH_LOG_COLUMNS[2:7]]
        epc = float(out.get("epc_loss", float("nan")))
        self.batches.write(
            f"{n_structures},{int(is_training)},"
            + ",".join(f"{v:.6g}" for v in vals)
            + f",{lr:.4g},{epc:.6g},{self.time0 + elapsed:.2f}\n"
        )

    def row(self, values: list):
        self.log.writerow(values)
        self.log_file.flush()

    def close(self):
        self.batches.close()
        self.log_file.close()


@dataclass
class Running:
    """Training metrics summed since the last validation."""

    loss: float = 0.0
    w1: float = 0.0
    shifted: float = 0.0  # fraction of k-points whose S fell below overlap_floor
    epc: float = 0.0
    n: int = 0
    n_epc: int = 0


class Throughput:
    """
    Training structures per second, excluding time spent validating: over the window since the
    last progress line, and since the last log.csv row.
    """

    def __init__(self):
        self.win_structs, self.win_t0 = 0, time.time()
        self.row_structs, self.row_time = 0, 0.0

    def end_window(self) -> float:
        dt = time.time() - self.win_t0
        sps = self.win_structs / max(dt, 1e-9)
        self.row_structs, self.row_time = self.row_structs + self.win_structs, self.row_time + dt
        self.win_structs, self.win_t0 = 0, time.time()
        return sps

    def end_row(self) -> float:
        sps = self.row_structs / max(self.row_time, 1e-9)
        self.row_structs, self.row_time = 0, 0.0
        self.win_t0 = time.time()  # don't count the validation pass
        return sps


def batch_loss(model, batch, loss_fn, args) -> tuple[torch.Tensor, dict, float]:
    """
    The batch's band loss terms, with the overlap penalty added to out["loss"] (it keeps every S
    comfortably positive definite, 2 x the hard floor). Also the TB eigenvalues and the fraction
    of k-points whose S fell below the floor.
    """
    if args.band_offset == "count":
        batch["n_valence"] = model.valence_electrons(batch)
    eps, aux = model(batch, return_aux=True)
    out = loss_fn(eps, batch)
    shifted = 0.0
    if "overlap_min_eig" in aux:
        lam = aux["overlap_min_eig"]
        lam = lam[torch.isfinite(lam)]  # real k-points only
        floor = model.cfg.overlap_floor
        out["loss"] = out["loss"] + args.overlap_penalty * (2 * floor - lam).clamp(min=0).mean()
        shifted = float((lam < floor).float().mean())
    return eps, out, shifted


def main():
    args = build_parser().parse_args()

    torch.manual_seed(args.seed)
    device = setup_device()
    os.makedirs(args.out, exist_ok=True)
    # --append: carry the earlier cycles' counters on (offsets added to everything logged)
    prev = {"step": 0, "epoch": 0.0, "time": 0.0, "best": float("inf")}
    if args.append:
        prev = previous_run(args.out, args.epc_weight)
        args.resume = args.resume or os.path.join(args.out, "last.pt")
        # keep each cycle's end
        shutil.copy(args.resume, os.path.join(args.out, f"last_step{prev['step']}.pt"))
        print(
            f"Appending to {args.out} after step {prev['step']} (epoch {prev['epoch']:.3f}); "
            f"from {args.resume}"
        )

    if args.resume:
        model, _ = load_checkpoint(args.resume, device)
    else:
        model = TightBindingModel(
            ModelConfig(**{f: getattr(args, f) for f in ModelConfig().to_dict()})
        )
        model = model.to(device)
    cfg = model.cfg
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters, {cfg}")

    exclude = F_BLOCK if args.exclude_f_block else None
    data_args = dict(exclude_z=exclude, max_k=args.max_k)
    train_ds = BandDataset(args.data, "train", limit=args.limit, **data_args)
    val_ds = BandDataset(args.data, "val", resample_k=False, **data_args)
    # A random (not size-sorted) subset, so periodic validation represents the whole population
    val_sub = BandDataset(
        args.data, "val", limit=args.val_structures, resample_k=False, **data_args
    )
    print(f"Data: {len(train_ds)} train / {len(val_ds)} val structures")
    loader_args = dict(
        neighbors=cfg.neighbors,
        basis=model.element_basis,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    train_dl = make_loader(train_ds, shuffle=True, seed=args.seed, **loader_args)
    val_dl = make_loader(val_ds, shuffle=False, **loader_args)
    val_sub_dl = make_loader(val_sub, shuffle=False, **loader_args)
    print(f"Batches/epoch: {len(train_dl)}")

    epc = EpcTraining(args, model, exclude) if args.epc_weight > 0 else None
    loss_fn = make_loss_fn(args, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    deadline = parse_deadline(args.until).timestamp() if args.until else None
    if deadline is not None:
        print(f"Training until {datetime.fromtimestamp(deadline):%Y-%m-%d %H:%M}")
    progress = Progress(int(args.epochs * len(train_dl)), deadline)
    # warm-up, then a cosine over progress() (steps, or wall-clock time with --until)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * progress()))
    )
    run_log = RunLog(args.out, args.append, prev["time"])

    def save(name, extra=None):
        torch.save(
            {
                "model": model.state_dict(),
                "model_config": cfg.to_dict(),
                "args": vars(args),
                "step": prev["step"] + progress.step,
                **(extra or {}),
            },
            os.path.join(args.out, name),
        )

    def validate(finished: bool) -> dict:
        """Validate (on the whole of val when finished, else the subset) and log it."""
        t_val = time.time()
        loader, n_val = (val_dl, len(val_ds)) if finished else (val_sub_dl, len(val_sub))
        v = evaluate(model, loader, loss_fn, device, count_offset=args.band_offset == "count")
        band_val_time = time.time() - t_val
        v["epc_loss"] = epc.validate(model) if epc else math.nan
        lr = sched.get_last_lr()[0]
        run_log.batch(n_val, False, {k: torch.tensor(v[k]) for k in v}, lr, progress.elapsed())
        if not finished:  # budget the full validation (+20%) before the deadline
            progress.final_val_time = 1.2 * (
                band_val_time * len(val_ds) / len(val_sub) + (time.time() - t_val - band_val_time)
            )
        print(
            f"  val: loss {v['loss']:.4f} w1 {v['w1']:.4f} eV/state "
            f"w1(E_F+-1eV) {v['w1_fermi']:.4f} "
            f"band mae {v['band_mae']:.4f} rmse {v['band_rmse']:.4f} eV "
            f"(offset counted {v['counted']:.0%})" + (f" epc {v['epc_loss']:.4f}" if epc else ""),
            flush=True,
        )
        return v

    best = prev["best"]
    running, throughput, n_skipped = Running(), Throughput(), 0
    model.train()
    while progress() < 1:
        for batch in train_dl:
            batch = to_device(batch, device)
            try:
                eps, out, shifted = batch_loss(model, batch, loss_fn, args)
                if epc and progress.step % args.epc_every == 0:
                    epc_loss = epc.term(model)
                    if epc_loss is not None:
                        out["loss"] = out["loss"] + epc.weight(progress()) * epc_loss
                        out["epc_loss"] = epc_loss.detach()
            except torch.linalg.LinAlgError:
                n_skipped += 1
                continue
            if not torch.isfinite(out["loss"]):
                n_skipped += 1
                continue
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            progress.step += 1
            step, lr = progress.step, sched.get_last_lr()[0]

            running.loss += out["loss"].item()
            running.w1 += float(out["w1"].mean())
            running.shifted += shifted
            running.n += 1
            if "epc_loss" in out:
                running.epc += float(out["epc_loss"])
                running.n_epc += 1
            n_structures = len(batch["n_atoms"])
            throughput.win_structs += n_structures
            bm = band_matched_error(eps, batch, e_lo=loss_fn.e_lo)
            out["band_mae"], out["band_rmse"] = bm["mae"], bm["rmse"]
            run_log.batch(n_structures, True, out, lr, progress.elapsed())
            finished = progress() >= 1
            validating = step % args.eval_every == 0 or finished

            if step % 100 == 0 or validating:
                sps = throughput.end_window()
            if step % 100 == 0:
                peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
                print(
                    (f"step {step}/{progress.total} " if deadline is None else f"step {step} ")
                    + f"({progress():.1%}) ep {step / len(train_dl):.2f} "
                    f"loss {running.loss / running.n:.4f} w1 {running.w1 / running.n:.4f} eV "
                    f"lr {lr:.2e} {progress.elapsed():.0f}s sps {sps:.0f} peak {peak / 2**30:.1f}GiB"
                    + (f" S<floor {running.shifted / running.n:.1%}" if cfg.overlap else "")
                    + (f" epc {running.epc / max(running.n_epc, 1):.4f}" if epc else "")
                    + (f" (skipped {n_skipped})" if n_skipped else ""),
                    flush=True,
                )
            if validating:
                v = validate(finished)
                run_log.row(
                    [
                        prev["step"] + step,
                        f"{prev['epoch'] + step / len(train_dl):.3f}",
                        f"{prev['time'] + progress.elapsed():.0f}",
                        f"{lr:.3e}",
                        f"{running.loss / running.n:.5f}",
                        f"{running.w1 / running.n:.5f}",
                        f"{v['loss']:.5f}",
                        f"{v['w1']:.5f}",
                        f"{v['w1_fermi']:.5f}",
                        f"{throughput.end_row():.1f}",
                        f"{v['band_mae']:.5f}",
                        f"{v['band_rmse']:.5f}",
                        f"{v['epc_loss']:.5f}",
                    ]
                )
                running = Running()
                save("last.pt", {"val": v})
                total_val = v["loss"] + (args.epc_weight * v["epc_loss"] if epc else 0.0)
                if total_val < best:
                    best = total_val
                    save("best.pt", {"val": v})
            if finished:
                break
    run_log.close()
    print(f"Done: best val loss {best:.4f}; checkpoints in {args.out}")


if __name__ == "__main__":
    main()
