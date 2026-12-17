import csv
import json
import sys

import numpy as np
import polars as pl
import pytest


def write_tiny_dataset(path, n_per_split=4, seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    for split in ("train", "val", "test"):
        for s in range(n_per_split):
            nat, nk, nb = int(rng.integers(1, 4)), int(rng.integers(1, 5)), 6
            eig = np.sort(rng.uniform(-7, 3, size=(nk, nb)), axis=1)
            recs.append(
                {
                    "id": f"{split}{s}",
                    "split": split,
                    "z": rng.choice([1, 6, 26], size=nat).tolist(),
                    "frac": rng.uniform(size=3 * nat).tolist(),
                    "lattice": (3.0 * np.eye(3)).ravel().tolist(),
                    "kfrac": rng.uniform(-0.5, 0.5, size=3 * nk).tolist(),
                    "kw": np.full(nk, 1.0 / nk).tolist(),
                    "nb": nb,
                    "eig": eig.ravel().tolist(),
                    "e_max": 4.0,
                }
            )
    pl.DataFrame(recs).write_parquet(path)


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--exclude-f-block"],
        ["--overlap", "True"],
        ["--until", "+4s"],
        ["--loss", "w1"],
        ["--loss", "band", "--band-taper", "0"],
        ["--loss", "band", "--band-offset", "search"],
        ["--seed", "3"],
    ],
)
def test_train_and_evaluate_end_to_end(tmp_path, monkeypatch, extra):
    from gpuq import evaluate, train

    data = tmp_path / "bands.parquet"
    write_tiny_dataset(data)
    out = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpuq-train",
            "--data",
            str(data),
            "--out",
            str(out),
            "--epochs",
            "2",
            "--workers",
            "0",
            "--eval-every",
            "2",
            "--val-structures",
            "2",
            "--warmup",
            "1",
            "--hidden",
            "16",
            "--n-layers",
            "1",
            "--n-neighbors",
            "6",
            *extra,
        ],
    )
    train.main()
    log = (out / "log.csv").read_text().splitlines()
    assert log[0].startswith("step,") and len(log) >= 2
    rows = list(csv.DictReader(log))
    assert all(float(r["train_sps"]) > 0 for r in rows)
    assert all(float(r["val_band_mae"]) >= 0 for r in rows)
    if "--until" not in extra:  # progress counts structures: exactly 2 epochs of them
        assert float(rows[-1]["epoch"]) == 2.0
    batches = list(csv.DictReader((out / "batches.csv").read_text().splitlines()))
    train_rows = [r for r in batches if r["is_training"] == "1"]
    val_rows = [r for r in batches if r["is_training"] == "0"]
    assert len(val_rows) == len(rows)  # one per validation pass, as in log.csv
    assert len(train_rows) == int(rows[-1]["step"])  # one per optimizer step
    assert all(int(r["structures"]) > 0 and float(r["w1"]) >= 0 for r in batches)
    assert all(float(r["band_mae"]) >= 0 for r in batches)
    assert (out / "best.pt").exists() and (out / "last.pt").exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpuq-eval",
            str(out / "best.pt"),
            "--data",
            str(data),
            "--workers",
            "0",
            "--n-plots",
            "2",
        ],
    )
    evaluate.main()
    metrics = json.loads((out / "eval" / "metrics.json").read_text())
    assert metrics["n_structures"] == 4 and np.isfinite(metrics["w1_mean_eV_per_state"])
    assert len(list((out / "eval").glob("bands_*.png"))) == 2


def test_boolean_options_parse_false():
    from gpuq.train import _parse_bool

    assert _parse_bool("False") is False and _parse_bool("true") is True
    with pytest.raises(Exception):
        _parse_bool("maybe")


def test_checkpoints_from_before_new_config_fields_still_load(tmp_path):
    import torch

    from gpuq.model import ModelConfig, TightBindingModel
    from gpuq.train import load_checkpoint

    old_cfg = ModelConfig(hidden=16, n_layers=1, global_shift=False, overlap=False).to_dict()
    model = TightBindingModel(ModelConfig(**old_cfg))
    for field in ("global_shift", "overlap"):  # as written before these fields existed
        del old_cfg[field]
    torch.save({"model": model.state_dict(), "model_config": old_cfg}, tmp_path / "old.pt")
    loaded, _ = load_checkpoint(str(tmp_path / "old.pt"))
    assert loaded.shift_head is None and loaded.overlap_head is None


def test_parse_deadline():
    from datetime import datetime

    from gpuq.train import parse_deadline

    now = datetime(2026, 12, 13, 22, 0)
    assert parse_deadline("09:00", now) == datetime(2026, 12, 14, 9, 0)
    assert parse_deadline("23:30", now) == datetime(2026, 12, 13, 23, 30)
    assert parse_deadline("+90m", now) == datetime(2026, 12, 13, 23, 30)
    assert parse_deadline("2026-12-15T08:00", now) == datetime(2026, 12, 15, 8, 0)


def test_append_continues_the_run_as_one_history(tmp_path, monkeypatch):
    import torch

    from gpuq import train

    data = tmp_path / "bands.parquet"
    write_tiny_dataset(data)
    out = tmp_path / "run"
    base = [
        "gpuq-train",
        "--data",
        str(data),
        "--out",
        str(out),
        "--epochs",
        "2",
        "--workers",
        "0",
        "--eval-every",
        "2",
        "--val-structures",
        "2",
        "--warmup",
        "1",
        "--hidden",
        "16",
        "--n-layers",
        "1",
        "--n-neighbors",
        "6",
    ]
    monkeypatch.setattr(sys, "argv", base)
    train.main()
    first = list(csv.DictReader((out / "log.csv").read_text().splitlines()))
    n_batches = len((out / "batches.csv").read_text().splitlines())
    last_step = int(first[-1]["step"])

    monkeypatch.setattr(sys, "argv", base + ["--append", "--seed", "1"])
    train.main()
    lines = (out / "log.csv").read_text().splitlines()
    assert sum(ln.startswith("step,") for ln in lines) == 1  # one header: one continuous log
    rows = list(csv.DictReader(lines))
    steps = [int(r["step"]) for r in rows]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)
    assert steps[-1] == 2 * last_step and float(rows[-1]["epoch"]) == 2 * float(first[-1]["epoch"])
    times = [float(r["time"]) for r in rows]
    assert times == sorted(times)
    blines = (out / "batches.csv").read_text().splitlines()
    assert len(blines) > n_batches and sum(ln.startswith("structures,") for ln in blines) == 1
    btimes = [float(ln.split(",")[-1]) for ln in blines[1:]]
    assert btimes == sorted(btimes)
    # the first cycle's end is kept, and checkpoints carry the global step
    assert (out / f"last_step{last_step}.pt").exists()
    assert torch.load(out / "last.pt", weights_only=False)["step"] == 2 * last_step
    best = min(float(r["val_loss"]) for r in rows)
    assert abs(torch.load(out / "best.pt", weights_only=False)["val"]["loss"] - best) < 1e-4


class FakeMeter:
    """Stands in for GpuMemory on the CPU: every batch peaks at 1% of the cap."""

    cap = 1e10

    def reset(self):
        pass

    def peak(self):
        return 1e8


class RecordingBudget:
    """At most `limit` structures, recording what run_budgeted reports."""

    def __init__(self, limit):
        self.limit, self.peaks, self.ooms = limit, [], []

    def predict(self, features):
        return float(features[0])

    def observe(self, features, peak):
        self.peaks.append((int(features[0]), peak))

    def observe_oom(self, features):
        self.ooms.append(int(features[0]))


def test_run_budgeted_splits_batches_that_run_out_of_memory(tmp_path):
    import torch

    from gpuq.data import BandDataset, make_loader
    from gpuq.model import ModelConfig, TightBindingModel
    from gpuq.train import run_budgeted

    data = tmp_path / "bands.parquet"
    write_tiny_dataset(data, n_per_split=8)
    ds = BandDataset(str(data), "train")
    model = TightBindingModel(ModelConfig(hidden=16, n_layers=1))
    budget = RecordingBudget(8)
    loader = make_loader(
        ds, model.cfg.neighbors, model.element_basis, False, predictor=budget, workers=0
    )
    seen = []

    def fn(batch):
        if len(batch["ids"]) > 2:
            raise torch.OutOfMemoryError("too big")
        seen.extend(batch["ids"])

    run_budgeted(loader, fn, "cpu", FakeMeter())
    assert sorted(seen) == sorted(ds.ids)  # every structure once, despite the failures
    assert budget.ooms == [8, 4, 4]  # 8 -> 4 + 4 -> 2 + 2 + 2 + 2
    assert [n for n, _ in budget.peaks] == [2, 2, 2, 2]


def test_training_sizes_batches_by_measured_memory(tmp_path, monkeypatch):
    from gpuq import train

    data = tmp_path / "bands.parquet"
    write_tiny_dataset(data, n_per_split=16)
    out = tmp_path / "run"
    monkeypatch.setattr(train, "memory_meter", lambda device, fraction: FakeMeter())
    monkeypatch.setattr(
        sys,
        "argv",
        ["gpuq-train", "--data", str(data), "--out", str(out), "--epochs", "4"]
        + ["--workers", "0", "--eval-every", "4", "--val-structures", "4", "--warmup", "1"]
        + ["--hidden", "16", "--n-layers", "1", "--n-neighbors", "6"],
    )
    train.main()
    batches = list(csv.DictReader((out / "batches.csv").read_text().splitlines()))
    sizes = [int(r["structures"]) for r in batches if r["is_training"] == "1"]
    # nothing measured: single structures; every batch peaks far below the cap, so they grow
    assert sizes[0] == 1 and max(sizes) > 4
    assert sum(sizes) == 4 * 16
