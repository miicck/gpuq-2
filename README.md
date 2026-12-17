# gpuq

A machine-learned tight-binding model of electronic band structures. A graph neural network
predicts Slater–Koster hopping and overlap integrals, and on-site energies, for each structure.
Bands come from solving the (non-orthogonal) tight-binding problem H c = ε S c. The model is
trained on the DFT eigenvalues in the epcdata xml dataset.

## Setup

```bash
uv sync
```

This requires the epcdata repository checked out at `../epcdata`, with its local dataset
available.

## Usage

Run these from the repo root:

```bash
# 1. Build the training data (only after the data or the units change; takes about 2 minutes)
uv run gpuq-prepare                      # writes data/bands.parquet

# 2. Train
uv run gpuq-train --out runs/my-run --exclude-f-block \
    --until 09:00 --lr 3e-4 --warmup 1000 --eval-every 5000 \
    --hidden 256 --n-layers 6 --overlap True

# 3. Evaluate on the test split: metrics plus band plots with DFT points on the path
uv run gpuq-eval runs/my-run/best.pt --split test --n-plots 12

# Live training curves (in another terminal, while training runs)
uv run gpuq-plot-training runs/my-run
```

- **Training length:** `--until` takes `HH:MM` (the next occurrence of that time), an ISO
  date-time, or a duration such as `+1h`. The learning-rate schedule follows the clock, and
  training stops in time for a final full validation. Use `--epochs N` instead to train for a
  fixed number of epochs.
- **Option defaults:** a 4.5M-parameter model (`--hidden 320 --n-layers 7`, about gpuq's
  size) trained with the band loss for 50 epochs under one cosine (`--lr` 5e-4 peak, `--warmup`
  1000); `--overlap` defaults to True. On an RTX 5090 this takes about 10 h, more on a busy card.
- **Loss:** `--loss band` (default) trains on
  bands matched by index (see Metric): the weighted mean Huber loss over matched pairs
  (quadratic below `--huber-delta`, default 1 eV), with the same `--fermi-weight` emphasis near
  E_F, and pairs outside the window tapered by exp(-(d/τ)²) at distance d from it
  (`--band-taper` τ, default 1 eV; 0 ignores them); `--loss w1` trains on the windowed W1
  below instead. Either way,
  validation reports W1 and the band-matched MAE/RMSE (`val_band_mae`, `val_band_rmse` in
  `log.csv`), and `best.pt` is chosen by the training loss on validation.
- **Quick test:** add `--limit 50000` to train on a random subset.
- **Warm restarts:** `--append` continues the run in `--out` from its `last.pt` with a fresh
  warm-up and cosine schedule, appending to its logs, so `gpuq-plot-training` shows every
  cycle as one curve. Each cycle's final checkpoint is kept as `last_step<N>.pt`, and
  `best.pt` is only replaced by a better validation loss. Vary `--seed` per cycle for a fresh
  batch order.
- **GPU memory and batch size:** batches are sized to fill `--gpu-mem-fraction` of the GPU
  (default 35%, also a hard cap), so more memory means larger batches. Each batch's peak is
  predicted from size features (structures, atoms, bonds, Bloch terms, assembled matrices,
  bands, and the eigensolve per power-of-two band of matrix size), by a model fitted to the
  measured peak of every batch during the run (`gpuq.batching`). Batches start as single
  structures and grow as they are measured, never more than 2x past anything measured, to
  about 90% of the cap less a margin for the fit's recent errors. Validation and `gpuq-eval`
  learn their own model (no gradients, so larger batches). A training batch that runs out of
  memory is skipped; an evaluation batch is split and re-run. Batches still group structures
  of similar orbital count. Progress lines show structures per batch, the last peak and the
  margin. Training progress counts structures, not steps, but `--warmup` is in steps.
- **Outputs:** the run directory gets `best.pt`, `last.pt` and `log.csv`. The log includes
  validation W1 and training throughput (`train_sps`). Progress goes to stdout.
- **Long runs:** to keep training after the terminal closes, wrap the command:
  `setsid nohup <command> > runs/my-run.out 2>&1 < /dev/null &`.
- **Live plotting:** `gpuq-plot-training` reads the run's per-batch log, `batches.csv`,
  re-reading it every `--refresh` seconds (default 10). The x-axis is training structures seen.
  Controls pick the metric (W1, W1 near E_F, band-matched MAE and RMSE, loss, learning rate,
  throughput), a rolling mean or median, the last N structures, a percentile y-autoscale and a
  log y-axis. Training batches are drawn smoothed (red), with validation passes as blue points.
  With autoscale off, refreshes keep the current zoom and pan (a new metric or y scale is
  fitted once).
  `--save plot.png` renders once to an image without a display.
- **Evaluation:** `gpuq-eval` writes `metrics.json`, `per_structure.npz` and band plots to
  `<checkpoint dir>/eval/`. On the band path, DFT eigenvalues are shown wherever a DFT k-point,
  or one of its symmetry images, lies within `--k-tol` (fractional coordinates, default 0.01)
  of the path.

Every command takes `--help`.

## Metric

W1 (eV per state) is the integral of |N_TB(E) − N_DFT(E)| over the energy window (default
−8 to +4 eV about the Fermi level), where N(E) counts states below E. It is averaged over
k-points and normalised by the number of states in the window. It needs no matching of
predicted bands to DFT bands. Its weakness: a band that sits just inside the window on one side
and just outside on the other changes the state count for the rest of the window, so a small
shift at an edge can cost as much as a band misplaced by several eV.

`gpuq-eval` also reports a band-matched error (`band_mae_*`, `band_rmse_*`, in eV), as in gpuq:
TB band i + o is paired with DFT band i at every k-point, with one index offset o per structure.
The data keeps every computed DFT band, so bands outside the window have their partners. Bands
beyond the overlap at either end go unmatched, except that every DFT band with any part in the
window must be matched (TB must reproduce it), and so must every TB band with any part below
e_max (DFT is complete there, so a TB band there without a partner is spurious). The offset
comes from counting electrons: the DFT calculation's count (from its occupations, exact on any
k-mesh) less the valence electrons the TB basis describes leaves the semicore electrons, and
o = -(semicore electrons) / 2. Without it, a spare TB band could pair with a deep semicore band,
where the taper makes the pair nearly free. Where the count is unknown (f-block elements,
except La, Ac and Th; Lu; data prepared before counts were stored) or odd, the offset is
searched for: the one with the fewest unmatched required bands, then the lowest weighted error.
`--band-offset search` always searches. The error is k-weighted over matched pairs with either
energy inside the window.

## Tests

```bash
uv run pytest
```
