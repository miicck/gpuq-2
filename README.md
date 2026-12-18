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
- **Batch size:** `--batch-size` (default 32) structures per batch. Batches group structures
  of similar orbital count, so padding is small. There is no memory cap: a batch too big for
  the GPU fails with an out-of-memory error, so lower `--batch-size` if that happens.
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

## Electron-phonon coupling

`gpuq.epc.epc_lambda` predicts the mode-resolved coupling λ_qν of a phonon of the model,
given its wavevector q (fractional), frequency ω_qν and dynamical-matrix eigenvector e_qν:

    λ_qν = 2 / (N_F ω_qν) Σ_k w_k Σ_mn |g^ν_mn(k, q)|² δ(ε_nk) δ(ε_m,k+q),
    g^ν = Σ_κα (ħ / 2 M_κ ω_qν)^½ e_κα ⟨m, k+q| ∂H/∂u_κα(q) − ε ∂S/∂u_κα(q) |n, k⟩,

with Gaussian deltas at the model's self-consistent Fermi level, N_F the DOS per spin, and ε the
mean of the two band energies. That Fermi level is the one at which Gaussian occupations, with
the same smearing on the same mesh, hold the valence electrons the basis describes, as QE's
`elphsum` sets E_F for each smearing. Calculations whose electron count is unknown for the basis
(mostly f-block) are skipped by `gpuq-epc`. `epc_lambda(e_fermi=...)` can still fix it (eV
relative to the DFT Fermi level, the model's energy zero), e.g. to tell a misplaced Fermi level
from a bad g. This is the convention of Quantum ESPRESSO's elphon, so
Σ_q w_q Σ_ν λ_qν is the λ it reports. ∂H/∂u is the model's exact derivative: on-site energies and
hoppings depend on the whole environment through the network, so it is found by forward-mode
differentiation on a q-commensurate supercell. Each bond's adaptive range is held fixed, because
it has no derivative in a degenerate neighbour shell. Modes below 20 cm⁻¹ are neglected, as in QE.

```bash
# DFT phonons fed to the model, on held-out structures; compares at the 0.02 Ry (0.272 eV) smearing
uv run gpuq-epc runs/my-run/best.pt --limit 100 --smearing 0.272 --k-spacing 0.15
```

`gpuq.epc.allen_dynes_tc` turns λ_qν into λ, ω_log and the Allen–Dynes Tc (the modified McMillan
form of QE's `lambda.x`, without the f₁f₂ strong-coupling corrections), with μ* = 0.125 by default
(`--mu-star`). The DFT Tc is recomputed from the DFT λ_qν at the same μ*, because epcdata's
`tc (smearing)` uses μ* = 0.1 (its `omega log` agrees with this ω_log).

`gpuq-epc` writes `lambda_qnu.parquet` (DFT and TB λ_qν of every q and mode),
`structures.parquet` (per-structure λ, ω_log and Tc), `metrics.json` and `lambda.png` to
`<checkpoint dir>/epc/`. The metrics compare groups of degenerate modes
(their individual λ depend on the basis chosen within the degenerate subspace) and per-structure
totals (dynamically stable structures only). The test split is defined per unique structure by the
band data, so no structure the model was fitted to is used. In the epcdata columns, the matdyn
eigenvectors are displacement patterns and its q-points are in a different order from the
lambdas'; `epc_record` matches them by q.

### Training on λ_qν

`gpuq-train --epc-weight W` fits λ_qν alongside the bands. Build the targets first (about 5 min):

```bash
uv run gpuq-prepare-epc                  # writes data/epc.parquet (DFT phonons and λ_qν)
uv run gpuq-train --out runs/my-run --exclude-f-block --epc-weight 1
```

Every `--epc-every` steps (default 8), one (calculation, q) adds W × its EPC loss to the band
batch's. `--epc-ramp f` ramps W linearly up from 0 over the first fraction f of training (gpuq
ramps over its first 1M structures). The DFT phonons are fed to the model, as in `gpuq-epc`, at the stored smearing nearest
`--epc-smearing` (default 0.272 eV). The k mesh is each calculation's DFT grid (`--epc-mesh dft`, the
default): the la2F grid its λ_qν are summed over, so the TB sum has the same discretisation as its
target. `--epc-mesh spacing` uses one with at most `--epc-k-spacing` (default 0.2 Å⁻¹) between
points instead, as `gpuq-epc` does for inference. The loss is on r = log(`--epc-floor` + λ) − log(floor +
λ_DFT) (floor default 0.01) per group of degenerate modes. It is relative where λ is well above
the floor, absolute below, and it doesn't depend on the basis chosen within a degenerate subspace.
Each r costs a Huber loss, quadratic up to `--epc-robust-scale` (default 1) and linear beyond.
Options and defaults taken from gpuq:

- `--epc-robust cauchy`: s²/2 · log(1 + (r/s)²) instead, with s = `--epc-robust-scale` (gpuq
  uses 0.5), whose gradient falls off for the worst-fit items. Off by default: in a 5-epoch run
  with it (and the Fermi surface held fixed, and the summed-λ term), the TB λs came out higher
  (mean 0.87 against DFT's 0.75 and 0.80 without), and λ and Tc were no better;
- `--epc-total-weight w` (default 0) adds w × the loss of the summed λ of the term's groups, which
  is the q-point's total λ only with `--epc-groups 0`;
- by default, groups of degenerate modes with a DFT λ below 0 or above `--epc-max-dft-lambda` (default 10)
  are left out: 695 of the 5.1M modes above 20 cm⁻¹ at 0.02 Ry exceed 10
  (up to 940, two thirds of them at Γ), which is double-delta noise;
- by default, TB group λs above `--epc-max-lambda` (default 3; DFT's reach about 1.5) cost
  `--epc-unphysical-weight` (default 0.3) times their excess, whatever the target.

To keep each step cheap:

- only `--epc-groups` random groups of modes (default 2; 0 for all) are computed, so the forward-mode
  passes for ∂H/∂u go along those modes only, vectorised and checkpointed;
- the Fermi-surface sum is over the whole mesh if it has at most `--epc-max-k` points (default
  32), else over that many drawn by their DOS at E_F and reweighted, so the estimate is unbiased
  (λ is; log λ is then biased low; `--epc-max-k 0` always sums the whole mesh, as gpuq does);
- E_F and N_F come from the whole mesh;
- q-points whose supercell has more than `--epc-max-sc-atoms` atoms (default 48) are left out.

Items are drawn with probability proportional to their q's Brillouin-zone weight (from lambda.x,
stored by `gpuq-prepare-epc`; uniform over a calculation's q for the 1% without), so each
calculation is drawn equally often and its q as they count towards its λ, as in gpuq.
`--no-epc-q-weighted` draws (calculation, q) items uniformly, which over-represents high-symmetry
q and calculations with many q.

This costs about 0.26 s per term on an RTX 5090 (3 GiB peak; about the same with
`--epc-detach-fs`), against about 0.08 s for a band step of 32 structures, on DFT grids and spacing
meshes alike. Validation over 50 items takes about 26 s on DFT grids (20 s by spacing). Before
the gpuq changes above, a term's gradient norm is typically 2–50, well above the band loss's and `--clip`
(1), so with W = 1 a step with an EPC term is mostly that term's. In a 10-minute fine-tune of a
band-trained model with a term every step, the band loss held and val_epc_loss did not yet
improve. Fitting a few items alone does work (their losses fall 2–100x in 60 steps). W and
`--epc-every` are not tuned yet.

With `--epc-detach-fs` the loss trains λ only through ∂H/∂u: the Fermi surface (the bands, E_F
and N_F) is held fixed and left to the band loss, as gpuq does, since gradients through
δ(ε − E_F) can be large and noisy. By default the whole λ is differentiated, as in `runs/epc-50ep`:
through
∂H/∂u (reverse-mode through the forward-mode passes), the eigenvectors, the DOS, and the
self-consistent E_F (by its implicit derivative at a fixed electron count). The sum Σ_mn |g_mn|² δ(ε_m) δ(ε_n) is computed as Tr[A P_k A† P_k+q], with
smeared projectors P = Σ_n δ(ε_n − E_F)|n⟩⟨n|, whose gradient (divided differences of δ between
bands) stays finite at degenerate bands, where eigenvector gradients diverge.

Validation adds `val_epc_loss` (over `--epc-val` fixed validation items, default 50, with every
mode and the whole mesh) to `log.csv`, and `epc_loss` to `batches.csv` (NaN on steps without an
EPC term). `best.pt` is chosen by val loss + W × val_epc_loss. The EPC split is the band data's,
per unique structure.

## Tests

```bash
uv run pytest
```
