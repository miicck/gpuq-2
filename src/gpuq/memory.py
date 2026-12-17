"""
Peak GPU memory of a micro-batch ("chunk"), predicted from its shape, so that a batch can be split
into chunks that fit a memory budget.

The prediction is a sum of terms, one per family of tensors the model builds, each the size of
that family times a non-negative coefficient fitted to measured peaks:

    const                weights, optimiser state, CUDA context
    S K N^2              assembled H and S matrices (complex)
    K pairs              per-bond Bloch terms (real orbital pairs of each canonical bond)
    sum(n_k) N^2, N      eigensolve: matrices and workspace (real k-points only), as two pairs
                         of terms, one for N <= 32 and one for N > 32
    sum(n_k) N^3         eigensolver workspace, should it ever scale so
    atoms H L            atom features through the network
    edges H L            per-bond messages through the network
    bonds H              bond-integral heads (canonical bonds)
    S K N                eigenvalues
    S K B                band loss (DFT bands)
    S B N                band matching (DFT x TB band pairs)

(S structures, K and N the chunk's largest k-mesh and orbital count, B its most DFT bands, H and
L the network's width and depth.)

The peak is set in the eigensolve, by what is alive then plus the solver's workspace, which
follows one law for small matrices and another for large ones (measured on an RTX 5090: ~150 B x
sum(n_k) N^2 for N <= 32, presumably cuSOLVER's batched Jacobi solver, and ~20 kB x sum(n_k) N
above). So each size range has its own terms: one sum over both was off by up to 30%, split by
~8%. Terms that are small today are included anyway: if a code change makes one of them matter,
its coefficient grows instead of needing new code.
"""

import warnings
from collections import deque

import numpy as np
import torch
from scipy.optimize import nnls

SMALL_N = 32  # matrix size up to which the eigensolve's memory follows its small-matrix law

TERMS = (
    "const",
    "SKN2",
    "Kpairs",
    "nkN2_small",
    "nkN_small",
    "nkN2_large",
    "nkN_large",
    "nkN3",
    "atomsHL",
    "edgesHL",
    "bondsH",
    "SKN",
    "SKB",
    "SBN",
)


def structure_stats(batch: dict, orbitals_per_z: torch.Tensor) -> dict:
    """
    Per-structure sizes of a collated (CPU) batch, numpy arrays of length S: n_atoms, n_k,
    n_orb (real orbitals), n_bands (DFT bands), edges (directed bonds), bonds (canonical bonds)
    and pairs (real orbital pairs over canonical bonds). orbitals_per_z: real orbitals of each
    element, indexed by atomic number.
    """
    S = len(batch["n_atoms"])
    per_atom = orbitals_per_z.cpu()[batch["z"]].long()
    struct = batch["atom_struct"]
    n_orb = torch.zeros(S, dtype=torch.long).index_add_(0, struct, per_atom)
    es, c = batch["edge_struct"], batch["edge_canonical"]
    pairs = per_atom[batch["edge_i"][c]] * per_atom[batch["edge_j"][c]]
    return {
        "n_atoms": batch["n_atoms"].numpy().astype(np.int64),
        "n_k": batch["n_k"].numpy().astype(np.int64),
        "n_orb": n_orb.numpy(),
        "n_bands": (batch["eig"][:, 0] < 500).sum(-1).numpy().astype(np.int64),
        "edges": np.bincount(es.numpy(), minlength=S),
        "bonds": np.bincount(es[c].numpy(), minlength=S),
        "pairs": torch.zeros(S, dtype=torch.long).index_add_(0, es[c], pairs).numpy(),
    }


def chunk_features(stats: dict, idx, hidden: int, layers: int) -> np.ndarray:
    """The terms of TERMS for the chunk made of structures `idx` (indices into stats)."""
    idx = np.asarray(idx)
    nk = stats["n_k"][idx]
    S, K = len(idx), float(nk.max())
    N, B = float(stats["n_orb"][idx].max()), float(stats["n_bands"][idx].max())
    sum_nk = float(nk.sum())
    small, large = float(N <= SMALL_N), float(N > SMALL_N)
    return np.array(
        [
            1.0,
            S * K * N * N,
            K * float(stats["pairs"][idx].sum()),
            small * sum_nk * N * N,
            small * sum_nk * N,
            large * sum_nk * N * N,
            large * sum_nk * N,
            sum_nk * N**3,
            float(stats["n_atoms"][idx].sum()) * hidden * layers,
            float(stats["edges"][idx].sum()) * hidden * layers,
            float(stats["bonds"][idx].sum()) * hidden,
            S * K * N,
            S * K * B,
            S * B * N,
        ]
    )


class MemoryModel:
    """
    Predicts a chunk's peak memory (bytes) from chunk_features, fitted with non-negative
    coefficients to the last `window` measured peaks, minimising relative error.

    Drift guard: the ratio of each measured peak to its prediction is tracked (in-sample for the
    chunks the current fit saw, out-of-sample for those after it). When the 95th percentile of
    recent ratios exceeds 1, the planning margin is `margin` divided by it, with a warning, so a
    fit that underestimates (e.g. after a code change its terms cannot express) is planned
    around. Until there are `min_rows` peaks (2 per term) the fit is redone on every peak and
    the guard is off: a fit to fewer points is underdetermined.
    """

    def __init__(self, window: int = 1000, margin: float = 0.9, refit_every: int = 20):
        self.X: deque = deque(maxlen=window)
        self.y: deque = deque(maxlen=window)
        self.ratios: deque = deque(maxlen=200)
        self.coef: np.ndarray | None = None
        self.base_margin, self.refit_every = margin, refit_every
        self.min_rows = 2 * len(TERMS)
        self._since_fit = 0
        self._warned_at = 1.1  # warn when the underestimate first exceeds this, then each +10%

    def add(self, features: np.ndarray, peak: float, refit: bool = True) -> None:
        """Record a measured peak; refit every `refit_every` peaks (if refit)."""
        if self.coef is not None:
            self.ratios.append(peak / max(self.predict(features), 1.0))
        self.X.append(np.asarray(features, dtype=np.float64))
        self.y.append(float(peak))
        self._since_fit += 1
        if refit and (len(self.y) <= self.min_rows or self._since_fit >= self.refit_every):
            self.fit()
        q = self.underestimate()
        if q > self._warned_at:
            warnings.warn(
                f"memory model underestimates peaks by up to {q - 1:.0%}: "
                f"planning margin widened to {self.margin:.2f}"
            )
            self._warned_at = q * 1.1
        elif q <= 1.1:
            self._warned_at = 1.1

    def fit(self) -> None:
        X, y = np.array(self.X), np.array(self.y)
        A = X / y[:, None]  # rows weighted 1/y: relative error
        scale = np.abs(A).max(0)
        scale[scale == 0] = 1.0
        c, _ = nnls(A / scale, np.ones(len(y)))
        self.coef = c / scale
        self._since_fit = 0
        # the new fit's own errors on recent chunks; later chunks add out-of-sample ratios
        n = self.ratios.maxlen
        self.ratios.clear()
        self.ratios.extend(y[-n:] / np.maximum(X[-n:] @ self.coef, 1.0))

    def predict(self, features: np.ndarray) -> float:
        if self.coef is None:
            raise RuntimeError("memory model has not been fitted")
        return float(np.asarray(features) @ self.coef)

    def underestimate(self) -> float:
        """95th percentile of measured / predicted peak over recent chunks (1 if too few)."""
        if len(self.y) < self.min_rows or len(self.ratios) < 10:
            return 1.0
        return float(np.quantile(self.ratios, 0.95))

    @property
    def margin(self) -> float:
        return self.base_margin / max(1.0, self.underestimate())

    def coefficients(self) -> dict:
        return dict(zip(TERMS, self.coef)) if self.coef is not None else {}


def plan_chunks(
    stats: dict,
    hidden: int,
    layers: int,
    memory: MemoryModel | None,
    budget: float | None,
) -> list[np.ndarray]:
    """
    Split a batch's structures into chunks whose predicted peak fits `budget` x memory.margin.
    Structures are taken in order of (orbitals, k-points), so chunk-mates are alike; a chunk
    grows until the next structure would take it over. A structure too large on its own is a
    chunk by itself. With no memory model or budget, the whole batch is one chunk.
    """
    S = len(stats["n_k"])
    if memory is None or budget is None or memory.coef is None:
        return [np.arange(S)]
    limit = budget * memory.margin
    order = np.lexsort((stats["n_k"], stats["n_orb"]))
    chunks, cur = [], []
    for i in order:
        if cur and memory.predict(chunk_features(stats, cur + [i], hidden, layers)) > limit:
            chunks.append(np.sort(cur))
            cur = []
        cur.append(int(i))
    chunks.append(np.sort(cur))
    return chunks


class MemoryPlanner:
    """
    Splits batches into chunks that fit `mem_fraction` of the GPU, by a MemoryModel fitted to
    the peaks of chunks it measures: first a few probes (`probe`), then, with `learn`, every
    chunk run through `run_chunks`. The fraction is a planning target, not a hard cap: a chunk
    may overshoot its prediction (the drift guard then widens the margin). On the CPU every
    batch is one chunk and nothing is measured.
    """

    def __init__(self, model, device, mem_fraction: float, margin: float = 0.9):
        self.orbitals_per_z = model.orbital_mask.sum(-1).cpu()
        self.hidden, self.layers = model.cfg.hidden, model.cfg.n_layers
        self.cuda = torch.device(device).type == "cuda"
        self.memory = MemoryModel(margin=margin) if self.cuda else None
        self.budget, self.max_peak = None, 0.0
        if self.cuda:
            total = torch.cuda.get_device_properties(torch.device(device)).total_memory
            self.budget = mem_fraction * total

    def stats(self, batch: dict) -> dict:
        return structure_stats(batch, self.orbitals_per_z)

    def features(self, stats: dict, idx) -> np.ndarray:
        return chunk_features(stats, idx, self.hidden, self.layers)

    def plan(self, batch: dict) -> tuple[dict, list[np.ndarray]]:
        st = self.stats(batch)
        return st, plan_chunks(st, self.hidden, self.layers, self.memory, self.budget)

    def run_chunks(self, batch: dict, run, learn: bool = True):
        """
        Plan `batch` and call run(batch, chunks, on_chunk); with learn, each chunk's peak is
        recorded, so run must call on_chunk(idx) after each chunk. Returns run's result.
        """
        st, chunks = self.plan(batch)
        if not (learn and self.cuda):
            return run(batch, chunks, None)
        self.begin()
        return run(batch, chunks, lambda idx: (self.record(st, idx), self.begin()))

    def begin(self) -> None:
        """Start measuring a chunk's peak."""
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()

    def record(self, stats: dict, idx) -> float:
        """Record the peak since begin() as chunk idx's; returns it (bytes; 0 on the CPU)."""
        if not self.cuda:
            return 0.0
        peak = torch.cuda.max_memory_allocated()
        self.memory.add(self.features(stats, idx), peak)
        self.max_peak = max(self.max_peak, peak)
        return peak

    def take_peak(self) -> float:
        """The largest peak recorded since the last call (bytes)."""
        p, self.max_peak = self.max_peak, 0.0
        return p

    def probe(self, batches, run, n_batches: int = 8) -> None:
        """
        Seed the fit: from `n_batches` batches spread across `batches` (a loader), chunks of the
        1, 2, 4, ... largest structures, each run by run(batch, [idx], on_chunk) and measured,
        until a chunk's peak passes half the budget or it is the whole batch.
        """
        if not self.cuda:
            return
        n = len(batches)
        pick = set(np.linspace(0, n - 1, min(n_batches, n)).round().astype(int).tolist())
        for b, batch in enumerate(batches):
            if b not in pick:
                continue
            st = self.stats(batch)
            order = np.lexsort((st["n_k"], st["n_orb"]))
            size = 1
            while True:
                idx = np.sort(order[-size:])
                peak = []
                self.begin()
                run(batch, [idx], lambda i, st=st, peak=peak: peak.append(self.record(st, i)))
                if not peak or peak[-1] > 0.5 * self.budget or size >= len(order):
                    break
                size = min(2 * size, len(order))

    def summary(self) -> str:
        m = self.memory
        if m is None or m.coef is None:
            return "memory model: none (one chunk per batch)"
        X, y = np.array(m.X), np.array(m.y)
        err = np.abs(X @ m.coef / y - 1)
        return (
            f"memory model: {len(y)} chunks, budget {self.budget / 2**30:.2f}GiB x margin "
            f"{m.margin:.2f}, fit error mean {err.mean():.1%} max {err.max():.1%}"
        )
