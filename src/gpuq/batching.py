"""
Batching structures by predicted memory.

`SizeBucketBatchSampler` packs structures of similar size into batches, adding structures to a
batch while a predictor says the batch still fits. The predictor sees each candidate batch as a
vector of size features (`FEATURES`), computed from the per-structure sizes in `StructureSizes`.
Each batch is packed only when the DataLoader asks for it, so a predictor that the training loop
updates takes effect within the DataLoader's prefetch.
"""

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import nnls

# Size features of a batch. A batch is padded to its largest k-mesh (K), orbital count (N) and
# band count (B), so some features use those maxima:
#   structures, atoms, bonds: network inputs and activations
#   bloch: K * sum(orbital pairs over bonds), the per-bond Bloch terms
#   assembly: S * K * N^2, the assembled matrices
#   bands: S * K * B, the DFT bands and losses on them
#   eigh_*: the flat batch of eigenproblems, sum(real k-points) * N, * N^2 and * N^3, with a
#     separate copy of the three for each band of N between EIGH_EDGES. Eigensolvers switch
#     algorithm with matrix size (measured: cuSOLVER's workspace per matrix changes law at
#     N = 32, and one set of terms for all N is off by up to 40%), usually at a power of two, so
#     each power-of-two band gets coefficients of its own (and only a band edge at the switch
#     works: bands between other edges were still off by 25%).
EIGH_EDGES = (16, 32, 64, 128)
_EIGH_BANDS = [f"le{e}" for e in EIGH_EDGES] + [f"gt{EIGH_EDGES[-1]}"]
FEATURES = ("structures", "atoms", "bonds", "bloch", "assembly", "bands") + tuple(
    f"eigh_n{p}_{band}" for band in _EIGH_BANDS for p in (1, 2, 3)
)


@dataclass
class StructureSizes:
    """Per-structure sizes that batch features are computed from (one entry per structure)."""

    n_orb: np.ndarray  # real orbitals (matrix size)
    n_k: np.ndarray  # k-points used
    n_pairs: np.ndarray  # orbital pairs over bonds
    n_atoms: np.ndarray
    n_bonds: np.ndarray
    n_bands: np.ndarray  # DFT bands

    def __post_init__(self):
        for f in self.__dataclass_fields__:
            setattr(self, f, np.asarray(getattr(self, f), dtype=np.float64))

    def __len__(self) -> int:
        return len(self.n_orb)


class _Running:
    """A batch's sums and maxima as structures are added, giving its features in O(1)."""

    def __init__(self, sizes: StructureSizes):
        self.sz = sizes
        self.idx: list[int] = []
        self.k = self.n = self.b = 0.0
        self.atoms = self.bonds = self.pairs = self.real_k = 0.0

    def features(self, extra: int | None = None) -> np.ndarray:
        """Features of the batch, or of the batch with structure `extra` added."""
        sz, S = self.sz, len(self.idx)
        k, n, b = self.k, self.n, self.b
        atoms, bonds, pairs, real_k = self.atoms, self.bonds, self.pairs, self.real_k
        if extra is not None:
            S += 1
            k, n, b = max(k, sz.n_k[extra]), max(n, sz.n_orb[extra]), max(b, sz.n_bands[extra])
            atoms += sz.n_atoms[extra]
            bonds += sz.n_bonds[extra]
            pairs += sz.n_pairs[extra]
            real_k += sz.n_k[extra]
        f = np.zeros(len(FEATURES))
        f[:6] = S, atoms, bonds, k * pairs, S * k * n * n, S * k * b
        band = int(np.searchsorted(EIGH_EDGES, n))  # n <= EIGH_EDGES[band]
        f[6 + 3 * band : 9 + 3 * band] = real_k * n, real_k * n * n, real_k * n**3
        return f

    def add(self, i: int):
        sz = self.sz
        self.idx.append(int(i))
        self.k, self.n = max(self.k, sz.n_k[i]), max(self.n, sz.n_orb[i])
        self.b = max(self.b, sz.n_bands[i])
        self.atoms += sz.n_atoms[i]
        self.bonds += sz.n_bonds[i]
        self.pairs += sz.n_pairs[i]
        self.real_k += sz.n_k[i]


def batch_features(sizes: StructureSizes, idx) -> np.ndarray:
    """Features (in FEATURES order) of the batch of structures `idx`."""
    r = _Running(sizes)
    for i in idx:
        r.add(i)
    return r.features()


class Predictor(Protocol):
    """Predicts a batch's cost from its features; batches are packed to stay within `limit`."""

    limit: float

    def predict(self, features: np.ndarray) -> float: ...


class StructureCap:
    """At most `n` structures per batch (where memory can't be measured, e.g. on the CPU)."""

    def __init__(self, n: int):
        self.limit = n

    def predict(self, features: np.ndarray) -> float:
        return float(features[0])


class MemoryPredictor:
    """
    A batch's peak memory (bytes), learned from measured peaks: c + w . features, with c and w
    non-negative. c covers what every batch pays (weights, gradients, optimiser state); the
    fit decides which features matter, so nothing about the model's memory use is assumed beyond
    the list of features. Fitted by non-negative least squares on relative errors (the budget is
    relative) over the last `window` observations: refitted on each of the first `refit_all`
    (while batches are still growing, and the fit is cheap) and on every `refit_every`-th after. The window is long because memory use doesn't
    change within a run, and rarely seen kinds of batch (e.g. uncommon N) must stay in the fit.
    """

    def __init__(
        self, limit: float, window: int = 2000, refit_every: int = 10, refit_all: int = 200
    ):
        self.limit, self.refit_every, self.refit_all = limit, refit_every, refit_all
        self._obs: deque[tuple[np.ndarray, float]] = deque(maxlen=window)
        self._n = 0
        self._max = np.zeros(len(FEATURES))
        self.coef: np.ndarray | None = None  # [c, *w]

    @property
    def fitted(self) -> bool:
        return self.coef is not None

    def observe(self, features: np.ndarray, peak: float):
        features = np.asarray(features, dtype=np.float64)
        self._obs.append((features, float(peak)))
        self._n += 1
        if self._n <= self.refit_all or self._n % self.refit_every == 0:
            self._fit()

    def max_features(self) -> np.ndarray:
        """Each feature's largest value among the observations of the latest fit."""
        return self._max

    def _fit(self):
        X = np.array([np.concatenate([[1.0], f]) for f, _ in self._obs])
        self._max = X[:, 1:].max(0)
        y = np.array([p for _, p in self._obs])
        A = X / y[:, None]  # relative errors: (X @ coef - y) / y
        scale = np.abs(A).max(0)  # equalise columns for conditioning
        scale[scale == 0] = 1.0
        coef, _ = nnls(A / scale, np.ones(len(y)))
        self.coef = coef / scale

    def predict(self, features: np.ndarray) -> float:
        if self.coef is None:
            raise RuntimeError("MemoryPredictor has no observations yet")
        return float(self.coef[0] + self.coef[1:] @ features)


class MemoryBudget:
    """
    Batches sized to fill `cap` bytes of GPU memory, by a MemoryPredictor learned during the run
    from the peak of every batch (`observe`). Used as the sampler's predictor.

    - A batch fits if its predicted peak x (1 + margin) is within cap x (1 - reserve). The
      reserve is room for the allocator, which holds more than the tensors alive at the peak.
    - The margin is how far peaks have come out above their predictions (made before the peak
      was fitted): the `quantile` of the last `error_window` ratios peak / predicted - 1, and
      at least `min_margin`. Accurate predictions give batches close to the cap.
    - No extrapolation: no feature of a batch may exceed `growth` x its largest value among the
      measurements fitted. Batches start as single structures (before any measurement nothing else fits) and
      grow geometrically as they are measured, so the fit only predicts near what it has seen.
      The same holds for an eigensolve band of N not seen before.
    - `observe_oom`: a batch that ran out of memory counts as a peak at the cap.
    - `prior`: another budget whose predictions are used until this one has measured anything,
      e.g. training's for validation (no gradients, so the same batch takes less memory).
    """

    def __init__(
        self,
        cap: float,
        reserve: float = 0.1,
        growth: float = 2.0,
        quantile: float = 0.95,
        min_margin: float = 0.02,
        window: int = 2000,
        error_window: int = 100,
        prior: "MemoryBudget | None" = None,
    ):
        self.cap, self.reserve, self.growth, self.prior = cap, reserve, growth, prior
        self.quantile, self.min_margin = quantile, min_margin
        self.model = MemoryPredictor(cap, window)
        self.ratios: deque[float] = deque(maxlen=error_window)
        self.max_features = np.zeros(len(FEATURES))
        self.margin = min_margin
        self.n_oom = 0

    @property
    def limit(self) -> float:
        return self.cap * (1 - self.reserve)

    def predict(self, features: np.ndarray) -> float:
        """Predicted peak with the margin; inf if that would extrapolate (or nothing is known)."""
        if not self.model.fitted and self.prior is not None:
            return self.prior.predict(features)
        if not self.model.fitted or (features > self.growth * self.max_features).any():
            return float("inf")
        return self.model.predict(features) * (1 + self.margin)

    def observe(self, features: np.ndarray, peak: float):
        features = np.asarray(features, dtype=np.float64)
        if self.model.fitted:
            pred = self.model.predict(features)
            if pred > 0:
                self.ratios.append(peak / pred)
                q = float(np.quantile(self.ratios, self.quantile))
                self.margin = max(self.min_margin, q - 1)
        self.model.observe(features, peak)
        self.max_features = self.model.max_features()

    def observe_oom(self, features: np.ndarray):
        self.n_oom += 1
        self.observe(features, self.cap)


class SizeBucketBatchSampler:
    """
    Batches of similarly-sized structures, each within the predictor's limit.

    Structures are shuffled, then taken a pool at a time and sorted by (orbital count, k-points),
    so that batch-mates are alike. Each sorted pool is cut into segments, which are visited in
    shuffled order (so that batch sizes don't run in order through the epoch). Within a segment,
    each batch is packed greedily while the predictor says it fits, and only when it is asked
    for: a change to the predictor applies to the next batch packed. A structure that doesn't fit
    on its own gets a batch of its own.

    Pools and segments hold about `pool` and `segment` batches' worth of structures, by a running
    mean of batch size, so neither caps how large batches get. The mean is floored at
    `mean_batch`: otherwise a run of small batches (e.g. while a MemoryBudget is still learning)
    shrinks segments, which keeps batches small.
    """

    def __init__(
        self,
        sizes: StructureSizes,
        predictor: Predictor,
        shuffle: bool = True,
        pool: int = 100,
        segment: int = 16,
        seed: int = 0,
        mean_batch: float = 32.0,
    ):
        self.sizes, self.predictor = sizes, predictor
        self.shuffle, self.seed, self.pool, self.segment = shuffle, seed, pool, segment
        self.mean_batch = self.min_mean = mean_batch
        self.epoch = 0
        # an estimate (batch sizes may change during the epoch): DataLoader and logging use it
        self._len = sum(1 for _ in self._batches(np.random.default_rng(seed)))
        self.mean_batch = mean_batch

    def _pack(self, idx: np.ndarray):
        """Greedy batches of `idx`, in order, each packed when the previous one is taken."""
        cur = _Running(self.sizes)
        for i in idx:
            if cur.idx and self.predictor.predict(cur.features(extra=i)) > self.predictor.limit:
                yield cur.idx
                cur = _Running(self.sizes)
            cur.add(i)
        if cur.idx:
            yield cur.idx

    def _batches(self, rng: np.random.Generator):
        sz = self.sizes
        order = rng.permutation(len(sz)) if self.shuffle else np.arange(len(sz))
        c = 0
        while c < len(order):
            mean = max(self.mean_batch, self.min_mean)
            n_pool, n_seg = round(self.pool * mean), round(self.segment * mean)
            idx = order[c : c + n_pool]
            c += n_pool
            idx = idx[np.lexsort((sz.n_k[idx], sz.n_orb[idx]))]
            starts = np.arange(0, len(idx), n_seg)
            if self.shuffle:
                starts = rng.permutation(starts)
            for s in starts:
                for b in self._pack(idx[s : s + n_seg]):
                    self.mean_batch += 0.05 * (len(b) - self.mean_batch)
                    yield b

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        self.epoch += 1
        yield from self._batches(rng)

    def __len__(self) -> int:
        return self._len
