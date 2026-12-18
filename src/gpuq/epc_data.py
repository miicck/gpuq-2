"""
Training data for the electron-phonon coupling: the DFT lambda_{q nu} of epcdata, with the
DFT phonons (frequencies and eigenvectors) the model's lambda_{q nu} is computed for.

`prepare_epc` writes the usable EPC calculations (see epc_compare.epc_record) of every split of
the band data to a parquet; `EpcDataset` serves one (calculation, q) at a time, ready for
epc.lambda_estimate; `epc_loss` compares the two.
"""

import numpy as np
import polars as pl
import torch

from gpuq.data import _Ragged
from gpuq.epc import RY_EV, lambda_item, supercell_size
from gpuq.epc_compare import degenerate_groups, k_mesh, load_records, stored_smearing
from gpuq.orbitals import ElementBasis


def prepare_epc(out_path: str, bands_path: str, max_atoms: int = 16) -> None:
    """One row per calculation: structure, q (fractional), their Brillouin-zone weights (null
    where lambda.x's weights couldn't be matched to the q), the DFT k grid (null if not
    recorded), frequencies (cm^-1), unit
    dynamical-matrix eigenvectors and lambda_{q nu} at every stored smearing (Ry)."""
    recs = load_records(bands_path, None, None, max_atoms, None)
    rows = [
        {
            "id": r["id"],
            "split": r["split"],
            "z": r["z"].tolist(),
            "frac": r["frac"].ravel().tolist(),
            "lattice": r["lattice"].ravel().tolist(),
            "q": r["q"].ravel().tolist(),
            "q_weights": None if r["weights"] is None else r["weights"].tolist(),
            "k_grid": None if r["k_grid"] is None else list(r["k_grid"]),
            "freqs": r["freqs"].ravel().tolist(),
            "modes_re": r["modes"].real.astype(np.float32).ravel().tolist(),
            "modes_im": r["modes"].imag.astype(np.float32).ravel().tolist(),
            "lam": r["lam"].astype(np.float32).ravel().tolist(),
            "smearings": r["smearings"].tolist(),
        }
        for r in recs
    ]
    pl.DataFrame(rows).write_parquet(out_path, compression="zstd")
    counts = pl.DataFrame(rows).group_by("split").len().sort("split").rows()
    print(f"Wrote {len(rows)} calculations to {out_path}: {dict(counts)}")


def _identity(x):
    return x


class EpcDataset(torch.utils.data.Dataset):
    """
    The (calculation, q) pairs of `split` that the model's lambda can be compared at: one of
    the calculation's smearings within 5% of smearing_ev (whose DFT lambdas are the target, and
    which the TB sum uses too), a supercell of at most max_sc_atoms, a basis whose valence
    electron count is known, and a usable mode: above 20 cm^-1, in a group of degenerate modes
    whose DFT lambdas are all in [0, max_dft_lambda] (larger ones, up to ~1000 at Gamma, are
    double-delta noise). A shuffled loader draws items with probability proportional to their
    q's Brillouin-zone weight (uniform over a calculation's q where it has none), so that each
    calculation is drawn equally often and its q as they count towards its lambda. Items are
    epc.lambda_item's, restricted to the usable modes, plus "id", "lam_dft" and "groups"
    (degenerate-mode labels) of those modes. Their k mesh is the calculation's DFT grid
    (mesh="dft"), so that the TB sum has the same discretisation as the DFT lambdas it's
    compared to, or one with at most k_spacing between points (mesh="spacing", and where no
    DFT grid was recorded).
    """

    def __init__(
        self,
        path: str,
        split: str,
        basis: ElementBasis,
        neighbors,
        smearing_ev: float = 0.02 * RY_EV,
        mesh: str = "dft",
        k_spacing: float = 0.2,
        max_sc_atoms: int = 48,
        exclude_z: frozenset[int] | None = None,
        max_dft_lambda: float = 10.0,
        limit: int | None = None,
        seed: int = 0,
    ):
        df = pl.read_parquet(path).filter(pl.col("split") == split)
        if exclude_z:
            df = df.filter(~pl.col("z").list.eval(pl.element().is_in(list(exclude_z))).list.any())
        self.ids = df["id"].to_list()
        self.z = _Ragged(df["z"], np.int64)
        self.frac = _Ragged(df["frac"], np.float64, 3)
        self.lattice = _Ragged(df["lattice"], np.float64, 3)
        self.q = _Ragged(df["q"], np.float64, 3)
        self.freqs = _Ragged(df["freqs"], np.float64)
        self.modes_re = _Ragged(df["modes_re"], np.float32)
        self.modes_im = _Ragged(df["modes_im"], np.float32)
        self.lam = _Ragged(df["lam"], np.float32)
        self.smearings = _Ragged(df["smearings"], np.float64)
        self.neighbors, self.k_spacing, self.smearing_ev = neighbors, k_spacing, smearing_ev
        if mesh not in ("dft", "spacing"):
            raise ValueError(f"unknown mesh {mesh!r}")
        if mesh == "dft" and "k_grid" not in df.columns:
            raise ValueError(f"{path} has no DFT k grids: rerun gpuq-prepare-epc")
        self.k_grids = df["k_grid"].to_list() if mesh == "dft" else [None] * len(df)
        valence = basis.valence_table(100).numpy()
        q_weights = df["q_weights"].to_list() if "q_weights" in df.columns else [None] * len(df)
        self.items = []  # (calculation, q index, smearing index, sigma, n_electrons, usable)
        self.weights = []  # Brillouin-zone weight of each item's q
        for r in range(len(self.ids)):
            z = self.z[r]
            found = stored_smearing(self.smearings[r], smearing_ev)
            if found is None or (valence[z] < 0).any():
                continue
            n_el = int(valence[z].sum())
            q = self.q[r]
            freqs = self.freqs[r].reshape(len(q), -1)
            lam = self.lam[r].reshape(len(q), len(self.smearings[r]), -1)[:, found[0]]
            for iq in range(len(q)):
                try:
                    n_sc = int(np.prod(supercell_size(q[iq]))) * len(z)
                except ValueError:
                    continue
                kept = freqs[iq] > 20.0
                usable = usable_modes(lam[iq][kept], freqs[iq][kept], max_dft_lambda)
                if n_sc <= max_sc_atoms and usable.any():
                    self.items.append((r, iq, found[0], found[1], n_el, usable))
                    qw = q_weights[r]
                    self.weights.append(1.0 / len(q) if qw is None else float(qw[iq]))
        if limit is not None and limit < len(self.items):
            pick = np.random.default_rng(seed).choice(len(self.items), limit, replace=False)
            self.items = [self.items[i] for i in np.sort(pick)]
            self.weights = [self.weights[i] for i in np.sort(pick)]

    def mesh(self, r: int) -> tuple[int, int, int]:
        """Calculation r's TB k mesh: its DFT grid (mesh="dft", where recorded), else by spacing."""
        grid = self.k_grids[r]
        return tuple(grid) if grid is not None else k_mesh(self.lattice[r], self.k_spacing)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        r, iq, s, sigma, n_el, usable = self.items[i]
        z, q = self.z[r], self.q[r]
        nat, nq, ns = len(z), len(q), len(self.smearings[r])
        nm = 3 * nat
        lattice = self.lattice[r]
        freqs = self.freqs[r].reshape(nq, nm)[iq]
        modes = self.modes_re[r] + 1j * self.modes_im[r].astype(np.float64)
        modes = modes.reshape(nq, nm, nat, 3)[iq]
        item = lambda_item(
            self.frac[r],
            lattice,
            z,
            q[iq],
            freqs,
            modes,
            self.mesh(r),
            sigma,
            n_el,
            self.neighbors,
        )
        kept = item["kept"].copy()
        kept[kept] = usable
        item["kept"] = kept
        item["a"], item["w"] = item["a"][usable], item["w"][usable]
        item["id"] = self.ids[r]
        item["lam_dft"] = self.lam[r].reshape(nq, ns, nm)[iq, s][kept].astype(np.float64)
        item["groups"] = degenerate_groups(freqs[kept])
        return item

    def loader(
        self, workers: int = 2, seed: int = 0, shuffle: bool = True, q_weighted: bool = True
    ):
        """
        Endless random items (with replacement; by their q's weight, or uniformly without
        q_weighted), or, unshuffled, each item once in order.
        """
        weights = self.weights if q_weighted else [1.0] * len(self)
        sampler = _EndlessWeightedSampler(weights, seed) if shuffle else None
        return torch.utils.data.DataLoader(
            self,
            batch_size=None,
            sampler=sampler,
            num_workers=workers,
            collate_fn=_identity,
            persistent_workers=shuffle and workers > 0,
        )


class _EndlessWeightedSampler(torch.utils.data.Sampler):
    """Endless indices drawn with replacement, with probability proportional to weights."""

    def __init__(self, weights, seed: int = 0, chunk: int = 1024):
        self.weights = torch.as_tensor(weights, dtype=torch.float64)
        self.seed, self.chunk = seed, chunk

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed)
        while True:
            yield from torch.multinomial(self.weights, self.chunk, True, generator=g).tolist()


def usable_modes(lam_dft: np.ndarray, freqs: np.ndarray, max_dft_lambda: float) -> np.ndarray:
    """
    Which modes (with DFT lambdas lam_dft and frequencies freqs, cm^-1) are in a degenerate
    group whose lambdas are all in [0, max_dft_lambda]: a whole group goes, as only its sum is
    meaningful.
    """
    groups = degenerate_groups(freqs)
    bad = (lam_dft < 0) | (lam_dft > max_dft_lambda) | ~np.isfinite(lam_dft)
    return ~np.isin(groups, groups[bad])


def epc_loss(
    lam_tb: torch.Tensor,
    lam_dft,
    groups,
    floor: float = 0.01,
    robust: str = "cauchy",
    scale: float = 0.5,
    total_weight: float = 1.0,
    max_lambda: float = 3.0,
    unphysical_weight: float = 0.3,
) -> torch.Tensor:
    """
    Loss on lambda per group of degenerate modes (whose individual lambdas depend on the
    arbitrary basis of the degenerate subspace), on r = log(floor + lambda_TB) -
    log(floor + lambda_DFT): relative errors where lambda is well above floor, absolute ones
    below. Each r costs rho(r), ~r^2 / 2 for |r| << scale: with robust="cauchy",
    scale^2 / 2 log(1 + (r / scale)^2), whose gradient falls off beyond scale so that the worst
    fit items don't dominate; with "huber", quadratic up to scale, linear beyond.

    The loss is the mean rho over groups, plus total_weight x rho of the groups' summed lambda,
    plus unphysical_weight x the mean excess of the TB groups' lambdas over max_lambda (which
    needs no target, so catches blow-ups whatever the DFT data says).
    """
    groups = torch.as_tensor(groups, device=lam_tb.device)
    n = int(groups.max()) + 1
    tb = lam_tb.new_zeros(n).index_add_(0, groups, lam_tb)
    dft = lam_tb.new_zeros(n).index_add_(
        0, groups, torch.as_tensor(lam_dft, dtype=lam_tb.dtype, device=lam_tb.device)
    )

    def rho(x, y):
        r = torch.log(floor + x.clamp(min=0)) - torch.log(floor + y.clamp(min=0))
        if robust == "cauchy":
            return 0.5 * scale**2 * torch.log1p((r / scale) ** 2)
        if robust == "huber":
            return torch.nn.functional.huber_loss(r, torch.zeros_like(r), "none", delta=scale)
        raise ValueError(f"unknown robust loss {robust!r}")

    loss = rho(tb, dft).mean()
    if total_weight:
        loss = loss + total_weight * rho(tb.sum(), dft.sum())
    if unphysical_weight:
        loss = loss + unphysical_weight * (tb - max_lambda).clamp(min=0).mean()
    return loss


def sample_groups(groups, n: int, rng: np.random.Generator):
    """
    Up to n random groups of degenerate modes (all of them for n <= 0): (indices of their
    modes, their group labels renumbered from 0), for a loss on just those (epc_loss is a mean
    over groups).
    """
    groups = np.asarray(groups)
    if n <= 0:
        return np.arange(len(groups)), np.unique(groups, return_inverse=True)[1]
    pick = rng.choice(groups.max() + 1, min(n, groups.max() + 1), replace=False)
    modes = np.flatnonzero(np.isin(groups, pick))
    return modes, np.unique(groups[modes], return_inverse=True)[1]
