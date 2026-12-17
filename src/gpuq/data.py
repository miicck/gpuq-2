"""
Training data: DFT band energies on the (irreducible) k-points of each structure.

`prepare_dataset` streams the epcdata xml auxiliary dataset (via load_aux_dataset_lazy's file),
joins it with structures from the primary dataset, converts to eV relative to the DFT Fermi level,
keeps every computed band (the band matcher needs partners outside the fitting window too),
and writes a compact parquet.
`BandDataset` + `collate` turn that into GPU-ready batches (with periodic neighbour lists).
"""

import hashlib
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from gpuq.orbitals import ElementBasis

# epcdata's xml eigenvalues and Fermi energies are in Rydberg (check: elemental Al's occupied
# bandwidth comes out at 11.1 eV, the known DFT value; Hartree would give 22 eV)
RYDBERG_EV = 13.605693122994

# ---------------------------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------------------------

XML_COLUMNS = [
    "id",
    "xml reciprocal lattice",
    "xml k points",
    "xml k point weights",
    "xml eigenvalues",
    "xml fermi energy",
    "xml occupations",
]
PRIMARY_COLUMNS = ["id", "lattice", "atomic numbers", "atom fractional coordinates"]


def split_of(id_: str, val_frac: float = 0.05, test_frac: float = 0.05) -> str:
    """Deterministic train/val/test assignment from a hash of the calculation id."""
    u = int(hashlib.md5(id_.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if u < test_frac:
        return "test"
    if u < test_frac + val_frac:
        return "val"
    return "train"


def process_row(row: dict, e_hi: float) -> dict | None:
    """Convert one joined xml+structure row to a training record (None if unusable)."""
    A = np.asarray(row["lattice"], dtype=np.float64)
    B = np.asarray(row["xml reciprocal lattice"], dtype=np.float64)
    M = A @ B.T
    if not np.allclose(M / M[0, 0], np.eye(3), atol=1e-4):
        return None  # xml cell is not the stored cell
    kfrac = np.asarray(row["xml k points"], dtype=np.float64) @ np.linalg.inv(B)
    eig = np.asarray(row["xml eigenvalues"], dtype=np.float64) - row["xml fermi energy"]
    eig *= RYDBERG_EV
    if eig.ndim != 2 or eig.shape[0] != kfrac.shape[0] or np.any(np.diff(eig, axis=1) < -1e-6):
        return None
    # DFT bands are only complete up to the highest computed band
    e_max = min(e_hi, float(eig[:, -1].min()) - 0.25)
    if e_max < 0.5:
        return None
    w = np.asarray(row["xml k point weights"], dtype=np.float64)
    # Electron count: QE sets E_F so the weighted occupations sum to it on its own k-mesh, so it
    # is exact however coarse the mesh. -1 if the occupations are missing or not an integer count.
    n_electrons = -1
    occ = row.get("xml occupations")
    if occ is not None:
        occ = np.asarray(occ, dtype=np.float64)
        if occ.shape == eig.shape:
            n = 2.0 * float((w[:, None] * occ).sum() / w.sum())
            if abs(n - round(n)) < 1e-3:
                n_electrons = int(round(n))
    z = np.asarray(row["atomic numbers"], dtype=np.int16)
    frac = np.asarray(row["atom fractional coordinates"], dtype=np.float64)
    if frac.shape != (len(z), 3):
        return None
    return {
        "id": row["id"],
        "split": split_of(row["id"]),
        "z": z.tolist(),
        "frac": frac.astype(np.float32).ravel().tolist(),
        "lattice": A.astype(np.float32).ravel().tolist(),
        "kfrac": kfrac.astype(np.float32).ravel().tolist(),
        "kw": (w / w.sum()).astype(np.float32).tolist(),
        "nb": int(eig.shape[1]),
        "eig": eig.astype(np.float32).ravel().tolist(),
        "e_max": float(e_max),
        "n_electrons": n_electrons,
    }


def prepare_dataset(
    out_path: str,
    e_hi: float = 4.0,
    max_atoms: int = 64,
    limit: int | None = None,
    batch_rows: int = 2000,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from epcdata.paths import aux_dataset_path, load_aux_dataset_lazy, load_local_dataset_lazy

    # 1) choose one calculation per unique structure (the one with the most k-points)
    print("Selecting calculations...")
    light = (
        load_aux_dataset_lazy("xml")
        .filter(pl.col("xml eigenvalues").is_not_null() & pl.col("xml fermi energy").is_not_null())
        .select("id", nk=pl.col("xml k points").list.len())
        .join(
            load_local_dataset_lazy().select(
                "id", "unique structure index", nat=pl.col("atomic numbers").list.len()
            ),
            on="id",
        )
        .filter(pl.col("nat").is_between(1, max_atoms))
        .with_columns(pl.col("unique structure index").cast(pl.String).fill_null(pl.col("id")))
        .sort("nk", "id", descending=[True, False])
        .unique("unique structure index", keep="first", maintain_order=True)
        .collect()
    )
    if limit is not None:
        light = light.sample(min(limit, len(light)), seed=0)
    keep_ids = set(light["id"].to_list())
    print(f"  {len(keep_ids)} structures (<= {max_atoms} atoms, one calculation each)")

    structures = (
        load_local_dataset_lazy()
        .select(PRIMARY_COLUMNS)
        .filter(pl.col("id").is_in(list(keep_ids)))
        .collect()
    )
    structures = {r["id"]: r for r in structures.iter_rows(named=True)}

    # 2) stream the (large) xml parquet and write the processed records
    xml_file = pq.ParquetFile(aux_dataset_path("xml"))
    writer, n_written, n_bad = None, 0, 0
    pbar = tqdm(total=xml_file.metadata.num_rows, desc="Processing xml", unit="row")
    try:
        for batch in xml_file.iter_batches(batch_size=batch_rows, columns=XML_COLUMNS):
            pbar.update(batch.num_rows)
            records = []
            for row in batch.to_pylist():
                if row["id"] not in keep_ids:
                    continue
                rec = process_row({**row, **structures[row["id"]]}, e_hi)
                if rec is None:
                    n_bad += 1
                else:
                    records.append(rec)
            if not records:
                continue
            table = pa.Table.from_pylist(records)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema, compression="zstd")
            writer.write_table(table.cast(writer.schema))
            n_written += len(records)
    finally:
        pbar.close()
        if writer is not None:
            writer.close()
    print(f"Wrote {n_written} structures to {out_path} ({n_bad} rejected)")


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------


class _Ragged:
    """A flat numpy array + offsets, for a polars list column."""

    def __init__(self, col: pl.Series, dtype, width: int = 1):
        lens = col.list.len().to_numpy().astype(np.int64)
        self.flat = col.explode().to_numpy().astype(dtype)
        self.offsets = np.concatenate([[0], np.cumsum(lens)])
        self.width = width

    def __getitem__(self, i: int) -> np.ndarray:
        x = self.flat[self.offsets[i] : self.offsets[i + 1]]
        return x.reshape(-1, self.width) if self.width > 1 else x


# Lanthanides (La-Lu) and actinides (Ac-Lr): their f states are outside an s/p/d basis
F_BLOCK = frozenset([*range(57, 72), *range(89, 104)])


class BandDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        path: str,
        split: str | None = None,
        limit: int | None = None,
        exclude_z: frozenset[int] | None = None,
        max_k: int | None = None,
        resample_k: bool = True,
    ):
        """
        exclude_z: drop every structure containing any of these atomic numbers.
        max_k: structures with more k-points use a random subset of this many (weights
            renormalised). Some calculations have meshes of >10^4 k-points, which would otherwise
            dominate memory. resample_k=True draws a new subset on every access (training);
            False fixes one subset per structure (stable validation metrics).
        """
        df = pl.read_parquet(path)
        if split is not None:
            df = df.filter(pl.col("split") == split)
        if exclude_z:
            df = df.filter(~pl.col("z").list.eval(pl.element().is_in(list(exclude_z))).list.any())
        if limit is not None:
            df = df.sample(min(limit, len(df)), seed=0)  # random, not file (date) order
        self.ids = df["id"].to_list()
        self.nb = df["nb"].to_numpy()
        self.e_max = df["e_max"].to_numpy().astype(np.float32)
        # DFT electron count (-1: unknown, e.g. data prepared before it was stored)
        self.n_electrons = (
            df["n_electrons"].to_numpy().astype(np.int64)
            if "n_electrons" in df.columns
            else np.full(len(df), -1, np.int64)
        )
        self.z = _Ragged(df["z"], np.int64)
        self.frac = _Ragged(df["frac"], np.float64, 3)
        self.lattice = _Ragged(df["lattice"], np.float64, 3)
        self.kfrac = _Ragged(df["kfrac"], np.float32, 3)
        self.kw = _Ragged(df["kw"], np.float32)
        self.eig = _Ragged(df["eig"], np.float32)
        self.n_atoms = np.diff(self.z.offsets)
        self.n_k = np.diff(self.kw.offsets)
        self.max_k, self.resample_k = max_k, resample_k
        self.n_k_used = self.n_k if max_k is None else np.minimum(self.n_k, max_k)
        lat = self.lattice.flat.reshape(-1, 3, 3)
        self.volume = np.abs(np.linalg.det(lat))

    def edge_estimate(self, nb: "NeighborConfig") -> np.ndarray:
        """
        Generous estimate of the number of (canonical) bonds per structure. Measured on the data,
        directed bonds per atom are ~1.1 (median) to ~1.4 (p99) x k * margin^3; sparse cells can
        hit max_cutoff first, which only lowers the count.
        """
        per_atom = 1.4 * nb.n_neighbors * nb.margin**3
        within_max = (self.n_atoms / self.volume) * (4 / 3) * np.pi * nb.max_cutoff**3
        return self.n_atoms * np.minimum(per_atom, within_max) / 2

    def orbital_counts(self, basis: ElementBasis) -> np.ndarray:
        """Real orbitals per structure in this per-element basis (its matrix size)."""
        per_z = basis.orbital_mask(int(self.z.flat.max())).sum(-1).numpy()
        return np.add.reduceat(per_z[self.z.flat], self.z.offsets[:-1])

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        kfrac, kw = self.kfrac[i], self.kw[i]
        eig = self.eig[i].reshape(self.n_k[i], self.nb[i])
        if self.max_k is not None and self.n_k[i] > self.max_k:
            rng = np.random.default_rng(None if self.resample_k else i)
            sel = np.sort(rng.choice(self.n_k[i], self.max_k, replace=False))
            kfrac, kw, eig = kfrac[sel], kw[sel] / kw[sel].sum(), eig[sel]
        return {
            "id": self.ids[i],
            "z": self.z[i],
            "frac": self.frac[i],
            "lattice": self.lattice[i],
            "kfrac": kfrac,
            "kw": kw,
            "eig": eig,
            "e_max": self.e_max[i],
            "n_electrons": int(self.n_electrons[i]),
        }


def neighbor_list(frac: np.ndarray, lattice: np.ndarray, cutoff: float):
    """
    All periodic pairs (i, j, n) with 0 < |r_j + n.A - r_i| < cutoff.

    Returns i, j (int), n (int, (E, 3)) and the cartesian bond vectors (E, 3).
    """
    frac = frac % 1.0
    pos = frac @ lattice
    heights = 1.0 / np.linalg.norm(np.linalg.inv(lattice), axis=0)
    nmax = np.ceil(cutoff / heights).astype(int) + 1
    grids = np.meshgrid(*[np.arange(-m, m + 1) for m in nmax], indexing="ij")
    shifts = np.stack([g.ravel() for g in grids], axis=1)
    d = pos[None, :, None, :] + (shifts @ lattice)[None, None] - pos[:, None, None, :]
    dist = np.linalg.norm(d, axis=-1)
    i, j, s = np.nonzero((dist < cutoff) & (dist > 1e-4))
    return i, j, shifts[s], d[i, j, s]


@dataclass(frozen=True)
class NeighborConfig:
    """
    Adaptive bonding range. Atom i gets a radius r_i = min(margin * d_k(i), max_cutoff), where
    d_k(i) is the distance to its k-th nearest neighbour (periodic images included), and bond
    (i, j) exists if |d_ij| < r_ij = max(r_i, r_j).

    - every atom has at least k neighbours (unless max_cutoff runs out first), and all members
      of a degenerate shell at d_k are included, so crystal symmetry is preserved;
    - the bond set is symmetric (i -> j exists iff j -> i does), as a Hermitian H needs;
    - with margin > 1 a smooth envelope can vanish at r_ij, so H stays continuous as atoms move
      and neighbour distances reorder (needed for dH/du in electron-phonon coupling).
    """

    n_neighbors: int = 24
    margin: float = 1.2
    max_cutoff: float = 10.0


def adaptive_neighbor_list(frac: np.ndarray, lattice: np.ndarray, cfg: NeighborConfig):
    """
    Like neighbor_list, with the adaptive range of NeighborConfig.

    Returns i, j, n, vec and r_ij, the per-bond range at which the envelope vanishes.
    """
    i, j, n, vec = neighbor_list(frac, lattice, cfg.max_cutoff)
    d = np.linalg.norm(vec, axis=1)
    nat = len(frac)
    order = np.lexsort((d, i))  # by atom, then distance
    counts = np.bincount(i, minlength=nat)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    d_k = np.full(nat, cfg.max_cutoff)
    has_k = counts >= cfg.n_neighbors
    d_k[has_k] = d[order][starts[has_k] + cfg.n_neighbors - 1]
    r = np.minimum(cfg.margin * d_k, cfg.max_cutoff)
    r_ij = np.maximum(r[i], r[j])
    keep = d < r_ij
    return i[keep], j[keep], n[keep], vec[keep], r_ij[keep]


def canonical_mask(i: np.ndarray, j: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Picks one of each (i,j,n) / (j,i,-n) pair, so every bond's hopping is assembled once."""
    first_nz = np.where(n[:, 0] != 0, n[:, 0], np.where(n[:, 1] != 0, n[:, 1], n[:, 2]))
    return (i < j) | ((i == j) & (first_nz > 0))


def collate(samples: list[dict], neighbors: NeighborConfig) -> dict:
    """Pad k-points/bands across the batch; concatenate atoms and edges."""
    S = len(samples)
    nat = np.array([len(s["z"]) for s in samples])
    nk = np.array([len(s["kw"]) for s in samples])
    nb = np.array([s["eig"].shape[1] for s in samples])
    K, Bm = nk.max(), nb.max()
    atom_off = np.concatenate([[0], np.cumsum(nat)[:-1]])

    kfrac = np.zeros((S, K, 3), np.float32)
    kw = np.zeros((S, K), np.float32)
    eig = np.full((S, K, Bm), 1e3, np.float32)  # padding sits far outside any window
    edges = {"i": [], "j": [], "n": [], "vec": [], "rc": [], "s": []}
    for s, smp in enumerate(samples):
        kfrac[s, : nk[s]] = smp["kfrac"]
        kw[s, : nk[s]] = smp["kw"]
        eig[s, : nk[s], : nb[s]] = smp["eig"]
        i, j, n, vec, rc = adaptive_neighbor_list(smp["frac"], smp["lattice"], neighbors)
        edges["i"].append(i + atom_off[s])
        edges["j"].append(j + atom_off[s])
        edges["n"].append(n)
        edges["vec"].append(vec)
        edges["rc"].append(rc)
        edges["s"].append(np.full(len(i), s))
    e = {k: np.concatenate(v) for k, v in edges.items()}
    return {
        "ids": [s["id"] for s in samples],
        "z": torch.from_numpy(np.concatenate([s["z"] for s in samples])),
        "atom_struct": torch.from_numpy(np.repeat(np.arange(S), nat)),
        "atom_local": torch.from_numpy(np.concatenate([np.arange(n) for n in nat])),
        "n_atoms": torch.from_numpy(nat),
        "n_k": torch.from_numpy(nk),
        "edge_i": torch.from_numpy(e["i"]),
        "edge_j": torch.from_numpy(e["j"]),
        "edge_n": torch.from_numpy(e["n"].astype(np.float32)),
        "edge_vec": torch.from_numpy(e["vec"].astype(np.float32)),
        "edge_rc": torch.from_numpy(e["rc"].astype(np.float32)),
        "edge_struct": torch.from_numpy(e["s"]),
        "edge_canonical": torch.from_numpy(canonical_mask(e["i"], e["j"], e["n"])),
        "kfrac": torch.from_numpy(kfrac),
        "kw": torch.from_numpy(kw),
        "eig": torch.from_numpy(eig),
        "e_max": torch.tensor([s["e_max"] for s in samples], dtype=torch.float32),
        "n_electrons": torch.tensor([s.get("n_electrons", -1) for s in samples]),
    }


def slice_batch(batch: dict, idx) -> dict:
    """
    The collated batch of structures `idx` (sorted indices into batch), re-padded to their own
    largest k-mesh and band count: what collate would give for those samples alone.
    """
    idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
    S = len(batch["n_atoms"])
    new_struct = torch.full((S,), -1, dtype=torch.long)
    new_struct[idx] = torch.arange(len(idx))
    atom_keep = new_struct[batch["atom_struct"]] >= 0
    new_atom = torch.cumsum(atom_keep.long(), 0) - 1
    edge_keep = new_struct[batch["edge_struct"]] >= 0
    K = int(batch["n_k"][idx].max())
    B = int((batch["eig"][idx, 0] < 500).sum(-1).max())
    out = {
        "ids": [batch["ids"][i] for i in idx.tolist()],
        "z": batch["z"][atom_keep],
        "atom_struct": new_struct[batch["atom_struct"][atom_keep]],
        "atom_local": batch["atom_local"][atom_keep],
        "edge_i": new_atom[batch["edge_i"][edge_keep]],
        "edge_j": new_atom[batch["edge_j"][edge_keep]],
        "edge_struct": new_struct[batch["edge_struct"][edge_keep]],
        "kfrac": batch["kfrac"][idx, :K],
        "kw": batch["kw"][idx, :K],
        "eig": batch["eig"][idx, :K, :B],
    }
    for k in ("edge_n", "edge_vec", "edge_rc", "edge_canonical"):
        out[k] = batch[k][edge_keep]
    for k in ("n_atoms", "n_k", "e_max", "n_electrons", "n_valence"):
        if k in batch:
            out[k] = batch[k][idx.to(batch[k].device)]
    return out


def to_device(batch: dict, device) -> dict:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


class Collate:
    """Picklable collate_fn for DataLoader workers."""

    def __init__(self, neighbors: NeighborConfig):
        self.neighbors = neighbors

    def __call__(self, samples):
        return collate(samples, self.neighbors)


class SizeBucketBatchSampler(torch.utils.data.Sampler):
    """
    Batches of similarly-sized structures, each capped in padded cost.

    A batch's matrices are padded to its largest orbital count (N), and its Bloch sums to its
    largest k-mesh (K). The dominant tensors are the assembled matrices, S * K * N^2 elements,
    and the per-bond Bloch terms, K * sum(orbital pairs over bonds), so
    cost = K * (S * N^2 + sum(pairs)). Structures are shuffled, sorted by size within pools of
    `pool` batches so that batch-mates are alike, then packed greedily under `max_cost`.
    """

    def __init__(
        self,
        n_orb: np.ndarray,
        n_k: np.ndarray,
        n_pairs: np.ndarray,
        max_cost: float,
        max_batch: int = 64,
        shuffle: bool = True,
        pool: int = 50,
        seed: int = 0,
    ):
        self.n_orb, self.n_k = np.asarray(n_orb), np.asarray(n_k)
        self.n_pairs = np.asarray(n_pairs, dtype=np.float64)
        self.max_cost, self.max_batch, self.shuffle = max_cost, max_batch, shuffle
        self.pool, self.seed = pool, seed
        self.epoch = 0
        self._len = len(self._batches(np.random.default_rng(seed)))

    @staticmethod
    def cost(n_structs: int, k_max: int, n_max: int, pairs: float) -> float:
        return k_max * (n_structs * n_max * n_max + pairs)

    def _batches(self, rng: np.random.Generator) -> list[list[int]]:
        order = rng.permutation(len(self.n_orb)) if self.shuffle else np.arange(len(self.n_orb))
        chunk = self.pool * self.max_batch
        batches = []
        for c in range(0, len(order), chunk):
            idx = order[c : c + chunk]
            idx = idx[np.lexsort((self.n_k[idx], self.n_orb[idx]))]
            cur, k_max, n_max, pairs = [], 0, 0, 0.0
            for i in idx:
                k, n = max(k_max, self.n_k[i]), max(n_max, self.n_orb[i])
                b = pairs + self.n_pairs[i]
                if cur and (
                    len(cur) >= self.max_batch or self.cost(len(cur) + 1, k, n, b) > self.max_cost
                ):
                    batches.append(cur)
                    cur, k, n, b = [], self.n_k[i], self.n_orb[i], self.n_pairs[i]
                cur.append(int(i))
                k_max, n_max, pairs = k, n, b
            if cur:
                batches.append(cur)
        if self.shuffle:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        return batches

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        self.epoch += 1
        yield from self._batches(rng)

    def __len__(self) -> int:
        return self._len


def make_loader(
    ds: BandDataset,
    neighbors: NeighborConfig,
    basis: ElementBasis,
    shuffle: bool,
    max_cost: float = 3e7,
    max_batch: int = 64,
    workers: int = 8,
    seed: int = 0,
) -> torch.utils.data.DataLoader:
    n_orb = ds.orbital_counts(basis)
    # orbital pairs over bonds: bonds x (mean orbitals per atom)^2
    n_pairs = ds.edge_estimate(neighbors) * (n_orb / ds.n_atoms) ** 2
    sampler = SizeBucketBatchSampler(
        n_orb, ds.n_k_used, n_pairs, max_cost, max_batch, shuffle, seed=seed
    )
    return torch.utils.data.DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=workers,
        collate_fn=Collate(neighbors),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
