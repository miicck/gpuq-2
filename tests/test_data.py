import numpy as np
from ase.neighborlist import neighbor_list as ase_neighbor_list

from gpuq.data import RYDBERG_EV, canonical_mask, neighbor_list, process_row


def test_neighbor_list_matches_ase():
    rng = np.random.default_rng(0)
    lattice = np.array([[2.5, 0.1, 0.0], [0.4, 2.2, 0.0], [0.3, 0.2, 3.1]])  # small, skewed
    frac = rng.uniform(size=(3, 3))
    i, j, n, vec = neighbor_list(frac, lattice, 4.5)

    from ase import Atoms

    atoms = Atoms("H3", scaled_positions=frac % 1.0, cell=lattice, pbc=True)
    ai, aj, aS = ase_neighbor_list("ijS", atoms, 4.5)
    assert sorted(zip(i, j, map(tuple, n))) == sorted(zip(ai, aj, map(tuple, aS)))
    pos = (frac % 1.0) @ lattice
    assert np.allclose(vec, pos[j] + n @ lattice - pos[i])


def test_canonical_mask_picks_one_of_each_bond_direction():
    lattice = 2.0 * np.eye(3)
    frac = np.array([[0, 0, 0], [0.5, 0.5, 0.5]])
    i, j, n, _ = neighbor_list(frac, lattice, 3.0)
    keys = set(zip(i, j, map(tuple, n)))
    assert all((b, a, tuple(-np.array(m))) in keys for a, b, m in keys)
    c = canonical_mask(i, j, n)
    assert c.sum() * 2 == len(i)
    chosen = {(a, b, m) for a, b, m, ok in zip(i, j, map(tuple, n), c) if ok}
    for a, b, m in chosen:
        assert (b, a, tuple(-np.array(m))) not in chosen


def test_process_row_converts_units_and_keeps_every_band():
    a = 3.0
    # 3 bands at 2 k-points, Rydberg; E_F = 0.5 Ry
    eig = np.array([[-1.0, 0.45, 0.6], [-0.9, 0.5, 0.65]])
    row = {
        "id": "abc",
        "lattice": (a * np.eye(3)).tolist(),
        "xml reciprocal lattice": np.eye(3).tolist(),  # 2 pi / alat units, alat = a
        "xml k points": [[0, 0, 0], [0.25, 0, 0]],
        "xml k point weights": [1.0, 3.0],
        "xml eigenvalues": eig.tolist(),
        "xml fermi energy": 0.5,
        # two filled bands at every k: 4 electrons
        "xml occupations": [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        "atomic numbers": [11],
        "atom fractional coordinates": [[0, 0, 0]],
    }
    rec = process_row(row, e_hi=4.0)
    # band 0 is ~-20 eV, far below any fitting window: kept all the same
    assert rec["nb"] == 3
    got = np.array(rec["eig"]).reshape(2, 3)
    assert np.allclose(got, (eig - 0.5) * RYDBERG_EV, atol=1e-4)
    assert np.allclose(np.array(rec["kfrac"]).reshape(2, 3), [[0, 0, 0], [0.25, 0, 0]])
    assert np.allclose(rec["kw"], [0.25, 0.75])
    # top band minimum is 0.1 Ry = 1.36 eV above E_F, so window is cut below that
    assert np.isclose(rec["e_max"], 0.1 * RYDBERG_EV - 0.25, atol=1e-6)
    assert rec["n_electrons"] == 4  # 2 filled bands, spin-degenerate
    row["xml occupations"] = [[1.0, 0.5, 0.0], [1.0, 1.0, 0.0]]  # 2*(1.5/4 + 2*3/4) = 3.75
    assert process_row(row, e_hi=4.0)["n_electrons"] == -1


def _random_sizes(n=2000, seed=0):
    from gpuq.batching import StructureSizes

    rng = np.random.default_rng(seed)
    n_atoms = rng.integers(1, 60, size=n)
    n_orb = n_atoms * rng.integers(1, 10, size=n)
    n_bonds = n_atoms * rng.uniform(10, 40, size=n)
    n_pairs = n_bonds * (n_orb / n_atoms) ** 2
    n_k = rng.integers(1, 300, size=n)
    return StructureSizes(n_orb, n_k, n_pairs, n_atoms, n_bonds, rng.integers(5, 100, size=n))


def test_size_bucket_sampler_covers_everything_once_within_the_limit():
    from gpuq.batching import SizeBucketBatchSampler, StructureCap

    sz = _random_sizes()
    s = SizeBucketBatchSampler(sz, StructureCap(32))
    for _ in range(2):  # two epochs, differently shuffled
        batches = list(s)
        flat = np.concatenate(batches)
        assert sorted(flat) == list(range(len(sz)))
        assert all(len(b) <= 32 for b in batches)
        assert np.mean([len(b) for b in batches]) > 25  # mostly full, given pools and segments
    assert abs(len(batches) - len(s)) <= 0.05 * len(s)


def test_sampler_pools_and_segments_dont_cap_batch_size():
    from gpuq.batching import SizeBucketBatchSampler, StructureCap

    # they follow the running mean batch size, so batches grow geometrically to the limit
    s = SizeBucketBatchSampler(_random_sizes(20000), StructureCap(1000), mean_batch=4.0)
    assert max(len(b) for b in s) == 1000


def test_batch_features_use_sums_and_padded_maxima():
    from gpuq.batching import FEATURES, StructureSizes, batch_features

    sz = StructureSizes(
        n_orb=[4, 9], n_k=[10, 3], n_pairs=[50, 200], n_atoms=[1, 2], n_bonds=[5, 8], n_bands=[6, 20]
    )
    f = dict(zip(FEATURES, batch_features(sz, [0, 1])))
    assert f == {
        "structures": 2,
        "atoms": 3,
        "bonds": 13,
        "bloch": 10 * 250,
        "assembly": 2 * 10 * 81,
        "bands": 2 * 10 * 20,
        **{f: 0 for f in FEATURES if f.startswith("eigh")},
        "eigh_n1_le16": 13 * 9,  # N = 9 is in the first band
        "eigh_n2_le16": 13 * 81,
        "eigh_n3_le16": 13 * 729,
    }
    sz.n_orb[1] = 32
    f = dict(zip(FEATURES, batch_features(sz, [0, 1])))
    assert f["eigh_n2_le32"] == 13 * 32**2 and f["eigh_n2_le16"] == f["eigh_n2_le64"] == 0


def test_sampler_follows_predictor_changes_from_the_next_batch():
    from gpuq.batching import SizeBucketBatchSampler, StructureCap

    cap = StructureCap(1000)
    it = iter(SizeBucketBatchSampler(_random_sizes(), cap))
    assert len(next(it)) > 1
    cap.limit = 1  # from now on every structure gets a batch of its own
    assert all(len(b) == 1 for b in it)


def test_band_dataset_can_exclude_elements(tmp_path):
    import polars as pl

    from gpuq.data import F_BLOCK, BandDataset

    def rec(id_, z):
        return {
            "id": id_,
            "split": "train",
            "z": z,
            "frac": [0.0, 0.0, 0.0] * len(z),
            "lattice": [3.0, 0, 0, 0, 3.0, 0, 0, 0, 3.0],
            "kfrac": [0.0, 0.0, 0.0],
            "kw": [1.0],
            "nb": 1,
            "eig": [0.0],
            "e_max": 4.0,
        }

    path = tmp_path / "d.parquet"
    pl.DataFrame(
        [rec("a", [1, 8]), rec("b", [71, 8]), rec("c", [92]), rec("d", [26])]
    ).write_parquet(path)
    assert sorted(BandDataset(str(path)).ids) == ["a", "b", "c", "d"]
    assert sorted(BandDataset(str(path), exclude_z=F_BLOCK).ids) == ["a", "d"]
    assert 57 in F_BLOCK and 71 in F_BLOCK and 89 in F_BLOCK and 56 not in F_BLOCK


def test_band_dataset_subsamples_large_k_meshes(tmp_path):
    import polars as pl

    from gpuq.data import BandDataset

    nk = 50
    rec = {
        "id": "a",
        "split": "train",
        "z": [1],
        "frac": [0.0, 0.0, 0.0],
        "lattice": [2.0, 0, 0, 0, 2.0, 0, 0, 0, 2.0],
        "kfrac": np.repeat(np.arange(nk, dtype=float), 3).tolist(),
        "kw": np.full(nk, 1.0 / nk).tolist(),
        "nb": 2,
        "eig": np.repeat(np.arange(nk, dtype=float), 2).tolist(),
        "e_max": 4.0,
    }
    path = tmp_path / "d.parquet"
    pl.DataFrame([rec]).write_parquet(path)

    full = BandDataset(str(path))[0]
    assert len(full["kw"]) == nk

    ds = BandDataset(str(path), max_k=8)
    s = ds[0]
    assert len(s["kw"]) == 8 and np.isclose(s["kw"].sum(), 1.0)
    k_index = s["kfrac"][:, 0].astype(int)
    assert np.allclose(s["eig"], k_index[:, None])  # k-points and their bands stay together
    assert ds.n_k_used[0] == 8

    fixed = BandDataset(str(path), max_k=8, resample_k=False)
    assert np.array_equal(fixed[0]["kfrac"], fixed[0]["kfrac"])
    # one atom in a 2 A cube (density 1/8 per A^3): bonds are the smaller of the k-based
    # estimate and what fits within max_cutoff, halved for canonical bonds
    from gpuq.data import NeighborConfig

    assert np.isclose(ds.edge_estimate(NeighborConfig(10, 1.0, 100.0))[0], 1.4 * 10 / 2)
    assert np.isclose(
        ds.edge_estimate(NeighborConfig(10, 1.0, 1.0))[0], (1 / 8) * 4 / 3 * np.pi / 2
    )
    # matrix size in the per-element basis
    from gpuq.orbitals import ElementBasis

    assert ds.orbital_counts(ElementBasis("auto")).tolist() == [1]  # one H atom: s only
    assert ds.orbital_counts(ElementBasis("spd")).tolist() == [9]


def test_adaptive_neighbors_include_degenerate_shells():
    from gpuq.data import NeighborConfig, adaptive_neighbor_list

    # simple cubic: 6 neighbours at a, 12 at sqrt(2) a, 8 at sqrt(3) a
    a = 2.0
    cfg = NeighborConfig(n_neighbors=7, margin=1.001, max_cutoff=10.0)
    i, j, n, vec, r_ij = adaptive_neighbor_list(np.zeros((1, 3)), a * np.eye(3), cfg)
    # the 7th neighbour is in the 12-fold shell: the whole shell comes too
    assert len(i) == 18
    assert np.allclose(r_ij, 1.001 * np.sqrt(2) * a)


def test_adaptive_neighbors_are_symmetric_and_at_least_k():
    from gpuq.data import NeighborConfig, adaptive_neighbor_list

    rng = np.random.default_rng(5)
    lattice = np.diag([4.0, 5.0, 9.0])
    frac = rng.uniform(size=(6, 3))
    cfg = NeighborConfig(n_neighbors=10, margin=1.2, max_cutoff=10.0)
    i, j, n, vec, r_ij = adaptive_neighbor_list(frac, lattice, cfg)
    assert (np.bincount(i, minlength=6) >= 10).all()
    fwd = {(a, b, tuple(m)): r for a, b, m, r in zip(i, j, n, r_ij)}
    for (a, b, m), r in fwd.items():
        assert fwd[(b, a, tuple(-np.array(m)))] == r  # reverse bond exists, same range
    assert (np.linalg.norm(vec, axis=1) < r_ij).all()


def test_adaptive_neighbors_respect_the_global_cutoff():
    from gpuq.data import NeighborConfig, adaptive_neighbor_list

    # far more neighbours requested than exist within 3 A: capped by max_cutoff
    cfg = NeighborConfig(n_neighbors=1000, margin=1.2, max_cutoff=3.0)
    i, j, n, vec, r_ij = adaptive_neighbor_list(np.zeros((1, 3)), 2.0 * np.eye(3), cfg)
    assert len(i) > 0
    assert (np.linalg.norm(vec, axis=1) < 3.0).all() and np.allclose(r_ij, 3.0)


def _true_peak(f, w, c=2e9):
    return c + f @ w


def test_memory_predictor_learns_a_linear_peak_model():
    from gpuq.batching import FEATURES, MemoryPredictor, batch_features

    sz = _random_sizes()
    rng = np.random.default_rng(1)
    w = np.zeros(len(FEATURES))
    w[FEATURES.index("assembly")] = 16.0
    w[FEATURES.index("eigh_n2_le32")] = 150.0
    w[FEATURES.index("eigh_n1_le64")] = 2e4
    w[FEATURES.index("atoms")] = 5e4
    batches = [rng.choice(len(sz), size=rng.integers(1, 40), replace=False) for _ in range(300)]
    p = MemoryPredictor(limit=1e10)
    for b in batches[:100]:
        f = batch_features(sz, b)
        p.observe(f, _true_peak(f, w) * rng.uniform(0.99, 1.01))  # 1% measurement noise
    for b in batches[100:]:  # held out
        f = batch_features(sz, b)
        assert abs(p.predict(f) / _true_peak(f, w) - 1) < 0.03
    assert (p.coef >= 0).all()


def test_memory_predictor_forgets_old_observations():
    from gpuq.batching import FEATURES, MemoryPredictor, batch_features

    sz = _random_sizes()
    rng = np.random.default_rng(2)
    w = np.zeros(len(FEATURES))
    w[FEATURES.index("assembly")] = 16.0
    p = MemoryPredictor(limit=1e10, window=50)
    for scale in (1.0, 3.0):  # e.g. the model grew: everything per batch costs 3x
        for _ in range(50):
            f = batch_features(sz, rng.choice(len(sz), size=10, replace=False))
            p.observe(f, _true_peak(f, scale * w))
    f = batch_features(sz, rng.choice(len(sz), size=10, replace=False))
    assert abs(p.predict(f) / _true_peak(f, 3 * w) - 1) < 0.01


def test_memory_budget_starts_with_single_structures_and_never_extrapolates():
    from gpuq.batching import MemoryBudget, batch_features

    sz = _random_sizes()
    budget = MemoryBudget(cap=1e10)
    f1 = batch_features(sz, [0])
    assert budget.predict(f1) == float("inf")  # nothing measured: only single structures
    budget.observe(f1, 3e8)
    assert np.isfinite(budget.predict(f1))
    # one measurement fits anything (e.g. all of it in the constant), yet a batch far beyond it
    # is refused rather than predicted cheap
    assert budget.predict(batch_features(sz, range(50))) == float("inf")


def test_memory_budget_fills_close_to_the_cap_in_closed_loop():
    from gpuq.batching import FEATURES, MemoryBudget, SizeBucketBatchSampler, batch_features

    sz = _random_sizes(5000)
    rng = np.random.default_rng(3)
    w = np.zeros(len(FEATURES))
    w[FEATURES.index("assembly")] = 16.0
    w[FEATURES.index("bloch")] = 40.0
    w[FEATURES.index("bonds")] = 8e4
    w[FEATURES.index("eigh_n2_le32")] = 150.0
    w[FEATURES.index("eigh_n1_le64")] = w[FEATURES.index("eigh_n1_le128")] = 2e4
    w[FEATURES.index("eigh_n1_gt128")] = 2e4
    cap = 8e9
    budget = MemoryBudget(cap)
    s = SizeBucketBatchSampler(sz, budget)
    fills = []
    for _ in range(3):
        for b in s:
            f = batch_features(sz, b)
            peak = _true_peak(f, w, c=3e8) * rng.uniform(0.97, 1.03)
            if peak > cap:
                budget.observe_oom(f)
            else:
                budget.observe(f, peak)
            fills.append(peak / cap)
    late = np.array(fills[len(fills) // 2 :])
    assert budget.n_oom <= 2  # only while learning, if at all
    assert (late <= 1).all()
    # batches end within each segment and some structures are large on their own, so not every
    # batch can be full; the bulk should be close to the usable 90%
    assert np.median(late) > 0.75


def test_memory_budget_uses_its_prior_until_it_has_measured_anything():
    from gpuq.batching import MemoryBudget, batch_features

    sz = _random_sizes()
    train = MemoryBudget(cap=1e10)
    for b in ([0], [1], [0, 1]):
        train.observe(batch_features(sz, b), 3e8 * len(b))
    val = MemoryBudget(cap=1e10, prior=train)
    f = batch_features(sz, [0, 1])
    assert val.predict(f) == train.predict(f)
    val.observe(f, 1e8)
    assert val.predict(f) < train.predict(f)
