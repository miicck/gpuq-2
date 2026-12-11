import numpy as np
from ase.neighborlist import neighbor_list as ase_neighbor_list

from gpuq.data import HARTREE_EV, canonical_mask, neighbor_list, process_row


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


def test_process_row_converts_units_and_windows_bands():
    a = 3.0
    # 3 bands at 2 k-points, Hartree; E_F = 0.5 Ha
    eig = np.array([[-1.0, 0.45, 0.6], [-0.9, 0.5, 0.65]])
    row = {
        "id": "abc",
        "lattice": (a * np.eye(3)).tolist(),
        "xml reciprocal lattice": np.eye(3).tolist(),  # 2 pi / alat units, alat = a
        "xml k points": [[0, 0, 0], [0.25, 0, 0]],
        "xml k point weights": [1.0, 3.0],
        "xml eigenvalues": eig.tolist(),
        "xml fermi energy": 0.5,
        "atomic numbers": [11],
        "atom fractional coordinates": [[0, 0, 0]],
    }
    rec = process_row(row, e_lo=-8.0, e_hi=4.0)
    # band 0 is ~-40 eV: dropped; bands 1,2 kept
    assert rec["nb"] == 2
    got = np.array(rec["eig"]).reshape(2, 2)
    assert np.allclose(got, (eig[:, 1:] - 0.5) * HARTREE_EV, atol=1e-4)
    assert np.allclose(np.array(rec["kfrac"]).reshape(2, 3), [[0, 0, 0], [0.25, 0, 0]])
    assert np.allclose(rec["kw"], [0.25, 0.75])
    # top band minimum is 0.1 Ha = 2.72 eV above E_F, so window is cut below that
    assert np.isclose(rec["e_max"], 0.1 * HARTREE_EV - 0.25, atol=1e-6)


def test_size_bucket_sampler_covers_everything_once_under_the_cost_cap():
    from gpuq.data import SizeBucketBatchSampler

    rng = np.random.default_rng(0)
    n_atoms = rng.integers(1, 40, size=2000)
    n_k = rng.integers(1, 300, size=2000)
    s = SizeBucketBatchSampler(n_atoms, n_k, max_cost=2e5, max_batch=32)
    for _ in range(2):  # two epochs, differently shuffled
        batches = list(s)
        flat = np.concatenate(batches)
        assert sorted(flat) == list(range(2000))
        for b in batches:
            assert len(b) <= 32
            if len(b) > 1:
                assert s.cost(len(b), n_k[b].max(), n_atoms[b].max()) <= 2e5
    assert abs(len(batches) - len(s)) <= 0.05 * len(s)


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
