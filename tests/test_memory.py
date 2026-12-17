import warnings

import numpy as np
import pytest
import torch

from gpuq.data import collate, slice_batch
from gpuq.memory import MemoryModel, chunk_features, plan_chunks, structure_stats
from gpuq.model import ModelConfig, TightBindingModel
from tests.helpers import sample


def random_samples(n, seed=0):
    """Small structures of varied size, k-mesh and DFT band count."""
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n):
        nat, nk, nb = rng.integers(1, 4), rng.integers(1, 5), rng.integers(1, 6)
        smp = sample(
            rng.uniform(size=(nat, 3)),
            rng.uniform(2.5, 3.5) * np.eye(3),
            rng.choice([1, 6, 8, 26], size=nat),
            rng.uniform(-0.5, 0.5, size=(nk, 3)),
        )
        smp["eig"] = np.sort(rng.uniform(-5, 3, size=(nk, nb)), -1).astype(np.float32)
        smp["id"] = f"s{s}"
        smp["n_electrons"] = int(rng.integers(-1, 6))
        out.append(smp)
    return out


@pytest.fixture(scope="module")
def model():
    cfg = ModelConfig(basis="auto", n_neighbors=8, hidden=16, n_layers=2)
    return TightBindingModel(cfg)


def test_slice_batch_matches_collating_the_subset(model):
    smps = random_samples(6)
    full = collate(smps, model.cfg.neighbors)
    idx = [1, 3, 4]
    got = slice_batch(full, idx)
    ref = collate([smps[i] for i in idx], model.cfg.neighbors)
    assert got.keys() == ref.keys()
    for k in ref:
        if torch.is_tensor(ref[k]):
            assert got[k].shape == ref[k].shape, k
            assert torch.equal(got[k], ref[k]), k
        else:
            assert got[k] == ref[k], k


def test_structure_stats_count_orbitals_bonds_and_pairs(model):
    smps = random_samples(5, seed=1)
    b = collate(smps, model.cfg.neighbors)
    st = structure_stats(b, model.orbital_mask.sum(-1))
    lay = model.layout(b)
    assert np.array_equal(st["n_orb"], lay["n_orb"].numpy())
    assert np.array_equal(st["n_bands"], [s["eig"].shape[1] for s in smps])
    assert st["edges"].sum() == len(b["edge_i"])
    assert st["bonds"].sum() == int(b["edge_canonical"].sum())
    c = b["edge_canonical"]
    m = lay["mask"]
    n_pairs = (m[b["edge_i"][c]].unsqueeze(-1) & m[b["edge_j"][c]].unsqueeze(-2)).sum()
    assert st["pairs"].sum() == int(n_pairs)


def random_stats(rng, S=40):
    return {
        "n_atoms": rng.integers(1, 30, S),
        "n_k": rng.integers(1, 128, S),
        "n_orb": rng.integers(4, 200, S),
        "n_bands": rng.integers(4, 100, S),
        "edges": rng.integers(10, 2000, S),
        "bonds": rng.integers(5, 1000, S),
        "pairs": rng.integers(50, 50000, S),
    }


def synthetic_chunks(rng, n, coef):
    X = []
    for _ in range(n):
        st = random_stats(rng)
        idx = rng.choice(40, size=rng.integers(1, 40), replace=False)
        X.append(chunk_features(st, idx, 320, 7))
    X = np.array(X)
    return X, X @ coef


def test_memory_model_recovers_non_negative_coefficients():
    rng = np.random.default_rng(0)
    coef = np.array([5e8, 16, 16, 150, 0, 0, 2e4, 0, 4, 4, 8, 0, 4, 0], dtype=np.float64)
    X, y = synthetic_chunks(rng, 300, coef)
    mm = MemoryModel(refit_every=1000)
    for f, p in zip(X, y):
        mm.add(f, p, refit=False)
    mm.fit()
    assert (mm.coef >= 0).all()
    Xt, yt = synthetic_chunks(rng, 100, coef)
    pred = np.array([mm.predict(f) for f in Xt])
    assert np.abs(pred / yt - 1).max() < 1e-3


def test_drift_guard_widens_the_margin_when_peaks_exceed_predictions():
    rng = np.random.default_rng(1)
    coef = np.array([5e8, 16, 16, 150, 0, 0, 2e4, 0, 4, 4, 8, 0, 4, 0], dtype=np.float64)
    X, y = synthetic_chunks(rng, 100, coef)
    mm = MemoryModel(margin=0.9, refit_every=10)
    for f, p in zip(X[:50], y[:50]):
        mm.add(f, p)
    assert mm.margin == pytest.approx(0.9)
    with pytest.warns(UserWarning, match="underestimates"):
        for f, p in zip(X[50:], y[50:]):
            mm.add(f, 1.5 * p, refit=False)  # a change the fitted terms do not follow
    assert mm.margin == pytest.approx(0.9 / 1.5, rel=1e-3)


def test_plan_chunks_fit_the_budget_and_cover_every_structure_once():
    rng = np.random.default_rng(2)
    coef = np.array([1e8, 16, 16, 150, 0, 0, 2e4, 0, 4, 4, 8, 0, 4, 0], dtype=np.float64)
    mm = MemoryModel(margin=0.9)
    mm.coef = coef
    st = random_stats(rng)
    budget = 2e9
    chunks = plan_chunks(st, 320, 7, mm, budget)
    assert sorted(np.concatenate(chunks).tolist()) == list(range(40))
    assert len(chunks) > 1
    for c in chunks:
        pred = mm.predict(chunk_features(st, c, 320, 7))
        assert len(c) == 1 or pred <= 0.9 * budget
    # one structure too large for the budget runs alone
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tiny = plan_chunks(st, 320, 7, mm, 1.0)
    assert all(len(c) == 1 for c in tiny) and len(tiny) == 40


def test_without_a_model_or_budget_the_batch_is_one_chunk():
    st = random_stats(np.random.default_rng(3), S=7)
    assert [c.tolist() for c in plan_chunks(st, 320, 7, None, 1e9)] == [list(range(7))]
    assert [c.tolist() for c in plan_chunks(st, 320, 7, MemoryModel(), None)] == [list(range(7))]


@pytest.mark.parametrize("loss", ["band", "w1"])
def test_accumulated_chunk_gradients_equal_the_full_batch_gradient(loss):
    from gpuq.loss import BandMatchedLoss, WindowedBandLoss
    from gpuq.train import train_step

    torch.manual_seed(0)
    # a high overlap floor, so the overlap penalty is active and its weighting is tested too
    cfg = ModelConfig(basis="auto", n_neighbors=8, hidden=16, n_layers=2, overlap_floor=0.6)
    m = TightBindingModel(cfg).double()
    loss_fn = BandMatchedLoss() if loss == "band" else WindowedBandLoss()
    b = collate(random_samples(6, seed=5), cfg.neighbors)
    b = {
        k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.items()
    }

    def grads(chunks, penalty=10.0):
        out = train_step(m, loss_fn, b, chunks, "cpu", overlap_penalty=penalty)
        return out, [p.grad.clone() for p in m.parameters() if p.grad is not None]

    full, g_full = grads([np.arange(6)])
    part, g_part = grads([np.array([0, 2]), np.array([1, 3, 4]), np.array([5])])
    assert full["loss"] > grads([np.arange(6)], penalty=0.0)[0]["loss"] + 1e-3  # penalty active
    assert full["shifted"] == part["shifted"]
    assert torch.allclose(full["loss"], part["loss"], rtol=1e-10)
    assert len(g_full) == len(g_part)
    for a, c in zip(g_full, g_part):
        assert torch.allclose(a, c, rtol=1e-8, atol=1e-12)
    order = [0, 2, 1, 3, 4, 5]
    for k in ("w1", "w1_fermi"):
        assert torch.allclose(full[k][order], part[k], rtol=1e-6)
