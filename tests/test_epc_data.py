import numpy as np
import polars as pl
import pytest
import torch

from gpuq.epc import RY_EV, lambda_estimate
from gpuq.epc_compare import epc_record
from gpuq.epc_data import EpcDataset, epc_loss, sample_groups, usable_modes
from tests.test_epc_compare import synthetic_row
from tests.test_model import make_model


def write_epc(path, splits=("train", "val"), q_weights=True, k_grids=True):
    rows = []
    for n, split in enumerate(splits):
        rec = epc_record({**synthetic_row(n)[0], "id": f"c{n}"})
        rows.append(
            {
                "id": rec["id"],
                "split": split,
                "z": rec["z"].tolist(),
                "frac": rec["frac"].ravel().tolist(),
                "lattice": rec["lattice"].ravel().tolist(),
                "q": rec["q"].ravel().tolist(),
                **({"q_weights": rec["weights"].tolist()} if q_weights else {}),
                **({"k_grid": list(rec["k_grid"])} if k_grids else {}),
                "freqs": rec["freqs"].ravel().tolist(),
                "modes_re": rec["modes"].real.ravel().tolist(),
                "modes_im": rec["modes"].imag.ravel().tolist(),
                "lam": rec["lam"].ravel().tolist(),
                "smearings": rec["smearings"].tolist(),
            }
        )
    pl.DataFrame(rows).write_parquet(path)
    return rec


@pytest.fixture(scope="module")
def model():
    return make_model("auto", True)


def test_dataset_items(tmp_path, model):
    path = tmp_path / "epc.parquet"
    write_epc(path)
    kw = dict(basis=model.element_basis, neighbors=model.cfg.neighbors)
    ds = EpcDataset(path, "train", **kw)
    rec = epc_record({**synthetic_row(0)[0], "id": "c0"})
    assert len(ds) == 4  # every q of c0 (supercells of <= 8 atoms)
    item = ds[2]
    assert item["mesh"] == rec["k_grid"] == (2, 2, 3)  # the DFT grid
    write_epc(tmp_path / "no_grids.parquet", k_grids=False)
    with pytest.raises(ValueError, match="no DFT k grids"):
        EpcDataset(tmp_path / "no_grids.parquet", "train", **kw)
    # a calculation whose grid wasn't recorded is left out
    df = pl.read_parquet(path)
    df.with_columns(
        k_grid=pl.when(pl.col("id") == "c0").then(None).otherwise(pl.col("k_grid"))
    ).write_parquet(tmp_path / "one_missing.parquet")
    assert len(EpcDataset(tmp_path / "one_missing.parquet", "train", **kw)) == 0
    assert len(EpcDataset(tmp_path / "one_missing.parquet", "val", **kw)) == 4
    s = 3  # 0.02 Ry
    np.testing.assert_allclose(item["sigma"], 0.02 * RY_EV)
    np.testing.assert_allclose(item["q"], rec["q"][2])
    np.testing.assert_allclose(item["lam_dft"], rec["lam"][2, s], rtol=1e-6)
    assert item["n_electrons"] == 4 + 3  # Si, B
    assert len(item["groups"]) == len(item["a"]) == 6
    # large supercells and smearings that aren't stored are left out
    assert len(EpcDataset(path, "train", max_sc_atoms=4, **kw)) == 3  # 1 or 2 cells: 2 or 4 atoms
    assert len(EpcDataset(path, "train", smearing_ev=0.1, **kw)) == 0
    assert len(EpcDataset(path, "val", **kw)) == 4
    # groups of modes with unusable DFT lambdas are left out, and items left with none
    assert len(EpcDataset(path, "train", max_dft_lambda=-1.0, **kw)) == 0
    cap = float(np.median(item["lam_dft"]))
    cut = [it for it in EpcDataset(path, "train", max_dft_lambda=cap, **kw)]
    cut = next(it for it in cut if np.allclose(it["q"], rec["q"][2]))
    assert 0 < len(cut["lam_dft"]) < 6 and (cut["lam_dft"] <= cap).all()
    assert len(cut["a"]) == len(cut["w"]) == len(cut["groups"]) == cut["kept"].sum()
    np.testing.assert_allclose(cut["lam_dft"], rec["lam"][2, s][cut["kept"]], rtol=1e-6)

    # drawn by q's Brillouin-zone weight, or uniformly without (or with no weights stored)
    np.testing.assert_allclose(ds.weights, rec["weights"])
    for loader, expect in [
        (ds.loader(workers=0), rec["weights"]),
        (ds.loader(workers=0, q_weighted=False), [0.25] * 4),
    ]:
        it = iter(loader)
        qs = [tuple(next(it)["q"]) for _ in range(400)]
        freq = [sum(np.allclose(x, q) for x in qs) / len(qs) for q in rec["q"]]
        np.testing.assert_allclose(freq, expect, atol=0.08)
    write_epc(tmp_path / "unweighted.parquet", q_weights=False)
    assert EpcDataset(tmp_path / "unweighted.parquet", "train", **kw).weights == [0.25] * 4

    dl = ds.loader(workers=0, seed=1)
    out = lambda_estimate(model.float(), next(iter(dl)), max_k=4)
    model.double()
    assert out["lambda"].shape == (6,) and torch.isfinite(out["lambda"]).all()


PLAIN_HUBER = dict(robust="huber", scale=1.0, total_weight=0.0, unphysical_weight=0.0)


def test_epc_loss_compares_degenerate_groups():
    tb = torch.tensor([0.1, 0.3, 0.2], dtype=torch.float64, requires_grad=True)
    groups = np.array([0, 0, 1])
    # the degenerate pair's split doesn't matter, only its sum
    assert float(epc_loss(tb.detach(), [0.25, 0.15, 0.2], groups)) < 1e-12
    loss = epc_loss(tb, [0.2, 0.0, 0.1], groups, **PLAIN_HUBER)
    expect = 0.5 * np.mean(np.log([0.41 / 0.21, 0.21 / 0.11]) ** 2)  # Huber: quadratic below 1
    np.testing.assert_allclose(loss.item(), expect)
    loss.backward()
    assert tb.grad[0] == tb.grad[1] > 0


CAUCHY = dict(robust="cauchy", scale=0.5)


def test_epc_loss_cauchy_total_and_unphysical():
    tb = torch.tensor([0.1, 0.3, 0.2], dtype=torch.float64)
    groups, dft = np.array([0, 0, 1]), [0.2, 0.0, 0.1]
    r = np.log([0.41 / 0.21, 0.21 / 0.11])
    rt = np.log(0.61 / 0.31)
    cauchy = lambda x: 0.125 * np.log1p((x / 0.5) ** 2)  # noqa: E731
    np.testing.assert_allclose(
        float(epc_loss(tb, dft, groups, **CAUCHY, total_weight=0.0)), np.mean(cauchy(r))
    )
    np.testing.assert_allclose(
        float(epc_loss(tb, dft, groups, **CAUCHY, total_weight=2.0)),
        np.mean(cauchy(r)) + 2 * cauchy(rt),
    )
    # the Cauchy loss's gradient falls off for large errors, Huber's doesn't
    far = torch.tensor([100.0], dtype=torch.float64, requires_grad=True)
    near = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    for x in (far, near):
        epc_loss(x, [0.5], [0], **CAUCHY, unphysical_weight=0.0).backward()
    assert far.grad < near.grad
    # groups above max_lambda are penalised by their excess, whatever the target
    big = torch.tensor([5.0, 1.0], dtype=torch.float64)
    base = epc_loss(big, [5.0, 1.0], [0, 1], max_lambda=3.0, unphysical_weight=0.0)
    full = epc_loss(big, [5.0, 1.0], [0, 1], max_lambda=3.0, unphysical_weight=0.3)
    np.testing.assert_allclose(float(full - base), 0.3 * 2.0 / 2)


def test_usable_modes_drops_whole_degenerate_groups():
    freqs = np.array([100.0, 100.5, 200.0, 300.0, 300.2])
    lam = np.array([0.1, 12.0, 0.2, -0.1, 0.3])
    assert usable_modes(lam, freqs, 10.0).tolist() == [False, False, True, False, False]


def test_sample_groups():
    groups = np.array([0, 0, 1, 2, 2])
    rng = np.random.default_rng(0)
    modes, labels = sample_groups(groups, 0, rng)  # all
    assert modes.tolist() == [0, 1, 2, 3, 4] and labels.tolist() == [0, 0, 1, 2, 2]
    modes, labels = sample_groups(groups, 1, rng)
    assert len(set(groups[modes])) == 1 and (labels == 0).all()
