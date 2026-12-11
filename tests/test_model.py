import numpy as np
import pytest
import torch

from gpuq.data import collate
from gpuq.model import ModelConfig, TightBindingModel
from tests.helpers import bands, random_rotation, sample


def make_model(basis):
    torch.manual_seed(0)
    m = TightBindingModel(ModelConfig(basis=basis, cutoff=4.0, hidden=32, n_layers=2)).double()
    # make sure the hoppings are not tiny, so symmetry errors would show
    for p in m.bond_head.parameters():
        p.data *= 3.0
    return m


@pytest.fixture(scope="module", params=["spd", "auto"])
def model(request):
    return make_model(request.param)


def double(batch):
    return {
        k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in batch.items()
    }


def test_bands_invariant_under_crystal_rotation(model):
    rng = np.random.default_rng(0)
    lattice = np.array([[3.1, 0.2, 0.0], [0.3, 2.9, 0.1], [0.0, 0.4, 3.3]])
    frac = rng.uniform(size=(3, 3))
    z, k = [6, 8, 26], rng.uniform(-0.5, 0.5, size=(4, 3))
    e0 = bands(model, sample(frac, lattice, z, k), 4.0)
    Q = random_rotation(3)
    e1 = bands(model, sample(frac, lattice @ Q.T, z, k), 4.0)
    assert torch.allclose(e0, e1, atol=1e-8)


def test_symmetry_equivalent_k_points_are_degenerate(model):
    # CsCl-type cubic structure: full Oh point group
    lattice = 3.0 * np.eye(3)
    frac = [[0, 0, 0], [0.5, 0.5, 0.5]]
    k = np.array([[0.1, 0.2, 0.3], [0.3, 0.1, 0.2], [-0.2, 0.1, -0.3], [0.2, -0.3, 0.1]])
    e = bands(model, sample(frac, lattice, [55, 17], k), 4.0)
    assert e.std(dim=0).max() < 1e-8
    # and a generic point is not degenerate with them (the test is not vacuous)
    e2 = bands(model, sample(frac, lattice, [55, 17], [[0.1, 0.2, 0.25]]), 4.0)
    assert (e2[0] - e[0]).abs().max() > 1e-4


def test_hamiltonian_is_hermitian(model):
    b = collate(
        [
            sample(
                np.random.default_rng(1).uniform(size=(2, 3)),
                3 * np.eye(3),
                [1, 3],
                [[0.1, 0.2, 0.3]],
            )
        ],
        4.0,
    )
    b = {
        k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.items()
    }
    H = model.hamiltonian(b, model.tb_parameters(b))
    assert torch.allclose(H, H.conj().transpose(-1, -2))


def test_hydrogen_gets_one_band_per_atom():
    m = make_model("auto")
    e = bands(
        m,
        sample(
            np.random.default_rng(2).uniform(size=(3, 3)),
            2.5 * np.eye(3),
            [1] * 3,
            [[0.1, 0.0, 0.2]],
        ),
        4.0,
    )
    assert e.shape[-1] == 3


def test_compact_hamiltonian_is_the_real_orbital_submatrix():
    m = make_model("auto")
    smp = sample(
        np.random.default_rng(3).uniform(size=(3, 3)),
        3 * np.eye(3),
        [1, 6, 26],
        [[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]],
    )
    b = double(collate([smp], 4.0))
    with torch.no_grad():
        tb = m.tb_parameters(b)
        Hp, Hc = m.padded_hamiltonian(b, tb), m.hamiltonian(b, tb)
    # H: s (orbital 0); C: s,p (9..12); Fe: all 9 (18..26)
    keep = [0] + list(range(9, 13)) + list(range(18, 27))
    assert Hc.shape[-1] == len(keep)
    assert torch.equal(Hc, Hp[:, :, keep][:, :, :, keep])


def test_bands_do_not_depend_on_batch_partners():
    m = make_model("auto")
    rng = np.random.default_rng(4)
    a = sample(rng.uniform(size=(2, 3)), 3 * np.eye(3), [1, 8], [[0.1, 0.2, 0.3]])
    b = sample(
        rng.uniform(size=(3, 3)), 3.5 * np.eye(3), [26, 26, 6], [[0.0, 0.1, 0.2], [0.3, 0.3, 0.3]]
    )
    with torch.no_grad():
        both = m(double(collate([a, b], 4.0)))
    ea, eb = bands(m, a, 4.0), bands(m, b, 4.0)
    assert torch.allclose(both[0, :1, : ea.shape[-1]], ea, atol=1e-8)
    assert torch.allclose(both[1, :, : eb.shape[-1]], eb, atol=1e-8)
    assert (both[0, :1, ea.shape[-1] :] > 50).all()  # padding sits far above any window
