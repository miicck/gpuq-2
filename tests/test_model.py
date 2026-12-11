import numpy as np
import pytest
import torch

from gpuq.data import collate
from gpuq.model import ModelConfig, TightBindingModel
from tests.helpers import bands, random_rotation, sample


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = TightBindingModel(ModelConfig(basis="spd", cutoff=4.0, hidden=32, n_layers=2)).double()
    # make sure the hoppings are not tiny, so symmetry errors would show
    for p in m.bond_head.parameters():
        p.data *= 3.0
    return m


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
