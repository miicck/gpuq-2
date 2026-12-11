import pytest
import torch

from gpuq.orbitals import Basis, bond_rotations, orbital_rotations
from tests.helpers import random_rotation


@pytest.mark.parametrize("shells", ["s", "sp", "spd", "sspd"])
def test_orbital_rotations_are_a_representation(shells):
    basis = Basis(shells)
    R1 = torch.tensor(random_rotation(1))[None]
    R2 = torch.tensor(random_rotation(2))[None]
    D1, D2, D12 = (orbital_rotations(R, basis) for R in (R1, R2, R1 @ R2))
    assert torch.allclose(D1 @ D1.transpose(1, 2), torch.eye(basis.n_orb, dtype=torch.float64)[None], atol=1e-12)
    assert torch.allclose(D1 @ D2, D12, atol=1e-12)


def test_bond_rotations_handle_all_directions():
    d = torch.tensor([[0, 0, 1.0], [0, 0, -1.0], [1.0, 0, 0], [-1.0, 0, 0], [0.6, 0.0, 0.8]])
    R = bond_rotations(d)
    assert torch.allclose(R[:, :, 2], d)
    assert torch.allclose(torch.linalg.det(R), torch.ones(len(d)))
