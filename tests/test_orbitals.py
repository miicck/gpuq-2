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
    assert torch.allclose(
        D1 @ D1.transpose(1, 2), torch.eye(basis.n_orb, dtype=torch.float64)[None], atol=1e-12
    )
    assert torch.allclose(D1 @ D2, D12, atol=1e-12)


def test_bond_rotations_handle_all_directions():
    d = torch.tensor([[0, 0, 1.0], [0, 0, -1.0], [1.0, 0, 0], [-1.0, 0, 0], [0.6, 0.0, 0.8]])
    R = bond_rotations(d)
    assert torch.allclose(R[:, :, 2], d)
    assert torch.allclose(torch.linalg.det(R), torch.ones(len(d)))


def test_element_basis_auto_and_overrides():
    from gpuq.orbitals import ElementBasis

    auto = ElementBasis("auto")
    assert (auto.shells_for(1), auto.shells_for(6), auto.shells_for(26)) == ("s", "sp", "spd")
    assert auto.padded.shells == "spd"
    m = auto.orbital_mask(100)
    assert m[1].tolist() == [True] + [False] * 8  # H: s only
    assert m[6].tolist() == [True] * 4 + [False] * 5  # C: s, p
    assert m[26].all()  # Fe: s, p, d

    custom = ElementBasis("sp,H:s,Fe:ssd")
    assert custom.padded.shells == "sspd"  # max multiplicity of each l
    assert custom.shells_for(8) == "sp"
    mc = custom.orbital_mask(100)
    # padded shells s,s,p,d -> orbitals [s0, s1, px, py, pz, 5 x d]
    assert mc[8].tolist() == [True, False, True, True, True] + [False] * 5
    assert mc[26].tolist() == [True, True, False, False, False] + [True] * 5
    assert ElementBasis("spd").orbital_mask(10).all()

    with pytest.raises(ValueError):
        ElementBasis("auto,Xx:sp").padded


def test_valence_electrons_follow_the_basis():
    from ase.data import atomic_numbers as Z
    from gpuq.orbitals import ElementBasis

    auto = ElementBasis("auto")
    want = {"H": 1, "O": 6, "Mg": 2, "Si": 4, "K": 1, "Fe": 8, "Zn": 12, "Rh": 9, "Ga": 3,
            "Pb": 4, "Ba": 2, "La": 3, "Hf": 4, "Hg": 12, "Th": 4}
    for sym, n in want.items():
        assert auto.valence_electrons(Z[sym]) == n, sym
    # the full d10 of p-block elements counts once the basis has a d shell for it
    assert ElementBasis("spd").valence_electrons(Z["Ga"]) == 13
    assert ElementBasis("sp").valence_electrons(Z["Zn"]) == 2
    # ambiguous or impossible: f-block, Lu, transition metals without d, more than the shells hold
    for sym, shells in [("Ce", "spd"), ("Gd", "spd"), ("Lu", "spd"), ("U", "spd"), ("Fe", "sp"), ("C", "s")]:
        assert ElementBasis(shells).valence_electrons(Z[sym]) is None, sym
    table = auto.valence_table(100)
    assert table[Z["Rh"]] == 9 and table[Z["Gd"]] == -1 and table[0] == -1


def test_mg2rhh6_semicore_is_eleven_bands():
    # Mg2RhH6 (DFT: 41 electrons with Mg 2s2p and Rh 4p semicore): 22 semicore electrons
    from ase.data import atomic_numbers as Z
    from gpuq.orbitals import ElementBasis

    table = ElementBasis("auto").valence_table(100)
    n_tb = int(table[[Z["Mg"]] * 2 + [Z["Rh"]] + [Z["H"]] * 6].sum())
    assert n_tb == 19 and (41 - n_tb) // 2 == 11


def test_element_basis_lists_unsupported_elements():
    from ase.data import atomic_numbers as Z

    from gpuq.orbitals import ElementBasis

    # auto: the f-block bar La, Ac and Th (no f electrons in their valence)
    want = {*range(Z["Ce"], Z["Lu"] + 1), *range(Z["Pa"], 101)}
    assert ElementBasis("auto").unsupported(100) == want
    # transition metals without a d shell cannot be described either
    assert Z["Fe"] in ElementBasis("sp").unsupported(100)
    assert Z["Fe"] not in ElementBasis("auto").unsupported(100)
