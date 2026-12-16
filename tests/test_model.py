import numpy as np
import pytest
import torch

from gpuq.data import collate
from gpuq.model import PAD_ENERGY, ModelConfig, TightBindingModel
from tests.helpers import bands, random_rotation, sample


def make_model(basis, overlap=False):
    torch.manual_seed(0)
    cfg = ModelConfig(basis=basis, n_neighbors=12, hidden=32, n_layers=2, overlap=overlap)
    m = TightBindingModel(cfg).double()
    # make sure the hoppings (and overlaps) are not tiny, so symmetry errors would show
    for p in m.bond_head.parameters():
        p.data *= 3.0
    if overlap:
        with torch.no_grad():
            m.overlap_head[-1].weight.mul_(20.0)
    return m


@pytest.fixture(scope="module", params=[("spd", False), ("auto", False), ("auto", True)])
def model(request):
    return make_model(*request.param)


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
    e0 = bands(model, sample(frac, lattice, z, k))
    Q = random_rotation(3)
    e1 = bands(model, sample(frac, lattice @ Q.T, z, k))
    assert torch.allclose(e0, e1, atol=1e-8)


def test_symmetry_equivalent_k_points_are_degenerate(model):
    # CsCl-type cubic structure: full Oh point group
    lattice = 3.0 * np.eye(3)
    frac = [[0, 0, 0], [0.5, 0.5, 0.5]]
    k = np.array([[0.1, 0.2, 0.3], [0.3, 0.1, 0.2], [-0.2, 0.1, -0.3], [0.2, -0.3, 0.1]])
    e = bands(model, sample(frac, lattice, [55, 17], k))
    assert e.std(dim=0).max() < 1e-8
    # and a generic point is not degenerate with them (the test is not vacuous)
    e2 = bands(model, sample(frac, lattice, [55, 17], [[0.1, 0.2, 0.25]]))
    assert (e2[0] - e[0]).abs().max() > 1e-4


def test_hamiltonian_is_hermitian(model):
    smp = sample(
        np.random.default_rng(1).uniform(size=(2, 3)), 3 * np.eye(3), [1, 3], [[0.1, 0.2, 0.3]]
    )
    b = double(collate([smp], model.cfg.neighbors))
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
    )
    assert e.shape[-1] == 3


def reference_bloch(m, b, s, blocks, diag, pad, N):
    """
    Structure s's Bloch matrices built the slow, obvious way: every atom's full per-atom block,
    one bond at a time, then reduced to the real orbitals and padded to N with `pad`.
    """
    no = m.basis.n_orb
    atoms = (b["atom_struct"] == s).nonzero().flatten()
    a0, nat = int(atoms[0]), len(atoms)
    k = b["kfrac"][s]
    M = torch.zeros(len(k), nat * no, nat * no, dtype=torch.complex128)
    canon = b["edge_canonical"].nonzero().flatten()
    for c, e in enumerate(canon.tolist()):
        if int(b["edge_struct"][e]) != s:
            continue
        i, j = int(b["edge_i"][e]) - a0, int(b["edge_j"][e]) - a0
        ph = torch.exp(2j * np.pi * (k.double() @ b["edge_n"][e].double()))
        M[:, i * no : (i + 1) * no, j * no : (j + 1) * no] += ph[:, None, None] * blocks[c]
    M = M + M.conj().transpose(-1, -2)
    M = M + torch.diag_embed(diag[atoms].reshape(-1).to(M.dtype)).unsqueeze(0)
    keep = m.orbital_mask[b["z"][atoms]].reshape(-1).nonzero().flatten()
    M = M[:, keep][:, :, keep]
    out = torch.diag_embed(torch.full((len(k), N), pad, dtype=M.dtype))
    out[:, : len(keep), : len(keep)] = M
    return out


@pytest.mark.parametrize("overlap", [False, True])
def test_bloch_matrices_match_a_bond_by_bond_reference(overlap):
    m = make_model("auto", overlap=overlap)
    rng = np.random.default_rng(3)
    smps = [
        sample(rng.uniform(size=(3, 3)), 3 * np.eye(3), [1, 6, 26], [[0.1, 0.2, 0.3], [0, 0, 0]]),
        sample(rng.uniform(size=(2, 3)), 2.8 * np.eye(3), [8, 1], [[0.3, 0.1, 0.0], [0.5, 0, 0]]),
    ]
    b = double(collate(smps, m.cfg.neighbors))
    with torch.no_grad():
        tb = m.tb_parameters(b)
        H = m.hamiltonian(b, tb)
        S = m.overlap(b, tb) if overlap else None
    assert H.shape[-1] == 1 + 4 + 9  # H: s; C: sp; Fe: spd
    for s in range(2):
        ref = reference_bloch(m, b, s, tb["blocks"], tb["onsite"], PAD_ENERGY, H.shape[-1])
        assert torch.allclose(H[s], ref, atol=1e-10)
        if overlap:
            ones = torch.ones_like(tb["onsite"])
            ref = reference_bloch(m, b, s, tb["overlap_blocks"], ones, 1.0, H.shape[-1])
            assert torch.allclose(S[s], ref, atol=1e-10)


def test_bands_do_not_depend_on_batch_partners():
    m = make_model("auto")
    rng = np.random.default_rng(4)
    a = sample(rng.uniform(size=(2, 3)), 3 * np.eye(3), [1, 8], [[0.1, 0.2, 0.3]])
    b = sample(
        rng.uniform(size=(3, 3)), 3.5 * np.eye(3), [26, 26, 6], [[0.0, 0.1, 0.2], [0.3, 0.3, 0.3]]
    )
    with torch.no_grad():
        both = m(double(collate([a, b], m.cfg.neighbors)))
    ea, eb = bands(m, a), bands(m, b)
    assert torch.allclose(both[0, :1, : ea.shape[-1]], ea, atol=1e-8)
    assert torch.allclose(both[1, :, : eb.shape[-1]], eb, atol=1e-8)
    assert (both[0, :1, ea.shape[-1] :] > 50).all()  # padding sits far above any window
    assert (both[0, 1:] == PAD_ENERGY).all()  # a's padding k-point is never diagonalised


def test_overlap_min_eig_is_infinite_on_padding_k_points():
    m = make_model("auto", overlap=True)
    rng = np.random.default_rng(9)
    a = sample(rng.uniform(size=(2, 3)), 3 * np.eye(3), [1, 8], [[0.1, 0.2, 0.3]])
    c = sample(rng.uniform(size=(2, 3)), 3 * np.eye(3), [6, 8], [[0.0, 0.1, 0.2], [0.2, 0, 0]])
    with torch.no_grad():
        eps, aux = m(double(collate([a, c], m.cfg.neighbors)), return_aux=True)
    lam = aux["overlap_min_eig"]
    assert lam.shape == eps.shape[:2]
    assert torch.isinf(lam[0, 1]) and torch.isfinite(lam[0, 0]) and torch.isfinite(lam[1]).all()


def test_global_shift_moves_all_bands_rigidly():
    m = make_model("auto")
    smp = sample(
        np.random.default_rng(6).uniform(size=(2, 3)), 3 * np.eye(3), [6, 26], [[0.1, 0.2, 0.3]]
    )
    e0 = bands(m, smp)
    with torch.no_grad():
        m.shift_head[-1].bias += 1.5
    e1 = bands(m, smp)
    real = e0 < 50  # padding is not shifted
    assert torch.allclose(e1[real], e0[real] + 1.5, atol=1e-8)
    assert torch.equal(e1[~real], e0[~real])


def overlap_case():
    m = make_model("auto", overlap=True)
    smp = sample(
        np.random.default_rng(7).uniform(size=(3, 3)),
        3.2 * np.eye(3),
        [1, 6, 26],
        [[0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
    )
    return m, double(collate([smp], m.cfg.neighbors))


def test_overlap_model_solves_the_generalized_problem():
    import scipy.linalg

    m, b = overlap_case()
    with torch.no_grad():
        tb = m.tb_parameters(b)
        H, S = m.hamiltonian(b, tb), m.overlap(b, tb)
        e, aux = m(b, return_aux=True)
    assert torch.allclose(S, S.conj().transpose(-1, -2))
    lam = aux["overlap_min_eig"][0]
    assert (lam > m.cfg.overlap_floor).all(), "test overlaps should not need the safety shift"
    assert (S[0] - torch.eye(S.shape[-1])).abs().max() > 0.05, "overlap should be non-trivial"
    for k in range(S.shape[1]):
        ref = scipy.linalg.eigh(H[0, k].numpy(), S[0, k].numpy(), eigvals_only=True)
        assert np.allclose(e[0, k].numpy(), ref, atol=1e-8)


def test_zero_overlap_reproduces_the_orthogonal_model():
    m, b = overlap_case()
    ortho = TightBindingModel(ModelConfig(**{**m.cfg.to_dict(), "overlap": False})).double()
    ortho.load_state_dict({k: v for k, v in m.state_dict().items() if "overlap_head" not in k})
    with torch.no_grad():
        m.overlap_head[-1].weight.zero_()
        m.overlap_head[-1].bias.zero_()
        assert torch.allclose(m(b), ortho(b), atol=1e-10)


def test_overlap_padding_stays_decoupled():
    m = make_model("auto", overlap=True)
    rng = np.random.default_rng(8)
    a = sample(rng.uniform(size=(1, 3)), 3 * np.eye(3), [1], [[0.1, 0.2, 0.3]])
    c = sample(rng.uniform(size=(3, 3)), 3.5 * np.eye(3), [26, 26, 6], [[0.0, 0.1, 0.2]])
    with torch.no_grad():
        both = m(double(collate([a, c], m.cfg.neighbors)))
        alone = bands(m, a)
    assert torch.allclose(both[0, :, :1], alone, atol=1e-8)
    assert (both[0, :, 1:] > 50).all()


def test_valence_electrons_per_structure():
    from ase.data import atomic_numbers as Z

    m = TightBindingModel(ModelConfig(basis="auto"))
    batch = {
        "z": torch.tensor([Z["Mg"], Z["Mg"], Z["Rh"]] + [Z["H"]] * 6 + [Z["Si"], Z["Gd"]]),
        "atom_struct": torch.tensor([0] * 9 + [1, 1]),
        "n_atoms": torch.tensor([9, 2]),
    }
    assert m.valence_electrons(batch).tolist() == [19, -1]  # Mg2RhH6; Gd's count is unknown
