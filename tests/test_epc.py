import numpy as np
import pytest
import torch

from gpuq.epc import (
    bloch_eigh,
    build_supercell,
    coupling,
    epc_lambda,
    lambda_estimate,
    lambda_item,
    parameter_response,
    perturbation_matrices,
    self_consistent_fermi_level,
    smeared_fermi_level,
    structure_batch,
    supercell_size,
)
from tests.test_model import make_model

LATTICE = np.array([[3.1, 0.2, 0.0], [0.3, 2.9, 0.1], [0.0, 0.4, 3.3]])
FRAC = np.array([[0.05, 0.1, 0.0], [0.55, 0.45, 0.6]])
Z = [6, 14]


@pytest.fixture(scope="module", params=[("auto", False), ("auto", True)])
def model(request):
    return make_model(*request.param)


def test_supercell_size():
    assert supercell_size([0.0, 0.5, -1 / 3]).tolist() == [1, 2, 3]
    assert supercell_size([0.25, 0.75, 1.0]).tolist() == [4, 4, 1]
    with pytest.raises(ValueError):
        supercell_size([0.1234567, 0, 0])


def unfold(model, frac, z, ncell, cell, k):
    """(N_sc, N) columns: the primitive Bloch orbitals at k in the supercell's basis."""
    mask = model.orbital_mask[torch.as_tensor(z)]
    per_atom = mask.sum(-1).tolist()
    n_prim = sum(per_atom)
    n_cells = int(np.prod(ncell))
    U = np.zeros((n_cells * n_prim, n_prim), complex)
    for c in range(n_cells):
        ph = np.exp(2j * np.pi * cell[c * len(z)] @ k) / np.sqrt(n_cells)
        U[c * n_prim : (c + 1) * n_prim] = ph * np.eye(n_prim)
    return U


def supercell_H(model, frac_sc, lat_sc, z_sc, K, u, key):
    """Supercell H(K) (or S) with atoms displaced by u, the bond list held fixed."""
    b = structure_batch(model, frac_sc, lat_sc, z_sc)
    b["edge_vec"] = b["edge_vec"] + u[b["edge_j"]] - u[b["edge_i"]]
    K = torch.as_tensor(K, dtype=torch.float64).view(1, 1, 3)
    with torch.no_grad():
        tb = model.tb_parameters(b)
        f = model.hamiltonian if key == "blocks" else model.overlap
        return f(b, tb, kfrac=K)[0, 0].numpy()


@pytest.mark.parametrize("q", [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1 / 3, 0.0, 0.5]])
def test_perturbation_matches_supercell_finite_difference(model, q):
    q = np.array(q)
    keys = ["blocks"] + (["overlap_blocks"] if model.cfg.overlap else [])
    resp = parameter_response(model, FRAC, LATTICE, Z, q)
    batch = structure_batch(model, FRAC, LATTICE, Z)
    k = np.array([0.1, -0.2, 0.3])
    ncell = supercell_size(q)
    frac_sc, lat_sc, z_sc, cell = build_supercell(FRAC, LATTICE, Z, ncell)
    U_k = unfold(model, FRAC, Z, ncell, cell, k)
    U_kq = unfold(model, FRAC, Z, ncell, cell, k + q)
    K = k * ncell  # k and k+q fold to the same supercell wavevector (up to a G)
    h = 1e-5
    theta = 2 * np.pi * cell @ q
    kappa = np.arange(len(z_sc)) % len(Z)
    for key in keys:
        dH = perturbation_matrices(model, batch, resp, torch.tensor(k[None]), key)[:, 0].numpy()
        for p in [0, 4]:
            fd = []
            for wave in (np.cos(theta), np.sin(theta)):
                u = np.zeros((len(z_sc), 3))
                sel = kappa == p // 3
                u[sel, p % 3] = wave[sel]
                u = torch.as_tensor(u)
                Hp = supercell_H(model, frac_sc, lat_sc, z_sc, K, h * u, key)
                Hm = supercell_H(model, frac_sc, lat_sc, z_sc, K, -h * u, key)
                fd.append(U_kq.conj().T @ ((Hp - Hm) / (2 * h)) @ U_k)
            expect = fd[0] + 1j * fd[1]
            assert np.abs(expect).max() > 1e-3  # not vacuous
            np.testing.assert_allclose(dH[p], expect, atol=1e-6)


def test_q0_diagonal_coupling_is_band_derivative(model):
    """Hellmann-Feynman: g_nn(k, 0) = d e_nk / du (bond list fixed)."""
    q = np.zeros(3)
    batch = structure_batch(model, FRAC, LATTICE, Z)
    k = torch.tensor([[0.13, -0.21, 0.32]], dtype=torch.float64)
    resp = parameter_response(model, FRAC, LATTICE, Z, q)
    with torch.no_grad():
        tb = model.tb_parameters(batch)
    g = coupling(model, batch, tb, resp, k, q)["g"][:, 0]
    e0 = bloch_eigh(model, batch, tb, k)[0][0]
    nondeg = torch.ones_like(e0, dtype=torch.bool)
    gaps = (e0[1:] - e0[:-1]).abs() < 1e-4
    nondeg[1:] &= ~gaps
    nondeg[:-1] &= ~gaps
    h = 1e-5
    for p in range(3 * len(Z)):
        e = []
        for sgn in (1, -1):
            u = torch.zeros(len(Z), 3, dtype=torch.float64)
            u[p // 3, p % 3] = sgn * h
            b = dict(batch, edge_vec=batch["edge_vec"] + u[batch["edge_j"]] - u[batch["edge_i"]])
            with torch.no_grad():
                e.append(bloch_eigh(model, b, model.tb_parameters(b), k)[0][0])
        fd = (e[0] - e[1]) / (2 * h)
        diag = torch.diagonal(g[p]).real
        assert fd[nondeg].abs().max() > 1e-3
        torch.testing.assert_close(diag[nondeg], fd[nondeg], atol=1e-6, rtol=1e-6)
        assert torch.diagonal(g[p]).imag.abs().max() < 1e-8


def test_lambda_follows_atoms_moved_to_other_cells(model):
    q = np.array([1 / 3, 0.0, 0.5])
    rng = np.random.default_rng(0)
    modes = rng.normal(size=(2, 2, 3)) + 1j * rng.normal(size=(2, 2, 3))
    modes /= np.linalg.norm(modes.reshape(2, -1), axis=1)[:, None, None]
    freqs = np.array([200.0, 400.0])
    kw = dict(mesh=(3, 3, 2), sigma=1.0)
    ref = epc_lambda(model, FRAC, LATTICE, Z, q, freqs, modes, **kw)
    assert ref["lambda"].min() > 0 and ref["dos"] > 0
    # atom 1 one cell over: same physical mode, its phase moved by exp(2 pi i q.m)
    m = np.array([1, -2, 1])
    frac = FRAC.copy()
    frac[1] += m
    moved = modes.copy()
    moved[:, 1] *= np.exp(2j * np.pi * q @ m)
    out = epc_lambda(model, frac, LATTICE, Z, q, freqs, moved, **kw)
    np.testing.assert_allclose(out["lambda"], ref["lambda"], rtol=1e-8)
    # and the unmoved phase is a different mode (the test is not vacuous)
    wrong = epc_lambda(model, frac, LATTICE, Z, q, freqs, modes, **kw)
    assert np.abs(wrong["lambda"] - ref["lambda"]).max() > 1e-3 * ref["lambda"].max()


def test_smeared_fermi_level_holds_the_electrons():
    e = torch.tensor([[-2.0, -1.0, 0.5, 3.0], [-1.5, -0.5, 1.0, 2.5]], dtype=torch.float64)
    for n, sigma in [(3, 0.3), (4, 0.1), (5.5, 0.5)]:
        ef = smeared_fermi_level(e, n, sigma)
        count = float(torch.erfc((e - ef) / sigma).sum()) / 2  # 2 per state, mean over k
        assert abs(count - n) < 1e-8
    # cold limit: between the 2nd and 3rd bands
    assert -0.5 < smeared_fermi_level(e, 4, 0.01) < 0.5
    with pytest.raises(ValueError):
        smeared_fermi_level(e, 9, 0.1)


def test_self_consistent_fermi_level_is_used(model):
    q = np.zeros(3)
    rng = np.random.default_rng(1)
    modes = rng.normal(size=(1, 2, 3))
    modes /= np.linalg.norm(modes)
    kw = dict(mesh=(3, 3, 3), sigma=0.5)
    ef = self_consistent_fermi_level(model, FRAC, LATTICE, Z, **kw)
    out = epc_lambda(model, FRAC, LATTICE, Z, q, [300.0], modes, **kw)  # the default
    assert out["e_fermi"] == ef
    fixed = epc_lambda(model, FRAC, LATTICE, Z, q, [300.0], modes, e_fermi=ef, **kw)
    np.testing.assert_allclose(out["lambda"], fixed["lambda"])


def test_smeared_projector_gradient_is_finite_at_degeneracy():
    from gpuq.epc import smeared_projector

    torch.manual_seed(0)
    X = torch.randn(5, 5, dtype=torch.complex128)

    def f(X):
        return smeared_projector(0.5 * (X + X.conj().T), 0.7)

    torch.autograd.gradcheck(f, (X.requires_grad_(),))
    # an exactly degenerate H: eigenvector gradients would be infinite, P's is not
    H = torch.diag(torch.tensor([-0.2, 0.1, 0.1, 0.1, 0.9], dtype=torch.complex128))
    torch.autograd.gradcheck(f, (H.requires_grad_(),))


def lambda_inputs(model, q):
    rng = np.random.default_rng(3)
    modes = rng.normal(size=(3, 2, 3)) + 1j * rng.normal(size=(3, 2, 3))
    modes /= np.linalg.norm(modes.reshape(3, -1), axis=1)[:, None, None]
    freqs = np.array([10.0, 250.0, 420.0])  # the first is below 20 cm^-1: left out
    kw = dict(mesh=(3, 3, 2), sigma=0.8)
    item = lambda_item(
        FRAC, LATTICE, Z, q, freqs, modes, n_electrons=8, neighbors=model.cfg.neighbors, **kw
    )
    return freqs, modes, kw, item


@pytest.mark.parametrize("q", [[0.0, 0.0, 0.0], [1 / 3, 0.0, 0.5]])
def test_lambda_estimate_matches_epc_lambda(model, q):
    q = np.array(q)
    freqs, modes, kw, item = lambda_inputs(model, q)
    with torch.no_grad():
        est = lambda_estimate(model, item)
    ref = epc_lambda(model, FRAC, LATTICE, Z, q, freqs, modes, **kw)
    assert item["kept"].tolist() == [False, True, True]
    assert ref["lambda"][1:].min() > 1e-3
    np.testing.assert_allclose(est["lambda"].numpy(), ref["lambda"][1:], rtol=1e-8)
    np.testing.assert_allclose(float(est["dos"]), ref["dos"], rtol=1e-8)
    np.testing.assert_allclose(float(est["e_fermi"]), ref["e_fermi"], atol=1e-8)


def test_lambda_estimate_sampled_is_unbiased(model):
    q = np.array([1 / 3, 0.0, 0.5])
    _, _, _, item = lambda_inputs(model, q)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        exact = lambda_estimate(model, item)["lambda"]
        draws = torch.stack([lambda_estimate(model, item, 8, g)["lambda"] for _ in range(100)])
    se = draws.std(0) / np.sqrt(len(draws))
    assert ((draws.mean(0) - exact).abs() < 4 * se + 1e-9).all()
    assert (draws.std(0) > 0).all()  # really sampled


def test_lambda_estimate_whole_mesh_when_it_fits(model):
    _, _, _, item = lambda_inputs(model, np.array([1 / 3, 0.0, 0.5]))  # 3 x 3 x 2 mesh
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        exact = lambda_estimate(model, item)["lambda"]
        for max_k in (18, 100):  # no sampling: exactly the whole-mesh sum
            same = lambda_estimate(model, item, max_k, g)["lambda"]
            np.testing.assert_allclose(same.numpy(), exact.numpy(), rtol=1e-12)
        assert not torch.allclose(lambda_estimate(model, item, 17, g)["lambda"], exact)


def test_lambda_estimate_gradient_matches_finite_difference(model):
    q = np.array([1 / 3, 0.0, 0.5])
    _, _, _, item = lambda_inputs(model, q)
    model.zero_grad()
    lam = lambda_estimate(model, item)["lambda"]
    lam.sum().backward()
    for p in [model.bond_head[0].weight, model.onsite_head[-1].bias]:
        idx = tuple(int(i) for i in torch.nonzero(p.grad.abs() == p.grad.abs().max())[0])
        h, p0 = 1e-4, p.data[idx].item()  # smaller h: noise from E_F's bisection shows
        vals = []
        for x in (p0 + h, p0 - h):
            p.data[idx] = x
            with torch.no_grad():
                vals.append(float(lambda_estimate(model, item)["lambda"].sum()))
        p.data[idx] = p0
        fd = (vals[0] - vals[1]) / (2 * h)
        assert abs(fd) > 1e-4
        np.testing.assert_allclose(p.grad[idx].item(), fd, rtol=1e-4)
    model.zero_grad()


def test_lambda_estimate_detached_fermi_surface(model):
    q = np.array([1 / 3, 0.0, 0.5])
    _, _, _, item = lambda_inputs(model, q)
    p = model.bond_head[0].weight
    grads = []
    for detach in (False, True):
        model.zero_grad()
        out = lambda_estimate(model, item, detach_fs=detach)
        out["lambda"].sum().backward()
        grads.append(p.grad.clone())
        if detach:
            assert not out["dos"].requires_grad and not out["e_fermi"].requires_grad
        else:
            lam_full = out["lambda"].detach()
    model.zero_grad()
    np.testing.assert_allclose(out["lambda"].detach().numpy(), lam_full.numpy(), rtol=1e-10)
    assert grads[1].abs().max() > 0  # still trains the electron-phonon matrix
    assert not torch.allclose(grads[0], grads[1])  # but not the Fermi surface
