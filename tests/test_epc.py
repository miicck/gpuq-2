import numpy as np
import pytest
import torch

from gpuq.epc import (
    build_supercell,
    parameter_response,
    perturbation_matrices,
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
