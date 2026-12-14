import numpy as np

from gpuq.evaluate import dft_on_path

CUBIC = 3.0 * np.eye(3)
ONE_ATOM = (np.zeros((1, 3)), np.array([29]))


def test_symmetry_equivalent_and_periodic_images_are_matched():
    # DFT only at one irreducible point, (0.5, 0, 0); the path visits its equivalents
    dft_k = np.array([[0.5, 0.0, 0.0]])
    dft_eig = np.array([[-1.0, 2.0]])
    path = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, -0.5], [0.5, 0.5, 0.0], [0.0, 0.0, 0.0]])
    hit, eig = dft_on_path(path, dft_k, dft_eig, CUBIC, *ONE_ATOM)
    assert hit.tolist() == [0, 1]  # equivalent by rotation, and by rotation + periodicity
    assert np.allclose(eig, [[-1.0, 2.0], [-1.0, 2.0]])


def test_tolerance_and_nearest_point():
    dft_k = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
    dft_eig = np.array([[0.0], [1.0]])
    path = np.array([[0.005, 0.0, 0.0], [0.245, 0.0, 0.0], [0.125, 0.0, 0.0]])
    hit, eig = dft_on_path(path, dft_k, dft_eig, CUBIC, *ONE_ATOM, tol=0.01)
    assert hit.tolist() == [0, 1]  # the midpoint is too far from both
    assert eig[:, 0].tolist() == [0.0, 1.0]


def test_low_symmetry_cell_matches_only_by_time_reversal():
    # triclinic cell, two different atoms: only identity (and inversion via time reversal)
    lat = np.array([[3.0, 0.1, 0.2], [0.3, 3.5, 0.1], [0.2, 0.4, 4.1]])
    frac = np.array([[0.0, 0.0, 0.0], [0.31, 0.17, 0.43]])
    z = np.array([1, 8])
    dft_k = np.array([[0.2, 0.1, 0.0]])
    path = np.array([[0.1, 0.2, 0.0], [-0.2, -0.1, 0.0]])
    hit, _ = dft_on_path(path, dft_k, np.ones((1, 1)), lat, frac, z)
    assert hit.tolist() == [1]
