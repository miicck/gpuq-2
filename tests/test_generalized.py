import numpy as np
import scipy.linalg
import torch

from gpuq.model import generalized_eigvalsh


def random_problem(n=7, batch=3, overlap_scale=0.3, seed=0):
    g = torch.Generator().manual_seed(seed)

    def herm(scale):
        a = torch.randn(batch, n, n, generator=g, dtype=torch.float64) * scale
        b = torch.randn(batch, n, n, generator=g, dtype=torch.float64) * scale
        m = torch.complex(a, b)
        return 0.5 * (m + m.conj().transpose(-1, -2))

    H = herm(1.0)
    S = torch.eye(n, dtype=torch.complex128) + herm(overlap_scale / np.sqrt(n))
    return H, S


def test_matches_scipy_generalized_eigh():
    H, S = random_problem()
    e, lam = generalized_eigvalsh(H, S, floor=0.01)
    for b in range(len(H)):
        ref = scipy.linalg.eigh(H[b].numpy(), S[b].numpy(), eigvals_only=True)
        assert np.allclose(e[b].numpy(), ref, atol=1e-10)
        assert np.isclose(lam[b].item(), np.linalg.eigvalsh(S[b].numpy())[0])


def test_identity_overlap_is_the_standard_problem():
    H, _ = random_problem()
    S = torch.eye(H.shape[-1], dtype=H.dtype).expand_as(H)
    e, _ = generalized_eigvalsh(H, S)
    assert torch.allclose(e, torch.linalg.eigvalsh(H), atol=1e-12)


def test_indefinite_overlap_is_shifted_not_fatal():
    H, S = random_problem(overlap_scale=6.0, seed=1)  # far from positive definite
    e, lam = generalized_eigvalsh(H, S, floor=0.1)
    assert (lam < 0.1).any() and torch.isfinite(e).all()
    shift = (0.1 - lam).clamp(min=0)
    S_shifted = S + shift[:, None, None] * torch.eye(S.shape[-1], dtype=S.dtype)
    for b in range(len(H)):
        ref = scipy.linalg.eigh(H[b].numpy(), S_shifted[b].numpy(), eigvals_only=True)
        assert np.allclose(e[b].numpy(), ref, atol=1e-8)


def test_gradients_are_finite_with_degenerate_overlap():
    # S = I has fully degenerate eigenvalues, the worst case for eigenvector derivatives
    H, _ = random_problem()
    S = torch.eye(H.shape[-1], dtype=H.dtype).expand_as(H).clone().requires_grad_(True)
    H = H.clone().requires_grad_(True)
    e, lam = generalized_eigvalsh(H, S)
    (e.sum() + lam.sum()).backward()
    assert torch.isfinite(H.grad).all() and torch.isfinite(S.grad).all()
