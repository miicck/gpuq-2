"""
Band-structure loss that needs no band matching.

At each k-point, compare the cumulative state counts inside the energy window (e_lo, e_max]:

    N(E) = #{bands with e_lo < eps <= E}

and integrate w(E) |N_TB(E) - N_DFT(E)| dE over the window. For equal counts (and w = 1) this is
the 1D Wasserstein (earth mover's) distance between the two sets of band energies: the total
distance bands must move to match. Dividing by max(N_DFT, N_TB) states in the window (per k)
gives an average band error in eV per state, which can never exceed the window width since
|N_TB - N_DFT| <= max(N_TB, N_DFT). (Dividing by N_DFT alone let the few structures with almost
no DFT states in the window, e.g. wide-gap insulators, dominate by factors of ~10^4.) It is invariant to band ordering/crossings, ignores spare TB
bands outside the window, and penalises missing or extra bands inside it.

Memory: counts come from searchsorted on the (sorted) eigenvalues, so nothing of size
bands x grid is built. The gradient is supplied analytically: raising a TB band eps_i by d
changes the integral by +w(eps_i) d if N_TB - N_DFT <= 0 just above eps_i, else -w(eps_i) d,
where N_TB just above the i-th sorted band is counted by rank, so degenerate bands split
correctly (the lower one is pulled down, the upper one up, as needed).

Deficit pull: TB bands outside the window get no gradient from the integral, so a band the
window needs would never come back once it had left. Where TB has d fewer bands in the window
than DFT at a k-point, the d TB bands nearest the window (from either side) are charged their
distance to its edge: the W1 cost of moving them in. The term vanishes once they are inside.
"""

import math

import torch


class WindowedBandLoss(torch.nn.Module):
    def __init__(
        self,
        e_lo: float = -8.0,
        e_hi: float = 4.0,
        de: float = 0.02,
        fermi_weight: float = 4.0,
        fermi_width: float = 1.0,
        pad_above: float = 50.0,
    ):
        """pad_above: TB energies above this are padding (decoupled states), never pulled in."""
        super().__init__()
        n = int(math.ceil((e_hi - e_lo) / de)) + 1
        self.e_lo, self.de = e_lo, (e_hi - e_lo) / (n - 1)
        self.fermi_weight, self.fermi_width = fermi_weight, fermi_width
        self.pad_above = pad_above
        self.register_buffer("grid", torch.linspace(e_lo, e_hi, n))

    def weight(self, e: torch.Tensor) -> torch.Tensor:
        """Extra emphasis on bands near the Fermi level (E = 0)."""
        return 1.0 + self.fermi_weight * torch.exp(-0.5 * (e / self.fermi_width) ** 2)

    def counts(self, eps: torch.Tensor) -> torch.Tensor:
        """Exact cumulative count N(E) on the grid for sorted eps: (S, K, B) -> (S, K, G)."""
        eps = eps.contiguous()
        g = self.grid.to(eps.dtype).expand(*eps.shape[:-1], -1).contiguous()
        below_lo = torch.searchsorted(
            eps, eps.new_full((*eps.shape[:-1], 1), self.e_lo), right=True
        )
        return torch.searchsorted(eps, g, right=True) - below_lo

    def forward(self, eps_tb: torch.Tensor, batch: dict) -> dict:
        S, K = eps_tb.shape[:2]
        eps = eps_tb.detach()
        dn = (self.counts(eps) - self.counts(batch["eig"])).float()  # (S, K, G)
        mask = (self.grid <= batch["e_max"].unsqueeze(-1)).float()  # (S, G): DFT complete
        err = dn.abs() * mask.unsqueeze(1) * self.de  # (S, K, G)

        kw = batch["kw"]  # (S, K), zero on padded k-points
        # states in the window at each k, for TB and DFT; normalise by the larger (a constant
        # as far as the gradient is concerned)
        e_max = batch["e_max"][:, None, None]
        n_dft = ((batch["eig"] > self.e_lo) & (batch["eig"] <= e_max)).sum(-1)
        n_tb = ((eps > self.e_lo) & (eps <= e_max)).sum(-1)
        n_states = torch.maximum(torch.maximum(n_dft, n_tb), torch.ones_like(n_dft)).float()
        denom = (kw * n_states).sum(-1).clamp(min=1e-6)  # (S,)

        w_grid = self.weight(self.grid)
        value = ((kw * (err * w_grid).sum(-1)).sum(-1) / denom).mean()

        # Analytic gradient wrt each TB band energy, from N_TB - N_DFT just above eps_i. Counted
        # by rank (not on the grid) so that (near-)degenerate TB bands get their own slopes.
        eps = eps.contiguous()
        lo = eps.new_full((*eps.shape[:-1], 1), self.e_lo)
        dft = batch["eig"].contiguous()
        rank = torch.arange(1, eps.shape[-1] + 1, device=eps.device)
        n_tb_above = rank - torch.searchsorted(eps, lo, right=True)
        n_dft_at = torch.searchsorted(dft, eps, right=True) - torch.searchsorted(
            dft, lo, right=True
        )
        dn_above = n_tb_above - n_dft_at  # (S, K, N)
        slope = torch.where(dn_above <= 0, 1.0, -1.0)
        inside = (eps > self.e_lo) & (eps <= batch["e_max"][:, None, None])
        coef = slope * inside * self.weight(eps) * (kw / denom.unsqueeze(-1)).unsqueeze(-1) / S
        surrogate = (coef * eps_tb).sum()

        # Deficit pull (see module docstring)
        deficit = (n_dft - n_tb).clamp(min=0)  # (S, K)
        below, above = eps <= self.e_lo, (eps > e_max) & (eps < self.pad_above)
        dist = torch.where(below, self.e_lo - eps_tb, eps_tb - e_max)
        far = torch.finfo(eps.dtype).max
        rank = torch.argsort(torch.argsort(torch.where(below | above, dist.detach(), far), -1), -1)
        pulled = (below | above) & (rank < deficit.unsqueeze(-1))
        edge_w = torch.where(below, self.weight(eps.new_tensor(self.e_lo)), self.weight(e_max))
        pull_k = (pulled * edge_w * dist).sum(-1)  # (S, K)
        pull = ((kw * pull_k).sum(-1) / denom).mean()

        loss = value + surrogate - surrogate.detach() + pull

        w1 = (kw * err.sum(-1)).sum(-1) / denom  # eV per state, per structure
        # integral of |N_TB - N_DFT| over E_F +- 1 eV, k-averaged (eV x states; 0 = perfect)
        near = (self.grid.abs() <= 1.0).float()
        w1_fermi = (kw * (err * near).sum(-1)).sum(-1) / kw.sum(-1).clamp(min=1e-6)
        return {"loss": loss, "w1": w1, "w1_fermi": w1_fermi, "pull": pull.detach()}


@torch.no_grad()
def band_matched_error(
    eps_tb: torch.Tensor,
    batch: dict,
    e_lo: float = -8.0,
    tb_pad: float = 50.0,
    dft_pad: float = 500.0,
) -> dict:
    """
    Band error with bands matched by index, as in gpuq's BandMatcher.

    Both sides have a fixed number of bands at every k-point, so TB band i + o is compared with
    DFT band i at every k, with one index offset o per structure: the offset with the smallest
    k-weighted mean squared error. It absorbs bands one side has and the other lacks (semicore,
    spare TB bands). DFT bands are selected whole: a band is compared at every k-point if any part
    of it lies in the window (e_lo, e_max], so the set of bands is the same at every k and nothing
    crosses a window edge. If TB has fewer bands than DFT, the best overlap of min(n_tb, n_dft)
    bands is used.

    eps_tb (S, K, B_tb) sorted TB eigenvalues; batch padding (DFT eig >= dft_pad, TB eps >= tb_pad,
    kw = 0) is ignored. Returns per-structure "mae" and "rmse" (eV) and the chosen "offset".
    """
    S = eps_tb.shape[0]
    mae, rmse, offset = (torch.full((S,), float("nan")) for _ in range(3))
    for s in range(S):
        kw = batch["kw"][s]
        k = kw > 0
        w = (kw[k] / kw[k].sum()).double()
        d = batch["eig"][s][k].double()
        t = eps_tb[s][k].double()
        d = d[:, (d < dft_pad).all(0)]
        d = d[:, (d.max(0).values > e_lo) & (d.min(0).values <= float(batch["e_max"][s]))]
        t = t[:, (t < tb_pad).all(0)]
        nd, nt = d.shape[1], t.shape[1]
        n = min(nd, nt)
        if n == 0:
            continue
        best = None
        for o in range(min(0, nt - nd), max(0, nt - nd) + 1):
            dd = d[:, max(0, -o) : max(0, -o) + n]
            tt = t[:, max(0, o) : max(0, o) + n]
            diff = tt - dd
            mse = float((w[:, None] * diff**2).sum() / n)
            if best is None or mse < best[0]:
                best = (mse, float((w[:, None] * diff.abs()).sum() / n), o)
        rmse[s], mae[s], offset[s] = best[0] ** 0.5, best[1], best[2]
    return {"mae": mae, "rmse": rmse, "offset": offset}
