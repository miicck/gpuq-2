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
def match_bands(
    eps_tb: torch.Tensor,
    batch: dict,
    e_lo: float = -8.0,
    tb_pad: float = 50.0,
    dft_pad: float = 500.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Match TB bands to DFT bands by index, as in gpuq's BandMatcher.

    Both sides have a fixed number of bands at every k-point, so TB band (i - i0) + o is paired
    with DFT band i at every k, with one index offset o per structure: the offset with the
    smallest k-weighted mean squared error. It absorbs bands one side has and the other lacks
    (semicore, spare TB bands). DFT bands are selected whole: a band is compared at every k-point
    if any part of it lies in the window (e_lo, e_max], so the set of bands is the same at every
    k and nothing crosses a window edge (i0 is the first such band). If TB has fewer bands than
    DFT, the best overlap of min(n_tb, n_dft) bands is used.

    eps_tb (S, K, B_tb) sorted TB eigenvalues; batch padding (DFT eig >= dft_pad, TB eps >= tb_pad,
    kw = 0) is ignored. Returns, per DFT band, the index of its TB partner (S, B_dft) (clamped
    to a valid index where unmatched), whether it is matched (S, B_dft), and the offset o (S,).
    """
    d, t, kw = batch["eig"].float(), eps_tb.detach().float(), batch["kw"].float()
    S, K, Bd = d.shape
    Bt = t.shape[-1]
    k_ok = (kw > 0).unsqueeze(-1)
    w = kw / kw.sum(-1, keepdim=True).clamp(min=1e-12)
    d = torch.where(k_ok, d, 0.0)  # padded k-points: finite, and weightless
    t = torch.where(k_ok, t, 0.0)
    # DFT bands to compare: real, and some part in the window. Sorted bands make this contiguous.
    big = torch.finfo(d.dtype).max
    d_max = torch.where(k_ok, d, -big).amax(1)
    d_min = torch.where(k_ok, d, big).amin(1)
    sel = (d_max < dft_pad) & (d_max > e_lo) & (d_min <= batch["e_max"].float().unsqueeze(-1))
    nd = sel.sum(-1)
    i0 = sel.int().argmax(-1)
    # TB bands: real ones (padding sits above them), counted per structure
    nt = (t < tb_pad).all(1).sum(-1)
    # cost[s, i, j] = sum_k w (d_i - t_j)^2
    cost = (w[:, :, None, None] * (d.unsqueeze(-1) - t.unsqueeze(-2)) ** 2).sum(1)
    rel = torch.arange(Bd, device=d.device) - i0.unsqueeze(-1)  # (S, Bd): i - i0
    offs = torch.arange(-Bd, Bt + 1, device=d.device)  # candidate offsets
    j = rel.unsqueeze(1) + offs[None, :, None]  # (S, O, Bd)
    pair = sel.unsqueeze(1) & (j >= 0) & (j < nt[:, None, None])
    c = cost.unsqueeze(1).expand(S, len(offs), Bd, Bt)
    c = c.gather(-1, j.clamp(0, Bt - 1).unsqueeze(-1)).squeeze(-1)
    n = torch.minimum(nd, nt).clamp(min=1).float()
    total = (c * pair).sum(-1) / n[:, None]  # (S, O)
    lo_o = torch.minimum(torch.zeros_like(nt), nt - nd)
    hi_o = torch.maximum(torch.zeros_like(nt), nt - nd)
    allowed = (offs[None] >= lo_o[:, None]) & (offs[None] <= hi_o[:, None])
    best = torch.where(allowed, total, float("inf")).argmin(-1)
    offset = offs[best]
    j = rel + offset.unsqueeze(-1)
    matched = sel & (j >= 0) & (j < nt.unsqueeze(-1))
    return j.clamp(0, Bt - 1), matched, offset


@torch.no_grad()
def band_matched_error(
    eps_tb: torch.Tensor,
    batch: dict,
    e_lo: float = -8.0,
    tb_pad: float = 50.0,
    dft_pad: float = 500.0,
) -> dict:
    """
    Band error with bands matched by index (see match_bands): per-structure "mae" and "rmse"
    (eV, k-weighted, over matched bands; NaN if nothing matched) and the chosen "offset".
    """
    j, m, offset = match_bands(eps_tb, batch, e_lo, tb_pad, dft_pad)
    S, K, Bd = batch["eig"].shape
    t = eps_tb.detach().double().gather(-1, j.unsqueeze(1).expand(S, K, Bd))
    diff = torch.where(m.unsqueeze(1), t - batch["eig"].double(), 0.0)
    w = batch["kw"].double() / batch["kw"].double().sum(-1, keepdim=True).clamp(min=1e-12)
    n = m.sum(-1).double()
    mae = (w.unsqueeze(-1) * diff.abs()).sum((1, 2)) / n
    rmse = ((w.unsqueeze(-1) * diff**2).sum((1, 2)) / n).sqrt()
    nan = torch.full_like(mae, float("nan"))
    return {
        "mae": torch.where(n > 0, mae, nan).float().cpu(),
        "rmse": torch.where(n > 0, rmse, nan).float().cpu(),
        "offset": offset.float().cpu(),
    }


class BandMatchedLoss(torch.nn.Module):
    """
    Training loss on bands matched by index (see match_bands): a Huber loss on each matched
    (TB, DFT) pair, weighted by the k-point weights and by the Fermi-level emphasis of
    WindowedBandLoss.weight at the DFT energy, averaged over matched bands and structures. The
    matching is chosen without gradient; the gradient flows through the matched TB energies.

    Also returns the W1 metrics (no gradient) and the band MAE/RMSE, so it can stand in for
    WindowedBandLoss in the training loop.
    """

    def __init__(
        self,
        e_lo: float = -8.0,
        e_hi: float = 4.0,
        fermi_weight: float = 4.0,
        fermi_width: float = 1.0,
        huber_delta: float = 1.0,
        tb_pad: float = 50.0,
    ):
        super().__init__()
        self.w1 = WindowedBandLoss(
            e_lo, e_hi, fermi_weight=fermi_weight, fermi_width=fermi_width, pad_above=tb_pad
        )
        self.e_lo, self.huber_delta, self.tb_pad = e_lo, huber_delta, tb_pad

    def forward(self, eps_tb: torch.Tensor, batch: dict) -> dict:
        with torch.no_grad():
            w1 = self.w1(eps_tb.detach(), batch)
        j, m, _ = match_bands(eps_tb, batch, self.e_lo, self.tb_pad)
        S, K, Bd = batch["eig"].shape
        t = eps_tb.gather(-1, j.unsqueeze(1).expand(S, K, Bd))
        d = batch["eig"].to(t.dtype)
        mask = m.unsqueeze(1).to(t.dtype)  # (S, 1, Bd)
        kw = batch["kw"].to(t.dtype)
        kw = (kw / kw.sum(-1, keepdim=True).clamp(min=1e-12)).unsqueeze(-1)  # (S, K, 1)
        d_safe = torch.where(mask > 0, d, t.detach())  # padding: zero error, finite
        h = torch.nn.functional.huber_loss(t, d_safe, reduction="none", delta=self.huber_delta)
        n = m.sum(-1).clamp(min=1).to(t.dtype)  # matched bands per structure
        per_s = (kw * mask * self.w1.weight(d_safe) * h).sum((1, 2)) / n
        with torch.no_grad():
            diff = (t - d_safe) * mask
            mae = (kw * diff.abs()).sum((1, 2)) / n
            rmse = ((kw * diff**2).sum((1, 2)) / n).sqrt()
        return {
            "loss": per_s.mean(),
            "w1": w1["w1"],
            "w1_fermi": w1["w1_fermi"],
            "band_mae": mae,
            "band_rmse": rmse,
        }
