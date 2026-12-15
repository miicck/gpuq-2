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


def window_taper(e: torch.Tensor, e_lo: float, e_max: torch.Tensor, taper: float) -> torch.Tensor:
    """1 inside (e_lo, e_max], exp(-(d / taper)^2) at distance d outside it (0 if taper is 0).
    e_max broadcasts against e (one value per structure, shaped to match)."""
    d = torch.clamp(e_lo - e, min=0) + torch.clamp(e - e_max, min=0)
    if taper <= 0:
        return (d == 0).to(e.dtype)
    return torch.exp(-((d / taper) ** 2))


def huber(x: torch.Tensor, delta: float | None) -> torch.Tensor:
    """Huber loss of x (squared below delta, linear above); 0.5 x^2 if delta is None."""
    if delta is None:
        return 0.5 * x**2
    a = x.abs()
    return torch.where(a < delta, 0.5 * x**2, delta * (a - 0.5 * delta))


@torch.no_grad()
def match_bands(
    eps_tb: torch.Tensor,
    batch: dict,
    e_lo: float = -8.0,
    taper: float = 1.0,
    fermi_weight: float = 0.0,
    fermi_width: float = 1.0,
    huber_delta: float | None = None,
    tb_pad: float = 50.0,
    dft_pad: float = 500.0,
    k_chunk_elems: int = 2**23,
) -> dict:
    """
    Match TB bands to DFT bands by index, with one offset o per structure: TB band i + o is
    paired with DFT band i at every k-point (both sides have a fixed number of bands at every k).
    Bands beyond the overlap on either side go unmatched, but some must be matched:

    - every DFT band with any part in the window (e_lo, e_max]: TB must reproduce it;
    - every TB band with any part at or below e_max: DFT is complete there, so it has a partner.

    Other bands (semicore, DFT bands the TB basis lacks, TB bands above the computed DFT
    spectrum) are free at the ends.

    The offset comes from counting electrons where the batch allows it: with "n_electrons" (DFT)
    and "n_valence" (what the TB basis describes; -1: unknown) the DFT bands below the TB ones
    number (n_electrons - n_valence) / 2, so o = -(n_electrons - n_valence) / 2. This stops
    spare TB bands being parked deep, on DFT semicore bands, where the taper makes them free.
    Elsewhere (unknown or odd counts, an offset out of range) the offset is searched: the one
    with the fewest unmatched required bands, then the lowest weighted mean pair loss, with
    weights from pair_weights (huber_delta None: squared error).

    eps_tb (S, K, B_tb) sorted TB eigenvalues; batch padding (DFT eig >= dft_pad, TB eps >= tb_pad,
    kw = 0) is ignored. Returns "j": the TB partner of each DFT band (S, B_dft), clamped to a valid
    index where unmatched; "matched" (S, B_dft); "offset" (S,); "violations" (S,): required bands
    left unmatched (0 unless TB and DFT cannot be reconciled); "counted" (S,): the offset came
    from the electron count.
    """
    d, t, kw = batch["eig"].float(), eps_tb.detach().float(), batch["kw"].float()
    S, K, Bd = d.shape
    Bt = t.shape[-1]
    k_ok = (kw > 0).unsqueeze(-1)
    d = torch.where(k_ok, d, 0.0)  # padded k-points: finite, and weightless
    t = torch.where(k_ok, t, 0.0)
    e_max = batch["e_max"].float()
    big = torch.finfo(d.dtype).max
    d_max = torch.where(k_ok, d, -big).amax(1)
    d_min = torch.where(k_ok, d, big).amin(1)
    t_min = torch.where(k_ok, t, big).amin(1)
    nd = (d_max < dft_pad).sum(-1)  # real bands come first, padding after
    nt = (t < tb_pad).all(1).sum(-1)
    idx_d = torch.arange(Bd, device=d.device)
    idx_t = torch.arange(Bt, device=d.device)
    need_d = (idx_d < nd[:, None]) & (d_max > e_lo) & (d_min <= e_max[:, None])
    need_t = (idx_t < nt[:, None]) & (t_min <= e_max[:, None])

    # cost[s, i, j] and weight[s, i, j]: weighted pair loss and weight summed over k, in chunks
    cost = d.new_zeros(S, Bd, Bt)
    wsum = d.new_zeros(S, Bd, Bt)
    kc = max(1, k_chunk_elems // max(S * Bd * Bt, 1))
    for k0 in range(0, K, kc):
        dk, tk = d[:, k0 : k0 + kc, :, None], t[:, k0 : k0 + kc, None, :]
        w = pair_weights(
            dk,
            tk,
            kw[:, k0 : k0 + kc, None, None],
            kw.sum(-1)[:, None, None, None],
            e_lo,
            e_max[:, None, None, None],
            taper,
            fermi_weight,
            fermi_width,
        )
        cost += (w * huber(tk - dk, huber_delta)).sum(1)
        wsum += w.sum(1)

    offs = torch.arange(-Bd, Bt + 1, device=d.device)  # candidate offsets
    j = idx_d[None, None, :] + offs[None, :, None]  # (1, O, Bd), broadcast over S
    pair = (idx_d < nd[:, None])[:, None, :] & (j >= 0) & (j < nt[:, None, None])  # (S, O, Bd)
    jc = j.clamp(0, Bt - 1).expand(S, -1, -1)
    c = cost.unsqueeze(1).expand(S, len(offs), Bd, Bt).gather(-1, jc.unsqueeze(-1)).squeeze(-1)
    w = wsum.unsqueeze(1).expand(S, len(offs), Bd, Bt).gather(-1, jc.unsqueeze(-1)).squeeze(-1)
    mean = (c * pair).sum(-1) / (w * pair).sum(-1).clamp(min=1e-12)  # (S, O)
    # required bands left out by each offset
    miss_d = (need_d[:, None, :] & ~pair).sum(-1)
    i_of_t = idx_t[None, None, :] - offs[None, :, None]  # DFT partner of each TB band
    t_paired = (i_of_t >= 0) & (i_of_t < nd[:, None, None])
    miss_t = (need_t[:, None, :] & ~t_paired).sum(-1)
    viol = miss_d + miss_t
    # fewest violations first, then the lowest mean loss
    key = viol.double() * 1e12 + mean.double()
    best = key.argmin(-1)
    counted = torch.zeros(S, dtype=torch.bool, device=d.device)
    if "n_electrons" in batch and "n_valence" in batch:
        n_e = batch["n_electrons"].to(d.device)
        n_v = batch["n_valence"].to(d.device)
        diff = n_e - n_v
        o = -torch.div(diff, 2, rounding_mode="floor")
        counted = (n_e >= 0) & (n_v >= 0) & (diff % 2 == 0) & (o >= -nd) & (o <= nt)
        best = torch.where(counted, o + Bd, best)
    offset = offs[best]
    j = idx_d[None, :] + offset[:, None]
    matched = (idx_d[None, :] < nd[:, None]) & (j >= 0) & (j < nt[:, None])
    return {
        "j": j.clamp(0, Bt - 1),
        "matched": matched,
        "offset": offset,
        "violations": viol.gather(-1, best[:, None]).squeeze(-1),
        "counted": counted,
    }


def pair_weights(
    d, t, kw, kw_total, e_lo, e_max, taper, fermi_weight=0.0, fermi_width=1.0
) -> torch.Tensor:
    """
    Weight of a (DFT, TB) pair at one k-point: normalised k-weight x Fermi emphasis at the DFT
    energy x the window taper of whichever of the two energies is nearer the window, so a TB band
    inside the window pays in full even if its DFT partner is far outside it.
    """
    w = kw / kw_total.clamp(min=1e-12)
    w = w * torch.maximum(window_taper(d, e_lo, e_max, taper), window_taper(t, e_lo, e_max, taper))
    if fermi_weight:
        w = w * (1.0 + fermi_weight * torch.exp(-0.5 * (d / fermi_width) ** 2))
    return w


@torch.no_grad()
def band_matched_error(
    eps_tb: torch.Tensor,
    batch: dict,
    e_lo: float = -8.0,
    taper: float = 1.0,
    tb_pad: float = 50.0,
    dft_pad: float = 500.0,
) -> dict:
    """
    Band error with bands matched by index (see match_bands, matched with the given taper and
    squared error). The error itself is a hard-window average: every matched (k, band) pair with
    either energy inside (e_lo, e_max] counts, k-weighted. Returns per-structure "mae" and "rmse"
    (eV; NaN if no pair is in the window), "offset", "violations" and "counted" (offset from the
    electron count).
    """
    m = match_bands(eps_tb, batch, e_lo, taper, tb_pad=tb_pad, dft_pad=dft_pad)
    S, K, Bd = batch["eig"].shape
    t = eps_tb.detach().double().gather(-1, m["j"].unsqueeze(1).expand(S, K, Bd))
    d = batch["eig"].double()
    kw = batch["kw"].double()
    w = pair_weights(
        d,
        t,
        kw[..., None],
        kw.sum(-1)[:, None, None],
        e_lo,
        batch["e_max"].double()[:, None, None],
        0.0,
    )
    w = w * m["matched"].unsqueeze(1)
    diff = torch.where(w > 0, t - d, 0.0)
    n = w.sum((1, 2))
    mae = (w * diff.abs()).sum((1, 2)) / n
    rmse = ((w * diff**2).sum((1, 2)) / n).sqrt()
    nan = torch.full_like(mae, float("nan"))
    return {
        "mae": torch.where(n > 0, mae, nan).float().cpu(),
        "rmse": torch.where(n > 0, rmse, nan).float().cpu(),
        "offset": m["offset"].float().cpu(),
        "violations": m["violations"].float().cpu(),
        "counted": m["counted"].float().cpu(),
    }


class BandMatchedLoss(torch.nn.Module):
    """
    Training loss on bands matched by index (see match_bands): per structure, the weighted mean
    Huber loss over matched (k, band) pairs, with pair_weights (k-weight x Fermi emphasis x window
    taper); the mean over structures. The offset is chosen by the same weighted loss, without
    gradient; the gradient flows through the matched TB energies.

    Also returns the W1 metrics (no gradient), so it can stand in for WindowedBandLoss in the
    training loop.
    """

    def __init__(
        self,
        e_lo: float = -8.0,
        e_hi: float = 4.0,
        fermi_weight: float = 4.0,
        fermi_width: float = 1.0,
        huber_delta: float = 1.0,
        taper: float = 1.0,
        tb_pad: float = 50.0,
    ):
        super().__init__()
        self.w1 = WindowedBandLoss(
            e_lo, e_hi, fermi_weight=fermi_weight, fermi_width=fermi_width, pad_above=tb_pad
        )
        self.e_lo, self.huber_delta, self.taper, self.tb_pad = e_lo, huber_delta, taper, tb_pad
        self.fermi_weight, self.fermi_width = fermi_weight, fermi_width

    def forward(self, eps_tb: torch.Tensor, batch: dict) -> dict:
        with torch.no_grad():
            w1 = self.w1(eps_tb.detach(), batch)
        m = match_bands(
            eps_tb,
            batch,
            self.e_lo,
            self.taper,
            self.fermi_weight,
            self.fermi_width,
            self.huber_delta,
            self.tb_pad,
        )
        S, K, Bd = batch["eig"].shape
        t = eps_tb.gather(-1, m["j"].unsqueeze(1).expand(S, K, Bd))
        d = batch["eig"].to(t.dtype)
        kw = batch["kw"].to(t.dtype)
        with torch.no_grad():
            w = pair_weights(
                d,
                t.detach(),
                kw[..., None],
                kw.sum(-1)[:, None, None],
                self.e_lo,
                batch["e_max"].to(t.dtype)[:, None, None],
                self.taper,
                self.fermi_weight,
                self.fermi_width,
            )
            w = w * m["matched"].unsqueeze(1)
            w = w / w.sum((1, 2), keepdim=True).clamp(min=1e-12)  # weighted mean per structure
        diff = torch.where(w > 0, t - d, 0.0)  # padding: zero error, finite gradient
        per_s = (w * huber(diff, self.huber_delta)).sum((1, 2))
        return {"loss": per_s.mean(), "w1": w1["w1"], "w1_fermi": w1["w1_fermi"]}
