"""
Band-structure loss that needs no band matching.

At each k-point, compare the cumulative state counts inside the energy window (e_lo, e_max]:

    N(E) = #{bands with e_lo < eps <= E}

and integrate w(E) |N_TB(E) - N_DFT(E)| dE over the window. For equal counts (and w = 1) this is
the 1D Wasserstein (earth mover's) distance between the two sets of band energies: the total
distance bands must move to match. Dividing by the number of DFT states in the window gives an
average band error in eV per state. It is invariant to band ordering/crossings, ignores spare TB
bands outside the window, and penalises missing or extra bands inside it.

Memory: counts come from searchsorted on the (sorted) eigenvalues, so nothing of size
bands x grid is built. The gradient is supplied analytically: raising a TB band eps_i by d
changes the integral by +w(eps_i) d if N_TB - N_DFT <= 0 just above eps_i, else -w(eps_i) d,
where N_TB just above the i-th sorted band is counted by rank, so degenerate bands split
correctly (the lower one is pulled down, the upper one up, as needed).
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
    ):
        super().__init__()
        n = int(math.ceil((e_hi - e_lo) / de)) + 1
        self.e_lo, self.de = e_lo, (e_hi - e_lo) / (n - 1)
        self.fermi_weight, self.fermi_width = fermi_weight, fermi_width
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
        top = (mask.sum(-1).long() - 1).clamp(min=0)  # grid index of e_max
        n_dft = self.counts(batch["eig"])
        n_states = n_dft.gather(-1, top[:, None, None].expand(-1, K, 1)).squeeze(-1).float()
        denom = (kw * n_states).sum(-1).clamp(min=1e-3)  # (S,)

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
        loss = value + surrogate - surrogate.detach()

        w1 = (kw * err.sum(-1)).sum(-1) / denom  # eV per state, per structure
        # integral of |N_TB - N_DFT| over E_F +- 1 eV, k-averaged (eV x states; 0 = perfect)
        near = (self.grid.abs() <= 1.0).float()
        w1_fermi = (kw * (err * near).sum(-1)).sum(-1) / kw.sum(-1).clamp(min=1e-6)
        return {"loss": loss, "w1": w1, "w1_fermi": w1_fermi}
