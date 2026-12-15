import math

import torch

from gpuq.loss import WindowedBandLoss


def make_batch(S=2, K=3, B=10, seed=0, lo=-7.0, hi=3.0):
    """Sorted, well-separated bands spread across the window, >= 0.5 eV from its edges."""
    g = torch.Generator().manual_seed(seed)
    gaps = 0.3 + torch.rand(S, K, B, generator=g) * 0.5
    cum = gaps.cumsum(-1)
    eig = lo + 0.5 + (hi - lo - 1.0) * cum / cum[..., -1:]
    batch = {"eig": eig, "kw": torch.full((S, K), 1.0 / K), "e_max": torch.full((S,), 4.0)}
    return eig, batch


def test_exact_bands_cost_nothing_and_spare_bands_outside_are_free():
    eig, batch = make_batch()
    loss = WindowedBandLoss()
    assert loss(eig, batch)["w1"].max() < 1e-6
    spare = torch.cat([eig, torch.full((*eig.shape[:2], 3), 50.0)], dim=-1)
    assert loss(spare, batch)["w1"].max() < 1e-6


def test_w1_measures_a_rigid_shift_in_ev_per_state():
    eig, batch = make_batch()
    loss = WindowedBandLoss(de=0.001)
    w1 = loss(eig + 0.1, batch)["w1"]
    assert torch.allclose(w1, torch.full_like(w1, 0.1), atol=2e-3)


def test_missing_band_is_penalised():
    eig, batch = make_batch()
    loss = WindowedBandLoss()
    missing = eig.clone()
    missing[..., 3] = 50.0
    assert loss(torch.sort(missing, -1).values, batch)["w1"].min() > 0.1


def test_gradient_matches_finite_differences():
    eig, batch = make_batch(S=1, K=2, B=6, seed=1)
    loss = WindowedBandLoss(de=0.0005, fermi_weight=3.0)
    g = torch.Generator().manual_seed(2)
    tb = eig + 0.12 * torch.randn(eig.shape, generator=g)
    tb = torch.sort(tb, -1).values.requires_grad_(True)
    loss(tb, batch)["loss"].backward()
    h = 0.01
    for k in range(2):
        for i in range(6):
            up, dn = tb.detach().clone(), tb.detach().clone()
            up[0, k, i] += h
            dn[0, k, i] -= h
            fd = (loss(up, batch)["loss"] - loss(dn, batch)["loss"]) / (2 * h)
            assert torch.isclose(tb.grad[0, k, i], fd, rtol=0.1, atol=0.01), (k, i)


def test_gradient_descent_recovers_dft_bands():
    eig, batch = make_batch()
    loss = WindowedBandLoss()
    g = torch.Generator().manual_seed(3)
    x = (torch.rand(*eig.shape[:2], 14, generator=g) * 10 - 7).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.05)
    for step in range(600):
        for pg in opt.param_groups:
            pg["lr"] = 0.05 * (1 - step / 600) + 1e-3
        opt.zero_grad()
        loss(torch.sort(x, -1).values, batch)["loss"].backward()
        opt.step()
    assert loss(torch.sort(x, -1).values, batch)["w1"].max() < 0.05


def test_degenerate_tb_bands_are_split_towards_their_dft_partners():
    # DFT bands at -2 and 0; both TB bands degenerate at -1 -> lower pulled down, upper up
    batch = {
        "eig": torch.tensor([[[-2.0, 0.0]]]),
        "kw": torch.ones(1, 1),
        "e_max": torch.tensor([4.0]),
    }
    tb = torch.tensor([[[-1.0, -1.0]]], requires_grad=True)
    WindowedBandLoss(fermi_weight=0.0)(tb, batch)["loss"].backward()
    assert tb.grad[0, 0, 0] > 0  # descent moves it down
    assert tb.grad[0, 0, 1] < 0  # descent moves it up


def test_w1_per_state_is_bounded_by_the_window_even_with_no_dft_states():
    # A wide-gap case: no DFT states in the window at all, TB has spurious bands in it
    loss = WindowedBandLoss(e_lo=-8.0, e_hi=4.0, fermi_weight=0.0)
    batch = {
        "eig": torch.tensor([[[-20.0, 10.0]]]),
        "kw": torch.ones(1, 1),
        "e_max": torch.tensor([4.0]),
    }
    tb = torch.tensor([[[-7.9, -7.8, -7.7, 3.0]]])
    w1 = loss(tb, batch)["w1"]
    assert 0 < w1.item() <= 12.0


def test_missing_bands_are_pulled_back_into_the_window():
    loss = WindowedBandLoss(e_lo=-8.0, e_hi=4.0, fermi_weight=0.0)
    batch = {
        "eig": torch.tensor([[[-5.0, -1.0]]]),
        "kw": torch.ones(1, 1),
        "e_max": torch.tensor([4.0]),
    }
    # one TB band inside, one far below the window, one above, and padding: one band is missing
    tb = torch.tensor([[[-12.0, -1.0, 6.0, 100.0]]], requires_grad=True)
    out = loss(tb, batch)
    out["loss"].backward()
    assert out["pull"] > 0
    assert tb.grad[0, 0, 2] > 0  # the nearest outside band (2 eV above) is pulled down
    assert tb.grad[0, 0, 0] == 0  # only as many bands as are missing
    assert tb.grad[0, 0, 3] == 0  # padding is never pulled


def test_no_pull_without_a_deficit():
    eig, batch = make_batch()
    loss = WindowedBandLoss()
    extra = torch.cat([eig, torch.full((*eig.shape[:2], 2), -20.0)], -1)
    extra = torch.sort(extra, -1).values.requires_grad_(True)
    out = loss(extra, batch)
    out["loss"].backward()
    assert out["pull"] == 0
    assert (extra.grad[extra.detach() < -8] == 0).all()


def test_gradient_descent_recovers_bands_starting_outside_the_window():
    eig, batch = make_batch()
    loss = WindowedBandLoss()
    g = torch.Generator().manual_seed(4)
    # every TB band starts well below the window
    x = (torch.rand(*eig.shape[:2], 12, generator=g) * 4 - 16).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.1)
    for step in range(800):
        for pg in opt.param_groups:
            pg["lr"] = 0.1 * (1 - step / 800) + 1e-3
        opt.zero_grad()
        loss(torch.sort(x, -1).values, batch)["loss"].backward()
        opt.step()
    assert loss(torch.sort(x, -1).values, batch)["w1"].max() < 0.1


def test_band_matched_error_finds_the_offset_and_ignores_padding():
    from gpuq.loss import band_matched_error

    eig, batch = make_batch(S=1, K=3, B=6)
    deep = torch.full((1, 3, 2), -20.0)  # TB-only deep bands with no stored DFT partner
    pad = torch.full((1, 3, 2), 100.0)  # TB padding orbitals
    tb = torch.cat([deep, eig + 0.1, pad], -1)
    out = band_matched_error(tb, batch)
    assert out["offset"][0] == 2  # TB band i + 2 <-> DFT band i
    assert abs(out["mae"][0] - 0.1) < 1e-6 and abs(out["rmse"][0] - 0.1) < 1e-6


def test_band_matched_error_charges_a_band_in_the_gap_its_full_displacement():
    from gpuq.loss import band_matched_error

    eig, batch = make_batch(S=1, K=2, B=4)
    tb = eig.clone()
    tb[..., 3] = eig[..., 3] - 2.0
    tb = tb.sort(-1).values
    out = band_matched_error(tb, batch)
    assert out["offset"][0] == 0
    assert out["mae"][0] > 0.3


def test_band_matched_error_k_weights_and_dft_padding():
    from gpuq.loss import band_matched_error

    eig = torch.tensor([[[-1.0, 1.0, 1e3], [-1.0, 1.0, 1e3]]])
    tb = torch.tensor([[[-1.0, 1.0, 5.0], [-1.0, 2.0, 5.0]]])
    batch = {"eig": eig, "kw": torch.tensor([[0.75, 0.25]]), "e_max": torch.tensor([4.0])}
    out = band_matched_error(tb, batch)
    assert out["offset"][0] == 0 and out["violations"][0] == 0
    # pairs in the window: both bands at both k; only k=1 band 2 is off, by 1 eV
    assert abs(out["mae"][0] - 0.25 * 1.0 / 2) < 1e-6


def test_dft_bands_without_a_tb_partner_are_free_at_the_ends():
    from gpuq.loss import band_matched_error

    # DFT: a deep band (no TB partner), two in the window, one wholly above e_max
    eig = torch.tensor([[[-9.5, -2.0, 2.0, 5.0], [-9.0, -1.0, 3.5, 6.0]]])
    batch = {"eig": eig, "kw": torch.tensor([[0.5, 0.5]]), "e_max": torch.tensor([3.0])}
    tb = torch.tensor([[[-2.0, 2.0, 10.0], [-1.0, 3.5, 10.0]]])
    out = band_matched_error(tb, batch)
    assert out["offset"][0] == -1 and out["violations"][0] == 0
    assert out["mae"][0] < 1e-6  # the 10 vs 5-6 eV pair lies wholly outside the window


def test_a_spurious_tb_band_inside_the_window_is_charged():
    from gpuq.loss import band_matched_error

    # DFT: a deep band and two in the window. TB has the two window bands plus an extra band
    # at -7.5 eV, inside the window, with no DFT counterpart. It must be matched (DFT is complete
    # below e_max), so either it pairs with the deep band or it pushes the others off by one.
    eig = torch.tensor([[[-12.0, -3.0, 1.0]]])
    batch = {"eig": eig, "kw": torch.tensor([[1.0]]), "e_max": torch.tensor([3.0])}
    tb = torch.tensor([[[-7.5, -3.0, 1.0]]])
    out = band_matched_error(tb, batch)
    assert out["violations"][0] == 0 and out["offset"][0] == 0
    assert out["mae"][0] > 1.0  # the -7.5 vs -12 eV pair counts: the TB band is in the window


def test_band_matched_loss_is_zero_for_exact_bands_and_reports_w1():
    from gpuq.loss import BandMatchedLoss

    eig, batch = make_batch(S=2, K=3, B=6)
    deep = torch.full((2, 3, 1), -20.0)
    tb = torch.cat([deep, eig, torch.full((2, 3, 2), 100.0)], -1)
    out = BandMatchedLoss()(tb, batch)
    assert out["loss"] < 1e-10
    assert out["w1"].shape == (2,) and out["w1"].max() < 1e-6


def test_band_matched_loss_tapers_pairs_outside_the_window():
    from gpuq.loss import BandMatchedLoss

    # one band in the window off by 0.5 eV; a deep band off by 0.5 eV, 2 eV below the window
    eig = torch.tensor([[[-10.0, 0.0]]])
    batch = {"eig": eig, "kw": torch.tensor([[1.0]]), "e_max": torch.tensor([3.0])}
    tb = torch.tensor([[[-10.5, 0.5]]], requires_grad=True)
    BandMatchedLoss(fermi_weight=0.0, taper=1.0)(tb, batch)["loss"].backward()
    g = tb.grad[0, 0]
    # weight of the deep pair: taper at the nearer energy (-10 eV, 2 eV out) = exp(-4)
    assert abs(float(g[0] / g[1]) + math.exp(-4.0)) < 1e-4 * math.exp(-4.0)
    tb.grad = None
    BandMatchedLoss(fermi_weight=0.0, taper=0.0)(tb, batch)["loss"].backward()
    assert tb.grad[0, 0, 0] == 0 and tb.grad[0, 0, 1] > 0


def test_band_matched_loss_gradient_descent_recovers_dft_bands():
    from gpuq.loss import BandMatchedLoss

    eig, batch = make_batch(S=1, K=2, B=5)
    g = torch.Generator().manual_seed(2)
    tb = (eig + 0.8 * torch.randn(eig.shape, generator=g)).sort(-1).values.requires_grad_()
    loss_fn = BandMatchedLoss(fermi_weight=0.0)
    opt = torch.optim.Adam([tb], lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        loss_fn(tb.sort(-1).values, batch)["loss"].backward()
        opt.step()
    from gpuq.loss import band_matched_error

    assert band_matched_error(tb.sort(-1).values, batch)["mae"][0] < 0.02


def test_electron_count_fixes_the_offset_so_spare_tb_bands_cannot_park_on_semicore():
    from gpuq.loss import BandMatchedLoss, band_matched_error

    # DFT: one semicore band at -50 eV, then two valence bands. TB (no semicore in its basis)
    # has three bands and parks the spare one at -49 eV, on the semicore band, where the taper
    # makes the pair nearly free; its two valence bands sit 0.2 eV too low.
    eig = torch.tensor([[[-50.0, -3.0, 1.0]]])
    tb = torch.tensor([[[-49.0, -3.2, 0.8]]], requires_grad=True)
    batch = {"eig": eig, "kw": torch.tensor([[1.0]]), "e_max": torch.tensor([3.0])}
    searched = band_matched_error(tb, batch)
    assert searched["offset"][0] == 0 and searched["counted"][0] == 0  # the parking pays off
    # 6 DFT electrons (3 bands) against 4 the TB basis describes: one semicore band, offset -1
    batch |= {"n_electrons": torch.tensor([6]), "n_valence": torch.tensor([4])}
    counted = band_matched_error(tb, batch)
    assert counted["offset"][0] == -1 and counted["counted"][0] == 1
    # TB band 0 now pairs with the -3 eV valence band, and is pulled up towards it
    out = BandMatchedLoss()(tb, batch)
    out["loss"].backward()
    assert tb.grad[0, 0, 0] < 0
    # an unknown or odd count falls back to the search
    for n_v in (-1, 5):
        batch["n_valence"] = torch.tensor([n_v])
        assert band_matched_error(tb, batch)["counted"][0] == 0
