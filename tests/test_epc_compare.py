import numpy as np

from gpuq.epc import atomic_masses
from gpuq.epc_compare import epc_record


def synthetic_row(seed=0):
    rng = np.random.default_rng(seed)
    lattice = np.array([[3.0, 0.0, 0.0], [1.5, 2.6, 0.0], [1.5, 0.9, 2.5]])
    z = [14, 5]
    q_frac = np.array([[0, 0, 0], [0, -0.5, 0], [0, -0.5, -0.5], [0, 0, -0.5]])
    alat = np.linalg.norm(lattice[0])
    q_cart = alat * q_frac @ np.linalg.inv(lattice.T)
    nq, nm = 4, 6
    freqs = rng.uniform(100, 500, size=(nq, nm))
    disp = rng.normal(size=(nq, nm, 2, 3)) + 1j * rng.normal(size=(nq, nm, 2, 3))
    order = [0, 3, 1, 2]  # matdyn's q order
    lx_order = [0, 3, 1, 2]
    lam = rng.uniform(size=(nq, 10, nm))
    return (
        {
            "id": "x",
            "lattice": lattice.tolist(),
            "atomic numbers": z,
            "atom fractional coordinates": [[0, 0, 0], [0.25, 0.25, 0.25]],
            "q points": q_cart.tolist(),
            "q point lambdas": lam.tolist(),
            "frequencies": freqs.tolist(),
            "matdyn q points": q_cart[order].tolist(),
            "matdyn frequencies": freqs[order].tolist(),
            "matdyn eigenvectors real": disp[order].real.tolist(),
            "matdyn eigenvectors imag": disp[order].imag.tolist(),
            "lambda.x q points": (q_frac[lx_order] % 1.0).tolist(),  # its own order, other images
            "lambda.x q weights": [0.25, 0.75, 0.25, 0.75],
            "smearing (smearing)": (0.005 * np.arange(1, 11)).tolist(),
            "lambda (smearing)": None,
            "k grid x": 2,
            "k grid y": 2,
            "k grid z": 3,
        },
        q_frac,
        disp,
        lam,
    )


def test_epc_record_matches_modes_and_weights_by_q():
    row, q_frac, disp, lam = synthetic_row()
    rec = epc_record(row)
    np.testing.assert_allclose(rec["q"], q_frac, atol=1e-12)
    np.testing.assert_allclose(rec["lam"], lam)
    # modes are the matching q's displacements, mass-weighted and normalised
    M = atomic_masses([14, 5])
    for iq in range(4):
        e = disp[iq] * np.sqrt(M)[None, :, None]
        e /= np.linalg.norm(e.reshape(6, -1), axis=1)[:, None, None]
        np.testing.assert_allclose(rec["modes"][iq], e)
    # lambda.x order [0, 3, 1, 2] with weights [.25, .75, .25, .75] -> q order
    np.testing.assert_allclose(rec["weights"], np.array([0.25, 0.25, 0.75, 0.75]) / 2.0)
    assert rec["k_grid"] == (2, 2, 3)
    assert epc_record({**row, "k grid z": None})["k_grid"] is None


def test_epc_record_rejects_ragged_lambdas():
    row = synthetic_row()[0]
    row["q point lambdas"] = [row["q point lambdas"][0], row["q point lambdas"][1][:3]]
    assert epc_record(row) is None


def test_epc_record_rejects_missing_smearings():
    row = synthetic_row()[0]
    row["smearing (smearing)"] = None
    assert epc_record(row) is None


def test_epc_record_drops_unmatched_q():
    row = synthetic_row()[0]
    mq = np.array(row["matdyn q points"])
    mq[1] += 0.1  # matdyn's second q (the lambdas' last) has no partner
    row["matdyn q points"] = mq.tolist()
    rec = epc_record(row)
    assert len(rec["q"]) == 3 and rec["weights"] is None


def test_degenerate_groups():
    from gpuq.epc_compare import degenerate_groups

    labels = degenerate_groups(np.array([300.0, 100.0, 100.4, 300.5, 200.0]))
    assert labels.tolist() == [2, 0, 0, 2, 1]


def test_summarize_sums_degenerate_modes_and_drops_unstable_structures():
    import polars as pl

    from gpuq.epc_compare import summarize

    rows = []
    for id_, freqs, w in [("a", [100.0, 100.0, 300.0], 1.0), ("b", [-50.0, 150.0, 200.0], 1.0)]:
        for nu, f in enumerate(freqs):
            rows.append(
                dict(
                    id=id_,
                    q_index=0,
                    q_weight=w,
                    mode=nu,
                    freq_cm=f,
                    group=[0, 0, 1][nu] if id_ == "a" else nu,
                    lambda_dft=0.1 * (nu + 1),
                    lambda_tb=0.2 * (nu + 1),
                )
            )
    metrics, groups, totals = summarize(pl.DataFrame(rows))
    a = groups.filter(pl.col("id") == "a").sort("group")
    np.testing.assert_allclose(a["lambda_dft"].to_numpy(), [0.3, 0.3])
    assert len(groups.filter(pl.col("id") == "b")) == 2  # the imaginary mode is left out
    assert totals["id"].to_list() == ["a"]  # b is unstable
    np.testing.assert_allclose(totals["lambda_tb"].to_numpy(), [1.2])
    assert {"omega_log_dft", "tc_dft", "omega_log_tb", "tc_tb"} <= set(totals.columns)
    assert totals["tc_tb"][0] > totals["tc_dft"][0] > 0  # lambda 1.2 vs 0.6, same frequencies


def test_stored_smearing_matches_within_tolerance():
    from gpuq.epc import RY_EV
    from gpuq.epc_compare import stored_smearing

    smear = 0.005 * np.arange(1, 11)
    i, ev = stored_smearing(smear, 0.27)
    assert i == 3 and abs(ev - 0.02 * RY_EV) < 1e-12
    assert stored_smearing(smear, 0.68)[0] == 9
    assert stored_smearing(smear, 0.1) is None  # between 0.068 and 0.136 eV


def test_allen_dynes_tc():
    from gpuq.epc import allen_dynes_tc

    # one q, two modes: lambda = 0.41 split over 300 and 400 cm^-1
    lam = np.array([[0.2, 0.21, 0.0]])
    f = np.array([[300.0, 400.0, 10.0]])  # the 10 cm^-1 mode is neglected
    out = allen_dynes_tc(lam, f, np.array([1.0]), mu_star=0.1)
    w_log = np.exp((0.2 * np.log(300) + 0.21 * np.log(400)) / 0.41) * 1.438776877
    assert abs(out["lambda"] - 0.41) < 1e-12 and abs(out["omega_log"] - w_log) < 1e-9
    expect = w_log / 1.2 * np.exp(-1.04 * 1.41 / (0.41 - 0.1 * (1 + 0.62 * 0.41)))
    assert abs(out["tc"] - expect) < 1e-9
    # too weak to beat mu*
    assert allen_dynes_tc(np.array([[0.1]]), np.array([[300.0]]), np.array([1.0]))["tc"] == 0.0
    # q weights are normalised
    two = allen_dynes_tc(np.vstack([lam, lam]), np.vstack([f, f]), np.array([3.0, 1.0]), 0.1)
    assert abs(two["tc"] - out["tc"]) < 1e-9
