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


def test_epc_record_rejects_ragged_lambdas():
    row = synthetic_row()[0]
    row["q point lambdas"] = [row["q point lambdas"][0], row["q point lambdas"][1][:3]]
    assert epc_record(row) is None


def test_epc_record_drops_unmatched_q():
    row = synthetic_row()[0]
    mq = np.array(row["matdyn q points"])
    mq[1] += 0.1  # matdyn's second q (the lambdas' last) has no partner
    row["matdyn q points"] = mq.tolist()
    rec = epc_record(row)
    assert len(rec["q"]) == 3 and rec["weights"] is None
