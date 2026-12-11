import numpy as np
import torch


def random_rotation(seed=0):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def sample(frac, lattice, z, kfrac):
    nk = len(kfrac)
    return {
        "id": "x",
        "z": np.asarray(z, dtype=np.int64),
        "frac": np.asarray(frac, dtype=np.float64),
        "lattice": np.asarray(lattice, dtype=np.float64),
        "kfrac": np.asarray(kfrac, dtype=np.float32),
        "kw": np.full(nk, 1.0 / nk, np.float32),
        "eig": np.zeros((nk, 1), np.float32),
        "e_max": np.float32(4.0),
    }


def bands(model, smp):
    from gpuq.data import collate

    b = collate([smp], model.cfg.neighbors)
    b = {
        k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.items()
    }
    with torch.no_grad():
        return model(b)[0]
