"""gpuq-prepare: build the training parquet from the epcdata xml auxiliary dataset."""

import argparse

from gpuq.data import prepare_dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/bands.parquet")
    p.add_argument(
        "--e-hi",
        type=float,
        default=4.0,
        help="window top, eV relative to E_F (e_max, the top of the complete DFT spectrum, is "
        "capped at this)",
    )
    p.add_argument("--max-atoms", type=int, default=64)
    p.add_argument("--limit", type=int, default=None, help="random subset of structures")
    a = p.parse_args()

    import os

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    prepare_dataset(a.out, e_hi=a.e_hi, max_atoms=a.max_atoms, limit=a.limit)


def main_epc():
    """gpuq-prepare-epc: the DFT phonons and lambda_qnu of epcdata, for training on the EPC."""
    p = argparse.ArgumentParser(description=main_epc.__doc__)
    p.add_argument("--out", default="data/epc.parquet")
    p.add_argument("--bands", default="data/bands.parquet", help="band data (for its split)")
    p.add_argument("--max-atoms", type=int, default=16)
    a = p.parse_args()

    import os

    from gpuq.epc_data import prepare_epc

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    prepare_epc(a.out, a.bands, a.max_atoms)


if __name__ == "__main__":
    main()
