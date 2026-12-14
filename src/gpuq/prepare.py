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


if __name__ == "__main__":
    main()
