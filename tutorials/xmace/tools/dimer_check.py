#!/usr/bin/env python
"""Size consistency of an excited-state model: dimers against their monomers.

    python dimer_check.py --model my.model --monomers test.xyz --distances 5 10 15 20

Pairs of monomers from the file (first with second, third with fourth, ...; or every
frame with itself with --identical) are placed side by side with the given gap between
their closest atoms, in random orientations. For two molecules that do not interact the
excited states of the pair are those of A together with those of B: the excitation
energies E_n - E_0 of the pair should be the lowest of the union of the monomers'
excitation energies, and E_0 of the pair the sum of the monomers' E_0. Prints, per
distance, the mean and largest deviation from that (eV). LEHExcitedMACE gives zero
beyond its receptive field; models that sum over the molecule do not.
"""

import argparse

import ase
import ase.io
import numpy as np
from scipy.spatial.transform import Rotation

from mace.calculators import ExcitedMACECalculator


def energies(calc, atoms):
    atoms = atoms.copy()
    atoms.calc = calc
    return np.asarray(calc.get_property("energies", atoms), dtype=float)


def place(a, b, gap, rng):
    """b next to a (along x) with the given gap between their closest atoms."""
    pa = a.positions - a.positions.mean(axis=0)
    pb = Rotation.random(random_state=rng).apply(b.positions - b.positions.mean(axis=0))
    shift = 0.0
    for _ in range(100):  # move b out until the closest atoms are gap apart
        d = np.linalg.norm(pa[:, None] - (pb + [shift, 0, 0])[None], axis=-1).min()
        if abs(d - gap) < 1e-6:
            break
        shift += gap - d
    return ase.Atoms(
        a.get_chemical_symbols() + b.get_chemical_symbols(),
        positions=np.concatenate([pa, pb + [shift, 0, 0]]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--monomers", required=True)
    parser.add_argument("--distances", type=float, nargs="+", default=[5, 10, 15, 20])
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument(
        "--identical", action="store_true", help="pair every frame with itself"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    calc = ExcitedMACECalculator(
        args.model, device=args.device, default_dtype="float64"
    )
    frames = [
        ase.Atoms(a.get_chemical_symbols(), positions=a.positions)
        for a in ase.io.read(args.monomers, ":")
    ]
    if args.identical:
        pairs = [(f, f) for f in frames[: args.pairs]]
    else:
        pairs = list(zip(frames[0::2], frames[1::2]))[: args.pairs]
    rng = np.random.default_rng(args.seed)
    single = {}
    print(
        f"{'gap (A)':>8} {'S0 sum: mean':>13} {'max':>8} {'excitations: mean':>18} {'max':>8}"
    )
    for gap in args.distances:
        s0_dev, exc_dev = [], []
        for a, b in pairs:
            for m in (a, b):
                if id(m) not in single:
                    single[id(m)] = energies(calc, m)
            ea, eb = single[id(a)], single[id(b)]
            pair = energies(calc, place(a, b, gap, rng))
            n = len(pair) - 1
            union = np.sort(np.concatenate([ea[1:] - ea[0], eb[1:] - eb[0]]))[:n]
            s0_dev.append(abs(pair[0] - ea[0] - eb[0]))
            exc_dev.append(np.abs(pair[1:] - pair[0] - union))
        exc = np.concatenate(exc_dev)
        print(
            f"{gap:8.1f} {np.mean(s0_dev):13.2e} {np.max(s0_dev):8.2e} "
            f"{exc.mean():18.2e} {exc.max():8.2e}"
        )


if __name__ == "__main__":
    main()
