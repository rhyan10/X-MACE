#!/usr/bin/env python
"""Toy charge-transfer data for global attention (--excited_attention_layers).

Formaldehyde (donor) and water (acceptor) 13-30 A apart, beyond the receptive field of
message passing, in random orientations. S0 = 0, S1 = 3 - 14.4/R eV (a charge-transfer
state: Coulomb attraction of the separated charges, R the distance between the
fragment centroids), S2 = 4 eV; forces from the analytic gradient.

    python ct_toy.py            # writes train.xyz (240 frames) and test.xyz (60)
    common="--train_file=train.xyz --valid_fraction=0.1 --test_file=test.xyz \\
      --model=ExcitedMACE --n_energies=3 --E0s={6:0.0,8:0.0,1:0.0} --r_max=4.0 \\
      --hidden_irreps=8x0e+8x1o --MLP_irreps=16x0e --max_ell=2 --correlation=2 \\
      --batch_size=16 --max_num_epochs=80 --lr=0.01 --scaling=no_scaling \\
      --energy_weight=10 --forces_weight=10 --error_table=EnergyNacsDipoleMAE"
    mace_run_train --name=plain $common
    mace_run_train --name=attn  $common --excited_attention_layers=2

Without attention no atom sees the other molecule (receptive field 3 x 4 A = 12 A), so
S1 cannot follow R: the validation MAE of the energies stays at 50-85 meV. With two
attention layers it falls to about 5 meV within 45 epochs (CPU, float32).
"""

import ase
import ase.io
import numpy as np
from scipy.spatial.transform import Rotation

DONOR = (
    ["C", "O", "H", "H"],
    [[0, 0, 0], [1.21, 0, 0], [-0.55, 0.94, 0], [-0.55, -0.94, 0]],
)
ACCEPTOR = (["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])


def frame(rng):
    distance = rng.uniform(13.0, 30.0)
    donor = np.array(DONOR[1], dtype=float)
    acceptor = np.array(ACCEPTOR[1], dtype=float)
    donor = Rotation.random(random_state=rng).apply(donor - donor.mean(0))
    acceptor = Rotation.random(random_state=rng).apply(acceptor - acceptor.mean(0))
    direction = Rotation.random(random_state=rng).apply([1.0, 0.0, 0.0])
    positions = np.concatenate([donor, acceptor + distance * direction])
    energies = np.array([0.0, 3.0 - 14.4 / distance, 4.0])
    slope = 14.4 / distance**2  # dE1/dR
    n_donor, n_acceptor = len(donor), len(acceptor)
    forces = np.zeros((n_donor + n_acceptor, 3, 3))
    forces[:n_donor, 1] = slope * direction / n_donor
    forces[n_donor:, 1] = -slope * direction / n_acceptor
    atoms = ase.Atoms(DONOR[0] + ACCEPTOR[0], positions=positions)
    atoms.info["REF_energy"] = energies
    atoms.info["REF_forces"] = forces
    return atoms


def main():
    rng = np.random.default_rng(0)
    frames = [frame(rng) for _ in range(300)]
    ase.io.write("train.xyz", frames[:240])
    ase.io.write("test.xyz", frames[240:])
    s1 = [atoms.info["REF_energy"][1] for atoms in frames]
    print(f"train.xyz (240), test.xyz (60); S1 from {min(s1):.2f} to {max(s1):.2f} eV")


if __name__ == "__main__":
    main()
