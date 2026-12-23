# X-MACE

**Excited-state MACE**: machine-learned potentials for several electronic states at
once — energies and forces of every state, non-adiabatic couplings (NACs),
spin–orbit couplings (SOCs), permanent and transition dipoles and oscillator
strengths — for non-adiabatic dynamics with SHARC or ASE and absorption spectra.

X-MACE is built on [MACE](https://github.com/ACEsuit/mace). Every state is the
energy of a ground-state MACE model (the *backbone*) plus a learned per-state
correction, so any MACE architecture or foundation model can carry excited states.

## Pretrained models

Pretrained X-MACE foundation models are on Hugging Face:
[RhyanBarrett/X-MACE-foundations](https://huggingface.co/RhyanBarrett/X-MACE-foundations).
They are fine-tuned from MACE-POLAR-1-S on ADC(2) and TD-DFT excited-state data (one
head per level of theory) and give energies and forces of S0 and the lowest singlet
states of organic molecules. Use them directly or as a starting point for fine-tuning:

    pip install graph_longrange huggingface_hub

```python
from huggingface_hub import hf_hub_download
from mace.calculators import ExcitedMACECalculator

path = hf_hub_download("RhyanBarrett/X-MACE-foundations", "xmace-leh-threehead-v1.model")
calc = ExcitedMACECalculator(path, device="cuda", head="adc2")
```

The models are for non-commercial use only (they inherit the licence of MACE-POLAR-1).
If you use them, please cite arXiv:2604.12699; see the model card for all citations.


## Features

* **Two models.** `ExcitedMACE` (one readout per state) and
  `AutoencoderExcitedMACE` (states ordered via a permutation-invariant latent
  eigenvalue problem; smooth crossings).
* **Physics built in.** Smooth NACs (NAC × ΔE), phase-free losses and metrics, any
  spin multiplicities (singlets … quintets, doublets, quartets) with exactly
  degenerate M_S components, Wigner–Eckart spin–orbit couplings (the full
  M_S-resolved SOC matrix from one coupling vector per pair of states), polar and
  axial couplings for planar molecules, ZBL core repulsion.
* **Any backbone and foundation model.** `ScaleShiftMACE`, `MACE`, `MACELES`,
  `PolarMACE`, `MagneticScaleShiftMACE`, from scratch or from MACE-MP/MPA/OMAT/MATPES,
  MACE-OFF, MACE-OMOL, MACE-MH-1 and MACE-POLAR-1; shared or state-specific
  electrostatics; optional Psiformer-style global attention over all atoms of a
  molecule, for excited states of large molecules beyond the receptive field.
* **Fine-tuning.** Full fine-tuning, frozen layers, per-group learning rates, LoRA,
  multi-head fine-tuning with replay and pseudolabels; a trained X-MACE model is
  itself a foundation (continue on more data, or transfer to new states).
* **Size-consistent excitation energies.** `LEHExcitedMACE` takes them from a local
  excitation Hamiltonian (LEH-MACE, Friederich 2026): separated molecules give the
  union of their spectra, and larger molecules are assembled from local pieces;
  optionally with the ground state in the matrix.
* **Heads.** Several excited-state and ground-state data sets (different methods,
  numbers of states or multiplicities) in one model.
* **Scale.** Multi-GPU data-parallel training, sharded HDF5 data, restartable runs,
  and a recipe for training an excited-state foundation model
  ([`foundation/`](foundation/README.md)).
* **Dynamics.** ASE calculator (all states, committees), and a SHARC 4.1 interface
  (`scripts/sharc/SHARC_MACE.py`, `sharc.x` and pysharc).

## Installation

```bash
git clone https://github.com/rhyan10/X-MACE.git && cd X-MACE
pip install -e ".[test]"          # Python >= 3.11, PyTorch >= 2.5
```

Optional, for some backbones and options:

```bash
pip install "git+https://github.com/ChengUCB/les.git@fadfb0ca3b89ed371e5de6b383f4425defabd4a8"  # MACELES
pip install graph_longrange       # MACE-POLAR-1 / PolarMACE
pip install "sphericart[torch]"   # magnetic models
pip install schedulefree          # --optimizer=schedulefree
```

The Python package is `mace` (X-MACE keeps the MACE library intact), so it replaces
an installed `mace-torch`; use a separate environment if you need both.

## Quick start

Data: extended XYZ with `REF_energy` `[S]`, `REF_forces` `[n_atoms, S, 3]` and,
optionally, `REF_nacs`, `REF_socs`, `REF_dipoles` in `atoms.info`.

```bash
# train: 3 singlets + 2 triplets, NACs, SOCs, dipoles, starting from MACE-OFF
mace_run_train --name=mol --model=ExcitedMACE --states="3 0 2" \
    --compute_nacs --compute_socs --compute_dipoles \
    --train_file=train.xyz --valid_fraction=0.1 --test_file=test.xyz --E0s=average \
    --foundation_model=small_off --max_num_epochs=200 --device=cuda

# evaluate
mace_eval_configs --configs=test.xyz --model=mol.model --output=pred.xyz
```

```python
from mace.calculators import ExcitedMACECalculator
calc = ExcitedMACECalculator("mol.model", state=1)     # ASE: energy/forces of S1
atoms.calc = calc
atoms.get_potential_energy()
calc.results["energies"], calc.results["nacs"], calc.results["soc_matrix"]
```

Several GPUs:

```bash
torchrun --standalone --nproc_per_node=4 -m mace.cli.run_train --distributed --launcher=torchrun ...
```

## Documentation

* [`XMACE.md`](XMACE.md) — the full reference: data layout, multiplicities and SOCs,
  every option, backbones, heads, foundation models, fine-tuning, multi-GPU,
  evaluation, SHARC.
* [`tutorials/xmace/`](tutorials/xmace/README.md) — nine notebooks in four parts:
  concepts; data, training and fine-tuning foundation models; using models and
  surface hopping with SHARC; more data, oscillator strengths and more models.
* [`foundation/`](foundation/README.md) — training an excited-state foundation
  model on many data sets (scripts, configs, SLURM, dry run).

## Tests

```bash
pytest tests                       # ~20 min on a CPU
pytest tests -m "not slow"         # unit tests only, ~5 min
source $SHARC/sharcvars.sh && pytest tests/test_sharc_real.py   # with a SHARC installation
```

## Relation to MACE

X-MACE contains the MACE library (from ACEsuit/mace `develop`, commit `7215fadd`)
with the excited-state code added: `mace/modules/{excited,excited_loss,spin_states}.py`,
`mace/data/{excited,sharc_labels}.py`, `mace/calculators/{excited,sharc_calculator}.py`,
and hooks in the training,
evaluation and preprocessing scripts. Ground-state MACE models train and run as in
MACE.

## References

If you use X-MACE, please cite the X-MACE papers:

```bibtex
@article{barrett2025transferable,
  title={Transferable machine learning potential X-MACE for excited states using integrated DeepSets},
  author={Barrett, Rhyan and Ortner, Christoph and Westermayr, Julia},
  journal={arXiv preprint arXiv:2502.12870},
  year={2025}
}

@article{barrett2026transferable,
  title={Transferable excited-state dynamics enable screening of fluorescent protein chromophores},
  author={Barrett, Rhyan and Wesely, Sophia and Westermayr, Julia},
  journal={arXiv preprint arXiv:2604.12699},
  year={2026}
}
```

and MACE:

```bibtex
@inproceedings{Batatia2022mace,
  title={{MACE}: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields},
  author={Ilyes Batatia and David Peter Kovacs and Gregor N. C. Simm and Christoph Ortner and Gabor Csanyi},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022},
  url={https://openreview.net/forum?id=YPpSngE-ZU}
}

@misc{Batatia2022Design,
  title = {The Design Space of E(3)-Equivariant Atom-Centered Interatomic Potentials},
  author = {Batatia, Ilyes and Batzner, Simon and Kov{\'a}cs, D{\'a}vid P{\'e}ter and Musaelian, Albert and Simm, Gregor N. C. and Drautz, Ralf and Ortner, Christoph and Kozinsky, Boris and Cs{\'a}nyi, G{\'a}bor},
  year = {2022},
  eprint = {2205.06643},
  archiveprefix = {arXiv}
}
```

With `LEHExcitedMACE`, please also cite the local excitation Hamiltonian:

```bibtex
@article{friederich2026leh,
  title={Toward universal excited-state machine-learned potentials: a local excitation Hamiltonian for size consistency and transferability},
  author={Friederich, Pascal},
  journal={arXiv preprint arXiv:2611.11019},
  year={2026}
}
```

Foundation models come with their own licenses and references (see their release
pages); SHARC is distributed separately.

## License

MIT License (see [LICENSE.md](LICENSE.md)), as MACE.
