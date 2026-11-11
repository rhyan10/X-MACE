"""Regression tests of fixed bugs: total charge and spin reaching the backbone from
the calculators and SHARC, SHARC labels without couplings, E0s without energies and
the scaling of preprocessed excited-state data."""

import logging
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import build_excited  # pylint: disable=import-error
from test_excited_calculators import (  # pylint: disable=import-error
    _interface,
    _load_sharc_interface,
)

from mace import data
from mace.calculators import ExcitedMACECalculator
from mace.calculators.excited import evaluate_excited_configs
from mace.calculators.sharc_calculator import BOHR_TO_ANGSTROM, SharcCalculator
from mace.data.sharc_labels import labels_from_sharc
from mace.tools import AtomicNumberTable


def _recording_model(**kwargs):
    """An excited-state model that records the total charge and spin of its inputs."""
    torch.manual_seed(5)
    model = build_excited(**kwargs)
    seen = []

    def hook(_module, args, kwargs_):
        inputs = args[0] if args else kwargs_["data"]
        seen.append(
            (
                inputs["total_charge"].detach().cpu().tolist(),
                inputs["total_spin"].detach().cpu().tolist(),
            )
        )

    model.register_forward_pre_hook(hook, with_kwargs=True)
    return model, seen


def test_calculator_passes_total_charge_and_spin(molecules):
    model, seen = _recording_model()
    calc = ExcitedMACECalculator(model_paths=None, models=[model])
    atoms = molecules[0].copy()
    atoms.info.update({"total_charge": -1.0, "total_spin": 2.0})
    atoms.calc = calc
    atoms.get_potential_energy()
    assert seen[-1] == ([-1.0], [2.0])
    # the MACECalculator convention (atoms.info "charge" and "spin") is read too
    atoms = molecules[1].copy()
    atoms.info.update({"charge": 1, "spin": 3})
    atoms.calc = calc
    atoms.get_potential_energy()
    assert seen[-1] == ([1.0], [3.0])
    # neither: neutral singlet
    atoms = molecules[2].copy()
    atoms.calc = calc
    atoms.get_potential_energy()
    assert seen[-1] == ([0.0], [1.0])


def test_evaluate_excited_configs_passes_total_charge_and_spin(molecules):
    model, seen = _recording_model()
    frames = [atoms.copy() for atoms in molecules[:2]]
    frames[0].info.update({"total_charge": 2.0, "total_spin": 3.0})
    evaluate_excited_configs(model, frames, batch_size=2)
    assert seen[-1] == ([2.0, 0.0], [3.0, 1.0])


def test_sharc_calculator_charge_and_spin(molecules):
    model, seen = _recording_model(n_states=3, states=[1, 0, 2], soc_mode="spin_orbit")
    calc = ExcitedMACECalculator(model_paths=None, models=[model])
    coords = molecules[0].positions / BOHR_TO_ANGSTROM
    symbols = molecules[0].get_chemical_symbols()
    sharc = SharcCalculator(symbols, None, calculator=calc, states=[1, 0, 2], charge=1)
    sharc.calculate(coords)
    assert seen[-1] == ([1.0], [1.0])  # lowest multiplicity requested: singlet
    doublets = build_excited(n_states=2, states=[0, 2], nacs=False, socs=False)
    seen_doublets = []
    doublets.register_forward_pre_hook(
        lambda _m, args: seen_doublets.append(float(args[0]["total_spin"][0]))
    )
    sharc = SharcCalculator(
        symbols,
        None,
        calculator=ExcitedMACECalculator(model_paths=None, models=[doublets]),
        states=[0, 2],
    )
    sharc.calculate(coords)
    assert seen_doublets[-1] == 2.0


def test_sharc_interface_passes_charge(monkeypatch, molecules, tmp_path):
    module = _load_sharc_interface(monkeypatch)
    path = tmp_path / "excited.model"
    torch.save(build_excited(), path)
    coords = molecules[0].positions / BOHR_TO_ANGSTROM
    interface = _interface(module, path, [3], coords, ["energy", "forces"])
    assert (interface.calculator.charge, interface.calculator.spin) == (0.0, 1.0)
    interface.QMin.molecule["charge"] = [-1, 0, -1]  # SHARC: one per multiplicity
    interface.QMin.template["spin"] = 1
    interface.setup_interface()
    assert interface.calculator.charge == -1.0
    info = interface.calculator.molecule.info
    assert (info["total_charge"], info["total_spin"]) == (-1.0, 1.0)


def test_sharc_labels_without_couplings():
    """One state per multiplicity (S0 and T1): no same-multiplicity pairs."""
    states = [1, 0, 1]
    n_atoms = 2
    h = np.diag([0.0, 0.1, 0.1, 0.1]).astype(complex)
    grad = np.zeros((4, n_atoms, 3))
    nacdr = np.zeros((4, 4, n_atoms, 3))
    dm = np.zeros((3, 4, 4))
    labels = labels_from_sharc(states, h, grad=grad, nacdr=nacdr, dm=dm)
    assert labels["nacs"].shape == (n_atoms, 0, 3)
    assert labels["dipoles"].shape == (2, 3)


def test_average_e0s_without_energies_warns(caplog):
    config = data.Configuration(
        atomic_numbers=np.array([1, 8]),
        positions=np.zeros((2, 3)),
        properties={"oscillator_strengths": np.array([0.1])},
        property_weights={},
    )
    with caplog.at_level(logging.WARNING):
        e0s = data.compute_average_E0s([config], AtomicNumberTable([1, 8]))
    assert e0s == {1: 0.0, 8: 0.0}
    assert "No training configurations with energies" in caplog.text


@pytest.mark.slow
def test_preprocess_honours_no_scaling(tmp_path):
    import json  # pylint: disable=import-outside-toplevel

    import ase.io  # pylint: disable=import-outside-toplevel
    from excited_data import (  # pylint: disable=import-error,import-outside-toplevel
        make_excited_configs,
    )

    from tests.helpers import (  # pylint: disable=import-outside-toplevel
        run_mace_train,
    )

    ase.io.write(tmp_path / "train.xyz", make_excited_configs(12, 3, seed=1))
    run_mace_train(
        {
            "train_file": str(tmp_path / "train.xyz"),
            "valid_fraction": 0.2,
            "h5_prefix": str(tmp_path / "h5") + "/",
            "r_max": 4.0,
            "E0s": "average",
            "n_energies": 3,
            "seed": 1,
            "num_process": 1,
            "compute_statistics": None,
            "scaling": "no_scaling",
        },
        script=Path(__file__).resolve().parents[1]
        / "mace"
        / "cli"
        / "preprocess_data.py",
    )
    statistics = json.loads((tmp_path / "h5" / "statistics.json").read_text())
    assert statistics["std"] == 1.0
    assert statistics["mean"] == [0.0, 0.0, 0.0]
