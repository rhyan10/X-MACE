"""LEHExcitedMACE: excitation energies as eigenvalues of a local excitation Hamiltonian
(Friederich, arXiv:2611.11019). Size consistency (the spectrum of separated molecules is
the union of their spectra), the optional ground-state row, symmetries, forces,
batching, multiplicities, heads, TorchScript, calculators and the command line."""

import ase
import ase.io
import numpy as np
import pytest
import torch
from conftest import atoms_to_batch, model_config  # pylint: disable=import-error
from e3nn import o3
from e3nn.util import jit
from excited_data import make_excited_configs  # pylint: disable=import-error

from mace.calculators import ExcitedMACECalculator
from mace.calculators.sharc_calculator import BOHR_TO_ANGSTROM, SharcCalculator
from mace import modules
from mace.modules import LEHExcitedMACE
from mace.modules.excited import excited_head_layout
from tests.helpers import run_mace_train


def _leh(n_states=4, seed=0, ground_coupling=False, **kwargs):
    torch.manual_seed(seed)
    model = LEHExcitedMACE(
        **model_config(),
        n_energies=n_states,
        leh_ground_coupling=ground_coupling,
        leh_shift=kwargs.pop("leh_shift", [[3.0, 0.0, 2.0]]),
        **kwargs,
    )
    generator = torch.Generator().manual_seed(seed + 11)
    with torch.no_grad():  # as after training: S0 readout and ground couplings on
        for readout in model.readouts:
            last = getattr(readout, "linear_2", None) or getattr(readout, "linear")
            last.weight.copy_(0.3 * torch.randn(last.weight.shape, generator=generator))
        if ground_coupling:
            weight = model.leh_ground[0][-1].weight
            weight.copy_(0.5 * torch.randn(weight.shape, generator=generator))
    return model


def _bare(atoms_list):
    return [
        ase.Atoms(a.get_chemical_symbols(), positions=a.positions) for a in atoms_list
    ]


def _pair(a, b, offset=40.0):
    return ase.Atoms(
        a.get_chemical_symbols() + b.get_chemical_symbols(),
        positions=np.concatenate([a.positions, b.positions + [offset, 0.0, 0.0]]),
    )


def _out(model, atoms_list):
    return model(atoms_to_batch(atoms_list, None).to_dict())


@pytest.fixture(name="bare")
def fixture_bare():
    return _bare(make_excited_configs(4, n_states=3, seed=3))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_states": 4},
        {"n_states": 5, "states": [3, 0, 2], "leh_channels": 2},
        {"n_states": 4, "states": [0, 2, 0, 2]},  # doublets and quartets
    ],
)
def test_separated_molecules_give_the_union_of_their_spectra(bare, kwargs):
    model = _leh(**kwargs)
    a, b = bare[0], bare[1]
    out_a, out_b = _out(model, [a]), _out(model, [b])
    out_ab = _out(model, [_pair(a, b)])
    states = model.head_states[0]
    ground = next(m for m, n in enumerate(states) if n > 0)
    start = 0
    for m, n in enumerate(states):
        first = start + (1 if m == ground else 0)
        if start + n > first:
            # excitations of this multiplicity: the lowest of A's and B's together
            together = torch.cat(
                [
                    out_a["excitation_energy"][0, first : start + n],
                    out_b["excitation_energy"][0, first : start + n],
                ]
            )
            expected = torch.sort(together).values[: start + n - first]
            torch.testing.assert_close(
                out_ab["excitation_energy"][0, first : start + n],
                expected,
                atol=1e-10,
                rtol=0,
            )
        start += n
    # S0 is additive
    s0 = out_a["energy"][0, 0] + out_b["energy"][0, 0]
    torch.testing.assert_close(out_ab["energy"][0, 0], s0, atol=1e-8, rtol=0)


def test_identical_molecules_give_degenerate_states(bare):
    model = _leh(n_states=4)
    out = _out(model, [_pair(bare[0], bare[0])])
    single = _out(model, [bare[0]])
    exc = out["excitation_energy"][0]
    torch.testing.assert_close(exc[1], exc[2], atol=1e-10, rtol=0)
    torch.testing.assert_close(exc[1], single["excitation_energy"][0, 1])


def test_ground_state_row(bare):
    """Ground couplings start at zero (the paper's model); switched on, S0 and the
    excited states repel each other and separability holds approximately: the S0
    corrections of two separated molecules add up, their excitations nearly so."""
    torch.manual_seed(0)
    plain = _leh(n_states=4)
    coupled = _leh(n_states=4, ground_coupling=True)
    fresh = LEHExcitedMACE(
        **model_config(),
        n_energies=4,
        leh_ground_coupling=True,
        leh_shift=[[3.0]],
    )
    fresh.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        fresh.leh_ground[0][-1].weight.zero_()
    torch.testing.assert_close(_out(fresh, bare)["energy"], _out(plain, bare)["energy"])

    a, b = bare[0], bare[1]
    out_a, out_b = _out(coupled, [a]), _out(coupled, [b])
    out_ab = _out(coupled, [_pair(a, b)])
    correction = out_a["excitation_energy"][0, 0]
    assert correction < 0  # S0 pushed down by the excited states
    torch.testing.assert_close(
        out_ab["excitation_energy"][0, 0],
        correction + out_b["excitation_energy"][0, 0],
        atol=1e-3,
        rtol=0,
    )
    together = torch.sort(
        torch.cat(
            [
                out_a["excitation_energy"][0, 1:] - correction,
                out_b["excitation_energy"][0, 1:] - out_b["excitation_energy"][0, 0],
            ]
        )
    ).values[:3]
    pair = out_ab["excitation_energy"][0, 1:] - out_ab["excitation_energy"][0, 0]
    assert float((pair - together).abs().max()) < 0.05


@pytest.mark.parametrize("ground_coupling", [False, True])
def test_symmetries(bare, ground_coupling):
    model = _leh(n_states=4, ground_coupling=ground_coupling, compute_nacs=True)
    out = _out(model, bare)
    rotation = o3.rand_matrix().numpy()
    perm = [2, 0, 3, 1]
    moved = [
        ase.Atoms(
            [a.get_chemical_symbols()[i] for i in perm],
            positions=(a.positions @ rotation.T + [3.0, -1.0, 2.0])[perm],
        )
        for a in bare
    ]
    out_r = _out(model, moved)
    R = torch.tensor(rotation)
    index = torch.cat([torch.tensor(perm) + 4 * g for g in range(len(bare))])
    torch.testing.assert_close(out_r["energy"], out["energy"])
    torch.testing.assert_close(out_r["forces"], out["forces"][index] @ R.T)
    torch.testing.assert_close(out_r["nacs"], out["nacs"][index] @ R.T)
    inverted = [
        ase.Atoms(a.get_chemical_symbols(), positions=-a.positions) for a in bare
    ]
    torch.testing.assert_close(_out(model, inverted)["energy"], out["energy"])


@pytest.mark.parametrize("ground_coupling", [False, True])
def test_forces_match_finite_differences(bare, ground_coupling):
    model = _leh(n_states=4, ground_coupling=ground_coupling)
    atoms = _pair(bare[0], bare[1], offset=4.0)  # pair blocks between the molecules
    forces = _out(model, [atoms])["forces"].detach().numpy()
    h = 1e-5
    for atom in (0, 5):
        for xyz in range(3):
            energies = []
            for sign in (1, -1):
                displaced = atoms.copy()
                displaced.positions[atom, xyz] += sign * h
                energies.append(_out(model, [displaced])["energy"].detach().numpy()[0])
            fd = -(energies[0] - energies[1]) / (2 * h)
            np.testing.assert_allclose(forces[atom, :, xyz], fd, atol=1e-6, rtol=1e-5)


def test_batching_matches_single_molecules(bare):
    model = _leh(n_states=5, states=[3, 0, 2], ground_coupling=True)
    frames = [bare[0], _pair(bare[1], bare[2], offset=6.0), bare[3]]
    together = _out(model, frames)
    start = 0
    for g, atoms in enumerate(frames):
        alone = _out(model, [atoms])
        n = len(atoms)
        torch.testing.assert_close(alone["energy"][0], together["energy"][g])
        torch.testing.assert_close(
            alone["forces"], together["forces"][start : start + n]
        )
        start += n


def test_state_order_with_multiplicities(bare):
    """S0, S1, T1, T2: the triplets are S0 plus the eigenvalues of their own matrix."""
    model = _leh(n_states=4, states=[2, 0, 2])
    assert model.leh_num_blocks == 2 and model.leh_levels == 2
    out = _out(model, bare[:1])
    exc = out["excitation_energy"][0]
    assert float(exc[0]) == 0.0 and exc[2] <= exc[3]
    torch.testing.assert_close(out["energy"][0], out["energy"][0, 0] + exc)


def test_heads_and_head_selection(bare):
    layouts = [excited_head_layout(4), excited_head_layout(3, states=[1, 0, 2])]
    torch.manual_seed(5)
    config = model_config()
    config["atomic_energies"] = np.stack(
        [config["atomic_energies"], config["atomic_energies"] + 0.1]
    )
    backbone = modules.ScaleShiftMACE(
        **config,
        atomic_inter_scale=[1.0, 1.0],
        atomic_inter_shift=[0.0, 0.0],
        heads=["singlets", "triplets"],
    )
    model = LEHExcitedMACE(
        backbone=backbone,
        head_layouts=layouts,
        MLP_irreps=config["MLP_irreps"],
        gate=torch.nn.functional.silu,
        leh_shift=[[3.0], [0.0, 0.0, 2.0]],
    )
    assert model.leh_num_blocks == 2
    batch = atoms_to_batch(bare[:2], None).to_dict()
    batch["head"] = torch.tensor([1, 1])
    full = model(dict(batch))
    only = model.select_heads(["triplets"])
    batch["head"] = torch.tensor([0, 0])
    selected = only(dict(batch))
    torch.testing.assert_close(selected["energy"][:, :3], full["energy"][:, :3])


@pytest.mark.parametrize("ground_coupling", [False, True])
def test_torchscript_and_calculators(tmp_path, bare, ground_coupling):
    model = _leh(n_states=3, ground_coupling=ground_coupling, compute_nacs=True)
    batch = atoms_to_batch(bare, None)
    out = model(batch.to_dict())
    torch.save(model, tmp_path / "leh.model")
    scripted = jit.compile(torch.load(tmp_path / "leh.model", weights_only=False))
    out_s = scripted(batch.clone().to_dict())
    for key in ("energy", "forces", "nacs"):
        torch.testing.assert_close(out_s[key], out[key])
    calc = ExcitedMACECalculator(str(tmp_path / "leh.model"))
    atoms = bare[0].copy()
    atoms.calc = calc
    np.testing.assert_allclose(
        calc.get_property("energies", atoms), out["energy"][0].detach().numpy()
    )
    sharc = SharcCalculator(
        atoms.get_chemical_symbols(),
        str(tmp_path / "leh.model"),
        states=[3],
        properties=["energy", "forces", "nacs"],
    )
    result = sharc.calculate(atoms.positions / BOHR_TO_ANGSTROM)
    assert result["h"].shape == (3, 3) and result["nacdr"].shape == (3, 3, 4, 3)


def test_periodic_cells_are_refused(bare):
    model = _leh(n_states=3)
    batch = atoms_to_batch(bare, None).to_dict()
    batch["pbc"] = torch.ones_like(batch["pbc"])
    with pytest.raises(RuntimeError, match="molecules only"):
        model(batch)


# --------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------


def _params(tmp_path, **overrides):
    params = {
        "name": "leh",
        "train_file": str(tmp_path / "train.xyz"),
        "valid_fraction": 0.2,
        "model": "LEHExcitedMACE",
        "n_energies": 3,
        "E0s": "average",
        "r_max": 4.0,
        "hidden_irreps": "8x0e + 8x1o",
        "MLP_irreps": "8x0e",
        "num_interactions": 2,
        "correlation": 2,
        "batch_size": 4,
        "max_num_epochs": 4,
        "lr": 0.01,
        "device": "cpu",
        "default_dtype": "float64",
        "seed": 1,
        "work_dir": str(tmp_path),
        "compute_nacs": None,
        "compute_dipoles": None,
    }
    params.update(overrides)
    return params


def _log(tmp_path, name):
    return "\n".join(p.read_text() for p in (tmp_path / "logs").glob(f"{name}*.log"))


@pytest.mark.slow
def test_command_line(tmp_path):
    ase.io.write(tmp_path / "train.xyz", make_excited_configs(20, 3, seed=1))
    run_mace_train(_params(tmp_path, leh_ground_coupling=True))
    log = _log(tmp_path, "leh")
    assert "LEHExcitedMACE head 0: mean excitation energy" in log
    assert "ground state in the matrix" in log
    model = torch.load(tmp_path / "leh.model", weights_only=False)
    assert type(model).__name__ == "LEHExcitedMACE"
    assert model.leh_config["leh_ground_coupling"] is True
    assert (tmp_path / "leh_compiled.model").exists()

    # continue from it: all weights kept, its LEH options too
    run_mace_train(
        _params(
            tmp_path,
            name="more",
            foundation_model=str(tmp_path / "leh.model"),
            E0s="foundation",
            lr=0.001,
        )
    )
    assert "Continuing from the excited-state foundation model" in _log(
        tmp_path, "more"
    )
    more = torch.load(tmp_path / "more.model", weights_only=False)
    assert more.leh_config == model.leh_config

    # too many states for the rows of a four-atom molecule
    ase.io.write(tmp_path / "big.xyz", make_excited_configs(10, 6, seed=1))
    result = run_mace_train(
        _params(
            tmp_path,
            name="big",
            train_file=str(tmp_path / "big.xyz"),
            n_energies=6,
        ),
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "--leh_channels=2" in result.stdout + result.stderr


def test_float32_model_and_non_finite_features(bare):
    """float32 models diagonalise in float64 (float32 eigensolvers fail to converge for
    larger matrices); a non-finite matrix gives a clear error."""
    model = _leh(n_states=4, ground_coupling=True)
    reference = _out(model, bare)
    single = model.float()
    batch = atoms_to_batch(bare, None).to_dict()
    batch = {
        k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v
        for k, v in batch.items()
    }
    out = single(batch)
    assert out["energy"].dtype == torch.float32
    torch.testing.assert_close(
        out["energy"].double(), reference["energy"], atol=1e-4, rtol=1e-5
    )
    assert torch.isfinite(out["forces"]).all()
    with torch.no_grad():
        single.leh_onsite[0].weight.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="NaN or inf"):
        single(batch)
