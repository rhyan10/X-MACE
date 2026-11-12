"""Global (Psiformer-style) self-attention on the adapter features: identity when new,
symmetries, batching, forces, non-locality beyond the receptive field, TorchScript, old
models, and the command line (from scratch, added to a trained model, kept)."""

import json

import ase
import ase.io
import numpy as np
import pytest
import torch
from conftest import atoms_to_batch, build_excited  # pylint: disable=import-error
from e3nn import o3
from e3nn.util import jit
from excited_data import make_excited_configs  # pylint: disable=import-error

from mace.modules.global_attention import GlobalAttentionBlock
from tests.helpers import run_mace_train

BOTH = [False, True]  # autoencoder


def _trained_attention(model, size=0.3, seed=7):
    """Random output weights, as after training (new blocks are the identity)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for block in model.attention:
            for weight in (
                block.output.weight,
                block.mlp_scalars.weight,
                block.mlp_vectors.weight,
                block.distance_weights.weight,
            ):
                weight.copy_(
                    size * torch.randn(weight.shape, generator=generator).to(weight)
                )
    return model


def _model(autoencoder=False, layers=2, **kwargs):
    torch.manual_seed(4)
    return _trained_attention(
        build_excited(autoencoder=autoencoder, attention_layers=layers, **kwargs)
    )


def _out(model, atoms_list):
    return model(atoms_to_batch(atoms_list, None).to_dict())


def _moved(atoms_list, rotation=None, shift=None, permute=None):
    out = []
    for atoms in atoms_list:
        positions = atoms.positions.copy()
        if rotation is not None:
            positions = positions @ rotation.T
        if shift is not None:
            positions = positions + shift
        symbols = atoms.get_chemical_symbols()
        if permute is not None:
            positions = positions[permute]
            symbols = [symbols[i] for i in permute]
        out.append(ase.Atoms(symbols, positions=positions))
    return out


def _pair(a, b, offset, rotation=None):
    """Molecule b (rotated) next to molecule a, as one molecule."""
    positions_b = b.positions - b.positions.mean(axis=0)
    if rotation is not None:
        positions_b = positions_b @ rotation.T
    return ase.Atoms(
        a.get_chemical_symbols() + b.get_chemical_symbols(),
        positions=np.concatenate([a.positions, positions_b + offset]),
    )


@pytest.mark.parametrize("autoencoder", BOTH)
def test_new_attention_is_the_identity(molecules, autoencoder):
    torch.manual_seed(1)
    plain = build_excited(autoencoder=autoencoder)
    with_attention = build_excited(autoencoder=autoencoder, attention_layers=2)
    result = with_attention.load_state_dict(plain.state_dict(), strict=False)
    assert all(key.startswith("attention.") for key in result.missing_keys)
    assert not result.unexpected_keys
    out, out_a = _out(plain, molecules), _out(with_attention, molecules)
    for key in ("energy", "forces", "nacs", "socs", "dipoles"):
        torch.testing.assert_close(out_a[key], out[key])
    # adding attention to a model changes nothing either
    plain.add_attention(1)
    torch.testing.assert_close(_out(plain, molecules)["energy"], out["energy"])
    assert plain.attention_config["layers"] == 1


@pytest.mark.parametrize("autoencoder", BOTH)
def test_symmetries(molecules, autoencoder):
    model = _model(autoencoder)
    out = _out(model, molecules)
    reference = _out(build_excited(autoencoder=autoencoder), molecules)
    assert (out["energy"] - reference["energy"]).abs().max() > 1e-3  # attention acts
    rotation = o3.rand_matrix().numpy()
    perm = [2, 0, 3, 1]
    moved = _moved(molecules, rotation, np.array([3.0, -1.0, 2.0]), perm)
    out_r = _out(model, moved)
    R = torch.tensor(rotation)
    index = torch.cat([torch.tensor(perm) + 4 * g for g in range(len(molecules))])
    torch.testing.assert_close(out_r["energy"], out["energy"])
    torch.testing.assert_close(out_r["socs"], out["socs"])
    torch.testing.assert_close(out_r["forces"], out["forces"][index] @ R.T)
    torch.testing.assert_close(out_r["nacs"], out["nacs"][index] @ R.T)
    torch.testing.assert_close(out_r["dipoles"], out["dipoles"] @ R.T)
    # inversion: energies invariant, permanent dipoles polar
    out_i = _out(model, _moved(molecules, -np.eye(3)))
    torch.testing.assert_close(out_i["energy"], out["energy"])
    n_states = out["energy"].shape[1]
    torch.testing.assert_close(
        out_i["dipoles"][:, :n_states], -out["dipoles"][:, :n_states]
    )


@pytest.mark.parametrize("autoencoder", BOTH)
def test_batching_matches_single_molecules(molecules, autoencoder):
    """Molecules of different sizes in one batch: attention stays within each one."""
    model = _model(autoencoder)
    bare = _moved(molecules)
    frames = [bare[0], _pair(bare[1], bare[2], [6.0, 0, 0]), bare[3]]
    together = _out(model, frames)
    start = 0
    for g, atoms in enumerate(frames):
        alone = _out(model, [atoms])
        n = len(atoms)
        torch.testing.assert_close(alone["energy"][0], together["energy"][g])
        torch.testing.assert_close(alone["dipoles"][0], together["dipoles"][g])
        torch.testing.assert_close(
            alone["forces"], together["forces"][start : start + n]
        )
        torch.testing.assert_close(alone["nacs"], together["nacs"][start : start + n])
        start += n


@pytest.mark.parametrize("autoencoder", BOTH)
def test_forces_match_finite_differences(molecules, autoencoder):
    model = _model(autoencoder)
    atoms = _pair(*_moved(molecules[:2]), [5.0, 1.0, 0.0])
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


def test_sees_beyond_the_receptive_field(molecules):
    """A molecule and a water 15 or 40 A away (receptive field 3 x 4 A): without
    attention the features of the molecule's atoms, which every readout reads, do not
    depend on how far away or how turned the water is; with attention they do (through
    distances and orientations), and so do the energies."""
    torch.manual_seed(4)
    plain = build_excited()
    model = _model()
    no_distance = _model(attention_distance=False)
    a = _moved(molecules[:1])[0]
    b = ase.Atoms("OHH", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    turn = o3.rand_matrix().numpy()
    far = _pair(a, b, [15.0, 0, 0])
    farther = _pair(a, b, [40.0, 0, 0])
    turned = _pair(a, b, [15.0, 0, 0], rotation=turn)

    def features(m, atoms):
        """Adapter features (after attention) of the molecule's atoms."""
        out = _out(m, [atoms])
        return out["node_feats"][: len(a)].detach(), out["energy"].detach()

    def change(m, first, second):
        (f1, e1), (f2, e2) = features(m, first), features(m, second)
        return float((f1 - f2).abs().max() / f1.abs().max()), float(
            (e1 - e2).abs().max()
        )

    assert change(plain, far, farther) == (0.0, 0.0)
    assert change(plain, far, turned) == (0.0, 0.0)
    for first, second in ((far, farther), (far, turned)):
        relative, energy = change(model, first, second)
        assert relative > 1e-3 and energy > 0.0
    # without the distance term the orientation is still seen, the distance is not
    assert change(no_distance, far, farther)[0] < 1e-12
    assert change(no_distance, far, turned)[0] > 1e-3


@pytest.mark.parametrize("autoencoder", BOTH)
def test_torchscript(molecules, autoencoder):
    model = _model(autoencoder)
    scripted = jit.compile(model)
    batch = atoms_to_batch(molecules, None)
    out = model(batch.to_dict())
    out_s = scripted(batch.clone().to_dict())
    for key in ("energy", "forces", "nacs", "socs", "dipoles"):
        torch.testing.assert_close(out_s[key], out[key])


def test_models_saved_without_attention_load(tmp_path, molecules):
    torch.manual_seed(2)
    model = build_excited()
    expected = _out(model, molecules)["energy"]
    del model._modules["attention"]  # pylint: disable=protected-access
    del model.attention_config
    torch.save(model, tmp_path / "old.model")
    loaded = torch.load(tmp_path / "old.model", weights_only=False)
    assert len(loaded.attention) == 0 and loaded.attention_config["layers"] == 0
    torch.testing.assert_close(_out(loaded, molecules)["energy"], expected)


def test_periodic_cells_and_bad_irreps_are_refused(molecules):
    model = _model()
    batch = atoms_to_batch(molecules, None).to_dict()
    batch["pbc"] = torch.ones_like(batch["pbc"]) if "pbc" in batch else torch.ones(1, 3)
    with pytest.raises(RuntimeError, match="molecules only"):
        model(batch)
    with pytest.raises(ValueError, match="Kx0e"):
        GlobalAttentionBlock(o3.Irreps("8x0e + 4x2e"))


# --------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------


def _params(tmp_path, **overrides):
    params = {
        "name": "att",
        "train_file": str(tmp_path / "train.xyz"),
        "valid_fraction": 0.2,
        "model": "ExcitedMACE",
        "n_energies": 3,
        "E0s": "average",
        "r_max": 4.0,
        "hidden_irreps": "8x0e + 8x1o",
        "MLP_irreps": "8x0e",
        "num_interactions": 2,
        "correlation": 2,
        "batch_size": 4,
        "max_num_epochs": 3,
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


def _losses(tmp_path, name):
    files = sorted((tmp_path / "results").glob(f"{name}*_train.txt"))
    return [
        json.loads(line)["loss"]
        for line in files[0].read_text().splitlines()
        if json.loads(line).get("mode") == "eval"
    ]


@pytest.mark.slow
def test_command_line(tmp_path):
    ase.io.write(tmp_path / "train.xyz", make_excited_configs(20, 3, seed=1))

    # from scratch
    run_mace_train(_params(tmp_path, name="scratch", excited_attention_layers=2))
    log = _log(tmp_path, "scratch")
    assert "global attention=2 layers" in log
    scratch = torch.load(tmp_path / "scratch.model", weights_only=False)
    assert scratch.attention_config == {
        "layers": 2,
        "heads": 4,
        "dim": 8,
        "distance": True,
    }
    losses = _losses(tmp_path, "scratch")
    assert np.isfinite(losses).all() and losses[-1] < losses[0]

    # added to a trained model without attention: starts from its predictions
    run_mace_train(_params(tmp_path, name="plain"))
    run_mace_train(
        _params(
            tmp_path,
            name="added",
            foundation_model=str(tmp_path / "plain.model"),
            excited_attention_layers=1,
            E0s="foundation",
            lr=0.001,
        )
    )
    assert "Adding 1 global attention layers" in _log(tmp_path, "added")
    added = torch.load(tmp_path / "added.model", weights_only=False)
    assert added.attention_config["layers"] == 1

    # a model with attention as foundation keeps it; changing it is refused
    params = _params(
        tmp_path,
        name="kept",
        foundation_model=str(tmp_path / "scratch.model"),
        E0s="foundation",
    )
    params.pop("compute_dipoles")  # other outputs: transfer to a new model
    run_mace_train(params)
    assert "Transfer from the excited-state foundation model" in _log(tmp_path, "kept")
    kept = torch.load(tmp_path / "kept.model", weights_only=False)
    assert kept.attention_config == scratch.attention_config
    result = run_mace_train(
        _params(
            tmp_path,
            name="changed",
            foundation_model=str(tmp_path / "scratch.model"),
            excited_attention_layers=1,
            E0s="foundation",
        ),
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "is kept as it is" in result.stdout + result.stderr
