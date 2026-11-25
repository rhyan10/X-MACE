###########################################################################################
# LEHExcitedMACE: excitation energies as eigenvalues of a local excitation Hamiltonian
#
# The readout of LEH-MACE (P. Friederich, "Toward universal excited-state
# machine-learned potentials: a local excitation Hamiltonian for size consistency and
# transferability", arXiv:2611.11019, 2026; https://github.com/aimat-lab/LEH, MIT
# licence), on top of the X-MACE model (any backbone, heads, multiplicities, couplings).
#
# For every multiplicity of a head, a symmetric matrix with k rows per atom:
#
#   H_ii = eps0 + sym[ phi_on(h_i) ]                                (k x k onsite block)
#   H_ij = 1/2 [ f_c(r_ij) phi_pair(h_i, h_j, b(r_ij)) + (i <-> j)^T ]   (r_ij < r_c)
#
# h_i the invariant features of atom i (scalars of every backbone layer and of the
# adapter), b a Bessel basis, f_c a polynomial cutoff, eps0 the mean excitation energy
# of that multiplicity in the training data; optional soft bounds c tanh(x / c) on the
# blocks (12 eV onsite, 5 eV pair, as in the paper's production models). The sorted
# eigenvalues are the excitation energies from S0 (for other multiplicities: T1 - S0,
# ...); S0 itself is X-MACE's additive readout on the backbone energy:
#
#   E_S0 = E_backbone + sum_i readout_i,       E_n = E_S0 + lambda_n.
#
# Molecules farther apart than the receptive field give a block-diagonal matrix, so the
# predicted spectrum of the pair is exactly the union of the two spectra (size
# consistency), and excitations of a large molecule are assembled from local pieces.
#
# ground_coupling=True (not in the paper; its suggested extension) adds the ground
# state as one more row of the ground multiplicity's matrix, coupled to every atom's
# rows by a local, bounded term g_i = c tanh(phi_g(h_i) / c), with 0 on its diagonal:
# the lowest eigenvalue mu_0 corrects S0, mu_1, mu_2, ... are S1, S2, ... relative to
# the additive S0. S0 and the excited states then repel each other through these
# couplings and S1/S0 crossings get the shape of a two-state crossing. g starts at
# zero (the model starts as the paper's); separability then holds only approximately.
#
# The construction follows the paper and its reference implementation; the code is
# written for X-MACE. LEH reference implementation:
#
#   MIT License
#
#   Copyright (c) 2026 Pascal Friederich, Karlsruhe Institute of Technology
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
#
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from e3nn import o3
from e3nn.util.jit import compile_mode

from mace.tools.scatter import scatter_sum

from .excited import (
    ExcitedMACE,
    _index_table,
    compute_multistate_forces,
    gather_heads,
)
from .radial import BesselBasis, PolynomialCutoff
from .utils import get_edge_vectors_and_lengths

PAD_VALUE = (
    1000.0  # eV, diagonal of padding rows (distinct values, far above any state)
)


def _mlp(dim_in: int, hidden: int, dim_out: int) -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Linear(dim_in, hidden),
        torch.nn.SiLU(),
        torch.nn.Linear(hidden, hidden),
        torch.nn.SiLU(),
        torch.nn.Linear(hidden, dim_out),
    )


def leh_blocks(head_layouts: Sequence[Dict[str, Any]]) -> List[Dict[str, int]]:
    """One matrix per head and multiplicity with excited states: its head, multiplicity
    index, number of excited states and whether it is the ground state's multiplicity.
    """
    blocks = []
    for h, layout in enumerate(head_layouts):
        states = [int(n) for n in (layout.get("states") or [layout["n_states"]])]
        ground = next((m for m, n in enumerate(states) if n > 0), 0)
        for m, n in enumerate(states):
            excited = n - 1 if m == ground else n
            if excited > 0:
                blocks.append(
                    {
                        "head": h,
                        "multiplicity": m,
                        "excited": excited,
                        "ground": int(m == ground),
                    }
                )
    return blocks


@compile_mode("script")
class LEHExcitedMACE(ExcitedMACE):
    """X-MACE with the local excitation Hamiltonian readout (LEH-MACE) for the energies;
    see the module docstring. Couplings (NACs, SOCs, dipoles, oscillator strengths),
    heads, multiplicities, global attention and state electrostatics work as in
    ExcitedMACE.

    leh_channels      k, rows per atom (k * n_atoms >= excited states of a multiplicity)
    leh_cutoff        r_c of the pair blocks (Å)
    leh_bound_onsite, leh_bound_pair   soft bounds of the blocks (eV); 0: none
    leh_ground_coupling   the ground state in the ground multiplicity's matrix
    leh_shift         eps0 per head and multiplicity ([H][multiplicities], eV)
    leh_hidden        width of the block networks
    """

    def __init__(
        self,
        *args: Any,
        leh_channels: int = 1,
        leh_cutoff: float = 5.0,
        leh_bound_onsite: float = 12.0,
        leh_bound_pair: float = 5.0,
        leh_ground_coupling: bool = False,
        leh_shift: Optional[Sequence[Sequence[float]]] = None,
        leh_hidden: int = 64,
        leh_num_bessel: int = 8,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        if leh_channels < 1:
            raise ValueError("leh_channels must be at least 1")
        k = int(leh_channels)
        self.leh_config: Dict[str, Any] = {
            "leh_channels": k,
            "leh_cutoff": float(leh_cutoff),
            "leh_bound_onsite": float(leh_bound_onsite),
            "leh_bound_pair": float(leh_bound_pair),
            "leh_ground_coupling": bool(leh_ground_coupling),
            "leh_hidden": int(leh_hidden),
            "leh_num_bessel": int(leh_num_bessel),
        }
        self.leh_k = k
        self.leh_pad = PAD_VALUE
        self.leh_cut = float(min(leh_cutoff, float(self.r_max)))
        self.leh_bound_onsite = float(leh_bound_onsite)
        self.leh_bound_pair = float(leh_bound_pair)
        self.leh_ground_coupling = bool(leh_ground_coupling)

        blocks = leh_blocks(self.head_layouts)
        self.leh_num_blocks = len(blocks)
        self.leh_levels = max([b["excited"] for b in blocks] + [1])
        self.leh_block_ground: List[bool] = [
            bool(b["ground"]) and self.leh_ground_coupling for b in blocks
        ]
        # eps0 of every block
        shifts = torch.zeros(max(len(blocks), 1))
        for b, block in enumerate(blocks):
            if leh_shift is not None and block["head"] < len(leh_shift):
                values = list(np.atleast_1d(np.asarray(leh_shift[block["head"]])))
                if block["multiplicity"] < len(values):
                    shifts[b] = float(values[block["multiplicity"]])
        self.register_buffer("leh_shift", shifts.to(torch.get_default_dtype()))
        # where every state of every head is in the eigenvalues: index 1 + b (L + 1) + j
        # of [0 | block 0: mu_0, lambda_1..lambda_L | block 1: ...] (0: no correction)
        width = self.leh_levels + 1
        table = torch.zeros(len(self.head_layouts), self.n_energies, dtype=torch.long)
        for b, block in enumerate(blocks):
            h = block["head"]
            states = [
                int(n)
                for n in (
                    self.head_layouts[h].get("states")
                    or [self.head_layouts[h]["n_states"]]
                )
            ]
            start = int(sum(states[: block["multiplicity"]]))
            first = start + (1 if block["ground"] else 0)
            for j in range(block["excited"]):
                table[h, first + j] = 1 + b * width + 1 + j
            if block["ground"] and self.leh_ground_coupling:
                table[h, start] = 1 + b * width  # S0 correction mu_0
        self.register_buffer("leh_index", table)
        self.register_buffer("leh_ground_index", _index_table([1] * len(self.heads)))

        # invariant features: the scalars of every feature set (backbone layers, adapter)
        feature_irreps = [
            o3.Irreps(str(p.linear.irreps_out)) for p in self.backbone.model.products
        ] + [o3.Irreps(self.adapter_config["adapter_irreps"])]
        columns: List[int] = []
        offset = 0
        for irreps in feature_irreps:
            for (mul, ir), part in zip(irreps, irreps.slices()):
                if ir == o3.Irrep(0, 1):
                    columns.extend(range(offset + part.start, offset + part.stop))
            offset += irreps.dim
        self.register_buffer("leh_scalars", torch.tensor(columns, dtype=torch.long))
        dim = len(columns)
        outputs = max(len(blocks), 1)
        self.leh_onsite = _mlp(dim, leh_hidden, outputs * k * k)
        self.leh_pair = _mlp(2 * dim + leh_num_bessel, leh_hidden, outputs * k * k)
        # couplings of the ground state to the atoms' rows (only with the ground row)
        self.leh_ground = torch.nn.ModuleList()
        if self.leh_ground_coupling:
            net = _mlp(dim, leh_hidden, outputs * k)
            with torch.no_grad():  # the ground state starts uncoupled (paper's model)
                net[-1].weight.zero_()
                net[-1].bias.zero_()
            self.leh_ground.append(net)
        self.leh_bessel = BesselBasis(r_max=self.leh_cut, num_basis=leh_num_bessel)
        self.leh_cutoff_fn = PolynomialCutoff(r_max=self.leh_cut, p=6)

    def _energy_readout_total(self) -> int:
        # the readouts give S0 only (one column per head); the excited states come from
        # the local Hamiltonian
        return len(self.head_n_states)

    def _zero_init_energy_readouts(self) -> bool:
        return True

    @torch.jit.unused
    def _select_extra_heads(self, source: "ExcitedMACE", keep: List[int]) -> None:
        # the block networks keep the blocks of all heads; only the tables are narrowed
        self.leh_index = source.leh_index[keep][:, : self.n_energies].clone()
        self.leh_ground_index = _index_table([1] * len(keep)).to(
            source.leh_ground_index.device
        )

    # ----------------------------------------------------------------------------------
    def _bound(self, x: torch.Tensor, bound: float) -> torch.Tensor:
        if bound > 0.0:
            return bound * torch.tanh(x / bound)
        return x

    def leh_matrices(
        self, data: Dict[str, torch.Tensor], node_feats: torch.Tensor
    ) -> torch.Tensor:
        """The local excitation Hamiltonians [G, B, D, D] of all graphs and blocks; row 0
        is the ground state (D = k * n_max + 1)."""
        h = node_feats.index_select(1, self.leh_scalars)
        batch, ptr = data["batch"], data["ptr"]
        num_nodes = h.shape[0]
        num_graphs = ptr.shape[0] - 1
        k = self.leh_k
        blocks = max(self.leh_num_blocks, 1)
        counts = ptr[1:] - ptr[:-1]
        size = int(counts.max()) * k + 1
        dtype, device = h.dtype, h.device
        local = torch.arange(num_nodes, device=device) - ptr[batch]
        a = torch.arange(k, device=device)
        block_ids = torch.arange(blocks, device=device)
        H = torch.zeros(num_graphs, blocks, size, size, dtype=dtype, device=device)

        # onsite blocks [N, B, k, k]
        onsite = self._bound(
            self.leh_onsite(h).view(num_nodes, blocks, k, k), self.leh_bound_onsite
        )
        onsite = 0.5 * (onsite + onsite.transpose(-1, -2))
        rows = 1 + local.view(-1, 1, 1, 1) * k + a.view(1, 1, -1, 1)
        cols = 1 + local.view(-1, 1, 1, 1) * k + a.view(1, 1, 1, -1)
        shape = (num_nodes, blocks, k, k)
        H = H.index_put(
            (
                batch.view(-1, 1, 1, 1).expand(shape),
                block_ids.view(1, -1, 1, 1).expand(shape),
                rows.expand(shape),
                cols.expand(shape),
            ),
            onsite,
            accumulate=True,
        )

        # pair blocks [E, B, k, k] for the edges within r_c (both directions)
        vectors, lengths = get_edge_vectors_and_lengths(
            positions=data["positions"],
            edge_index=data["edge_index"],
            shifts=data["shifts"],
        )
        within = (lengths.view(-1) < self.leh_cut).nonzero().view(-1)
        sender = data["edge_index"][0].index_select(0, within)
        receiver = data["edge_index"][1].index_select(0, within)
        r = lengths.index_select(0, within)  # [E, 1]
        num_edges = int(within.shape[0])
        if num_edges > 0:
            inputs = torch.cat([h[sender], h[receiver], self.leh_bessel(r)], dim=-1)
            pair = self._bound(
                self.leh_pair(inputs).view(num_edges, blocks, k, k),
                self.leh_bound_pair,
            ) * self.leh_cutoff_fn(r).view(-1, 1, 1, 1)
            rows = 1 + local[sender].view(-1, 1, 1, 1) * k + a.view(1, 1, -1, 1)
            cols = 1 + local[receiver].view(-1, 1, 1, 1) * k + a.view(1, 1, 1, -1)
            shape = (num_edges, blocks, k, k)
            H = H.index_put(
                (
                    batch[sender].view(-1, 1, 1, 1).expand(shape),
                    block_ids.view(1, -1, 1, 1).expand(shape),
                    rows.expand(shape),
                    cols.expand(shape),
                ),
                pair,
                accumulate=True,
            )

        # couplings of the ground state (row 0) to every atom's rows
        for net in self.leh_ground:
            ground = self._bound(net(h).view(num_nodes, blocks, k), self.leh_bound_pair)
            uses = torch.tensor(
                self.leh_block_ground + [False] * (blocks - len(self.leh_block_ground)),
                device=device,
            )
            ground = ground * uses.view(1, -1, 1).to(dtype)
            shape2 = (num_nodes, blocks, k)
            H = H.index_put(
                (
                    batch.view(-1, 1, 1).expand(shape2),
                    block_ids.view(1, -1, 1).expand(shape2),
                    torch.zeros(shape2, dtype=torch.long, device=device),
                    (1 + local.view(-1, 1, 1) * k + a.view(1, 1, -1)).expand(shape2),
                ),
                ground,
                accumulate=True,
            )
        H = 0.5 * (H + H.transpose(-1, -2))

        # diagonal: eps0 on the rows of real atoms; distinct large values on padding rows
        # and on row 0 of matrices without the ground state
        index = torch.arange(size, device=device)
        real = (index.view(1, -1) >= 1) & (
            index.view(1, -1) < 1 + counts.view(-1, 1) * k
        )
        pad = self.leh_pad + 10.0 * index.to(dtype)
        shift = self.leh_shift[:blocks].to(dtype)
        diagonal = torch.where(
            real.view(num_graphs, 1, size),
            shift.view(1, -1, 1).expand(num_graphs, blocks, size),
            pad.view(1, 1, size).expand(num_graphs, blocks, size),
        )
        has_ground = torch.tensor(
            self.leh_block_ground + [False] * (blocks - len(self.leh_block_ground)),
            device=device,
        )
        row0 = torch.where(
            has_ground.view(1, -1),
            torch.zeros(1, blocks, dtype=dtype, device=device),
            torch.full((1, blocks), self.leh_pad - 10.0, dtype=dtype, device=device),
        ).expand(num_graphs, blocks)
        diagonal = torch.cat([row0.unsqueeze(-1), diagonal[:, :, 1:]], dim=-1)
        return H + torch.diag_embed(diagonal)

    def leh_energies(
        self, data: Dict[str, torch.Tensor], node_feats: torch.Tensor
    ) -> torch.Tensor:
        """[G, 1 + B (L + 1)]: 0, then for every block mu_0 (S0 correction, 0 without the
        ground state) and its lowest L excitation energies."""
        H = self.leh_matrices(data, node_feats)
        num_graphs, blocks, size = H.shape[0], H.shape[1], H.shape[2]
        if not bool(torch.isfinite(H).all()):
            raise RuntimeError(
                "LEHExcitedMACE: the excitation Hamiltonian contains NaN or inf, the "
                "model's features are not finite (training diverged: lower --lr, or "
                "check the data for broken geometries)"
            )
        # always in float64: the eigensolvers of float32 (cuSOLVER in particular) fail
        # to converge for larger matrices with a wide spectrum (padding rows)
        values = (
            torch.linalg.eigvalsh(H.reshape(-1, size, size).to(torch.float64))
            .to(H.dtype)
            .view(num_graphs, blocks, size)
        )
        levels = self.leh_levels
        if size < levels + 1:  # fewer rows than states: padding values
            extra = self.leh_pad + 10.0 * torch.arange(
                size, levels + 1, dtype=values.dtype, device=values.device
            )
            values = torch.cat(
                [values, extra.view(1, 1, -1).expand(num_graphs, blocks, -1)], dim=-1
            )
        has_ground = torch.tensor(
            self.leh_block_ground + [False] * (blocks - len(self.leh_block_ground)),
            device=values.device,
        ).view(1, -1, 1)
        # with the ground state: mu_0, mu_1..mu_L; without: 0, lambda_1..lambda_L (row 0
        # is then a padding row, its eigenvalue far above)
        coupled = values[:, :, : levels + 1]
        uncoupled = torch.cat(
            [torch.zeros_like(values[:, :, :1]), values[:, :, :levels]], dim=-1
        )
        per_block = torch.where(has_ground, coupled, uncoupled)
        zero = torch.zeros(num_graphs, 1, dtype=values.dtype, device=values.device)
        return torch.cat([zero, per_block.reshape(num_graphs, -1)], dim=-1)

    def forward(
        self,
        data: Dict[str, torch.Tensor],
        training: bool = False,
        compute_force: bool = True,
        compute_virials: bool = False,  # pylint: disable=unused-argument
        compute_stress: bool = False,  # pylint: disable=unused-argument
        compute_displacement: bool = False,  # pylint: disable=unused-argument
        compute_hessian: bool = False,  # pylint: disable=unused-argument
        compute_edge_forces: bool = False,  # pylint: disable=unused-argument
        compute_atomic_stresses: bool = False,  # pylint: disable=unused-argument
        lammps_mliap: bool = False,  # pylint: disable=unused-argument
    ) -> Dict[str, Optional[torch.Tensor]]:
        backbone_out = self.backbone(data, training)
        ground = backbone_out["energy"]
        node_feats = backbone_out["node_feats"]
        assert ground is not None
        assert node_feats is not None
        if "pbc" in data and bool(torch.any(data["pbc"])):
            raise RuntimeError(
                "LEHExcitedMACE supports molecules only (no periodic cells)"
            )
        num_graphs = ground.shape[0]
        graph_heads, node_heads = self._heads(data)
        features = self._features(data, node_feats)

        # S0: backbone + additive readout, as in ExcitedMACE
        node_delta = torch.zeros(node_feats.shape[0], 0, dtype=ground.dtype)
        node_delta = node_delta.to(ground.device)
        for i, readout in enumerate(self.readouts):
            value = readout(features[i])
            node_delta = value if node_delta.shape[1] == 0 else node_delta + value
        node_delta = gather_heads(node_delta, self.leh_ground_index, node_heads)
        node_delta = node_delta * self.delta_scale[node_heads].unsqueeze(
            -1
        ) + self.delta_shift[node_heads][:, :1].to(node_delta.dtype)
        delta = scatter_sum(node_delta, data["batch"], dim=0, dim_size=num_graphs)
        ground_state = ground + delta[:, 0]

        # excitation energies from the local excitation Hamiltonians
        all_features = torch.cat(features, dim=-1)
        if self.leh_num_blocks > 0:
            values = self.leh_energies(data, all_features)
            excitation = torch.gather(values, 1, self.leh_index[graph_heads])
        else:
            excitation = torch.zeros(
                num_graphs, self.n_energies, dtype=ground.dtype, device=ground.device
            )
        energy = ground_state.unsqueeze(-1) + excitation
        electrostatic, state_charges = self._state_electrostatics(
            data, features, backbone_out, node_heads, num_graphs
        )
        if electrostatic is not None:
            energy = energy + electrostatic

        couplings = self._couplings(data, features, node_heads, graph_heads, num_graphs)
        forces: Optional[torch.Tensor] = None
        if compute_force:
            forces = compute_multistate_forces(energy, data["positions"], training)
        return {
            "energy": energy,
            "ground_energy": ground,
            "excitation_energy": excitation,
            "node_energy": None,
            "contributions": None,
            "forces": forces,
            "nacs": couplings["nacs"],
            "socs": couplings["socs"],
            "dipoles": couplings["dipoles"],
            "soc_vectors": couplings["soc_vectors"],
            "oscillator_strengths": couplings["oscillator_strengths"],
            "oscillator_strengths_scale": couplings["oscillator_strengths_scale"],
            "state_charges": state_charges,
            "state_electrostatic_energy": electrostatic,
            "edge_forces": None,
            "virials": None,
            "stress": None,
            "atomic_virials": None,
            "atomic_stresses": None,
            "displacement": backbone_out.get("displacement"),
            "hessian": None,
            "node_feats": all_features,
        }
