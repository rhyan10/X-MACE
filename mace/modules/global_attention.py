###########################################################################################
# Global self-attention over the atoms of a molecule (X-MACE)
#
# A Psiformer-style attention layer (von Glehn, Spencer & Pfau, "A Self-Attention
# Ansatz for Ab-initio Quantum Chemistry", ICLR 2023, arXiv:2211.13672), made
# rotation-equivariant for atomic features with scalars (0e) and vectors (1o):
#
#   f_i  = h_i + W_o concat_heads[ sum_j softmax_j(a^h_ij) v^h_j ]
#   h'_i = f_i + [ tanh(W_s s_i + b_s) ; (W_v v_i) * tanh(W_g s_i + b_g) ]
#
#   a^h_ij = q^h_i . k^h_j / sqrt(D) + sum_b w^h_b phi_b(log(1 + r_ij))
#
# q, k and v are equivariant linear maps of the features; q.k sums the products of the
# scalar channels and the dot products of the vector channels, so the attention weights
# are invariant and see the relative orientation of the two atoms' features (the
# Psiformer's q^T k). The optional distance term (not in the Psiformer, whose electrons
# get electron-electron distances only through a Jastrow factor) gives the weights the
# distance between the two atoms, on the logarithmic scale the Psiformer uses for its
# inputs. Values are weighted by invariant weights, so the output is equivariant. The
# nonlinear sublayer is the Psiformer's tanh layer, with the vectors gated by scalars.
#
# Every atom attends to every atom of its own molecule, with no cutoff: features
# beyond the receptive field of message passing (charge transfer across a large
# molecule) reach every atom. W_o and the sublayer's output weights start at zero, so a
# new block is the identity: a model with attention starts exactly where the model
# without it is. Cost O(n^2) per molecule of n atoms (molecules only, no periodic cells).
#
# Related: nonlocal attention in SpookyNet (Unke et al., Nat. Commun. 12, 7273, 2021)
# and Euclidean fast attention (Frank et al., arXiv:2412.08541).
#
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################

import math
from typing import Dict

import torch
from e3nn import o3
from e3nn.util.jit import compile_mode

SCALAR = o3.Irrep(0, 1)
VECTOR = o3.Irrep(1, -1)


def _check_irreps(irreps: o3.Irreps) -> None:
    allowed = o3.Irreps(f"{irreps.count(SCALAR)}x0e + {irreps.count(VECTOR)}x1o")
    if irreps.count(SCALAR) == 0 or o3.Irreps(irreps).simplify() != allowed.simplify():
        raise ValueError(
            f"Global attention needs features 'Kx0e + Lx1o' (scalars first), got {irreps}"
        )


@compile_mode("script")
class GlobalAttentionBlock(torch.nn.Module):
    """One Psiformer-style attention layer (attention + tanh sublayer, both residual)
    over all atoms of each molecule of a batch; equivariant for 'Kx0e + Lx1o'
    features. See the module docstring."""

    def __init__(
        self,
        irreps: o3.Irreps,
        num_heads: int = 4,
        head_dim: int = 8,
        distance: bool = True,
        num_distance_basis: int = 8,
        max_distance: float = 50.0,
    ):
        super().__init__()
        irreps = o3.Irreps(str(irreps)).simplify()
        _check_irreps(irreps)
        if num_heads < 1 or head_dim < 1:
            raise ValueError("Global attention needs num_heads >= 1 and head_dim >= 1")
        self.irreps = irreps
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_scalars = irreps.count(SCALAR)
        self.num_vectors = irreps.count(VECTOR)
        heads, d = self.num_heads, self.head_dim
        has_vectors = self.num_vectors > 0
        qk = f"{heads * d}x0e" + (f" + {heads * d}x1o" if has_vectors else "")
        self.qk_irreps = o3.Irreps(qk)
        # per head: d scalars and d vectors (3 components each)
        self.qk_dim = d * (4 if has_vectors else 1)
        values = f"{heads * self.num_scalars}x0e" + (
            f" + {heads * self.num_vectors}x1o" if has_vectors else ""
        )
        self.value_irreps = o3.Irreps(values)
        self.value_dim = self.num_scalars + 3 * self.num_vectors
        self.query = o3.Linear(irreps, self.qk_irreps)
        self.key = o3.Linear(irreps, self.qk_irreps)
        self.value = o3.Linear(irreps, self.value_irreps)
        self.output = o3.Linear(self.value_irreps, irreps)
        # distance between the two atoms in the attention weights
        self.distance = bool(distance)
        self.register_buffer(
            "distance_centers",
            torch.linspace(0.0, math.log1p(max_distance), num_distance_basis),
        )
        self.distance_width = math.log1p(max_distance) / max(num_distance_basis - 1, 1)
        self.distance_weights = torch.nn.Linear(num_distance_basis, heads, bias=False)
        # Psiformer's tanh sublayer; vectors gated by the scalars
        self.mlp_scalars = torch.nn.Linear(self.num_scalars, self.num_scalars)
        self.mlp_gates = torch.nn.Linear(self.num_scalars, max(self.num_vectors, 1))
        self.mlp_vectors = o3.Linear(
            o3.Irreps(f"{max(self.num_vectors, 1)}x1o"),
            o3.Irreps(f"{max(self.num_vectors, 1)}x1o"),
        )
        self.has_vectors = has_vectors
        self.reset_output()

    def reset_output(self) -> None:
        """Zero output weights: the block is the identity (until trained)."""
        with torch.no_grad():
            self.output.weight.zero_()
            self.mlp_scalars.weight.zero_()
            self.mlp_scalars.bias.zero_()
            self.mlp_vectors.weight.zero_()

    def _split_heads(self, x: torch.Tensor, scalars: int, vectors: int) -> torch.Tensor:
        """e3nn layout [N, H*s + 3*H*v] -> [N, H, s + 3*v]."""
        n, heads = x.shape[0], self.num_heads
        s = x[:, : heads * scalars].reshape(n, heads, scalars)
        if vectors == 0:
            return s
        v = x[:, heads * scalars :].reshape(n, heads, 3 * vectors)
        return torch.cat([s, v], dim=-1)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[N, H, s + 3*v] -> e3nn layout [N, H*s + 3*H*v]."""
        n = x.shape[0]
        s = x[:, :, : self.num_scalars].reshape(n, -1)
        if not self.has_vectors:
            return s
        v = x[:, :, self.num_scalars :].reshape(n, -1)
        return torch.cat([s, v], dim=-1)

    def forward(
        self,
        node_feats: torch.Tensor,
        positions: torch.Tensor,
        batch: torch.Tensor,
        ptr: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = node_feats.shape[0]
        num_graphs = ptr.shape[0] - 1
        counts = ptr[1:] - ptr[:-1]
        n_max = int(counts.max())
        local = torch.arange(num_nodes, device=batch.device) - ptr[batch]
        index = (batch, local)
        dtype, device = node_feats.dtype, node_feats.device
        heads = self.num_heads

        # attention sublayer
        d = self.head_dim
        vec = d if self.has_vectors else 0
        q = self._split_heads(self.query(node_feats), d, vec)
        k = self._split_heads(self.key(node_feats), d, vec)
        v = self._split_heads(
            self.value(node_feats), self.num_scalars, self.num_vectors
        )
        q_dense = torch.zeros(
            num_graphs, n_max, heads, self.qk_dim, dtype=dtype, device=device
        ).index_put(index, q)
        k_dense = torch.zeros(
            num_graphs, n_max, heads, self.qk_dim, dtype=dtype, device=device
        ).index_put(index, k)
        v_dense = torch.zeros(
            num_graphs, n_max, heads, self.value_dim, dtype=dtype, device=device
        ).index_put(index, v)
        logits = torch.einsum("gihd,gjhd->ghij", q_dense, k_dense) / math.sqrt(
            float(self.qk_dim)
        )
        if self.distance:
            pos = torch.zeros(
                num_graphs, n_max, 3, dtype=positions.dtype, device=device
            ).index_put(index, positions)
            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            # differentiable at r = 0 (an atom and itself, padding)
            r = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-12)
            u = torch.log1p(r).unsqueeze(-1)
            basis = torch.exp(
                -torch.square((u - self.distance_centers) / self.distance_width)
            )
            logits = logits + self.distance_weights(basis.to(dtype)).permute(0, 3, 1, 2)
        keys = torch.arange(n_max, device=device).unsqueeze(0) < counts.unsqueeze(1)
        logits = logits.masked_fill(~keys.view(num_graphs, 1, 1, n_max), float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        attended = torch.einsum("ghij,gjhc->gihc", weights, v_dense)
        out = attended[batch, local]  # [N, H, value_dim]
        f = node_feats + self.output(self._merge_heads(out))

        # tanh sublayer (scalars; vectors gated by the scalars)
        s = f[:, : self.num_scalars]
        update_s = torch.tanh(self.mlp_scalars(s))
        if not self.has_vectors:
            return f + update_s
        vectors = f[:, self.num_scalars :]
        gates = torch.tanh(self.mlp_gates(s))
        update_v = self.mlp_vectors(vectors).reshape(num_nodes, self.num_vectors, 3)
        update_v = (update_v * gates.unsqueeze(-1)).reshape(num_nodes, -1)
        return f + torch.cat([update_s, update_v], dim=-1)


def attention_config(
    layers: int = 0, heads: int = 4, dim: int = 8, distance: bool = True
) -> Dict[str, object]:
    return {
        "layers": int(layers),
        "heads": int(heads),
        "dim": int(dim),
        "distance": bool(distance),
    }
