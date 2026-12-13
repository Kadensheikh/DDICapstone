"""GraphSAGE encoder + two-head pair decoder.

Why GraphSAGE fits this problem
-------------------------------
The label for a pair is almost never readable from the two molecules alone; it comes
from how each drug sits in the interaction network (what it is metabolised by, what it
already interacts with). SAGE's aggregate-then-concat update gives each drug an
embedding built from its neighbourhood, and because the aggregator is learned over
*features* rather than over node identities, embeddings can be produced for a drug with
no training edges at all -- which is the cold-start case in the "drug" split.

Encoder
    h0 = Linear(x)
    for k in 1..K:
        h_k = LayerNorm( W_self h_{k-1} + sum_r  SAGEConv_r(h_{k-1}, E_r) ) + h_{k-1}
    z   = h_K

    One SAGEConv per relation r, where r ranges over the effect classes plus one
    "any interaction" relation carrying every train message edge. This is the relational
    part: a neighbour reached through a bleeding-risk edge is aggregated by different
    weights than one reached through an exposure edge, so the encoder keeps interaction
    *type* information instead of flattening the graph to plain adjacency.

Decoder
    Pair features must be symmetric -- f(u,v) == f(v,u) -- because the pairs are
    unordered. Hadamard product, absolute difference and sum all satisfy this; raw
    concatenation does not, and using it would make the model learn two inconsistent
    answers for the same pair.

    g = MLP([ z_u * z_v , |z_u - z_v| , z_u + z_v ])
      -> exist_logit  : 1
      -> type_logits  : C      (independent sigmoids, not softmax: a pair can carry
                                several effect types at once)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class RelationalSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_relations: int, dropout: float):
        super().__init__()
        self.self_lin = nn.Linear(in_dim, out_dim)
        self.rel_convs = nn.ModuleList(
            [SAGEConv(in_dim, out_dim, aggr="mean", root_weight=False)
             for _ in range(num_relations)]
        )
        self.rel_scale = nn.Parameter(torch.ones(num_relations))
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = dropout

    def forward(self, h: torch.Tensor, edge_index_per_rel: list[torch.Tensor]) -> torch.Tensor:
        out = self.self_lin(h)
        for r, (conv, ei) in enumerate(zip(self.rel_convs, edge_index_per_rel)):
            if ei.numel() == 0:
                continue
            out = out + self.rel_scale[r] * conv(h, ei)
        out = self.norm(out)
        out = F.relu(out)
        return F.dropout(out, p=self.dropout, training=self.training)


class DDIGraphSAGE(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        num_relations: int,
        hidden: int = 256,
        layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList(
            [RelationalSAGELayer(hidden, hidden, num_relations, dropout) for _ in range(layers)]
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
        )
        self.exist_head = nn.Linear(hidden // 2, 1)
        self.type_head = nn.Linear(hidden // 2, num_classes)

    def encode(self, x: torch.Tensor, edge_index_per_rel: list[torch.Tensor]) -> torch.Tensor:
        h = self.input_proj(x)
        for layer in self.layers:
            h = h + layer(h, edge_index_per_rel)   # residual: keeps the 1-hop signal
        return h

    def decode(self, z: torch.Tensor, pairs: torch.Tensor):
        zu, zv = z[pairs[:, 0]], z[pairs[:, 1]]
        feat = torch.cat([zu * zv, (zu - zv).abs(), zu + zv], dim=-1)
        g = self.pair_mlp(feat)
        return self.exist_head(g).squeeze(-1), self.type_head(g)

    def forward(self, x, edge_index_per_rel, pairs):
        return self.decode(self.encode(x, edge_index_per_rel), pairs)


def pos_weight_from_labels(labels: torch.Tensor) -> torch.Tensor:
    """Per-class pos_weight for BCE. The effect classes are badly imbalanced (thousands
    of exposure pairs vs a handful of rare ones), so without this the type head learns
    to predict the two common classes and ignore the rest."""
    pos = labels.sum(0).clamp(min=1.0)
    neg = labels.shape[0] - pos
    return (neg / pos).clamp(max=50.0)
