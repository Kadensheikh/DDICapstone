"""Training / evaluation loop for the DDI GraphSAGE draft.

    python -m ddi_graphsage.train --data-dir /path/to/data/interim --split pair
    python -m ddi_graphsage.train --data-dir /path/to/data/interim --split drug

Loss = existence BCE (positives vs hard + random negatives)
     + type BCE on positives only (multi-label, per-class pos_weight)

The type term is masked to positives: asking the type head what kind of interaction a
non-interacting pair has is meaningless and just adds noise.

Reported metrics
    existence : ROC-AUC, average precision, AP on hard negatives only
    type      : macro / micro F1 at 0.5, macro average precision, per-class AP
Macro AP is the number to watch -- accuracy and micro F1 look fine while the rare
classes are being ignored entirely.
"""

from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .data import load
from .model import DDIGraphSAGE, pos_weight_from_labels
from .splits import make_split, sample_negatives, to_edge_index


def build_relation_edges(
    message_pairs: np.ndarray,
    message_labels: np.ndarray | None,
    num_classes: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """One edge_index per relation: the `num_classes` effect relations, then an
    'any interaction' relation holding every message edge."""
    rels: list[torch.Tensor] = []
    for c in range(num_classes):
        if message_labels is None:
            sub = message_pairs[:0]
        else:
            sub = message_pairs[message_labels[:, c] > 0]
        rels.append(torch.as_tensor(to_edge_index(sub), device=device))
    rels.append(torch.as_tensor(to_edge_index(message_pairs), device=device))
    return rels


@torch.no_grad()
def evaluate(model, x, rel_edges, pos, lab, hard_negs, rand_negs, device):
    model.eval()
    z = model.encode(x, rel_edges)

    neg = np.concatenate([a for a in (hard_negs, rand_negs) if len(a)]) if (
        len(hard_negs) or len(rand_negs)
    ) else np.zeros((0, 2), dtype=np.int64)
    all_pairs = torch.as_tensor(np.concatenate([pos, neg]), device=device)
    exist_logit, type_logit = model.decode(z, all_pairs)

    y_exist = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    p_exist = torch.sigmoid(exist_logit).cpu().numpy()

    out = {
        "exist_auc": roc_auc_score(y_exist, p_exist) if len(neg) else float("nan"),
        "exist_ap": average_precision_score(y_exist, p_exist) if len(neg) else float("nan"),
    }
    if len(hard_negs):
        n_h = len(hard_negs)
        y_h = np.concatenate([np.ones(len(pos)), np.zeros(n_h)])
        p_h = np.concatenate([p_exist[: len(pos)], p_exist[len(pos) : len(pos) + n_h]])
        out["exist_ap_hard"] = average_precision_score(y_h, p_h)

    # type metrics on true positives only
    p_type = torch.sigmoid(type_logit[: len(pos)]).cpu().numpy()
    y_type = lab
    pred = (p_type >= 0.5).astype(int)
    out["type_f1_macro"] = f1_score(y_type, pred, average="macro", zero_division=0)
    out["type_f1_micro"] = f1_score(y_type, pred, average="micro", zero_division=0)
    aps = [
        average_precision_score(y_type[:, c], p_type[:, c])
        for c in range(y_type.shape[1])
        if y_type[:, c].sum() > 0
    ]
    out["type_ap_macro"] = float(np.mean(aps)) if aps else float("nan")
    out["_per_class_ap"] = aps
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", choices=["pair", "drug"], default="pair")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--fp-bits", type=int, default=2048)
    ap.add_argument("--neg-ratio", type=int, default=3)
    ap.add_argument("--type-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--min-pairs-per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = load(args.data_dir, fp_bits=args.fp_bits, min_pairs=args.min_pairs_per_class)
    print(
        f"{d.num_nodes} drugs | {len(d.pos_pairs)} interacting pairs | "
        f"{len(d.classes)} effect classes | {len(d.hard_negs)} stated-no-effect pairs"
    )

    sp = make_split(
        d.pos_pairs, d.pos_labels, d.hard_negs, d.num_nodes,
        mode=args.split, seed=args.seed,
    )

    # labels aligned to the message edges, needed to type the relation graphs
    lab_of = {(int(a), int(b)): i for i, (a, b) in enumerate(d.pos_pairs)}
    msg_lab = np.stack(
        [d.pos_labels[lab_of[(int(a), int(b))]] for a, b in sp.message_pairs]
    ) if len(sp.message_pairs) else np.zeros((0, len(d.classes)), np.float32)

    x = torch.as_tensor(d.x, device=device)
    rel_edges = build_relation_edges(sp.message_pairs, msg_lab, len(d.classes), device)

    model = DDIGraphSAGE(
        in_dim=x.shape[1],
        num_classes=len(d.classes),
        num_relations=len(d.classes) + 1,
        hidden=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    known = {(int(a), int(b)) for a, b in d.pos_pairs}
    degree = np.bincount(d.pos_pairs.reshape(-1), minlength=d.num_nodes).astype(np.float64)
    degree = degree + 1.0   # smoothing so isolated drugs can still be sampled

    train_lab_t = torch.as_tensor(sp.train_lab, device=device)
    pw = pos_weight_from_labels(train_lab_t).to(device)

    # Fixed eval negatives so val/test numbers are comparable across epochs.
    # In the cold-start split the negatives are anchored on the same withheld drugs the
    # positives touch -- otherwise connectivity, not interaction, separates the classes.
    anchor_val = sp.held_val_nodes if args.split == "drug" else None
    anchor_test = sp.held_test_nodes if args.split == "drug" else None
    val_rand = sample_negatives(len(sp.val_sup) * 2, d.num_nodes, known, rng, degree,
                                anchor_nodes=anchor_val)
    test_rand = sample_negatives(len(sp.test_sup) * 2, d.num_nodes, known, rng, degree,
                                 anchor_nodes=anchor_test)

    best, best_state, bad = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()

        # fresh random negatives each epoch + the stated-no-effect pairs
        n_rand = len(sp.train_sup) * args.neg_ratio
        negs = sample_negatives(n_rand, d.num_nodes, known, rng, degree)
        if len(sp.train_hard_negs):
            negs = np.concatenate([negs, sp.train_hard_negs])

        pairs = torch.as_tensor(np.concatenate([sp.train_sup, negs]), device=device)
        z = model.encode(x, rel_edges)
        exist_logit, type_logit = model.decode(z, pairs)

        y_exist = torch.cat([
            torch.ones(len(sp.train_sup), device=device),
            torch.zeros(len(negs), device=device),
        ])
        loss_exist = F.binary_cross_entropy_with_logits(exist_logit, y_exist)
        loss_type = F.binary_cross_entropy_with_logits(
            type_logit[: len(sp.train_sup)], train_lab_t, pos_weight=pw
        )
        loss = loss_exist + args.type_weight * loss_type
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if epoch % 5 == 0 or epoch == 1:
            m = evaluate(model, x, rel_edges, sp.val_sup, sp.val_lab,
                         sp.val_hard_negs, val_rand, device)
            score = m["type_ap_macro"] + m["exist_ap"]
            print(
                f"ep {epoch:4d} loss {loss.item():.4f} "
                f"(exist {loss_exist.item():.4f} type {loss_type.item():.4f}) | "
                f"val exist AUC {m['exist_auc']:.3f} AP {m['exist_ap']:.3f} | "
                f"type macroAP {m['type_ap_macro']:.3f} microF1 {m['type_f1_micro']:.3f}"
            )
            if score > best:
                best, bad = score, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"early stop at epoch {epoch}")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    m = evaluate(model, x, rel_edges, sp.test_sup, sp.test_lab,
                 sp.test_hard_negs, test_rand, device)
    print("\n=== test ===")
    for k, v in m.items():
        if not k.startswith("_"):
            print(f"  {k:18s} {v:.4f}")


if __name__ == "__main__":
    main()
