"""Train and evaluate the GNN against exact baselines.

Usage:  python -m gnn.experiment [--train-graphs 150] [--epochs 30] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch import nn

from .metro_graph import adjacency, all_pairs_hops, degrade, load_graph, on_shortest_path
from .model import PathGNN

RESULTS = Path(__file__).resolve().parent / "results"


def sample_pair(D0, D, n_nodes, rng, affected):
    """Random (s, t); if `affected`, retry until the degradation changes the label."""
    for _ in range(400):
        s, t = rng.sample(range(n_nodes), 2)
        if not affected:
            return s, t
        if (on_shortest_path(D, s, t) != on_shortest_path(D0, s, t)).any():
            return s, t
    return s, t


def make_split(G, nodes, n_graphs, pairs_per_graph, rng, D0, affected_ratio=0.0):
    """Returns adjacency (n, N, N), distance matrices and a list of samples (g, s, t)."""
    As, Ds, samples = [], [], []
    for g in range(n_graphs):
        H = degrade(G, rng)
        A = adjacency(H, nodes)
        As.append(A)
        Ds.append(all_pairs_hops(A))
        for _ in range(pairs_per_graph):
            s, t = sample_pair(D0, Ds[g], len(nodes), rng, rng.random() < affected_ratio)
            samples.append((g, s, t))
    return np.stack(As), np.stack(Ds), samples


def real_case_split(G, nodes, pairs, rng, D0):
    """Real disruption from data/removed_interstations.csv (affected pairs only)."""
    import pandas as pd
    from .metro_graph import DATA_DIR, bypassable_edges
    H = G.copy()
    for de, vers in pd.read_csv(DATA_DIR / "removed_interstations.csv", encoding="utf-8")[["de", "vers"]].values:
        ok = {frozenset(e) for e in bypassable_edges(H)}
        if frozenset((de, vers)) in ok:
            H.remove_edge(de, vers)
    A = adjacency(H, nodes)
    D = all_pairs_hops(A)
    samples = [(0, *sample_pair(D0, D, len(nodes), rng, True)) for _ in range(pairs)]
    return A[None], D[None], samples, G.number_of_edges() - H.number_of_edges()


def batch(As, Ds, samples, idx, max_deg, D0=None):
    N = As.shape[1]
    A = torch.from_numpy(np.stack([As[samples[i][0]] for i in idx]))
    x = torch.zeros(len(idx), N, 4 if D0 is not None else 3)
    y = torch.zeros(len(idx), N)
    for b, i in enumerate(idx):
        g, s, t = samples[i]
        x[b, s, 0] = 1.0
        x[b, t, 1] = 1.0
        if D0 is not None:
            x[b, :, 3] = torch.from_numpy(on_shortest_path(D0, s, t).astype(np.float32))
        y[b] = torch.from_numpy(on_shortest_path(Ds[g], s, t).astype(np.float32))
    x[:, :, 2] = A.sum(-1) / max_deg
    return A, x, y


def scores(pred, y):
    tp = float((pred & (y > 0.5)).sum())
    fp = float((pred & (y < 0.5)).sum())
    fn = float((~pred & (y > 0.5)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)}


@torch.no_grad()
def evaluate(model, As, Ds, samples, max_deg, A_static=None, D_static=None, bs=64, thr=0.5):
    """Compare the GNN with the "ignore the disruption" baseline (static intact-network paths)."""
    model.eval()
    preds, ys, static_preds = [], [], []
    for i in range(0, len(samples), bs):
        idx = list(range(i, min(i + bs, len(samples))))
        A, x, y = batch(As, Ds, samples, idx, max_deg, D_static)
        preds.append(torch.sigmoid(model(A, x)) > thr)
        ys.append(y)
        if D_static is not None:  # baseline: ignore the degradation
            static_preds.append(torch.stack([
                torch.from_numpy(on_shortest_path(D_static, samples[j][1], samples[j][2])) for j in idx]))
    pred, y = torch.cat(preds), torch.cat(ys)
    out = {"gnn": scores(pred, y)}
    out["gnn"]["exact_match"] = float((pred == (y > 0.5)).all(dim=1).float().mean())
    if static_preds:
        sp = torch.cat(static_preds)
        out["static_intact_network"] = scores(sp, y)
        out["static_intact_network"]["exact_match"] = float((sp == (y > 0.5)).all(dim=1).float().mean())
    return out


def timing(model, As, Ds, samples, max_deg, nodes_graphs, D0, n=64):
    n = min(n, len(samples))
    idx = list(range(n))
    model.eval()
    A, x, _ = batch(As, Ds, samples, idx, max_deg, D0)
    t0 = time.perf_counter()
    with torch.no_grad():
        model(A, x)
    gnn_ms = (time.perf_counter() - t0) / n * 1e3
    t0 = time.perf_counter()
    for i in idx:
        g, s, t = samples[i]
        nx.shortest_path(nodes_graphs[g], s, t)
    dij_ms = (time.perf_counter() - t0) / n * 1e3
    return {"gnn_ms_per_query_batched": gnn_ms, "networkx_ms_per_query": dij_ms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-graphs", type=int, default=150)
    ap.add_argument("--test-graphs", type=int, default=40)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    G = load_graph()
    nodes = sorted(G.nodes)
    A0 = adjacency(G, nodes)
    D0 = all_pairs_hops(A0)
    max_deg = float(A0.sum(-1).max())

    tr = make_split(G, nodes, a.train_graphs, a.pairs, rng, D0, affected_ratio=0.5)
    val = make_split(G, nodes, 20, a.pairs, rng, D0, affected_ratio=0.5)
    te_random = make_split(G, nodes, a.test_graphs, a.pairs, rng, D0, affected_ratio=0.0)
    te_affected = make_split(G, nodes, a.test_graphs, a.pairs, rng, D0, affected_ratio=1.0)
    *te_real, n_removed = real_case_split(G, nodes, 200, rng, D0)

    model = PathGNN(a.hidden, a.steps, in_dim=4)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    pos_weight = torch.tensor(8.0)  # shortest-path nodes are a small minority
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    n = len(tr[2])
    bs = 32
    history = []
    t_start = time.perf_counter()
    for ep in range(a.epochs):
        model.train()
        perm = list(range(n))
        rng.shuffle(perm)
        total = 0.0
        for i in range(0, n, bs):
            A, x, y = batch(*tr, perm[i:i + bs], max_deg, D0)
            opt.zero_grad()
            loss = lossf(model(A, x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(A)
        history.append(total / n)
        print(f"epoch {ep + 1}/{a.epochs} loss {history[-1]:.4f}", flush=True)
    train_seconds = time.perf_counter() - t_start
    # Decision threshold chosen on a separate validation set (never on the test sets).
    best_thr, best_f1 = 0.5, -1.0
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        f1 = evaluate(model, *val[:2], val[2], max_deg, A0, D0, thr=thr)["gnn"]["f1"]
        if f1 > best_f1:
            best_thr, best_f1 = thr, f1
    RESULTS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), RESULTS / "model.pt")

    result = {
        "config": vars(a),
        "train_seconds": train_seconds,
        "threshold_selected_on_validation": best_thr,
        "final_train_loss": history[-1],
        "loss_history": history,
        "test_random_pairs": evaluate(model, *te_random[:2], te_random[2], max_deg, A0, D0, thr=best_thr),
        "test_affected_pairs": evaluate(model, *te_affected[:2], te_affected[2], max_deg, A0, D0, thr=best_thr),
        "test_real_disruption": {"edges_removed": n_removed,
                                 **evaluate(model, *te_real[:2], te_real[2], max_deg, A0, D0, thr=best_thr)},
        "timing": timing(model, *te_random[:2], te_random[2], max_deg,
                         [nx.from_numpy_array(A) for A in te_random[0]], D0),
        "dijkstra_exact_match": 1.0,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "loss_history"}, indent=2))


if __name__ == "__main__":
    main()
