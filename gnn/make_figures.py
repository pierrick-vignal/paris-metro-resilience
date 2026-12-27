"""Regenerate the figures of gnn/README.md from gnn/results/metrics.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent / "results"
OUT = Path(__file__).resolve().parent.parent / "images"
metrics = json.loads((R / "metrics.json").read_text())

sets = [("test_random_pairs", "Random pairs"),
        ("test_affected_pairs", "Affected pairs"),
        ("test_real_disruption", "Real disruption")]
labels = [n for _, n in sets]
series = [
    ("Static baseline (intact network)", [metrics[k]["static_intact_network"]["f1"] for k, _ in sets], "#9aa5b1"),
    ("GNN", [metrics[k]["gnn"]["f1"] for k, _ in sets], "#3d405b"),
]
fig, ax = plt.subplots(figsize=(8, 4.2))
w = 0.34
for i, (name, vals, col) in enumerate(series):
    xs = [j + (i - 0.5) * w for j in range(len(sets))]
    bars = ax.bar(xs, vals, w, label=name, color=col)
    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
ax.axhline(1.0, color="green", lw=1, ls="--")
ax.text(len(sets) - 0.55, 1.015, "BFS / Dijkstra = 1.00", color="green", fontsize=8, ha="right")
ax.set_xticks(range(len(sets)), labels)
ax.set_ylim(0, 1.12)
ax.set_ylabel("F1 on shortest-path stations")
ax.set_title("GNN vs baselines on unseen degraded metro graphs")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "gnn_f1.png", dpi=150)

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(range(1, len(metrics["loss_history"]) + 1), metrics["loss_history"], color="#3d405b")
ax.set_xlabel("epoch")
ax.set_ylabel("training loss")
ax.set_title("GNN training loss")
fig.tight_layout()
fig.savefig(OUT / "gnn_loss.png", dpi=150)
