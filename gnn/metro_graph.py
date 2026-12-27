"""Metro graph loading, random degradation and exact shortest-path labels."""
from __future__ import annotations

import random
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_graph(data_dir: Path = DATA_DIR) -> nx.Graph:
    """Undirected metro graph: one station = one node, one connection = one edge.

    Same construction as in Main.ipynb (unit weights, transfers inside a
    station are not edges), with the corrections of plan_corrections.csv.
    Expected size: 307 nodes, 365 edges.
    """
    plan = pd.read_csv(data_dir / "plan_du_metro.csv", encoding="utf-8")
    G = nx.Graph()
    for a, b in zip(plan["de Station"], plan["vers Station"]):
        if a != b:
            G.add_edge(a, b)
    corrections = pd.read_csv(data_dir / "plan_corrections.csv", encoding="utf-8")
    for action, a, b in corrections[["action", "station_1", "station_2"]].values:
        if action == "remove":
            G.remove_edge(a, b)
        else:
            G.add_edge(a, b)
    return G


def bypassable_edges(G: nx.Graph) -> list[tuple[str, str]]:
    """Edges whose removal keeps the graph connected (non-bridges)."""
    bridges = {frozenset(e) for e in nx.bridges(G)}
    return [(u, v) for u, v in G.edges() if frozenset((u, v)) not in bridges]


def degrade(G: nx.Graph, rng: random.Random, poisson_lambda: float = 8.0) -> nx.Graph:
    """Remove a random number of edges while keeping the graph connected.

    The number of removed edges follows a Poisson law (as in the challenge
    notebook), capped at a third of the bypassable edges and at least 1.
    """
    H = G.copy()
    cap = max(1, len(bypassable_edges(H)) // 3)
    k = max(1, min(_poisson(rng, poisson_lambda), cap))
    for _ in range(k):
        candidates = bypassable_edges(H)
        if not candidates:
            break
        H.remove_edge(*rng.choice(candidates))
    return H


def _poisson(rng: random.Random, lam: float) -> int:
    # Knuth's algorithm, to depend only on the standard library RNG.
    limit, k, p = np.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def adjacency(G: nx.Graph, nodes: list[str]) -> np.ndarray:
    return nx.to_numpy_array(G, nodelist=nodes, dtype=np.float32)


def all_pairs_hops(A: np.ndarray) -> np.ndarray:
    """All-pairs shortest path length in hops (BFS on the unweighted graph)."""
    return shortest_path(A, method="D", unweighted=True)


def on_shortest_path(D: np.ndarray, s: int, t: int) -> np.ndarray:
    """Boolean mask of the nodes lying on at least one shortest s -> t path.

    Node v qualifies iff d(s, v) + d(v, t) = d(s, t). Unlike one arbitrary
    Dijkstra path, this label does not depend on how ties are broken.
    """
    return (D[s] + D[:, t]) == D[s, t]
