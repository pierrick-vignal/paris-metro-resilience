import random

import networkx as nx
import numpy as np
import torch

from gnn.metro_graph import (adjacency, all_pairs_hops, bypassable_edges, degrade,
                             load_graph, on_shortest_path)
from gnn.model import PathGNN


def test_graph_size():
    G = load_graph()
    assert (G.number_of_nodes(), G.number_of_edges()) == (307, 365)
    assert nx.is_connected(G)


def test_wrong_connections_are_removed():
    G = load_graph()
    assert not G.has_edge("Pointe du Lac", "Pont de Sèvres")
    assert not G.has_edge("Villejuif - Louis Aragon", "Porte d'Italie")
    assert G.has_edge("Maison Blanche", "Porte d'Italie")
    assert G.has_edge("La Fourche", "Brochant")


def test_degrade_keeps_graph_connected_and_removes_edges():
    G = load_graph()
    H = degrade(G, random.Random(0))
    assert nx.is_connected(H)
    assert H.number_of_edges() < G.number_of_edges()


def test_bypassable_edge_count_matches_readme():
    assert len(bypassable_edges(load_graph())) == 252


def test_label_matches_networkx_shortest_paths():
    G = load_graph()
    nodes = sorted(G.nodes)
    D = all_pairs_hops(adjacency(G, nodes))
    rng = random.Random(1)
    for _ in range(10):
        s, t = rng.sample(range(len(nodes)), 2)
        mask = on_shortest_path(D, s, t)
        expected = {n for p in nx.all_shortest_paths(G, nodes[s], nodes[t]) for n in p}
        assert {nodes[i] for i in np.flatnonzero(mask)} == expected


def test_model_output_shape_and_gradient():
    N = 12
    A = torch.from_numpy(nx.to_numpy_array(nx.cycle_graph(N), dtype=np.float32))[None]
    x = torch.zeros(1, N, 4)
    x[0, 0, 0] = 1
    x[0, 5, 1] = 1
    model = PathGNN(hidden=8, steps=4, in_dim=4)
    out = model(A, x)
    assert out.shape == (1, N)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
