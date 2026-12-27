# GNN for shortest paths on a degraded Paris metro network

The challenge version of this project mentioned a GNN that predicts shortest paths on degraded metro graphs. The trained model (226 MB) was lost and its code no longer ran. This folder rebuilds that part from scratch, with a fixed evaluation protocol and exact baselines, and reports the result as it is.

## Task

Given a degraded metro graph (random edge removals, graph kept connected) and a pair (source, target), predict for every station whether it lies on **at least one shortest path** from the source to the target.

- Distance = number of inter-stations (as in `Main.ipynb`, 307 nodes, 365 edges, diameter 34, with the map corrections of `data/plan_corrections.csv`).
- The label "on at least one shortest path" (`d(s,v) + d(v,t) = d(s,t)`) does not depend on how ties are broken, unlike one arbitrary Dijkstra path.
- Exact ground truth comes from breadth-first search on each degraded graph.

## Model

`model.py`: recurrent message passing in plain PyTorch (no extra graph library). One GRU-based step is repeated 36 times with shared weights, so information can travel 36 hops (the diameter is 34). Inputs per node: is-source, is-target, normalized degree and the intact-network shortest-path indicator: the model only has to learn the correction caused by the disruption. About 42k parameters.

## Protocol

| Item | Value |
|---|---|
| Training | 150 random degraded graphs × 16 (source, target) pairs, half of the pairs chosen so that the degradation changes the answer |
| Validation | 20 graphs, used only to pick the decision threshold (0.8) |
| Test | 40 unseen graphs × 16 pairs, in three settings (see below) |
| Seed | 42, CPU only (2 cores), 30 epochs, about 45 minutes |

Baseline: **static**, i.e. ignore the degradation and use the shortest paths of the intact network. Dijkstra/BFS on the degraded graph is exact by definition (F1 = 1).

## Results

![F1 of the GNN against the baselines](../images/gnn_f1.png)

F1 on the node labels (precision, recall and exact match in `results/metrics.json`):

| Test set | Static baseline | GNN | BFS / Dijkstra |
|---|---:|---:|---:|
| Random pairs, random degradations | 0.90 | 0.92 | 1.00 |
| Pairs whose answer changes (affected pairs) | 0.76 | 0.80 | 1.00 |
| Real disruption (`data/removed_interstations.csv`, 6 edges removed, affected pairs) | 0.77 | 0.84 | 1.00 |

- Exact match (every station right): 73% on random pairs (static baseline 69%), 21% on affected pairs and 35% on the real disruption. By construction the static baseline has 0 % on affected pairs.
- Inference: about 13.1 ms per query for the GNN (batched, CPU) against about 0.05 ms for NetworkX.
- Real disruption: 3 of the 9 closures are left out because they would split the network, and some pairs would have no path.
- A first model without the intact-network input did worse than the static baseline. These results were computed again in December 2026 on the corrected map, for the final model only.

![Training loss](../images/gnn_loss.png)

## What this shows

- The GNN improves on the static baseline: +4 F1 points on affected pairs, +7 on the real disruption, +1 on random pairs. It does **not** reach the exact algorithm, and it is much slower.
- BFS/Dijkstra is exact, faster and needs no training on a graph of this size. A GNN has no practical advantage here. The value of this folder is the protocol, the baselines and the comparison.
- The model uses information from the intact network, which a routing system would have anyway; this is a design choice, stated explicitly.
- Remaining limits: small training set (150 graphs), short training (30 epochs, the loss was still going down), one seed, mean aggregation over up to 34 hops. These were not varied one by one.

## Possible next steps

- Larger training set and longer training; a regression target (distance to the target) instead of a classification.
- Larger graphs or weighted travel times, where an approximate model could become useful.

## Reproduce

```bash
pip install -r gnn/requirements.txt
python -m pytest tests            # 6 tests
python -m gnn.experiment          # defaults match the table above, writes gnn/results/
python gnn/make_figures.py        # needs matplotlib and metrics.json
```

Files: `metro_graph.py` (graph, degradation, labels), `model.py`, `experiment.py` (training and evaluation), `make_figures.py` (regenerates `images/gnn_*.png`), `results/` (metrics and weights, about 170 KB).
