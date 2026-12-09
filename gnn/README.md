# GNN for shortest paths on a degraded Paris metro network

The challenge version of this project mentioned a GNN that predicts shortest paths on degraded metro graphs. The trained model (226 MB) was lost and its code no longer ran. This folder rebuilds that part from scratch, with a fixed evaluation protocol and exact baselines, and reports the result as it is.

## Task

Given a degraded metro graph (random edge removals, graph kept connected) and a pair (source, target), predict for every station whether it lies on **at least one shortest path** from the source to the target.

- Distance = number of inter-stations (as in `Main.ipynb`, 307 nodes, 377 edges, diameter 29).
- The label "on at least one shortest path" (`d(s,v) + d(v,t) = d(s,t)`) does not depend on how ties are broken, unlike one arbitrary Dijkstra path.
- Exact ground truth comes from breadth-first search on each degraded graph.

## Model

`model.py`: recurrent message passing in plain PyTorch (no extra graph library). One GRU-based step is repeated 32 times with shared weights, so information can travel 32 hops (the diameter is 29). Inputs per node: is-source, is-target, normalized degree and (v2) the intact-network shortest-path indicator. About 42k parameters.

## Protocol

| Item | Value |
|---|---|
| Training | 150 random degraded graphs × 16 (source, target) pairs, half of the pairs chosen so that the degradation changes the answer |
| Validation | 20 graphs, used only to pick the decision threshold (0.8) |
| Test | 40 unseen graphs × 16 pairs, in three settings (see below) |
| Seed | 42, CPU only (4 cores), 30 epochs, about 25 minutes |

Baseline: **static**, i.e. ignore the degradation and use the shortest paths of the intact network. Dijkstra/BFS on the degraded graph is exact by definition (F1 = 1).

## Results

![F1 of the GNN against the baselines](../images/gnn_f1.png)

F1 on the node labels (precision, recall and exact match in `results/metrics.json`; v1 in `results/metrics_v1.json`):

| Test set | Static baseline | GNN v1 | GNN v2 | BFS / Dijkstra |
|---|---:|---:|---:|---:|
| Random pairs, random degradations | 0.87 | 0.56 | **0.88** | 1.00 |
| Pairs whose answer changes (affected pairs) | 0.56 | 0.57 | **0.65** | 1.00 |
| Real disruption (`data/removed_interstations.csv`, 8 edges removed, affected pairs) | 0.79 | 0.56 | **0.81** | 1.00 |

- **v1** gets only the source, the target and the node degrees as input. It learns something (training loss 0.84 to 0.38) but stays below the static baseline on two of three sets.
- **v2** also receives the shortest-path stations of the intact network as an input channel, so it only has to learn the correction caused by the disruption. It is the version in `model.py` and `experiment.py`.
- Exact match (every station right): v2 reaches 52 % on random pairs (static baseline 75 %), 2 % on affected pairs and 16 % on the real disruption. By construction the static baseline has 0 % on affected pairs.
- Inference: about 5.9 ms per query for the GNN (batched, CPU) against about 0.04 ms for NetworkX.

![Training loss](../images/gnn_loss.png)

## What this shows

- The GNN improves on the static baseline only on the pairs that matter (+9 F1 points on affected pairs, +2.5 on the real disruption). It does **not** reach the exact algorithm, and it is slower.
- BFS/Dijkstra is exact, faster and needs no training on a graph of this size. A GNN has no practical advantage here. The value of this folder is the protocol, the baselines and the honest comparison, not a better method.
- The model uses information from the intact network, which a routing system would have anyway; this is a design choice, stated explicitly.
- Remaining limits: small training set (150 graphs), short training (30 epochs), mean aggregation over up to 29 hops. These were not varied one by one.

## Possible next steps

- Larger training set and longer training; a regression target (distance to the target) instead of a classification.
- Larger graphs or weighted travel times, where an approximate model could become useful.

## Reproduce

```bash
pip install -r gnn/requirements.txt
python -m pytest tests            # 5 tests
python -m gnn.experiment          # v2, defaults match the table above, writes gnn/results/
python gnn/make_figures.py        # needs matplotlib and the two metrics files
```

Files: `metro_graph.py` (graph, degradation, labels), `model.py`, `experiment.py` (training and evaluation), `make_figures.py` (regenerates `images/gnn_*.png`), `results/` (metrics and weights, v1 and v2, about 170 KB each).
