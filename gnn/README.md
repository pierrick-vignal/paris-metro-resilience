# GNN for shortest paths on a degraded Paris metro network

The challenge version of this project mentioned a GNN that predicts shortest paths on degraded metro graphs. The trained model (226 MB) was lost and its code no longer ran. This folder rebuilds that part from scratch, with a fixed evaluation protocol and exact baselines, and reports the result as it is.

## Task

Given a degraded metro graph (random edge removals, graph kept connected) and a pair (source, target), predict for every station whether it lies on **at least one shortest path** from the source to the target.

- Distance = number of inter-stations (as in `Main.ipynb`, 307 nodes, 377 edges, diameter 29).
- The label "on at least one shortest path" (`d(s,v) + d(v,t) = d(s,t)`) does not depend on how ties are broken, unlike one arbitrary Dijkstra path.
- Exact ground truth comes from breadth-first search on each degraded graph.

## Model

`model.py`: recurrent message passing in plain PyTorch (no extra graph library). One GRU-based step is repeated 32 times with shared weights, so information can travel 32 hops (the diameter is 29). Inputs per node: is-source, is-target, normalized degree. About 42k parameters.

## Protocol

| Item | Value |
|---|---|
| Training | 150 random degraded graphs × 16 (source, target) pairs, half of the pairs chosen so that the degradation changes the answer |
| Validation | 20 graphs, used only to pick the decision threshold (0.8) |
| Test | 40 unseen graphs × 16 pairs, in three settings (see below) |
| Seed | 42, CPU only (4 cores), 30 epochs, about 25 minutes |

Baseline: **static**, i.e. ignore the degradation and use the shortest paths of the intact network. Dijkstra/BFS on the degraded graph is exact by definition (F1 = 1).

## Results

F1 on the node labels (precision / recall in `results/metrics.json`):

| Test set | GNN | Static baseline |
|---|---:|---:|
| Random pairs, random degradations | 0.56 | **0.87** |
| Pairs whose answer changes (affected pairs) | 0.57 | 0.56 |
| Real disruption (`data/removed_interstations.csv`, 8 edges removed, affected pairs) | 0.56 | **0.79** |

Exact match (every station labelled correctly): GNN 0.3 % on random pairs and 0 % elsewhere; the static baseline reaches 75 % on random pairs (most pairs are not affected by a few removed edges).

Inference time per query: about 6.4 ms for the GNN (batched, CPU) against about 0.04 ms for NetworkX shortest paths.

## What this shows

- The GNN learned something (the training loss went from 0.84 to 0.38 and it matches the static baseline on affected pairs), but it **does not beat** the trivial baseline overall, and it is far from the exact algorithm.
- Dijkstra/BFS is exact, faster and needs no training on a graph of this size. A GNN has no advantage here. This is an honest negative result, not an improvement of the method.
- The likely limits are the small training set (150 graphs), the short training, and the difficulty of learning exact distances with mean aggregation over 29 hops. They were not tested one by one.

## Possible next steps

- Feed the static-path indicator as an input so that the model only learns the correction.
- Larger training set and longer training; a regression target (distance to the target) instead of a classification.
- Larger graphs or weighted travel times, where an approximate model could become useful.

## Reproduce

```bash
pip install -r gnn/requirements.txt
python -m pytest tests            # 5 tests
python -m gnn.experiment          # defaults match the table above, writes gnn/results/
```

Files: `metro_graph.py` (graph, degradation, labels), `model.py`, `experiment.py` (training and evaluation), `results/metrics.json`, `results/model.pt` (171 KB).
