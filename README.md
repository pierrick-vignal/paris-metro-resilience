# Data Challenge – Paris Metro Network Resilience

Team project from the IA Pau Data Challenge (subject proposed by Alstom): **simulate disruptions on the Paris metro network and identify the most critical inter-stations**.

Stack: Python, pandas, networkx, matplotlib, Jupyter.

## Table of contents

- [Contributions](#contributions)
- [Problem](#problem)
- [Correcting the metro map](#correcting-the-metro-map)
- [Approach](#approach)
- [Results](#results)
- [Setup and usage](#setup-and-usage)
- [Repository structure](#repository-structure)
- [Fixes since the challenge version](#fixes-since-the-challenge-version)
- [Limitations](#limitations)
- [Possible improvements](#possible-improvements)

## Contributions

Group project from the IA Pau Data Challenge: the team worked on it together and shared the work. This repository is my own clean version of the challenge code. I rewrote the analysis, translated it to English, corrected the metro map, fixed the bugs listed below, analysed every connection instead of 10, and rebuilt the GNN experiment (`gnn/`) with baselines and tests.

## Problem

Input data (original French file and column names are kept):

- the metro map (`plan_du_metro.csv`),
- GPS positions of the stations (`position_gps_des_stations_de_metro.csv`),
- passenger flows (`passagers.csv`: 93,942 trips `de` → `vers` with a passenger count `nombre`, 468,804 passengers in total).

Goals:

1. estimate the passenger flow on every connection and station (shortest path for each trip);
2. simulate the removal of inter-stations and measure the effect on flows and travel distances;
3. identify the most critical inter-stations.

## Correcting the metro map

The map file provided for the challenge lists the stations of all lines in one single chain, so the last station of a line is linked to the first station of the next one. Example: Pointe du Lac (line 8) and Pont de Sèvres (line 9) are neighbours in the file, but 18 km apart. About 43 % of the simulated passengers used at least one of these false connections.

[`data/plan_corrections.csv`](data/plan_corrections.csv) lists every change with its reason: 22 connections removed and 10 added. The original file is unchanged.

| Correction | Removed | Added |
|---|---:|---:|
| Links between two different lines | 15 | 0 |
| Branches of lines 7 and 13 | 2 | 2 |
| Loops of lines 7bis and 10 | 5 | 8 |

Effect on the results:

| Measure | Original map | Corrected map |
|---|---:|---:|
| Connections | 377 | 365 |
| Connections with a detour | 368 | 252 |
| Average trip (inter-stations) | 10.4 | 11.9 |

## Approach

Everything is in `Main.ipynb`.

1. **Loading and cleaning**: duplicate stations, parsing GPS coordinates.
2. **Graph** (`networkx`): one station = one node, one connection = one edge (307 nodes, 365 edges after the correction). The edge weight is 1 by default, or the real haversine distance (`USE_FIXED_DISTANCE`).
3. **Flows**: for each trip, shortest path (Dijkstra), then passengers are accumulated on every edge and station. An option (`USE_PASSENGER_WEIGHTING`) spreads one passenger over all the items of their path.
4. **Most loaded edges and stations**: exported to `results/Overload_edges.csv` and `results/Overload_nodes.csv`.
5. **Bypassable edges**: edges whose removal does not disconnect the graph (they are not bridges). 252 of the 365 edges qualify.
6. **Degradation analysis**: remove one bypassable edge at a time (all 252), then compare with the original network (flow difference on edges and stations, difference in average travel distance). The ranking is exported to `results/critical_intersections.csv`.
7. **Connections without a detour**: for the 113 other edges, count the passengers who have no path left. Exported to `results/connections_without_detour.csv`.
8. **Real case**: apply `data/removed_interstations.csv` and plot the flows on the degraded network.
9. **GNN training set**: generate random degraded graphs with their optimal paths, plus `results/node_ids.csv`.

## Results

Full network (fixed distance, no weighting):

- average travel distance per passenger: 11.9 inter-stations;
- most loaded connections: Concorde – Madeleine (118,000 passengers), Châtelet – Gare de Lyon (102,000) and Châtelet – Pyramides (94,000);
- most loaded stations: Madeleine (160,000) and Châtelet (150,000), then Concorde and Gare de Lyon.

These three connections cannot really be ranked: half of the passengers have several shortest paths of the same length, and the notebook keeps one of them. When passengers are split between tied paths, all three carry between 101,000 and 104,000 passengers, and Châtelet – Gare de Lyon comes first (`scripts/check_tied_paths.py`).

![Top 10 most loaded connections](images/top_flows.png)

**Connections with a detour (252).** Top 5 by increase of the average travel distance, which does not depend on ties:

| Removed inter-station | Increase in average distance |
|---|---:|
| Châtelet – Gare de Lyon | 3.7 % |
| Avenue Émile-Zola – La Motte-Picquet - Grenelle | 2.5 % |
| Châtelet – Pyramides | 2.3 % |
| Denfert-Rochereau – Raspail | 2.2 % |
| Nation – Reuilly - Diderot | 2.2 % |

![Top 10 critical inter-stations](images/critical_interstations.png)

**Connections without a detour (113).** Top 5 by number of passengers cut from their destination:

| Removed inter-station | Passengers cut off | Share |
|---|---:|---:|
| Daumesnil – Michel Bizot | 35,184 | 7.5 % |
| Place d'Italie – Tolbiac | 32,439 | 6.9 % |
| Michel Bizot – Porte Dorée | 32,246 | 6.9 % |
| Maison Blanche – Tolbiac | 29,605 | 6.3 % |
| Porte de Charenton – Porte Dorée | 29,369 | 6.3 % |

These are the first connections of the southern branches of lines 8 and 7: everything beyond them is isolated.

![Top 10 inter-stations without a detour](images/no_detour.png)

**Real case.** `removed_interstations.csv` has 10 rows for 9 different connections (Saint-Marcel → Gare d'Austerlitz is the reversed duplicate of another row). Two of them have no detour: Basilique de Saint-Denis – Saint-Denis - Porte de Paris and Gambetta – Porte de Bagnolet. After the removal, 18,341 passengers (3.9 %) have no path left.

### GNN experiment

A GNN that predicts shortest paths on degraded graphs was rebuilt in [`gnn/`](gnn) and compared with a static baseline and with exact BFS/Dijkstra. It improves on the static baseline for disrupted pairs (F1 0.80 against 0.76) but stays below the exact algorithm and is slower. Details, protocol and limits in [`gnn/README.md`](gnn/README.md).

![GNN against baselines](images/gnn_f1.png)

## Setup and usage

```bash
git clone https://github.com/pierrick-vignal/paris-metro-resilience.git
cd paris-metro-resilience
python -m venv .venv
.venv\Scripts\activate        # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Main.ipynb
```

- Run the notebook **from the repository root** (paths are `data/` and `results/`).
- Full run takes about 3 minutes (most of it is the analysis of the 252 degraded graphs).
- Random seeds are fixed (`SEED = 42`).
- The GNN dataset cell writes `results/generated_graphs.json` (ignored by git because it can be regenerated).

## Repository structure

```
.
├── Main.ipynb          # full analysis (with outputs)
├── data/               # input CSV files
├── results/            # files produced by the notebook
├── gnn/                # GNN experiment, baselines and its README
├── tests/              # tests of the gnn/ code
├── scripts/            # make_figures.py (images below), check_tied_paths.py
├── images/             # figures used in this README
├── requirements.txt
└── README.md
```

## Fixes since the challenge version

- **Metro map** (December 2026): false connections removed, see [Correcting the metro map](#correcting-the-metro-map).
- **GPS file**: Malesherbes was placed in the town of the same name, 63 km from the centre of Paris. Its position is corrected; the results use a fixed distance per connection and do not change.
- **Station flows**: a passenger who crossed a station was counted twice, once per connection.
- **Connections without a detour** are now measured. The first version left them out, although they are the most serious closures.
- **Last section**: the code read the GPS file instead of the metro map (`KeyError: 'vers Station'`). The graph is now built from `plan_du_metro.csv`, and it is no longer rebuilt right after the removals (which cancelled them).
- **Edge flows**: the graph is undirected but flows were stored in the direction of the trip, so A→B and B→A were counted separately and not found again when plotting. Keys are now sorted.
- **Speed**: one Dijkstra run per origin station (instead of one per trip) and `nx.bridges` for bypassable edges. This makes it possible to analyse all 368 edges instead of 10 (252 after the map correction).
- Misc: random seed, file paths, UTF-8 encoding, badly formatted `print` in `degrade_plan`, `use_passenger_weighting` ignored in `analyze_degraded_graphs`, English naming and documentation.

## Limitations

- **Distance = number of inter-stations** by default. Travel times, transfer walking time, train frequency and line capacity are not modelled.
- **A single shortest path per trip.** With a fixed distance many paths are tied (half of the passengers) and the choice between them is arbitrary, so the flows of individual connections depend on it. In reality passengers spread out.
- **No capacity or congestion model**: we measure flows, not saturation.
- The graph is **undirected** and merges all lines: lines are not distinguished.
- Percentage differences are very large for edges with a low initial flow (several thousand % at most), so averages should be read with care.
- **The map was corrected by hand** from the public metro map. It covers the network of the challenge file, without later extensions (line 14 stops at Olympiades, for example).
- Only one edge is removed at a time: the cumulative effect of simultaneous failures is not captured.
- The README shows bar charts only, no geographic map.
- With `USE_POSITIONS=True`, stations without GPS coordinates are ignored.
- **The original GNN could not be recovered** (trained model of 226 MB lost, code no longer ran). It was rebuilt from scratch in [`gnn/`](gnn); on this small graph it improves on a static baseline for disrupted pairs but stays below exact BFS/Dijkstra (see [`gnn/README.md`](gnn/README.md)).
- Energy impact (Green AI part of the challenge, GAIA platform) is not included.
- No automated tests for the notebook (checked by re-running it); the graph and `gnn/` code has 6 tests in `tests/`.

## Possible improvements

- Use **real travel times** (inter-station times, transfer penalty).
- **Spread passengers** over several close paths (k shortest paths) and iterate with a congestion model.
- Add **line capacities** and measure saturation.
- Remove **several edges at once** (iterative approach sketched in the notebook) and test station removals.
- Improve the GNN of [`gnn/`](gnn) (larger training set, distance regression, static-path input).
- Move the rest of the notebook code into a Python module.

## Data

The files in `data/` come from the Data Challenge (metro map, station GPS positions, passenger flows).
