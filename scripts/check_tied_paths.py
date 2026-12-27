"""Check how much the ranking of the most loaded connections depends on ties.

Many trips have several shortest paths of the same length. The notebook picks one
of them; this script splits the passengers equally between all of them.

Run from the repository root:  python -m scripts.check_tied_paths
"""
from collections import defaultdict

import networkx as nx
import pandas as pd

from gnn.metro_graph import DATA_DIR, load_graph

G = load_graph()
trips = pd.read_csv(DATA_DIR / "passagers.csv", encoding="utf-8")
trips = trips[trips["de"].isin(G) & trips["vers"].isin(G)]

flow = defaultdict(float)
single_path = 0
for start, group in trips.groupby("de"):
    distance = nx.single_source_shortest_path_length(G, start)
    arrivals = group.groupby("vers")["nombre"].sum()
    order = sorted(distance, key=distance.get)

    # Number of shortest paths from start to every station
    paths = {start: 1}
    for station in order[1:]:
        paths[station] = sum(paths[n] for n in G[station] if distance[n] == distance[station] - 1)
    single_path += sum(count for station, count in arrivals.items() if paths[station] == 1)

    # Send the passengers back towards the start, split between the shortest paths
    passing = defaultdict(float)
    for station in reversed(order):
        total = passing[station] + arrivals.get(station, 0)
        for neighbour in G[station]:
            if distance[neighbour] == distance[station] - 1:
                share = total * paths[neighbour] / paths[station]
                passing[neighbour] += share
                flow[tuple(sorted((station, neighbour)))] += share

print(f"Passengers with a single shortest path: {single_path / trips['nombre'].sum():.0%}")
print("Most loaded connections, passengers split between tied paths:")
for (a, b), value in sorted(flow.items(), key=lambda item: -item[1])[:5]:
    print(f"  {a} - {b}: {value:,.0f}")
