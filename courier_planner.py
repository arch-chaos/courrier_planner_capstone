"""
Mini-Courier Planner - Capstone Assignment (ETCCDA302)
Student Name: Vishal Jangir
Roll Number: 2501410073
Programme: B.Tech CSE (Cybersecurity), 2nd Year / 3rd Semester
Course: Design & Analysis of Algorithms (ETCCDA302)
Faculty: Dr. Shweta Agarwal
"""

import json
import time
import random
import heapq
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==============================================================================
# PHASE 1: DATA DESIGN & PROBLEM REPRESENTATION
# ==============================================================================
class Parcel:
    """Represents a delivery parcel with priority, deadline, weight, and value."""
    def __init__(self, parcel_id, destination, weight, value, priority, deadline):
        self.parcel_id = parcel_id
        self.destination = destination
        self.weight = weight        # in kg (integer for 0/1 Knapsack DP)
        self.value = value          # utility/revenue score
        self.priority = priority    # 1 (Highest) to 5 (Lowest)
        self.deadline = deadline    # delivery deadline in hours from dispatch

    def to_dict(self):
        return {
            "parcel_id": self.parcel_id,
            "destination": self.destination,
            "weight": self.weight,
            "value": self.value,
            "priority": self.priority,
            "deadline": self.deadline,
        }

    def __repr__(self):
        return (
            f"Parcel({self.parcel_id}, dest={self.destination}, "
            f"w={self.weight}kg, val={self.value}, prio={self.priority}, ddl={self.deadline}h)"
        )


class CityGraph:
    """Weighted undirected graph representing delivery hubs and customer locations."""
    def __init__(self):
        self.adj = {}  # node -> list of (neighbor, distance_km)

    def add_edge(self, u, v, distance):
        self.adj.setdefault(u, []).append((v, distance))
        self.adj.setdefault(v, []).append((u, distance))

    @classmethod
    def from_dict(cls, edge_list):
        graph = cls()
        for u, v, dist in edge_list:
            graph.add_edge(u, v, dist)
        return graph


# ==============================================================================
# PHASE 2: PACKAGE PRIORITIZATION (MERGE SORT) & BOX FILLING (0/1 KNAPSACK DP)
# ==============================================================================
def merge_sort_parcels(parcels):
    """
    Sorts parcels using Merge Sort in O(N log N) time and O(N) auxiliary space.
    Sort Key: (priority ascending, deadline ascending, -value descending)
    Ensures urgent, tight-deadline, high-value parcels are prioritized first.
    """
    if len(parcels) <= 1:
        return parcels[:]

    mid = len(parcels) // 2
    left = merge_sort_parcels(parcels[:mid])
    right = merge_sort_parcels(parcels[mid:])
    return _merge(left, right)


def _merge(left, right):
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        key_l = (left[i].priority, left[i].deadline, -left[i].value)
        key_r = (right[j].priority, right[j].deadline, -right[j].value)
        if key_l <= key_r:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def knapsack_box_filling(parcels, capacity, return_table=False):
    """
    0/1 Knapsack Dynamic Programming in O(N * W) time and O(N * W) space.
    Selects the subset of parcels maximizing total value within vehicle capacity.
    """
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        w_i = parcels[i - 1].weight
        v_i = parcels[i - 1].value
        for w in range(capacity + 1):
            if w_i <= w:
                dp[i][w] = max(dp[i - 1][w], v_i + dp[i - 1][w - w_i])
            else:
                dp[i][w] = dp[i - 1][w]

    # Backtrack to find selected parcels
    selected = []
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            selected.append(parcels[i - 1])
            w -= parcels[i - 1].weight

    selected.reverse()
    max_value = dp[n][capacity]
    if return_table:
        return max_value, selected, dp
    return max_value, selected


# ==============================================================================
# PHASE 3: ROUTE MAKER (DIJKSTRA'S SHORTEST PATH + NEAREST-NEIGHBOR TSP)
# ==============================================================================
def dijkstra_shortest_paths(graph, source):
    """
    Computes shortest paths from `source` to all reachable nodes in O((V + E) log V).
    Returns (distances_dict, previous_node_dict).
    """
    dist = {node: float("inf") for node in graph.adj}
    prev = {node: None for node in graph.adj}
    dist[source] = 0
    pq = [(0, source)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, weight in graph.adj.get(u, []):
            if dist[u] + weight < dist[v]:
                dist[v] = dist[u] + weight
                prev[v] = u
                heapq.heappush(pq, (dist[v], v))

    return dist, prev


def reconstruct_path(prev, start, end):
    """Reconstructs the exact node sequence from `start` to `end`."""
    path = []
    curr = end
    while curr is not None:
        path.append(curr)
        curr = prev[curr]
    path.reverse()
    return path if path and path[0] == start else []


def nearest_neighbor_tsp(graph, depot, destinations):
    """
    Approximates the Traveling Salesperson Problem (TSP) route starting and ending
    at `depot` using the Nearest-Neighbor heuristic powered by Dijkstra distances.
    Time Complexity: O(K^2 + K * (V + E) log V) where K = unique delivery stops.
    """
    unique_stops = list(dict.fromkeys(destinations))
    all_nodes = [depot] + [s for s in unique_stops if s != depot]

    # Precompute all-pairs shortest distances among required nodes via Dijkstra
    shortest_dist = {}
    shortest_paths = {}
    for node in all_nodes:
        d_map, p_map = dijkstra_shortest_paths(graph, node)
        shortest_dist[node] = d_map
        shortest_paths[node] = p_map

    unvisited = set(s for s in unique_stops if s != depot)
    current = depot
    tour_stops = [depot]
    detailed_legs = []
    total_distance = 0

    while unvisited:
        nearest = min(unvisited, key=lambda city: shortest_dist[current][city])
        leg_dist = shortest_dist[current][nearest]
        leg_path = reconstruct_path(shortest_paths[current], current, nearest)
        detailed_legs.append((current, nearest, leg_dist, leg_path))
        total_distance += leg_dist
        current = nearest
        tour_stops.append(current)
        unvisited.remove(current)

    # Return to depot
    if current != depot:
        return_dist = shortest_dist[current][depot]
        return_path = reconstruct_path(shortest_paths[current], current, depot)
        detailed_legs.append((current, depot, return_dist, return_path))
        total_distance += return_dist
        tour_stops.append(depot)

    return tour_stops, total_distance, detailed_legs


# ==============================================================================
# PHASE 4: PERFORMANCE BENCHMARKING & CHART GENERATION
# ==============================================================================
def generate_synthetic_dataset(num_parcels, num_nodes=25, seed=42):
    """Generates random synthetic parcels and a connected weighted graph for scaling tests."""
    rng = random.Random(seed + num_parcels)
    nodes = ["Depot"] + [f"Loc_{i}" for i in range(1, num_nodes)]
    graph = CityGraph()

    # Ensure connected backbone (spanning tree)
    for i in range(1, num_nodes):
        parent = rng.randint(0, i - 1)
        graph.add_edge(nodes[parent], nodes[i], rng.randint(2, 15))

    # Add extra cross-edges for realistic road network density
    for _ in range(num_nodes * 2):
        u, v = rng.sample(nodes, 2)
        if u != v:
            graph.add_edge(u, v, rng.randint(3, 20))

    parcels = [
        Parcel(
            parcel_id=f"PKG-{i:04d}",
            destination=rng.choice(nodes[1:]),
            weight=rng.randint(1, 12),
            value=rng.randint(10, 100),
            priority=rng.randint(1, 5),
            deadline=rng.randint(1, 24),
        )
        for i in range(1, num_parcels + 1)
    ]
    return graph, parcels


def run_benchmarks(output_dir="output"):
    """Benchmarks Merge Sort, 0/1 Knapsack DP, and Dijkstra + TSP across dataset sizes."""
    os.makedirs(output_dir, exist_ok=True)
    sizes = [10, 50, 100, 250, 500, 1000]
    capacity = 60  # fixed courier van capacity (kg)

    results = []
    for n in sizes:
        graph, parcels = generate_synthetic_dataset(n, num_nodes=min(40, 10 + n // 15))

        t0 = time.perf_counter()
        sorted_parcels = merge_sort_parcels(parcels)
        t_sort = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        _, selected = knapsack_box_filling(sorted_parcels, capacity)
        t_knapsack = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        destinations = [p.destination for p in selected]
        nearest_neighbor_tsp(graph, "Depot", destinations)
        t_routing = (time.perf_counter() - t2) * 1000.0

        results.append({
            "n": n,
            "sort_ms": round(t_sort, 4),
            "knapsack_ms": round(t_knapsack, 4),
            "routing_ms": round(t_routing, 4),
            "total_ms": round(t_sort + t_knapsack + t_routing, 4),
        })

    # Plot runtime chart
    plt.figure(figsize=(9, 5.2))
    ns = [r["n"] for r in results]
    plt.plot(ns, [r["sort_ms"] for r in results], marker="o", linewidth=2, label="Merge Sort O(N log N)")
    plt.plot(ns, [r["knapsack_ms"] for r in results], marker="s", linewidth=2, label="0/1 Knapsack DP O(N·W)")
    plt.plot(ns, [r["routing_ms"] for r in results], marker="^", linewidth=2, label="Dijkstra + NN-TSP")
    plt.plot(ns, [r["total_ms"] for r in results], marker="d", linestyle="--", linewidth=2, label="Total Pipeline Time")

    plt.title("Mini-Courier Planner: Algorithmic Runtime Scaling (Vishal Jangir - 2501410073)", fontsize=11, fontweight="bold")
    plt.xlabel("Number of Parcels (N)", fontsize=10)
    plt.ylabel("Execution Time (milliseconds)", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    chart_path = os.path.join(output_dir, "runtime_comparison.png")
    plt.savefig(chart_path, dpi=200)
    plt.close()

    return results, chart_path


# ==============================================================================
# MAIN DEMONSTRATION PIPELINE
# ==============================================================================
def run_sample_pipeline(dataset_path="data/sample_dataset.json"):
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    depot = data["depot"]
    capacity = data["vehicle_capacity_kg"]
    graph = CityGraph.from_dict(data["edges"])
    parcels = [Parcel(**p) for p in data["parcels"]]

    print("=" * 72)
    print("MINI-COURIER PLANNER | VISHAL JANGIR (2501410073) | ETCCDA302")
    print("=" * 72)
    print(f"Depot: {depot} | Vehicle Capacity: {capacity} kg | Total Parcels: {len(parcels)}\n")

    # Step 1: Merge Sort Prioritization
    sorted_parcels = merge_sort_parcels(parcels)
    print("[PHASE 2A] PRIORITIZED PARCELS (MERGE SORT: Priority -> Deadline -> Value):")
    for idx, p in enumerate(sorted_parcels, 1):
        print(f"  {idx}. {p}")

    # Step 2: 0/1 Knapsack DP Optimization
    max_val, selected_parcels, dp_table = knapsack_box_filling(
        sorted_parcels, capacity, return_table=True
    )
    total_weight = sum(p.weight for p in selected_parcels)
    print(f"\n[PHASE 2B] OPTIMAL PACKING PLAN (0/1 KNAPSACK DP):")
    print(f"  Selected Count : {len(selected_parcels)} / {len(parcels)}")
    print(f"  Total Weight   : {total_weight} / {capacity} kg")
    print(f"  Total Value    : {max_val}")
    for p in selected_parcels:
        print(f"  -> PACKED: {p.parcel_id} | Dest: {p.destination} | Weight: {p.weight}kg | Value: {p.value}")

    print("\n  DP Table (Rows: Items 0..N, Cols: Capacity 0..W):")
    header = "  i\w | " + " ".join(f"{w:3d}" for w in range(capacity + 1))
    print(header)
    print("  " + "-" * (len(header) - 2))
    for i, row in enumerate(dp_table):
        print(f"  {i:3d} | " + " ".join(f"{val:3d}" for val in row))

    # Step 3: Dijkstra + Nearest-Neighbor TSP Route Optimization
    delivery_destinations = [p.destination for p in selected_parcels]
    tour_stops, total_dist, legs = nearest_neighbor_tsp(graph, depot, delivery_destinations)

    print(f"\n[PHASE 3] OPTIMIZED DELIVERY ROUTE (DIJKSTRA + NEAREST-NEIGHBOR TSP):")
    print(f"  Stop Sequence  : {' -> '.join(tour_stops)}")
    print(f"  Total Distance : {total_dist} km")
    print("  Turn-by-Turn Shortest Path Breakdown:")
    for u, v, dist, path in legs:
        print(f"    * {u} -> {v} ({dist} km) via [{' -> '.join(path)}]")

    # Step 4: Performance Benchmarking
    bench_results, chart_file = run_benchmarks("output")
    print(f"\n[PHASE 4] PERFORMANCE BENCHMARK RESULTS (Chart saved to {chart_file}):")
    print(f"  {'N':>6} | {'MergeSort (ms)':>14} | {'Knapsack (ms)':>13} | {'Dijkstra+TSP (ms)':>17} | {'Total (ms)':>10}")
    print("  " + "-" * 70)
    for r in bench_results:
        print(
            f"  {r['n']:>6} | {r['sort_ms']:>14.4f} | {r['knapsack_ms']:>13.4f} | "
            f"{r['routing_ms']:>17.4f} | {r['total_ms']:>10.4f}"
        )
    print("=" * 72)


if __name__ == "__main__":
    run_sample_pipeline()
