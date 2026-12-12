"""Travel Optimizer - Graph Routing, Waypoint Optimization, and Budget Allocation.

This module provides:
1. TravelGraph: A graph data structure for multi-modal travel networks.
2. dijkstra_shortest_path: Dijkstra's algorithm implemented from scratch using heapq.
3. find_multi_city_route: Multi-city waypoint route chaining.
4. optimize_waypoint_order: Held-Karp Bitmask DP for optimal city visiting permutation.
5. allocate_budget_dp: Multiple-Choice Knapsack 2D DP budget allocation with Pareto frontier.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence


class GraphError(Exception):
    """Base exception for graph-related operations."""


class PathNotFoundError(GraphError):
    """Raised when no path exists between two nodes in the graph."""


class UnreachableDestinationError(PathNotFoundError):
    """Raised when the target destination cannot be reached from the source."""


class BudgetInfeasibleError(ValueError):
    """Raised when a requested budget cannot satisfy one choice per category."""


@dataclass(frozen=True)
class Edge:
    """Represents a directed travel connection between two cities."""

    u: str
    v: str
    distance_km: float = 0.0
    time_hrs: float = 0.0
    cost: float = 0.0
    properties: dict[str, Any] = field(default_factory=dict)

    def get_weight(self, weight_key: str) -> float:
        """Retrieve edge weight by key (supports standard names and aliases)."""
        key_normalized = weight_key.strip().lower()
        if key_normalized in ("cost", "base_transit_cost", "transit_cost", "price", "fare"):
            return float(self.cost)
        elif key_normalized in ("distance", "distance_km", "dist", "dist_km", "km"):
            return float(self.distance_km)
        elif key_normalized in ("time", "time_hrs", "transit_time", "duration", "hours", "hrs"):
            return float(self.time_hrs)
        elif weight_key in self.properties:
            return float(self.properties[weight_key])
        elif hasattr(self, weight_key):
            return float(getattr(self, weight_key))
        raise KeyError(
            f"Weight key '{weight_key}' not found on connection '{self.u}' -> '{self.v}'. "
            f"Available keys: ['cost', 'distance_km', 'time_hrs'] + {list(self.properties.keys())}"
        )


@dataclass
class RouteResult:
    """Result of a route computation between cities."""

    path: list[str]
    total_distance: float
    total_time: float
    total_cost: float
    weight_key: str = "cost"

    @property
    def distance_km(self) -> float:
        return self.total_distance

    @property
    def time_hrs(self) -> float:
        return self.total_time

    @property
    def transit_time_hrs(self) -> float:
        return self.total_time

    @property
    def base_transit_cost(self) -> float:
        return self.total_cost

    @property
    def cost(self) -> float:
        return self.total_cost

    @property
    def distance(self) -> float:
        return self.total_distance

    @property
    def time(self) -> float:
        return self.total_time

    @property
    def total_weight(self) -> float:
        """Return the total accumulated weight for the chosen optimization metric."""
        key_normalized = self.weight_key.strip().lower()
        if key_normalized in ("cost", "base_transit_cost", "transit_cost", "price", "fare"):
            return self.total_cost
        elif key_normalized in ("distance", "distance_km", "dist", "dist_km", "km"):
            return self.total_distance
        elif key_normalized in ("time", "time_hrs", "transit_time", "duration", "hours", "hrs"):
            return self.total_time
        return self.total_cost

    def __iter__(self) -> Iterator[Any]:
        """Allows 4-tuple unpacking: (path, total_distance, total_time, total_cost)."""
        return iter((self.path, self.total_distance, self.total_time, self.total_cost))

    def __len__(self) -> int:
        return 4

    def __getitem__(self, item: int | str) -> Any:
        if isinstance(item, int):
            return (self.path, self.total_distance, self.total_time, self.total_cost)[item]
        if not isinstance(item, str):
            raise TypeError(f"Key must be int or str, got {type(item).__name__}")
        key = item.strip().lower()
        if key in ("path", "cities", "route"):
            return self.path
        elif key in ("total_distance", "distance", "distance_km", "dist"):
            return self.total_distance
        elif key in ("total_time", "time", "time_hrs", "transit_time", "duration"):
            return self.total_time
        elif key in ("total_cost", "cost", "base_transit_cost", "price"):
            return self.total_cost
        elif key in ("total_weight", "weight"):
            return self.total_weight
        elif key in ("weight_key",):
            return self.weight_key
        raise KeyError(f"Key '{item}' not found in RouteResult")

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "total_distance": self.total_distance,
            "total_time": self.total_time,
            "total_cost": self.total_cost,
            "weight_key": self.weight_key,
        }


@dataclass
class WaypointOptimizationResult:
    """Result of Held-Karp bitmask DP waypoint ordering."""

    optimal_order: list[str]
    total_weight: float
    weight_key: str
    route_result: RouteResult
    input_order_weight: float

    @property
    def savings(self) -> float:
        return round(self.input_order_weight - self.total_weight, 4)

    def savings_vs_input_order(self) -> float:
        """Return savings compared to the input order weight."""
        return self.savings

    @property
    def savings_pct(self) -> float:
        if self.input_order_weight == 0:
            return 0.0
        return round(100.0 * self.savings / self.input_order_weight, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "optimal_order": self.optimal_order,
            "total_weight": self.total_weight,
            "weight_key": self.weight_key,
            "input_order_weight": self.input_order_weight,
            "savings": self.savings,
            "savings_pct": self.savings_pct,
            "route": self.route_result.to_dict(),
        }


@dataclass
class BudgetAllocationResult:
    """Result of Multiple-Choice Knapsack budget allocation."""

    selected_options: dict[str, dict[str, Any]]
    total_cost: int
    remaining_budget: int
    total_utility: float

    @property
    def total_rating(self) -> float:
        return self.total_utility

    @property
    def total_utility_score(self) -> float:
        return self.total_utility

    @property
    def options(self) -> list[dict[str, Any]]:
        return list(self.selected_options.values())

    def __iter__(self) -> Iterator[Any]:
        """Allows 4-tuple unpacking: (selected_options, total_cost, remaining_budget, total_utility)."""
        return iter((self.selected_options, self.total_cost, self.remaining_budget, self.total_utility))

    def __len__(self) -> int:
        return 4

    def __getitem__(self, item: int | str) -> Any:
        if isinstance(item, int):
            return (self.selected_options, self.total_cost, self.remaining_budget, self.total_utility)[item]
        if not isinstance(item, str):
            raise TypeError(f"Key must be int or str, got {type(item).__name__}")
        key = item.strip().lower()
        if key in ("selected_options", "selections", "options_dict"):
            return self.selected_options
        elif key in ("total_cost", "cost", "spent"):
            return self.total_cost
        elif key in ("remaining_budget", "remaining", "surplus"):
            return self.remaining_budget
        elif key in ("total_utility", "total_rating", "total_utility_score", "utility", "rating", "score"):
            return self.total_utility
        elif key in ("options", "selected_list"):
            return self.options
        elif item in self.selected_options:
            return self.selected_options[item]
        raise KeyError(f"Key '{item}' not found in BudgetAllocationResult")

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_options": self.selected_options,
            "total_cost": self.total_cost,
            "remaining_budget": self.remaining_budget,
            "total_utility": self.total_utility,
        }


class TravelGraph:
    """Multi-modal travel graph holding cities and transit connections."""

    def __init__(self) -> None:
        self.nodes: set[str] = set()
        self.adj: dict[str, list[Edge]] = {}

    def add_node(self, node: str) -> None:
        if not isinstance(node, str) or not node.strip():
            raise ValueError("City node name must be a non-empty string")
        if node not in self.nodes:
            self.nodes.add(node)
            self.adj[node] = []

    def add_edge(self, u: str, v: str, distance_km: float = 0.0, time_hrs: float = 0.0,
                 cost: float = 0.0, bidirectional: bool = True, **kwargs: Any) -> None:
        props = dict(kwargs)
        if "distance" in props and not distance_km:
            distance_km = float(props.pop("distance"))
        if "dist" in props and not distance_km:
            distance_km = float(props.pop("dist"))
        if "time" in props and not time_hrs:
            time_hrs = float(props.pop("time"))
        if "transit_time" in props and not time_hrs:
            time_hrs = float(props.pop("transit_time"))
        if "base_cost" in props and not cost:
            cost = float(props.pop("base_cost"))
        if "base_transit_cost" in props and not cost:
            cost = float(props.pop("base_transit_cost"))

        dist_f, time_f, cost_f = float(distance_km), float(time_hrs), float(cost)
        if dist_f < 0 or time_f < 0 or cost_f < 0:
            raise ValueError(f"Edge metrics must be non-negative: distance_km={dist_f}, time_hrs={time_f}, cost={cost_f}")

        self.add_node(u)
        self.add_node(v)
        self.adj[u].append(Edge(u=u, v=v, distance_km=dist_f, time_hrs=time_f, cost=cost_f, properties=props))
        if bidirectional:
            self.adj[v].append(Edge(u=v, v=u, distance_km=dist_f, time_hrs=time_f, cost=cost_f, properties=props))

    def get_edges(self, node: str) -> list[Edge]:
        if node not in self.nodes:
            raise KeyError(f"City '{node}' does not exist in graph")
        return self.adj[node]

    def get_neighbors(self, node: str) -> list[str]:
        return [edge.v for edge in self.get_edges(node)]

    def __contains__(self, node: str) -> bool:
        return node in self.nodes

    def __len__(self) -> int:
        return len(self.nodes)

    def __repr__(self) -> str:
        total_edges = sum(len(edges) for edges in self.adj.values())
        return f"<TravelGraph: {len(self.nodes)} cities, {total_edges} connections>"

    def dijkstra_shortest_path(self, start: str, end: str, weight_key: str = "cost",
                               raise_on_unreachable: bool = True) -> RouteResult | None:
        return dijkstra_shortest_path(self, start, end, weight_key=weight_key, raise_on_unreachable=raise_on_unreachable)

    def find_multi_city_route(self, cities: Sequence[str], weight_key: str = "cost") -> RouteResult:
        return find_multi_city_route(self, cities, weight_key=weight_key)


def dijkstra_shortest_path(graph: TravelGraph, start: str, end: str, weight_key: str = "cost",
                           raise_on_unreachable: bool = True) -> RouteResult | None:
    """Compute the optimal path using Dijkstra's algorithm from scratch with heapq."""
    if start not in graph:
        if raise_on_unreachable:
            raise UnreachableDestinationError(f"Starting city '{start}' does not exist in graph")
        return None
    if end not in graph:
        if raise_on_unreachable:
            raise UnreachableDestinationError(f"Destination city '{end}' does not exist in graph")
        return None
    if start == end:
        return RouteResult(path=[start], total_distance=0.0, total_time=0.0, total_cost=0.0, weight_key=weight_key)

    distances: dict[str, float] = {node: float("inf") for node in graph.nodes}
    distances[start] = 0.0
    predecessors: dict[str, tuple[str, Edge]] = {}
    seq = 0
    pq: list[tuple[float, int, str]] = [(0.0, seq, start)]
    visited: set[str] = set()

    while pq:
        curr_dist, _, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        if u == end:
            break
        for edge in graph.get_edges(u):
            v = edge.v
            if v in visited:
                continue
            weight = edge.get_weight(weight_key)
            if weight < 0:
                raise ValueError(f"Dijkstra's algorithm does not support negative weights: {weight} on edge '{u}' -> '{v}'")
            new_dist = curr_dist + weight
            if new_dist < distances[v]:
                distances[v] = new_dist
                predecessors[v] = (u, edge)
                seq += 1
                heapq.heappush(pq, (new_dist, seq, v))

    if end not in predecessors:
        if raise_on_unreachable:
            raise UnreachableDestinationError(f"Destination city '{end}' is unreachable from start '{start}'")
        return None

    curr = end
    path_rev = [curr]
    edges_rev: list[Edge] = []
    while curr != start:
        prev_node, edge = predecessors[curr]
        path_rev.append(prev_node)
        edges_rev.append(edge)
        curr = prev_node

    path = list(reversed(path_rev))
    edges = list(reversed(edges_rev))
    return RouteResult(
        path=path,
        total_distance=round(sum(e.distance_km for e in edges), 4),
        total_time=round(sum(e.time_hrs for e in edges), 4),
        total_cost=round(sum(e.cost for e in edges), 4),
        weight_key=weight_key,
    )


def find_multi_city_route(graph: TravelGraph, cities: Sequence[str], weight_key: str = "cost") -> RouteResult:
    """Chains optimal paths across an ordered list of waypoint cities."""
    if not cities:
        return RouteResult(path=[], total_distance=0.0, total_time=0.0, total_cost=0.0, weight_key=weight_key)
    for city in cities:
        if city not in graph:
            raise UnreachableDestinationError(f"Waypoint city '{city}' does not exist in graph")
    if len(cities) == 1:
        return RouteResult(path=[cities[0]], total_distance=0.0, total_time=0.0, total_cost=0.0, weight_key=weight_key)

    full_path: list[str] = []
    total_distance = 0.0
    total_time = 0.0
    total_cost = 0.0

    for i in range(len(cities) - 1):
        leg = dijkstra_shortest_path(graph, cities[i], cities[i + 1], weight_key=weight_key, raise_on_unreachable=True)
        if leg is None:
            raise UnreachableDestinationError(f"Leg between '{cities[i]}' and '{cities[i+1]}' is unreachable")
        if i == 0:
            full_path.extend(leg.path)
        else:
            full_path.extend(leg.path[1:])
        total_distance += leg.total_distance
        total_time += leg.total_time
        total_cost += leg.total_cost

    return RouteResult(path=full_path, total_distance=round(total_distance, 4),
                       total_time=round(total_time, 4), total_cost=round(total_cost, 4), weight_key=weight_key)


def optimize_waypoint_order(graph: TravelGraph, start_city: str, waypoints: Sequence[str],
                            weight_key: str = "cost") -> WaypointOptimizationResult:
    """Find the optimal visiting permutation using Held-Karp Bitmask DP.

    Computes all-pairs shortest paths between start_city and every waypoint, then
    solves for the minimum-weight Hamiltonian path from start_city through all
    waypoints using bitmask DP in O(n^2 * 2^n) time and O(n * 2^n) space.
    """
    if start_city not in graph:
        raise UnreachableDestinationError(f"Start city '{start_city}' does not exist in graph")
    for wp in waypoints:
        if wp not in graph:
            raise UnreachableDestinationError(f"Waypoint '{wp}' does not exist in graph")

    wp_list = list(waypoints)
    n = len(wp_list)

    if n == 0:
        route = RouteResult(path=[start_city], total_distance=0.0, total_time=0.0, total_cost=0.0, weight_key=weight_key)
        return WaypointOptimizationResult(optimal_order=[start_city], total_weight=0.0, weight_key=weight_key,
                                          route_result=route, input_order_weight=0.0)

    # All nodes: index 0 = start_city, indices 1..n = waypoints
    all_nodes = [start_city] + wp_list
    INF = float("inf")

    # All-pairs shortest path weights via Dijkstra
    dist: list[list[float]] = [[INF] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dist[i][i] = 0.0
    for i in range(n + 1):
        for j in range(n + 1):
            if i == j:
                continue
            result = dijkstra_shortest_path(graph, all_nodes[i], all_nodes[j],
                                            weight_key=weight_key, raise_on_unreachable=False)
            if result is not None:
                dist[i][j] = result.total_weight

    # Held-Karp bitmask DP
    full_mask = (1 << n) - 1
    dp: list[list[float]] = [[INF] * n for _ in range(1 << n)]
    parent: list[list[int]] = [[-1] * n for _ in range(1 << n)]

    for j in range(n):
        dp[1 << j][j] = dist[0][j + 1]

    for mask in range(1, 1 << n):
        for j in range(n):
            if not (mask & (1 << j)):
                continue
            if dp[mask][j] == INF:
                continue
            for k in range(n):
                if mask & (1 << k):
                    continue
                new_mask = mask | (1 << k)
                new_cost = dp[mask][j] + dist[j + 1][k + 1]
                if new_cost < dp[new_mask][k]:
                    dp[new_mask][k] = new_cost
                    parent[new_mask][k] = j

    best_cost = INF
    last = -1
    for j in range(n):
        if dp[full_mask][j] < best_cost:
            best_cost = dp[full_mask][j]
            last = j

    if last == -1 or best_cost == INF:
        raise UnreachableDestinationError(f"Cannot find a path visiting all waypoints from '{start_city}'")

    order_indices: list[int] = []
    mask = full_mask
    cur = last
    while cur != -1:
        order_indices.append(cur)
        prev = parent[mask][cur]
        mask ^= (1 << cur)
        cur = prev
    order_indices.reverse()

    optimal_order = [start_city] + [wp_list[i] for i in order_indices]
    route_result = find_multi_city_route(graph, optimal_order, weight_key=weight_key)

    input_order = [start_city] + wp_list
    input_route = find_multi_city_route(graph, input_order, weight_key=weight_key)

    return WaypointOptimizationResult(
        optimal_order=optimal_order, total_weight=round(best_cost, 4), weight_key=weight_key,
        route_result=route_result, input_order_weight=round(input_route.total_weight, 4),
    )


def _run_mckp_dp(
    cat_names: list[str],
    scaled_cats: list[list[tuple[int, float, int]]],
    max_budget: int,
) -> tuple[list[list[float]], list[list[tuple[int, int]]]]:
    """Run the core MCKP DP table fill. Returns (dp, parent) tables."""
    num_categories = len(cat_names)
    dp: list[list[float]] = [[float("-inf")] * (max_budget + 1) for _ in range(num_categories + 1)]
    parent: list[list[tuple[int, int]]] = [[(-1, -1)] * (max_budget + 1) for _ in range(num_categories + 1)]
    dp[0][0] = 0.0

    for i in range(1, num_categories + 1):
        for scaled_cost, rating, opt_idx in scaled_cats[i - 1]:
            for prev_b in range(0, max_budget - scaled_cost + 1):
                if dp[i - 1][prev_b] != float("-inf"):
                    cand = dp[i - 1][prev_b] + rating
                    curr_b = prev_b + scaled_cost
                    if cand > dp[i][curr_b] + 1e-9:
                        dp[i][curr_b] = cand
                        parent[i][curr_b] = (prev_b, opt_idx)

    return dp, parent


def _validate_categories(
    categories: Mapping[str, Sequence[dict[str, Any]]],
    nights: int,
    scalable_categories: set[str],
) -> tuple[list[str], list[list[tuple[int, float, int]]], int]:
    """Validate and build scaled option lists. Returns (cat_names, scaled_cats, min_possible_cost)."""
    cat_names = list(categories.keys())
    scaled_cats: list[list[tuple[int, float, int]]] = []
    min_possible_cost = 0

    for cat_name in cat_names:
        options = categories[cat_name]
        if not options:
            raise BudgetInfeasibleError(f"Category '{cat_name}' has no available options to select from")

        cat_min: int | None = None
        cat_scaled: list[tuple[int, float, int]] = []

        for opt_idx, opt in enumerate(options):
            if not isinstance(opt, dict):
                raise ValueError(f"Option in category '{cat_name}' must be a dict, got {type(opt).__name__}")
            if "name" not in opt or "cost" not in opt or "rating" not in opt:
                raise ValueError(f"Option in category '{cat_name}' must contain 'name', 'cost', and 'rating': {opt}")
            cost_val = opt["cost"]
            if not isinstance(cost_val, int) or cost_val < 0:
                raise ValueError(
                    f"Option '{opt.get('name')}' in category '{cat_name}' has invalid cost: {cost_val}. "
                    "Cost must be a non-negative integer."
                )
            if float(opt["rating"]) < 0:
                raise ValueError(f"Option '{opt.get('name')}' in category '{cat_name}' has negative rating: {opt['rating']}")

            scale = nights if cat_name.lower() in scalable_categories else 1
            sc = cost_val * scale
            cat_scaled.append((sc, float(opt["rating"]), opt_idx))
            if cat_min is None or sc < cat_min:
                cat_min = sc

        scaled_cats.append(cat_scaled)
        if cat_min is not None:
            min_possible_cost += cat_min

    return cat_names, scaled_cats, min_possible_cost


def allocate_budget_dp(
    categories: Mapping[str, Sequence[dict[str, Any]]],
    max_budget: int,
    nights_per_city: int = 1,
) -> BudgetAllocationResult:
    """Solve budget allocation using 2D DP (Multiple-Choice Knapsack).

    Scales accommodation and activity costs by nights_per_city.
    """
    if max_budget < 0:
        raise BudgetInfeasibleError(f"max_budget cannot be negative (got {max_budget})")
    if not categories:
        return BudgetAllocationResult(selected_options={}, total_cost=0, remaining_budget=max_budget, total_utility=0.0)

    nights = max(1, nights_per_city)
    scalable = {"accommodation", "activities"}
    cat_names, scaled_cats, min_possible_cost = _validate_categories(categories, nights, scalable)
    num_categories = len(cat_names)

    if min_possible_cost > max_budget:
        raise BudgetInfeasibleError(
            f"Budget {max_budget} is infeasible. The minimum required cost to select one option per category is {min_possible_cost}."
        )

    dp, parent = _run_mckp_dp(cat_names, scaled_cats, max_budget)

    best_utility = float("-inf")
    best_budget = -1
    for b in range(max_budget + 1):
        if dp[num_categories][b] != float("-inf") and dp[num_categories][b] > best_utility + 1e-9:
            best_utility = dp[num_categories][b]
            best_budget = b

    if best_budget == -1 or best_utility == float("-inf"):
        raise BudgetInfeasibleError(f"Budget {max_budget} is insufficient to satisfy one choice per category")

    selected_options: dict[str, dict[str, Any]] = {}
    curr_b = best_budget
    for i in range(num_categories, 0, -1):
        prev_b, opt_idx = parent[i][curr_b]
        cat_name = cat_names[i - 1]
        orig = dict(categories[cat_name][opt_idx])
        scale = nights if cat_name.lower() in scalable else 1
        orig["scaled_cost"] = orig["cost"] * scale
        orig["nights"] = scale
        selected_options[cat_name] = orig
        curr_b = prev_b

    return BudgetAllocationResult(
        selected_options=selected_options, total_cost=best_budget,
        remaining_budget=max_budget - best_budget, total_utility=round(best_utility, 4),
    )


def allocate_budget_pareto(
    categories: Mapping[str, Sequence[dict[str, Any]]],
    max_budget: int,
    nights_per_city: int = 1,
) -> list[BudgetAllocationResult]:
    """Return top-3 Pareto-optimal allocations from a single DP pass.

    1. Budget Saver: lowest cost feasible solution.
    2. Balanced Value: highest utility at or below midpoint budget.
    3. Max Experience: highest utility overall.
    """
    if not categories:
        empty = BudgetAllocationResult(selected_options={}, total_cost=0, remaining_budget=max_budget, total_utility=0.0)
        return [empty]

    nights = max(1, nights_per_city)
    scalable = {"accommodation", "activities"}
    cat_names, scaled_cats, _ = _validate_categories(categories, nights, scalable)
    num_categories = len(cat_names)

    dp, parent = _run_mckp_dp(cat_names, scaled_cats, max_budget)

    def _backtrack(budget_val: int) -> dict[str, dict[str, Any]]:
        sel: dict[str, dict[str, Any]] = {}
        b = budget_val
        for i in range(num_categories, 0, -1):
            pb, oidx = parent[i][b]
            cat_name = cat_names[i - 1]
            orig = dict(categories[cat_name][oidx])
            scale = nights if cat_name.lower() in scalable else 1
            orig["scaled_cost"] = orig["cost"] * scale
            orig["nights"] = scale
            sel[cat_name] = orig
            b = pb
        return sel

    feasible = [(b, dp[num_categories][b]) for b in range(max_budget + 1) if dp[num_categories][b] != float("-inf")]
    if not feasible:
        raise BudgetInfeasibleError(f"Budget {max_budget} is insufficient")

    max_util_pt = max(feasible, key=lambda x: x[1])
    min_cost_pt = min(feasible, key=lambda x: x[0])
    mid = (min_cost_pt[0] + max_util_pt[0]) // 2
    bal_cands = [(b, u) for b, u in feasible if b <= mid]
    balanced_pt = max(bal_cands, key=lambda x: x[1]) if bal_cands else min_cost_pt

    seen: set[tuple[int, float]] = set()
    results: list[BudgetAllocationResult] = []
    for b_val, u_val in [min_cost_pt, balanced_pt, max_util_pt]:
        key = (b_val, round(u_val, 4))
        if key in seen:
            continue
        seen.add(key)
        results.append(BudgetAllocationResult(
            selected_options=_backtrack(b_val), total_cost=b_val,
            remaining_budget=max_budget - b_val, total_utility=round(u_val, 4),
        ))

    return results
