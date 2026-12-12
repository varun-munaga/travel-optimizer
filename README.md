# Travel Optimizer

A production-grade algorithmic travel itinerary and budget optimization platform built in Python and Flask. Travel Optimizer combines from-scratch graph routing, Held-Karp Bitmask Dynamic Programming, Multiple-Choice Knapsack budget allocation with Pareto frontiers, live Wikivoyage scraping with SQLite TTL caching, spatial routing (Google Maps & offline Haversine), and high-DPI editorial data visualizations.

---

## System Architecture

```
                               +----------------------------+
                               |     Flask Web Server       |
                               |          (app.py)          |
                               +--------------+-------------+
                                              |
                     +------------------------+------------------------+
                     |                                                 |
                     v                                                 v
       +----------------------------+                    +----------------------------+
       |   src/optimizer.py         |                    |    src/maps_service.py     |
       |  - TravelGraph             |                    |  - Google Maps API         |
       |  - dijkstra_shortest_path  |                    |  - Offline Haversine       |
       |  - optimize_waypoint_order |                    |  - Stored Coordinates      |
       |  - allocate_budget_dp      |                    |  - Polyline Encoding       |
       |  - allocate_budget_pareto  |                    +----------------------------+
       +----------------------------+                                  |
                     |                                                 |
                     +------------------------+------------------------+
                                              |
                     +------------------------+------------------------+
                     |                                                 |
                     v                                                 v
       +----------------------------+                    +----------------------------+
       |   src/scraper.py           |                    |   src/visualizer.py        |
       |  - PriceScraper            |                    |  - Editorial Minimalist    |
       |  - Wikivoyage Scraper      |                    |  - 3-Panel Matplotlib Agg  |
       |  - SQLite TTL Cache (24h)  |                    |  - Pareto Trade-Off Curve  |
       |  - Fallback JSON Loader    |                    |  - Segment Profile Charts  |
       +----------------------------+                    +----------------------------+
```

### Core Capabilities

1. **Graph Routing & Held-Karp Permutation Solver (`src/optimizer.py`)**:
   - `TravelGraph`: Custom object-oriented graph data structure storing cities and multi-modal transit edges (`distance_km`, `time_hrs`, `cost`).
   - `dijkstra_shortest_path`: Implemented from scratch using `heapq` priority queue without third-party graph libraries. Optimizes across any chosen weight metric (`cost`, `distance`, `time`).
   - `find_multi_city_route`: Chains optimal paths across ordered waypoints, eliminates duplicate waypoint nodes in transit, and returns total distance, transit duration, and base transit fares.
   - `optimize_waypoint_order`: Solves the minimum-weight Hamiltonian path visiting intermediate waypoints using **Held-Karp Bitmask Dynamic Programming** in $\mathcal{O}(n^2 2^n)$ time. Finds the globally optimal city visiting permutation rather than blindly following input sequence.

2. **Knapsack DP with Multi-City Stays & Pareto Frontiers (`src/optimizer.py`)**:
   - `allocate_budget_dp`: Solves the **Multiple-Choice Knapsack Problem (MCKP)** using a 2D dynamic programming table and backpointers. Supports multi-night stays (`nights_per_city`) scaling accommodation and activities costs dynamically.
   - `allocate_budget_pareto`: Extracts top-3 Pareto-optimal trade-off allocations (*Budget Saver*, *Balanced Value*, *Max Experience*) in a single DP pass, allowing instantaneous sensitivity comparison.

3. **Wikivoyage Scraper & SQLite TTL Cache (`src/scraper.py`, `data/scraper_cache.sqlite`)**:
   - `ScraperCache`: SQLite-backed persistent cache storing scraped listings with a 24-hour TTL (`fetched_at` timestamp). Supports offline resilience with graceful stale cache access.
   - `PriceScraper`: Targets public Wikivoyage travel pages (`https://en.wikivoyage.org/wiki/<City>`) to extract local transport notes, attractions/activities, and benchmark budget figures, normalized via `pandas`.
   - Resolution chain: SQLite Cache Hit $\rightarrow$ Live Web Scrape $\rightarrow$ Stale Cache $\rightarrow$ Fallback JSON.

4. **Spatial & Routing Service (`src/maps_service.py`)**:
   - Integrates `googlemaps` Directions & Distance Matrix API reading `GOOGLE_MAPS_API_KEY`.
   - Seamlessly falls back to stored coordinates for Indian cities (Hyderabad, Bengaluru, Chennai, Mumbai, Goa, Kochi) and **Haversine distance** calculations if the API key is missing or unbilled.

5. **Editorial Minimalist Visualization (`src/visualizer.py`)**:
   - Employs `matplotlib` with non-GUI `Agg` backend using an editorial minimalist aesthetic (`#FAFAFA` canvas, `#111827` ink, `#0F766E` teal, monospace numbers).
   - Generates high-DPI base64 PNGs containing (a) budget allocation breakdown donut, (b) dual-axis transit distance vs. fare comparison, and (c) Budget vs. Utility Pareto frontier curve.

6. **Editorial Dashboard (`templates/index.html`)**:
   - Crisp, high-contrast typography, hairline borders (`1px solid #E5E7EB`), and monospace tabular figures.
   - Interactive INR Budget Slider debounced at 250ms for live real-time re-optimization.
   - Interactive Pareto trade-off pills to instantly toggle between Budget Saver, Balanced Value, and Max Experience plans.
   - Leaflet.js OpenStreetMap interactive route geometries and waypoint pins.

---

## Algorithmic Complexity

### 1. Dijkstra Shortest Path (`dijkstra_shortest_path`)
- **Time Complexity**: $\mathcal{O}((V + E) \log V)$
  - Each vertex is pushed and popped from the `heapq` priority queue at most once ($\mathcal{O}(V \log V)$), and edge relaxation takes $\mathcal{O}(\log V)$ time ($\mathcal{O}(E \log V)$).
- **Space Complexity**: $\mathcal{O}(V + E)$

### 2. Held-Karp Bitmask DP (`optimize_waypoint_order`)
- **Time Complexity**: $\mathcal{O}(n^2 2^n)$
  - For $n$ intermediate waypoints, computes all-pairs shortest paths via Dijkstra in $\mathcal{O}(n^2 \cdot (V + E) \log V)$, then fills the bitmask DP table of size $2^n \times n$ where each state transitions to at most $n$ unvisited cities.
- **Space Complexity**: $\mathcal{O}(n \cdot 2^n)$
  - DP table `dp[1 << n][n]` and parent table `parent[1 << n][n]` for path reconstruction.

### 3. Multiple-Choice Knapsack DP (`allocate_budget_dp`, `allocate_budget_pareto`)
- **Time Complexity**: $\mathcal{O}(N \cdot M \cdot B)$
  - Where $N$ is the number of categories (transport, accommodation, activities), $M$ is the maximum number of candidate options per category, and $B = \text{max\_budget}$ is the integer knapsack capacity.
- **Space Complexity**: $\mathcal{O}(N \cdot B)$
  - 2D DP matrix (`dp[N+1][B+1]`) and parent backpointer reconstruction table.

---

## Benchmark Evaluation Results

The standalone benchmark suite (`benchmarks/evaluate_algorithms.py`) evaluates performance across 50 randomized multi-city itineraries:

```bash
python benchmarks/evaluate_algorithms.py
```

### Benchmark Summary Table (50 Randomized Scenarios)

| Metric | Result |
| :--- | :--- |
| **Held-Karp Routing Cost Improvement** | **19.57%** average savings vs. input order |
| **Suboptimal Input Orders Rectified** | **82.0%** of scenarios reordered |
| **Avg Held-Karp Execution Latency** | **0.211 ms** |
| **MCKP DP Utility Score Improvement** | **+0.14%** vs. Greedy Heuristic |
| **MCKP DP Optimal / Superior Rate** | **100.0%** |
| **MCKP Strict Wins over Greedy** | **5 / 50** scenarios |
| **Avg MCKP DP Execution Latency** | **18.15 ms** |

Detailed scenario-by-scenario metrics are persisted to [data/benchmark_results.json](file:///c:/Users/varun/Desktop/travel%20optimizer/data/benchmark_results.json).

---

## Setup & Installation

### Prerequisites
- Python 3.10+ (tested on Python 3.12)

### 1. Clone & Install Dependencies
```bash
git clone <repo-url>
cd "travel optimizer"
pip install -r requirements.txt
```

### 2. Run Test Suite & Type Checker
```bash
# Run 43 comprehensive unit tests
pytest -v

# Run static type checker
mypy src tests app.py benchmarks
```

### 3. Start the Web Application
```bash
python app.py
```
Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your web browser.

---

## REST API Reference

### `POST /api/optimize`
Computes the optimal route via Held-Karp Bitmask DP and Multiple-Choice Knapsack budget allocation.

**Request Payload:**
```json
{
  "start_city": "Mumbai",
  "waypoints": ["Kochi", "Goa"],
  "max_budget": 35000,
  "optimize_for": "cost",
  "nights_per_city": 2
}
```
*(Also accepts legacy `"cities": ["City1", "City2", ...]` payload for backward compatibility.)*

**Response (HTTP 200 OK):**
```json
{
  "status": "success",
  "optimal_order": ["Mumbai", "Goa", "Kochi"],
  "input_order": ["Mumbai", "Kochi", "Goa"],
  "reordering_savings": {
    "saved_cost": 1400.0,
    "saved_time_hrs": 13.0,
    "was_reordered": true
  },
  "route": {
    "path": ["Mumbai", "Goa", "Kochi"],
    "total_distance_km": 1340.0,
    "total_time_hrs": 25.0,
    "base_transit_cost": 1750,
    "segments": [...],
    "reordered": true,
    "original_order": ["Mumbai", "Kochi", "Goa"],
    "waypoint_savings": 1400.0
  },
  "budget_plan": {
    "max_budget": 35000,
    "total_trip_cost": 12750,
    "remaining_budget": 22250,
    "total_utility": 13.5,
    "base_transit_cost": 1750,
    "selected_options": { ... },
    "pareto_plans": [
      {"label": "Budget Saver", "total_trip_cost": 5350, "stay_cost": 3600, "total_utility": 11.8},
      {"label": "Balanced Value", "total_trip_cost": 12750, "stay_cost": 11000, "total_utility": 13.5},
      {"label": "Max Experience", "total_trip_cost": 23550, "stay_cost": 21800, "total_utility": 14.3}
    ],
    "nights_per_city": 2
  },
  "route_coordinates": {
    "city_markers": [...],
    "polylines": [...]
  },
  "chart_image": "data:image/png;base64,..."
}
```

### `GET /api/scrape-preview?city=Hyderabad`
Demonstrates the BeautifulSoup + Pandas extraction pipeline with SQLite TTL cache status.

**Response (HTTP 200 OK):**
```json
{
  "status": "success",
  "city": "Hyderabad",
  "source": "cached_fallback",
  "cache_status": "fallback",
  "source_url": null,
  "count": 9,
  "columns": ["city", "category", "name", "price", "cost", "rating", "tier"],
  "records": [...]
}
```
