"""Tests for Travel Optimizer (Graph Routing and DP Budget Allocation)."""

from pathlib import Path
from typing import Any

import pytest

from src.optimizer import (
    BudgetInfeasibleError,
    BudgetAllocationResult,
    Edge,
    PathNotFoundError,
    RouteResult,
    TravelGraph,
    UnreachableDestinationError,
    allocate_budget_dp,
    dijkstra_shortest_path,
    find_multi_city_route,
)


@pytest.fixture
def six_city_graph() -> TravelGraph:
    """Create a 6-city graph with distinct trade-offs between distance, cost, and time.

    Cities:
    1. New York
    2. Pittsburgh
    3. Chicago
    4. Philadelphia
    5. Washington
    6. Columbus

    Path options from New York to Chicago:
    - Route 1 (Direct via Pittsburgh):
        New York -> Pittsburgh (370 km, 4.0 hrs, $120)
        Pittsburgh -> Chicago (460 km, 5.0 hrs, $130)
        Totals: 830 km, 9.0 hrs, $250.
        -> Shorter distance, faster time, higher cost.
    - Route 2 (Scenic via Philadelphia, Washington, Columbus):
        New York -> Philadelphia (150 km, 2.0 hrs, $20)
        Philadelphia -> Washington (220 km, 2.5 hrs, $25)
        Washington -> Columbus (650 km, 7.0 hrs, $40)
        Columbus -> Chicago (500 km, 5.5 hrs, $35)
        Totals: 1520 km, 17.0 hrs, $120.
        -> Longer distance, slower time, cheaper cost.
    """
    g = TravelGraph()

    # Route 1 edges
    g.add_edge("New York", "Pittsburgh", distance_km=370, time_hrs=4.0, cost=120)
    g.add_edge("Pittsburgh", "Chicago", distance_km=460, time_hrs=5.0, cost=130)

    # Route 2 edges
    g.add_edge("New York", "Philadelphia", distance_km=150, time_hrs=2.0, cost=20)
    g.add_edge("Philadelphia", "Washington", distance_km=220, time_hrs=2.5, cost=25)
    g.add_edge("Washington", "Columbus", distance_km=650, time_hrs=7.0, cost=40)
    g.add_edge("Columbus", "Chicago", distance_km=500, time_hrs=5.5, cost=35)

    return g


@pytest.fixture
def sample_budget_categories() -> dict:
    """Sample budget categories for Multiple-Choice Knapsack."""
    return {
        "transport": [
            {"name": "Flight", "cost": 300, "rating": 4.8},
            {"name": "Train", "cost": 150, "rating": 4.2},
            {"name": "Bus", "cost": 50, "rating": 3.0},
        ],
        "accommodation": [
            {"name": "Luxury Resort", "cost": 400, "rating": 4.9},
            {"name": "Boutique Hotel", "cost": 200, "rating": 4.3},
            {"name": "Hostel", "cost": 70, "rating": 3.2},
        ],
        "activities": [
            {"name": "Scuba Excursion", "cost": 250, "rating": 4.7},
            {"name": "Museum Pass", "cost": 100, "rating": 4.0},
            {"name": "Free Walking Tour", "cost": 0, "rating": 3.5},
        ],
    }


# =====================================================================
# 1. Dijkstra & Shortest Path vs. Cheapest Path Tests on 6-City Graph
# =====================================================================

def test_graph_initialization_and_node_count(six_city_graph: TravelGraph) -> None:
    assert len(six_city_graph) == 6
    expected_cities = {"New York", "Pittsburgh", "Chicago", "Philadelphia", "Washington", "Columbus"}
    assert six_city_graph.nodes == expected_cities
    assert "New York" in six_city_graph
    assert "Chicago" in six_city_graph


def test_shortest_path_vs_cheapest_path_selection(six_city_graph: TravelGraph) -> None:
    """Verify Dijkstra selects the shortest path by distance and cheapest by cost."""
    # 1. Optimize for shortest distance
    shortest_route = dijkstra_shortest_path(six_city_graph, "New York", "Chicago", weight_key="distance")
    assert shortest_route is not None
    assert shortest_route.path == ["New York", "Pittsburgh", "Chicago"]
    assert shortest_route.total_distance == 830.0
    assert shortest_route.total_cost == 250.0
    assert shortest_route.total_time == 9.0

    # 2. Optimize for cheapest cost
    cheapest_route = dijkstra_shortest_path(six_city_graph, "New York", "Chicago", weight_key="cost")
    assert cheapest_route is not None
    assert cheapest_route.path == ["New York", "Philadelphia", "Washington", "Columbus", "Chicago"]
    assert cheapest_route.total_cost == 120.0
    assert cheapest_route.total_distance == 1520.0
    assert cheapest_route.total_time == 17.0

    # Compare metrics: shortest is shorter in distance, cheapest is lower in cost
    assert shortest_route.total_distance < cheapest_route.total_distance
    assert cheapest_route.total_cost < shortest_route.total_cost


def test_fastest_time_path_selection(six_city_graph: TravelGraph) -> None:
    """Verify optimization for transit time."""
    fastest_route = dijkstra_shortest_path(six_city_graph, "New York", "Chicago", weight_key="time")
    assert fastest_route is not None
    assert fastest_route.path == ["New York", "Pittsburgh", "Chicago"]
    assert fastest_route.total_time == 9.0


def test_route_result_unpacking_and_aliases(six_city_graph: TravelGraph) -> None:
    """Ensure RouteResult supports 4-tuple unpacking, property aliases, and dict access."""
    result = dijkstra_shortest_path(six_city_graph, "New York", "Pittsburgh", weight_key="cost")
    assert result is not None

    # Unpacking
    path, dist, time, cost = result
    assert path == ["New York", "Pittsburgh"]
    assert dist == 370.0
    assert time == 4.0
    assert cost == 120.0

    # Aliases
    assert result.distance_km == 370.0
    assert result.time_hrs == 4.0
    assert result.base_transit_cost == 120.0
    assert result["path"] == ["New York", "Pittsburgh"]
    assert result["total_cost"] == 120.0
    assert result.to_dict()["total_distance"] == 370.0


def test_single_city_route(six_city_graph: TravelGraph) -> None:
    """Path to the same city has 0 distance, time, and cost."""
    route = dijkstra_shortest_path(six_city_graph, "New York", "New York")
    assert route is not None
    assert route.path == ["New York"]
    assert route.total_distance == 0.0
    assert route.total_time == 0.0
    assert route.total_cost == 0.0


def test_multi_city_waypoint_routing(six_city_graph: TravelGraph) -> None:
    """Verify multi-city waypoint routing chains legs and avoids duplicate waypoint nodes."""
    waypoints = ["New York", "Washington", "Chicago"]
    route = find_multi_city_route(six_city_graph, waypoints, weight_key="cost")

    expected_path = ["New York", "Philadelphia", "Washington", "Columbus", "Chicago"]
    assert route.path == expected_path
    assert route.total_distance == 1520.0
    assert route.total_cost == 120.0
    assert route.total_time == 17.0

    # Test as method on TravelGraph
    graph_method_route = six_city_graph.find_multi_city_route(waypoints, weight_key="cost")
    assert graph_method_route.path == route.path
    assert graph_method_route.total_cost == route.total_cost


# =====================================================================
# 2. Unreachable Destination & Error Handling Tests
# =====================================================================

def test_unreachable_destination_in_disconnected_graph(six_city_graph: TravelGraph) -> None:
    """Test handling of disconnected city nodes."""
    # Add an isolated island city
    six_city_graph.add_node("Honolulu")

    # By default, raise UnreachableDestinationError (subclass of PathNotFoundError)
    with pytest.raises(UnreachableDestinationError) as exc_info:
        dijkstra_shortest_path(six_city_graph, "New York", "Honolulu")
    assert "unreachable" in str(exc_info.value).lower()
    assert issubclass(UnreachableDestinationError, PathNotFoundError)

    # With raise_on_unreachable=False, returns None
    result = dijkstra_shortest_path(six_city_graph, "New York", "Honolulu", raise_on_unreachable=False)
    assert result is None


def test_nonexistent_city_handling(six_city_graph: TravelGraph) -> None:
    """Querying cities not in the graph raises UnreachableDestinationError."""
    with pytest.raises(UnreachableDestinationError) as exc:
        dijkstra_shortest_path(six_city_graph, "Atlantis", "Chicago")
    assert "does not exist" in str(exc.value)

    with pytest.raises(UnreachableDestinationError) as exc:
        dijkstra_shortest_path(six_city_graph, "New York", "El Dorado")
    assert "does not exist" in str(exc.value)


def test_directed_graph_one_way_unreachable() -> None:
    """Test one-way edge where the reverse direction is unreachable."""
    g = TravelGraph()
    g.add_edge("Alpha", "Beta", distance_km=100, cost=50, bidirectional=False)

    # Forward route exists
    forward = dijkstra_shortest_path(g, "Alpha", "Beta")
    assert forward is not None
    assert forward.path == ["Alpha", "Beta"]

    # Reverse route is unreachable
    with pytest.raises(UnreachableDestinationError):
        dijkstra_shortest_path(g, "Beta", "Alpha")


def test_multi_city_unreachable_leg(six_city_graph: TravelGraph) -> None:
    """Multi-city routing fails if any waypoint leg is unreachable."""
    six_city_graph.add_node("Honolulu")
    with pytest.raises(UnreachableDestinationError):
        find_multi_city_route(six_city_graph, ["New York", "Honolulu", "Chicago"])


# =====================================================================
# 3. Dynamic Programming Budget Allocation Tests
# =====================================================================

def test_budget_allocation_tight_budget(sample_budget_categories: dict) -> None:
    """Tight budget: exactly the minimum cost required (50 + 70 + 0 = 120)."""
    min_cost = 50 + 70 + 0  # 120
    result = allocate_budget_dp(sample_budget_categories, max_budget=min_cost)

    assert result.total_cost == 120
    assert result.remaining_budget == 0
    assert result.total_utility == round(3.0 + 3.2 + 3.5, 4)

    # Exactly the cheapest option per category must be chosen
    assert result.selected_options["transport"]["name"] == "Bus"
    assert result.selected_options["accommodation"]["name"] == "Hostel"
    assert result.selected_options["activities"]["name"] == "Free Walking Tour"


def test_budget_allocation_exact_budget(sample_budget_categories: dict) -> None:
    """Exact budget: optimal combination utilizes 100% of the budget with zero remainder."""
    # With budget = 350:
    # Option A: Train ($150, 4.2) + Boutique Hotel ($200, 4.3) + Free Walking Tour ($0, 3.5)
    # Total cost = 350, utility = 12.0
    # Option B: Bus ($50, 3.0) + Boutique Hotel ($200, 4.3) + Museum Pass ($100, 4.0)
    # Total cost = 350, utility = 11.3
    # The DP should pick Option A because 12.0 > 11.3.
    result = allocate_budget_dp(sample_budget_categories, max_budget=350)

    assert result.total_cost == 350
    assert result.remaining_budget == 0
    assert result.total_utility == 12.0
    assert result.selected_options["transport"]["name"] == "Train"
    assert result.selected_options["accommodation"]["name"] == "Boutique Hotel"
    assert result.selected_options["activities"]["name"] == "Free Walking Tour"


def test_budget_allocation_surplus_budget(sample_budget_categories: dict) -> None:
    """Surplus budget: budget is large enough to select highest utility in every category."""
    # Max possible utility:
    # Flight ($300, 4.8) + Luxury Resort ($400, 4.9) + Scuba Excursion ($250, 4.7)
    # Cost = 300 + 400 + 250 = 950
    # Utility = 4.8 + 4.9 + 4.7 = 14.4
    budget = 1500
    result = allocate_budget_dp(sample_budget_categories, max_budget=budget)

    assert result.total_cost == 950
    assert result.remaining_budget == budget - 950  # 550
    assert result.total_utility == 14.4
    assert result.selected_options["transport"]["name"] == "Flight"
    assert result.selected_options["accommodation"]["name"] == "Luxury Resort"
    assert result.selected_options["activities"]["name"] == "Scuba Excursion"


def test_budget_allocation_infeasible_budget(sample_budget_categories: dict) -> None:
    """Infeasible budget: budget lower than minimum required cost raises BudgetInfeasibleError."""
    # Minimum required is 120
    with pytest.raises(BudgetInfeasibleError) as exc_info:
        allocate_budget_dp(sample_budget_categories, max_budget=119)
    assert "infeasible" in str(exc_info.value).lower() or "insufficient" in str(exc_info.value).lower()

    # Negative budget
    with pytest.raises(BudgetInfeasibleError):
        allocate_budget_dp(sample_budget_categories, max_budget=-50)


def test_budget_allocation_empty_category_error() -> None:
    """Category with no options raises BudgetInfeasibleError."""
    categories = {
        "transport": [{"name": "Bus", "cost": 10, "rating": 3.0}],
        "accommodation": [],  # Empty!
    }
    with pytest.raises(BudgetInfeasibleError) as exc:
        allocate_budget_dp(categories, max_budget=100)
    assert "no available options" in str(exc.value).lower()


def test_budget_allocation_result_unpacking_and_dict_access(sample_budget_categories: dict) -> None:
    """Ensure BudgetAllocationResult supports unpacking, properties, and dictionary indexing."""
    result = allocate_budget_dp(sample_budget_categories, max_budget=120)

    # 4-tuple unpacking
    selected, cost, remaining, utility = result
    assert isinstance(selected, dict)
    assert cost == 120
    assert remaining == 0
    assert utility == 9.7

    # Properties and methods
    assert result.total_rating == 9.7
    assert result.total_utility_score == 9.7
    assert len(result.options) == 3
    assert result["total_cost"] == 120
    assert result["remaining_budget"] == 0
    assert "transport" in result.selected_options
    assert result.to_dict()["total_cost"] == 120


def test_budget_allocation_empty_categories() -> None:
    """Empty categories dictionary returns zero cost and full remaining budget."""
    result = allocate_budget_dp({}, max_budget=500)
    assert result.total_cost == 0
    assert result.remaining_budget == 500
    assert result.total_utility == 0.0
    assert result.selected_options == {}


# =====================================================================
# 4. Additional Robustness & Edge Case Tests
# =====================================================================

def test_dijkstra_negative_weight_rejection() -> None:
    """Verify Dijkstra algorithm rejects graphs with negative weights."""
    g = TravelGraph()
    # Add an edge with a negative weight directly to properties
    g.add_node("A")
    g.add_node("B")
    g.adj["A"].append(Edge(u="A", v="B", distance_km=10.0, properties={"custom_metric": -5.0}))

    with pytest.raises(ValueError) as exc:
        dijkstra_shortest_path(g, "A", "B", weight_key="custom_metric")
    assert "negative" in str(exc.value).lower()


def test_edge_weight_key_aliases_and_errors() -> None:
    """Verify Edge.get_weight supports various aliases and raises KeyError on unknown keys."""
    edge = Edge(u="A", v="B", distance_km=100.0, time_hrs=2.5, cost=50.0, properties={"carbon_kg": 15.2})

    # Standard & alias keys
    assert edge.get_weight("cost") == 50.0
    assert edge.get_weight("price") == 50.0
    assert edge.get_weight("fare") == 50.0
    assert edge.get_weight("distance") == 100.0
    assert edge.get_weight("distance_km") == 100.0
    assert edge.get_weight("km") == 100.0
    assert edge.get_weight("time") == 2.5
    assert edge.get_weight("time_hrs") == 2.5
    assert edge.get_weight("duration") == 2.5
    assert edge.get_weight("carbon_kg") == 15.2

    with pytest.raises(KeyError):
        edge.get_weight("nonexistent_key")


def test_multi_city_route_empty_and_single_city(six_city_graph: TravelGraph) -> None:
    """Verify empty city list and single city list return cleanly."""
    empty_route = find_multi_city_route(six_city_graph, [])
    assert empty_route.path == []
    assert empty_route.total_cost == 0.0

    single_route = find_multi_city_route(six_city_graph, ["Chicago"])
    assert single_route.path == ["Chicago"]
    assert single_route.total_cost == 0.0


def test_budget_allocation_invalid_inputs() -> None:
    """Verify validation of option dictionary schemas."""
    # Missing required field
    with pytest.raises(ValueError) as exc:
        allocate_budget_dp({"cat1": [{"name": "OnlyName"}]}, max_budget=100)
    assert "must contain 'name', 'cost', and 'rating'" in str(exc.value)

    # Negative cost
    with pytest.raises(ValueError) as exc:
        allocate_budget_dp({"cat1": [{"name": "Item", "cost": -10, "rating": 5.0}]}, max_budget=100)
    assert "Cost must be a non-negative integer" in str(exc.value)

    # Non-integer cost
    with pytest.raises(ValueError) as exc:
        allocate_budget_dp({"cat1": [{"name": "Item", "cost": 10.5, "rating": 5.0}]}, max_budget=100)
    assert "Cost must be a non-negative integer" in str(exc.value)

    # Negative rating
    with pytest.raises(ValueError) as exc:
        allocate_budget_dp({"cat1": [{"name": "Item", "cost": 10, "rating": -1.0}]}, max_budget=100)
    assert "negative rating" in str(exc.value)


# =====================================================================
# 5. PriceScraper & HTML Listings Tests
# =====================================================================

@pytest.fixture
def mock_html_listings() -> str:
    """Mock HTML containing structured travel cards with currency strings, ratings, and duplicates."""
    return """
    <div class="travel-catalog">
        <div class="listing-card">
            <h3 class="provider-name">Taj Falaknuma Palace</h3>
            <span class="category">Accommodation</span>
            <span class="price">₹ 28,000 / night</span>
            <span class="rating">4.9 ★</span>
            <span class="tier">premium</span>
        </div>
        <div class="listing-card">
            <h3 class="provider-name">Nomads Backpacker Hostel</h3>
            <span class="category">Accommodation</span>
            <span class="price">₹ 750</span>
            <span class="rating">4.1 / 5</span>
            <span class="tier">budget</span>
        </div>
        <!-- Exact duplicate to test deduplication -->
        <div class="listing-card">
            <h3 class="provider-name">Nomads Backpacker Hostel</h3>
            <span class="category">Accommodation</span>
            <span class="price">₹ 750</span>
            <span class="rating">4.1</span>
            <span class="tier">budget</span>
        </div>
        <div class="listing-card">
            <h3 class="provider-name">TSRTC City Bus Pass</h3>
            <span class="category">Transport</span>
            <span class="price">Rs. 150</span>
            <span class="rating">3.9</span>
            <span class="tier">budget</span>
        </div>
        <div class="listing-card">
            <h3 class="provider-name">Golconda Heritage Walk</h3>
            <span class="category">Activities</span>
            <span class="price">INR 350</span>
            <span class="rating">4.3</span>
            <span class="tier">budget</span>
        </div>
    </div>
    """


def test_scrape_html_listings_cards_cleaning_and_deduplication(mock_html_listings: str) -> None:
    """Verify HTML card parsing, currency cleaning into integers, and deduplication."""
    from src.scraper import PriceScraper, scrape_html_listings

    scraper = PriceScraper()
    df = scraper.scrape_html_listings(mock_html_listings)

    # 4 unique records after deduplicating the second Nomads Hostel
    assert len(df) == 4
    assert set(df["category"]) == {"accommodation", "transport", "activities"}

    # Validate price integer conversion (commas, symbols, and extra text removed)
    taj_row = df[df["name"] == "Taj Falaknuma Palace"].iloc[0]
    assert taj_row["price"] == 28000
    assert isinstance(taj_row["price"], (int, type(df["price"].iloc[0])))
    assert taj_row["rating"] == 4.9
    assert taj_row["category"] == "accommodation"

    nomads_row = df[df["name"] == "Nomads Backpacker Hostel"].iloc[0]
    assert nomads_row["price"] == 750
    assert nomads_row["rating"] == 4.1

    bus_row = df[df["name"] == "TSRTC City Bus Pass"].iloc[0]
    assert bus_row["price"] == 150
    assert bus_row["rating"] == 3.9
    assert bus_row["category"] == "transport"

    # Module-level wrapper test
    df_wrap = scrape_html_listings(mock_html_listings)
    assert len(df_wrap) == len(df)


def test_scrape_html_listings_table_format() -> None:
    """Verify HTML table parsing with columns for Provider, Category, Price, and Rating."""
    from src.scraper import scrape_html_listings

    table_html = """
    <table class="services-table">
        <thead>
            <tr>
                <th>Provider</th>
                <th>Category</th>
                <th>Price</th>
                <th>Rating</th>
                <th>Tier</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td>Vande Bharat Express</td>
                <td>transport</td>
                <td>INR 1,400</td>
                <td>4.5</td>
                <td>standard</td>
            </tr>
            <tr>
                <td>Old City Biryani Trail</td>
                <td>activities</td>
                <td>₹ 1,500</td>
                <td>4.7</td>
                <td>standard</td>
            </tr>
        </tbody>
    </table>
    """
    df = scrape_html_listings(table_html)
    assert len(df) == 2
    assert df.iloc[0]["name"] == "Vande Bharat Express"
    assert df.iloc[0]["price"] == 1400
    assert df.iloc[0]["rating"] == 4.5
    assert df.iloc[1]["name"] == "Old City Biryani Trail"
    assert df.iloc[1]["price"] == 1500


def test_fetch_live_or_cached_fallback_on_error_or_none() -> None:
    """Verify fetch_live_or_cached falls back to data/fallback_listings.json when offline."""
    from src.scraper import PriceScraper, fetch_live_or_cached

    scraper = PriceScraper()

    # 1. url=None loads cached data
    df_cached = scraper.fetch_live_or_cached("Hyderabad", url=None)
    assert not df_cached.empty
    assert "Hyderabad" in set(df_cached["city"])
    # 3 categories x 3 tiers = 9 listings
    assert len(df_cached) == 9
    assert set(df_cached["category"]) == {"transport", "accommodation", "activities"}
    assert all(isinstance(p, (int, type(df_cached["price"].iloc[0]))) for p in df_cached["price"])

    # 2. Invalid or blocked URL automatically triggers fallback
    df_fallback = scraper.fetch_live_or_cached("Bengaluru", url="http://invalid-nonexistent-domain.xyz/listings")
    assert not df_fallback.empty
    assert "Bengaluru" in set(df_fallback["city"])
    assert len(df_fallback) == 9

    # 3. Module-level wrapper test
    df_wrap = fetch_live_or_cached("Mumbai")
    assert not df_wrap.empty
    assert "Mumbai" in set(df_wrap["city"])


# =====================================================================
# 6. MapsService & Haversine Distance Tests
# =====================================================================

def test_haversine_distance_calculation() -> None:
    """Verify Haversine formula against known city distances."""
    from src.maps_service import haversine_distance

    # Bengaluru coords: (12.9716, 77.5946), Chennai coords: (13.0827, 80.2707)
    bengaluru = (12.9716, 77.5946)
    chennai = (13.0827, 80.2707)

    dist = haversine_distance(bengaluru, chennai)
    # Great-circle distance is roughly 290 km (+- 10 km)
    assert 280.0 <= dist <= 300.0


def test_maps_service_offline_fallback() -> None:
    """Verify MapsService operates seamlessly in offline mode without an API key."""
    from src.maps_service import MapsService

    # Instantiate without API key (forces offline fallback)
    service = MapsService(api_key="")

    # Route between pre-calibrated cities (Hyderabad -> Bengaluru)
    route = service.get_route("Hyderabad", "Bengaluru")
    assert route.origin == "Hyderabad"
    assert route.destination == "Bengaluru"
    assert route.distance_km == 570.0
    assert route.duration_hrs == 9.0
    assert route.source == "haversine_offline"
    assert len(route.polyline) > 0
    assert len(route.coordinates) >= 2

    # Convenience method
    dist, dur = service.get_distance_and_duration("Hyderabad", "Bengaluru")
    assert dist == 570.0
    assert dur == 9.0

    # Test coordinate lookup
    coords = service.get_city_coordinates("Goa")
    assert coords == (15.4909, 73.8278)


def test_maps_service_google_maps_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MapsService uses Google Maps API response when client succeeds."""
    from unittest.mock import MagicMock
    from src.maps_service import MapsService

    mock_client = MagicMock()
    mock_client.directions.return_value = [
        {
            "legs": [
                {
                    "distance": {"value": 568400},  # 568.4 km
                    "duration": {"value": 32400},   # 9.0 hrs
                    "start_location": {"lat": 17.3850, "lng": 78.4867},
                    "end_location": {"lat": 12.9716, "lng": 77.5946},
                    "steps": [],
                }
            ],
            "overview_polyline": {"points": "mock_encoded_polyline_points"},
        }
    ]

    service = MapsService(api_key="valid_dummy_key")
    service.client = mock_client

    route = service.get_route("Hyderabad", "Bengaluru")
    assert route.source == "google_maps"
    assert route.distance_km == 568.4
    assert route.duration_hrs == 9.0
    assert route.polyline == "mock_encoded_polyline_points"


# =====================================================================
# 7. Held-Karp Waypoint Permutation Tests
# =====================================================================

def test_held_karp_waypoint_reordering() -> None:
    """Verify Held-Karp Bitmask DP reorders waypoints to find optimal path."""
    from src.optimizer import TravelGraph, optimize_waypoint_order

    g = TravelGraph()
    g.add_edge("A", "B", cost=10.0, bidirectional=True)
    g.add_edge("B", "C", cost=10.0, bidirectional=True)
    g.add_edge("C", "D", cost=10.0, bidirectional=True)
    g.add_edge("A", "C", cost=50.0, bidirectional=True)
    g.add_edge("B", "D", cost=50.0, bidirectional=True)
    g.add_edge("A", "D", cost=100.0, bidirectional=True)

    result = optimize_waypoint_order(g, start_city="A", waypoints=["D", "B", "C"], weight_key="cost")
    assert result.optimal_order == ["A", "B", "C", "D"]
    assert result.total_weight == 30.0
    assert result.savings_vs_input_order() > 0


def test_held_karp_single_waypoint() -> None:
    """Verify Held-Karp with single waypoint."""
    from src.optimizer import TravelGraph, optimize_waypoint_order

    g = TravelGraph()
    g.add_edge("A", "B", cost=15.0, bidirectional=True)

    result = optimize_waypoint_order(g, start_city="A", waypoints=["B"], weight_key="cost")
    assert result.optimal_order == ["A", "B"]
    assert result.total_weight == 15.0


def test_held_karp_no_waypoints() -> None:
    """Verify Held-Karp with empty waypoints list."""
    from src.optimizer import TravelGraph, optimize_waypoint_order

    g = TravelGraph()
    g.add_node("A")

    result = optimize_waypoint_order(g, start_city="A", waypoints=[], weight_key="cost")
    assert result.optimal_order == ["A"]
    assert result.total_weight == 0.0


def test_held_karp_unreachable_waypoint() -> None:
    """Verify Held-Karp raises UnreachableDestinationError if a waypoint is disconnected."""
    from src.optimizer import TravelGraph, UnreachableDestinationError, optimize_waypoint_order

    g = TravelGraph()
    g.add_edge("A", "B", cost=10.0, bidirectional=True)
    g.add_node("Z")

    with pytest.raises(UnreachableDestinationError):
        optimize_waypoint_order(g, start_city="A", waypoints=["B", "Z"], weight_key="cost")


# =====================================================================
# 8. Multi-City Stays & Pareto Frontier Tests
# =====================================================================

def test_allocate_budget_dp_nights_scaling() -> None:
    """Verify nights_per_city scales accommodation and activities but not transport."""
    from src.optimizer import allocate_budget_dp

    categories = {
        "transport": [{"name": "Cab", "cost": 100, "rating": 4.0}],
        "accommodation": [{"name": "Hotel", "cost": 500, "rating": 4.5}],
        "activities": [{"name": "Tour", "cost": 200, "rating": 4.2}],
    }

    res1 = allocate_budget_dp(categories, max_budget=1000, nights_per_city=1)
    assert res1.total_cost == 800

    res2 = allocate_budget_dp(categories, max_budget=2000, nights_per_city=2)
    assert res2.total_cost == 1500
    assert res2.selected_options["transport"]["scaled_cost"] == 100
    assert res2.selected_options["accommodation"]["scaled_cost"] == 1000
    assert res2.selected_options["activities"]["scaled_cost"] == 400


def test_allocate_budget_pareto_three_plans() -> None:
    """Verify Pareto allocation returns up to 3 trade-off plans in one pass."""
    from src.optimizer import allocate_budget_pareto

    categories = {
        "transport": [
            {"name": "Metro", "cost": 50, "rating": 3.8},
            {"name": "Cab", "cost": 200, "rating": 4.6},
        ],
        "accommodation": [
            {"name": "Hostel", "cost": 500, "rating": 3.5},
            {"name": "Boutique", "cost": 1500, "rating": 4.4},
            {"name": "Luxury", "cost": 3000, "rating": 4.9},
        ],
        "activities": [
            {"name": "Self Walking", "cost": 0, "rating": 3.5},
            {"name": "Guided Walk", "cost": 400, "rating": 4.3},
            {"name": "Private VIP Tour", "cost": 1200, "rating": 4.8},
        ],
    }

    plans = allocate_budget_pareto(categories, max_budget=5000)
    assert 1 <= len(plans) <= 3
    costs = [p.total_cost for p in plans]
    assert costs == sorted(costs)


# =====================================================================
# 9. Scraper SQLite TTL Cache Tests
# =====================================================================

def test_scraper_cache_put_and_hit(tmp_path: Any) -> None:
    """Verify ScraperCache stores and retrieves DataFrame within TTL."""
    import pandas as pd
    from src.scraper import ScraperCache

    db_file = tmp_path / "test_cache.sqlite"
    cache = ScraperCache(db_path=db_file, ttl_seconds=3600.0)

    sample_df = pd.DataFrame([
        {"name": "Test Hotel", "category": "accommodation", "price": 2000, "cost": 2000, "rating": 4.5, "tier": "standard"}
    ])

    cache.put("Hyderabad", sample_df, source_url="https://test.example.com/hyderabad")

    hit = cache.get("Hyderabad")
    assert hit is not None
    cached_df, source_url = hit
    assert len(cached_df) == 1
    assert cached_df.iloc[0]["name"] == "Test Hotel"
    assert source_url == "https://test.example.com/hyderabad"


def test_scraper_cache_ttl_expiry(tmp_path: Any) -> None:
    """Verify ScraperCache expires entries when TTL elapsed, but get_stale still accesses."""
    import pandas as pd
    from src.scraper import ScraperCache

    db_file = tmp_path / "test_cache_exp.sqlite"
    cache = ScraperCache(db_path=db_file, ttl_seconds=0.0)

    sample_df = pd.DataFrame([
        {"name": "Old Cafe", "category": "activities", "price": 300, "cost": 300, "rating": 4.1, "tier": "budget"}
    ])

    cache.put("Goa", sample_df, source_url="https://test.example.com/goa")

    assert cache.get("Goa") is None

    stale = cache.get_stale("Goa")
    assert stale is not None
    df_stale, _ = stale
    assert df_stale.iloc[0]["name"] == "Old Cafe"

