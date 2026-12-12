"""Tests for Flask web application and API endpoints."""

import json
import pytest

from app import app


@pytest.fixture
def client():
    """Create Flask test client."""
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_index_route(client):
    """Verify GET / returns 200 and loads HTML template with city names."""
    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Travel Optimizer" in html
    assert "Hyderabad" in html
    assert "Bengaluru" in html


def test_api_optimize_valid_route(client):
    """Verify POST /api/optimize returns HTTP 200 with optimal route and DP budget."""
    payload = {
        "cities": ["Hyderabad", "Bengaluru", "Chennai"],
        "max_budget": 25000,
        "optimize_for": "cost",
    }
    response = client.post(
        "/api/optimize",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert response.status_code == 200
    data = response.get_json()

    assert data["status"] == "success"
    # Route checks
    assert data["route"]["path"] == ["Hyderabad", "Bengaluru", "Chennai"]
    assert data["route"]["total_distance_km"] == 920.0
    assert data["route"]["base_transit_cost"] == 1750
    assert len(data["route"]["segments"]) == 2

    # Budget plan checks
    budget_plan = data["budget_plan"]
    assert budget_plan["max_budget"] == 25000
    assert budget_plan["remaining_budget"] > 0
    assert budget_plan["total_trip_cost"] <= 25000
    assert "transport" in budget_plan["selected_options"]
    assert "accommodation" in budget_plan["selected_options"]
    assert "activities" in budget_plan["selected_options"]

    # Chart image check
    assert data["chart_image"].startswith("data:image/png;base64,")


def test_api_optimize_time_preference(client):
    """Verify POST /api/optimize respects 'time' optimization metric."""
    payload = {
        "cities": ["Mumbai", "Goa"],
        "max_budget": 30000,
        "optimize_for": "time",
    }
    response = client.post(
        "/api/optimize",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "success"
    assert data["route"]["path"] == ["Mumbai", "Goa"]


def test_api_optimize_infeasible_budget(client):
    """Verify POST /api/optimize returns HTTP 400 when budget is infeasible."""
    payload = {
        "cities": ["Hyderabad", "Bengaluru", "Chennai"],
        "max_budget": 500,  # Far below transit cost of 1750
        "optimize_for": "cost",
    }
    response = client.post(
        "/api/optimize",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data["status"] == "infeasible"
    assert "insufficient" in data["error"].lower()


def test_api_optimize_invalid_inputs(client):
    """Verify POST /api/optimize validation errors."""
    # Less than 2 cities
    res1 = client.post("/api/optimize", json={"cities": ["Hyderabad"], "max_budget": 10000})
    assert res1.status_code == 400

    # Negative budget
    res2 = client.post("/api/optimize", json={"cities": ["Hyderabad", "Bengaluru"], "max_budget": -500})
    assert res2.status_code == 400

    # Unknown city
    res3 = client.post("/api/optimize", json={"cities": ["Hyderabad", "Paris"], "max_budget": 10000})
    assert res3.status_code == 400


def test_api_scrape_preview(client):
    """Verify GET /api/scrape-preview returns parsed records."""
    response = client.get("/api/scrape-preview?city=Hyderabad")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "success"
    assert data["city"] == "Hyderabad"
    assert data["count"] == 9
    assert len(data["records"]) == 9


def test_api_optimize_with_pareto_and_reorder(client):
    """Verify POST /api/optimize returns Pareto trade-off plans and handles waypoint reordering."""
    payload = {
        "cities": ["Chennai", "Hyderabad", "Bengaluru"],
        "max_budget": 35000,
        "optimize_for": "cost",
        "reorder_waypoints": True,
        "nights_per_city": 2,
    }
    response = client.post(
        "/api/optimize",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "success"

    # Route checks
    assert len(data["route"]["path"]) == 3
    assert "reordered" in data["route"]

    # Pareto plans check
    budget_plan = data["budget_plan"]
    assert "pareto_plans" in budget_plan
    assert len(budget_plan["pareto_plans"]) >= 1
    first_plan = budget_plan["pareto_plans"][0]
    assert "label" in first_plan
    assert "total_trip_cost" in first_plan
    assert "total_utility" in first_plan
    assert budget_plan["nights_per_city"] == 2


def test_api_scrape_preview_cache_status(client):
    """Verify GET /api/scrape-preview provides cache_status and source_url metadata."""
    response = client.get("/api/scrape-preview?city=Bengaluru")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "success"
    assert "cache_status" in data
    assert data["cache_status"] in ("hit", "fallback", "miss_live", "stale_hit")


def test_api_optimize_start_city_and_waypoints_reordering(client):
    """Verify POST /api/optimize accepts dedicated start_city and unordered waypoints, solving optimal order."""
    # From Mumbai, suboptimal order visiting Kochi before Goa costs 1800 + 950 = 2750
    # Optimal Held-Karp order visiting Goa then Kochi costs 800 + 950 = 1750 (saving 1000)
    payload = {
        "start_city": "Mumbai",
        "waypoints": ["Kochi", "Goa"],
        "max_budget": 40000,
        "optimize_for": "cost",
        "nights_per_city": 2,
    }
    response = client.post(
        "/api/optimize",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "success"

    # Optimal sequence checks
    assert data["optimal_order"] == ["Mumbai", "Goa", "Kochi"]
    assert data["input_order"] == ["Mumbai", "Kochi", "Goa"]
    assert data["route"]["path"] == ["Mumbai", "Goa", "Kochi"]

    # Reordering savings verification
    savings = data["reordering_savings"]
    assert savings["was_reordered"] is True
    assert savings["saved_cost"] == 1400.0
    assert savings["saved_time_hrs"] > 0.0

    # Leaflet markers matching optimal order
    markers = data["route_coordinates"]["city_markers"]
    assert [m["city"] for m in markers] == ["Mumbai", "Goa", "Kochi"]


def test_api_optimize_start_city_and_waypoints_already_optimal(client):
    """Verify POST /api/optimize when waypoint selection order is already globally optimal."""
    payload = {
        "start_city": "Hyderabad",
        "waypoints": ["Bengaluru", "Chennai"],
        "max_budget": 30000,
        "optimize_for": "cost",
    }
    response = client.post("/api/optimize", json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "success"
    assert data["optimal_order"] == ["Hyderabad", "Bengaluru", "Chennai"]
    assert data["reordering_savings"]["was_reordered"] is False
    assert data["reordering_savings"]["saved_cost"] == 0.0


def test_api_optimize_start_city_in_waypoints_deduplication(client):
    """Verify POST /api/optimize strips start_city from waypoints and handles duplicates."""
    payload = {
        "start_city": "Hyderabad",
        "waypoints": ["Hyderabad", "Bengaluru", "Bengaluru", "Chennai"],
        "max_budget": 30000,
    }
    response = client.post("/api/optimize", json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "success"
    assert data["optimal_order"] == ["Hyderabad", "Bengaluru", "Chennai"]


def test_index_route_contains_date_inputs_and_duration_bar(client):
    """Verify index HTML includes Departure Date, Return Date, and Duration summary card."""
    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'id="departure-date"' in html
    assert 'id="return-date"' in html
    assert 'id="kpi-duration"' in html
    assert 'id="date-duration-pill"' in html




