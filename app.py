"""Flask application for Travel Optimizer dashboard and API."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from src.maps_service import MapsService
from src.optimizer import (
    BudgetInfeasibleError,
    PathNotFoundError,
    TravelGraph,
    UnreachableDestinationError,
    allocate_budget_dp,
    allocate_budget_pareto,
    find_multi_city_route,
    optimize_waypoint_order,
)
from src.scraper import PriceScraper, fetch_live_or_cached
from src.visualizer import generate_summary_chart

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

DATA_PATH = Path(__file__).resolve().parent / "data" / "fallback_listings.json"
maps_service = MapsService()
scraper = PriceScraper()


def load_fallback_data() -> dict[str, Any]:
    """Load cached city and route data from JSON."""
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_travel_graph(fallback_data: dict[str, Any]) -> TravelGraph:
    """Construct a TravelGraph from the fallback JSON route network."""
    g = TravelGraph()
    for route in fallback_data.get("routes", []):
        g.add_edge(
            u=route["origin"],
            v=route["destination"],
            distance_km=float(route.get("distance_km", 0.0)),
            time_hrs=float(route.get("duration_hrs", 0.0)),
            cost=float(route.get("base_cost", 0.0)),
            bidirectional=True,
        )
    return g


@app.route("/", methods=["GET"])
def index() -> str:
    """Render the main interactive dashboard."""
    data = load_fallback_data()
    available_cities = sorted(list(data.get("cities", {}).keys()))
    google_maps_key = os.getenv("GOOGLE_MAPS_API_KEY", "")
    return render_template(
        "index.html",
        cities=available_cities,
        google_maps_key=google_maps_key,
    )


@app.route("/api/optimize", methods=["POST"])
def optimize_trip():
    """Optimize route using Held-Karp Bitmask DP and allocate budget."""
    payload = request.get_json(silent=True) or {}

    start_city = payload.get("start_city")
    waypoints = payload.get("waypoints")
    cities = payload.get("cities")

    # Backward compatibility: extract start_city and waypoints from cities list
    if (not start_city or not waypoints) and isinstance(cities, list) and len(cities) >= 2:
        start_city = str(cities[0]).strip()
        waypoints = [str(c).strip() for c in cities[1:]]

    if not start_city or not isinstance(waypoints, list) or len(waypoints) < 1:
        return jsonify({
            "error": "Please provide a valid start_city and a list of at least one destination waypoint.",
            "status": "invalid_input",
        }), 400

    start_city_clean = str(start_city).strip()

    # Clean and deduplicate waypoints while preserving order, removing start_city if present
    cleaned_waypoints: list[str] = []
    for w in waypoints:
        w_clean = str(w).strip()
        if w_clean and w_clean != start_city_clean and w_clean not in cleaned_waypoints:
            cleaned_waypoints.append(w_clean)

    if not cleaned_waypoints:
        return jsonify({
            "error": "Please provide at least one destination waypoint distinct from the start city.",
            "status": "invalid_input",
        }), 400

    max_budget = payload.get("max_budget")
    optimize_for = str(payload.get("optimize_for", "cost")).strip().lower()
    nights_per_city = max(1, int(payload.get("nights_per_city", 2)))

    if max_budget is None or not isinstance(max_budget, (int, float)) or int(max_budget) <= 0:
        return jsonify({
            "error": "Please provide a valid positive integer for max_budget.",
            "status": "invalid_input",
        }), 400

    max_budget_int = int(max_budget)
    fallback_data = load_fallback_data()
    known_cities = set(fallback_data.get("cities", {}).keys())

    all_cities = [start_city_clean] + cleaned_waypoints
    for c in all_cities:
        if c not in known_cities:
            return jsonify({
                "error": f"City '{c}' is not in the supported network ({sorted(list(known_cities))}).",
                "status": "unknown_city",
            }), 400

    # 1. Graph Construction & Route Optimization via Held-Karp Bitmask DP
    graph = build_travel_graph(fallback_data)
    input_order = list(all_cities)

    try:
        baseline_route = find_multi_city_route(graph, input_order, weight_key=optimize_for)
        wp_res = optimize_waypoint_order(
            graph=graph,
            start_city=start_city_clean,
            waypoints=cleaned_waypoints,
            weight_key=optimize_for,
        )
        optimal_order = wp_res.optimal_order
        route_result = wp_res.route_result
    except (UnreachableDestinationError, PathNotFoundError) as e:
        return jsonify({"error": str(e), "status": "unreachable"}), 400

    was_reordered = bool(optimal_order != input_order)
    saved_cost = max(0.0, round(baseline_route.total_cost - route_result.total_cost, 2))
    saved_time_hrs = max(0.0, round(baseline_route.total_time - route_result.total_time, 2))

    reordering_savings = {
        "saved_cost": saved_cost,
        "saved_time_hrs": saved_time_hrs,
        "was_reordered": was_reordered,
    }

    base_transit_cost = int(round(route_result.total_cost))

    # 2. Check if transit alone exceeds max budget
    if max_budget_int < base_transit_cost:
        return jsonify({
            "error": (
                f"Budget ₹{max_budget_int:,} is insufficient for inter-city transit. "
                f"Minimum base transit cost is ₹{base_transit_cost:,}."
            ),
            "status": "infeasible",
            "required_budget": base_transit_cost,
        }), 400

    budget_for_stay = max_budget_int - base_transit_cost

    # 3. Dynamic Programming Budget Allocation (MCKP with Multi-City Stays & Pareto Frontier)
    destination_city = optimal_order[-1]
    city_options = fallback_data["cities"].get(destination_city, {})

    categories: dict[str, list[dict[str, Any]]] = {
        "transport": city_options.get("transport", []),
        "accommodation": city_options.get("accommodation", []),
        "activities": city_options.get("activities", []),
    }

    try:
        alloc_result = allocate_budget_dp(
            categories,
            max_budget=budget_for_stay,
            nights_per_city=nights_per_city,
        )
        pareto_allocations = allocate_budget_pareto(
            categories,
            max_budget=budget_for_stay,
            nights_per_city=nights_per_city,
        )
    except BudgetInfeasibleError:
        min_cat_cost = sum(
            min(opt["cost"] for opt in opts) * (nights_per_city if cat in ("accommodation", "activities") else 1)
            for cat, opts in categories.items()
        )
        total_min_needed = base_transit_cost + min_cat_cost
        return jsonify({
            "error": (
                f"Budget ₹{max_budget_int:,} cannot accommodate stay, local transit, and activities "
                f"in {destination_city} ({nights_per_city} nights). Minimum required total budget is ₹{total_min_needed:,} "
                f"(₹{base_transit_cost:,} transit + ₹{min_cat_cost:,} minimum stay options)."
            ),
            "status": "infeasible",
            "required_budget": total_min_needed,
        }), 400

    total_trip_cost = base_transit_cost + alloc_result.total_cost
    remaining_budget = max_budget_int - total_trip_cost

    # Build Pareto trade-off plans
    label_pool = ["Budget Saver", "Balanced Value", "Max Experience"]
    if len(pareto_allocations) == 3:
        labels = label_pool
    elif len(pareto_allocations) == 2:
        labels = [label_pool[0], label_pool[1]]
    else:
        labels = [label_pool[1]]

    pareto_plans: list[dict[str, Any]] = []
    pareto_points: list[tuple[int, float, str]] = []
    for alloc, lbl in zip(pareto_allocations, labels):
        plan_cost = base_transit_cost + alloc.total_cost
        pareto_plans.append({
            "label": lbl,
            "total_trip_cost": plan_cost,
            "stay_cost": alloc.total_cost,
            "base_transit_cost": base_transit_cost,
            "remaining_budget": max_budget_int - plan_cost,
            "total_utility": alloc.total_utility,
            "selected_options": alloc.selected_options,
        })
        pareto_points.append((plan_cost, alloc.total_utility, lbl))

    # 4. Segment-by-segment metrics and coordinates for Map & Chart
    segments: list[dict[str, Any]] = []
    polylines: list[str] = []
    city_markers: list[dict[str, Any]] = []

    for i in range(len(optimal_order) - 1):
        orig = optimal_order[i]
        dest = optimal_order[i + 1]
        route_detail = maps_service.get_route(orig, dest)
        segments.append({
            "origin": orig,
            "destination": dest,
            "distance_km": route_detail.distance_km,
            "duration_hrs": route_detail.duration_hrs,
            "cost": route_detail.base_cost,
            "source": route_detail.source,
        })
        polylines.append(route_detail.polyline)

    for city in optimal_order:
        try:
            coords = maps_service.get_city_coordinates(city)
            city_markers.append({
                "city": city,
                "lat": coords[0],
                "lng": coords[1],
            })
        except KeyError:
            continue

    # 5. Itemized Breakdown & Matplotlib Chart Generation
    budget_breakdown = {
        "Transit (Inter-city)": base_transit_cost,
        "Accommodation": alloc_result.selected_options["accommodation"]["cost"],
        "Local Transport": alloc_result.selected_options["transport"]["cost"],
        "Activities": alloc_result.selected_options["activities"]["cost"],
    }

    chart_image_b64 = generate_summary_chart(
        budget_breakdown=budget_breakdown,
        route_segments=segments,
        max_budget=max_budget_int,
        total_cost=total_trip_cost,
        pareto_points=pareto_points,
    )

    return jsonify({
        "status": "success",
        "optimal_order": optimal_order,
        "input_order": input_order,
        "reordering_savings": reordering_savings,
        "route": {
            "path": route_result.path,
            "total_distance_km": route_result.total_distance,
            "total_time_hrs": route_result.total_time,
            "base_transit_cost": base_transit_cost,
            "segments": segments,
            "reordered": was_reordered,
            "original_order": input_order,
            "waypoint_savings": saved_cost,
            "optimal_order": optimal_order,
            "input_order": input_order,
            "reordering_savings": reordering_savings,
        },
        "budget_plan": {
            "max_budget": max_budget_int,
            "total_trip_cost": total_trip_cost,
            "remaining_budget": remaining_budget,
            "total_utility": alloc_result.total_utility,
            "base_transit_cost": base_transit_cost,
            "selected_options": alloc_result.selected_options,
            "breakdown": budget_breakdown,
            "pareto_plans": pareto_plans,
            "nights_per_city": nights_per_city,
        },
        "route_coordinates": {
            "city_markers": city_markers,
            "polylines": polylines,
        },
        "chart_image": chart_image_b64,
    })


@app.route("/api/scrape-preview", methods=["GET"])
def scrape_preview():
    """Demonstrate BeautifulSoup + Pandas scraping pipeline on sample/live listings with SQLite cache."""
    city = request.args.get("city", "Hyderabad").strip()
    url = request.args.get("url", None)
    live = request.args.get("live", "false").strip().lower() in ("true", "1", "yes")

    try:
        df = scraper.fetch_live_or_cached(city=city, url=url, live=live)
        cache_status = df.attrs.get("cache_status", "fallback")
        source_url = df.attrs.get("source_url", None)

        return jsonify({
            "status": "success",
            "city": city,
            "source": "live" if (url or live) else ("cached" if cache_status == "hit" else "cached_fallback"),
            "cache_status": cache_status,
            "source_url": source_url,
            "count": len(df),
            "columns": list(df.columns),
            "records": df.to_dict(orient="records"),
        })
    except Exception as e:
        logger.error(f"Scrape preview failed: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
