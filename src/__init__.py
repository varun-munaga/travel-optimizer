"""Travel Optimizer package."""

from .maps_service import (
    DEFAULT_CITY_COORDINATES,
    MapsService,
    RouteDetails,
    encode_polyline,
    haversine_distance,
)
from .optimizer import (
    BudgetInfeasibleError,
    BudgetAllocationResult,
    Edge,
    GraphError,
    PathNotFoundError,
    RouteResult,
    TravelGraph,
    UnreachableDestinationError,
    WaypointOptimizationResult,
    allocate_budget_dp,
    allocate_budget_pareto,
    dijkstra_shortest_path,
    find_multi_city_route,
    optimize_waypoint_order,
)
from .scraper import (
    PriceScraper,
    ScraperCache,
    fetch_live_or_cached,
    scrape_html_listings,
    scrape_wikivoyage,
)
from .visualizer import generate_summary_chart

__all__ = [
    "BudgetInfeasibleError",
    "BudgetAllocationResult",
    "DEFAULT_CITY_COORDINATES",
    "Edge",
    "GraphError",
    "MapsService",
    "PathNotFoundError",
    "PriceScraper",
    "RouteDetails",
    "RouteResult",
    "ScraperCache",
    "TravelGraph",
    "UnreachableDestinationError",
    "WaypointOptimizationResult",
    "allocate_budget_dp",
    "allocate_budget_pareto",
    "dijkstra_shortest_path",
    "encode_polyline",
    "fetch_live_or_cached",
    "find_multi_city_route",
    "generate_summary_chart",
    "haversine_distance",
    "optimize_waypoint_order",
    "scrape_html_listings",
    "scrape_wikivoyage",
]
