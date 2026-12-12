"""Maps service integrating Google Maps API with seamless offline Haversine fallback.

Provides:
- MapsService: Handles route calculations, Distance Matrix / Directions API querying,
  and offline fallback to stored city coordinates and Haversine distance.
- haversine_distance: Standalone function calculating great-circle distance.
- encode_polyline: Encodes lat/lng coordinate pairs into Google polyline format.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv
import googlemaps

# Ensure environment variables from .env are loaded
load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_FALLBACK_PATH = Path(__file__).resolve().parent.parent / "data" / "fallback_listings.json"

# Stored default city coordinates for the 6 Indian cities (lat, lng)
DEFAULT_CITY_COORDINATES: dict[str, tuple[float, float]] = {
    "Hyderabad": (17.3850, 78.4867),
    "Bengaluru": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707),
    "Mumbai": (19.0760, 72.8777),
    "Goa": (15.4909, 73.8278),
    "Kochi": (9.9312, 76.2673),
}


def haversine_distance(coord1: tuple[float, float], coord2: tuple[float, float]) -> float:
    """Calculate the great-circle distance between two (lat, lng) coordinates in kilometers.

    Args:
        coord1: (latitude, longitude) of point 1.
        coord2: (latitude, longitude) of point 2.

    Returns:
        Great-circle distance in kilometers rounded to 2 decimal places.
    """
    lat1, lon1 = coord1
    lat2, lon2 = coord2
    R = 6371.0  # Earth's mean radius in kilometers

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return round(R * c, 2)


def encode_polyline(points: list[tuple[float, float]]) -> str:
    """Encode a list of (lat, lng) tuples into Google's encoded polyline format."""
    if not points:
        return ""

    result: list[str] = []
    prev_lat = 0
    prev_lng = 0

    for lat, lng in points:
        lat_i = int(round(lat * 1e5))
        lng_i = int(round(lng * 1e5))

        d_lat = lat_i - prev_lat
        d_lng = lng_i - prev_lng

        prev_lat = lat_i
        prev_lng = lng_i

        for d in (d_lat, d_lng):
            val = ~(d << 1) if d < 0 else (d << 1)
            while val >= 0x20:
                result.append(chr((0x20 | (val & 0x1F)) + 63))
                val >>= 5
            result.append(chr(val + 63))

    return "".join(result)


@dataclass
class RouteDetails:
    """Represents transit route metrics, coordinates, and polyline between two locations."""

    origin: str
    destination: str
    distance_km: float
    duration_hrs: float
    origin_coords: tuple[float, float]
    destination_coords: tuple[float, float]
    polyline: str
    coordinates: list[tuple[float, float]] = field(default_factory=list)
    source: str = "haversine_offline"
    base_cost: int = 0

    def __iter__(self) -> Iterator[Any]:
        """Allows unpacking as (origin, destination, distance_km, duration_hrs)."""
        return iter((self.origin, self.destination, self.distance_km, self.duration_hrs))

    def __getitem__(self, item: str) -> Any:
        if hasattr(self, item):
            return getattr(self, item)
        raise KeyError(f"Key '{item}' not found in RouteDetails")

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin": self.origin,
            "destination": self.destination,
            "distance_km": self.distance_km,
            "duration_hrs": self.duration_hrs,
            "origin_coords": self.origin_coords,
            "destination_coords": self.destination_coords,
            "polyline": self.polyline,
            "coordinates": self.coordinates,
            "source": self.source,
            "base_cost": self.base_cost,
        }


class MapsService:
    """Manages Google Maps Directions / Distance Matrix queries with offline fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        fallback_path: str | Path | None = None,
    ) -> None:
        """Initialize MapsService.

        Args:
            api_key: Optional Google Maps API key. Defaults to GOOGLE_MAPS_API_KEY env var.
            fallback_path: Path to fallback JSON file.
        """
        self.api_key = api_key or os.getenv("GOOGLE_MAPS_API_KEY")
        self.fallback_path = Path(fallback_path) if fallback_path else DEFAULT_FALLBACK_PATH
        self.city_coordinates: dict[str, tuple[float, float]] = dict(DEFAULT_CITY_COORDINATES)
        self.known_routes: dict[tuple[str, str], dict[str, Any]] = {}

        self._load_fallback_data()

        self.client: googlemaps.Client | None = None
        if self.api_key and self.api_key.strip() and self.api_key.strip() not in ("YOUR_API_KEY", "dummy"):
            try:
                self.client = googlemaps.Client(key=self.api_key)
            except Exception as e:
                logger.warning(f"Could not initialize Google Maps Client: {e}. Running in offline fallback mode.")
                self.client = None

    def _load_fallback_data(self) -> None:
        """Load stored city coordinates and pre-calibrated route metrics from fallback JSON."""
        if not self.fallback_path.exists():
            return

        try:
            with open(self.fallback_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Update city coordinates from JSON if provided
            for city, details in data.get("cities", {}).items():
                coords = details.get("coordinates")
                if coords and "lat" in coords and "lng" in coords:
                    self.city_coordinates[city] = (float(coords["lat"]), float(coords["lng"]))

            # Store pre-calibrated route records
            for route in data.get("routes", []):
                u = route.get("origin")
                v = route.get("destination")
                if u and v:
                    self.known_routes[(u.lower(), v.lower())] = route
                    self.known_routes[(v.lower(), u.lower())] = route
        except Exception as e:
            logger.warning(f"Could not load fallback data from {self.fallback_path}: {e}")

    def get_city_coordinates(self, city: str) -> tuple[float, float]:
        """Look up coordinates for a known city or raise KeyError."""
        for name, coords in self.city_coordinates.items():
            if name.lower() == city.strip().lower():
                return coords
        raise KeyError(f"Coordinates for city '{city}' not found in stored cities: {list(self.city_coordinates.keys())}")

    def get_route(
        self,
        origin: str,
        destination: str,
        mode: str = "driving",
    ) -> RouteDetails:
        """Compute route details between origin and destination.

        Attempts Google Maps API if configured; seamlessly falls back to Haversine
        distance and stored coordinates if the API is missing, unbilled, or offline.

        Args:
            origin: Origin city.
            destination: Destination city.
            mode: Travel mode ("driving", "transit", "walking", etc.).

        Returns:
            RouteDetails object.
        """
        # Try live Google Maps API query if client is available
        if self.client is not None:
            try:
                directions = self.client.directions(origin, destination, mode=mode)
                if directions and len(directions) > 0:
                    route = directions[0]
                    leg = route["legs"][0]
                    dist_km = round(leg["distance"]["value"] / 1000.0, 2)
                    dur_hrs = round(leg["duration"]["value"] / 3600.0, 2)
                    orig_coord = (leg["start_location"]["lat"], leg["start_location"]["lng"])
                    dest_coord = (leg["end_location"]["lat"], leg["end_location"]["lng"])
                    poly = route.get("overview_polyline", {}).get("points", "")

                    # Extract step coordinates if available
                    coords: list[tuple[float, float]] = [orig_coord]
                    for step in leg.get("steps", []):
                        end_loc = step.get("end_location", {})
                        if "lat" in end_loc and "lng" in end_loc:
                            coords.append((end_loc["lat"], end_loc["lng"]))
                    if dest_coord not in coords:
                        coords.append(dest_coord)

                    return RouteDetails(
                        origin=origin,
                        destination=destination,
                        distance_km=dist_km,
                        duration_hrs=dur_hrs,
                        origin_coords=orig_coord,
                        destination_coords=dest_coord,
                        polyline=poly,
                        coordinates=coords,
                        source="google_maps",
                    )
            except Exception as e:
                logger.warning(
                    f"Google Maps Directions API query for '{origin}' -> '{destination}' failed: {e}. "
                    "Falling back to stored coordinates and Haversine distance."
                )

        # Fallback offline computation
        return self._compute_offline_route(origin, destination)

    def _compute_offline_route(self, origin: str, destination: str) -> RouteDetails:
        """Compute route using stored coordinates, pre-calibrated road data, and Haversine formula."""
        orig_coords = self.get_city_coordinates(origin)
        dest_coords = self.get_city_coordinates(destination)

        # Check if pre-calibrated route metrics exist in fallback data
        key = (origin.lower(), destination.lower())
        known_route = self.known_routes.get(key)

        if known_route:
            distance_km = float(known_route.get("distance_km", 0.0))
            duration_hrs = float(known_route.get("duration_hrs", 0.0))
            base_cost = int(known_route.get("base_cost", 0))
        else:
            # Haversine distance with standard highway detour factor (~1.2x)
            hav_dist = haversine_distance(orig_coords, dest_coords)
            distance_km = round(hav_dist * 1.2, 2)
            # Estimate driving duration based on ~65 km/h highway speed
            duration_hrs = round(distance_km / 65.0, 2)
            base_cost = int(round(distance_km * 2.0))

        # Generate intermediate interpolated coordinates for realistic polyline
        num_steps = 5
        coords: list[tuple[float, float]] = []
        for step in range(num_steps + 1):
            fraction = step / num_steps
            lat = orig_coords[0] + fraction * (dest_coords[0] - orig_coords[0])
            lng = orig_coords[1] + fraction * (dest_coords[1] - orig_coords[1])
            coords.append((round(lat, 5), round(lng, 5)))

        polyline_str = encode_polyline(coords)

        return RouteDetails(
            origin=origin,
            destination=destination,
            distance_km=distance_km,
            duration_hrs=duration_hrs,
            origin_coords=orig_coords,
            destination_coords=dest_coords,
            polyline=polyline_str,
            coordinates=coords,
            source="haversine_offline",
            base_cost=base_cost,
        )

    def get_distance_and_duration(
        self,
        origin: str,
        destination: str,
        mode: str = "driving",
    ) -> tuple[float, float]:
        """Convenience method returning (distance_km, duration_hrs)."""
        route = self.get_route(origin, destination, mode=mode)
        return route.distance_km, route.duration_hrs
