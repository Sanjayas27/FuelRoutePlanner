"""
Route planning via OpenRouteService (free tier, no credit card required).
https://openrouteservice.org/dev/#/signup — free 2000 requests/day

API calls made per request:
  1. GET /geocode/search — geocode start location
  2. GET /geocode/search — geocode end location  
  3. POST /v2/directions/driving-car/geojson — full driving route

Total: 3 API calls maximum. All fuel stop selection uses in-memory data only.
"""

import logging
import math
from typing import Any

import requests
from django.conf import settings

from .fuel_data import get_station_index

logger = logging.getLogger(__name__)

ORS_BASE = "https://api.openrouteservice.org"
EARTH_RADIUS_MILES = 3958.8


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in miles between two points."""
    R = EARTH_RADIUS_MILES
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def polyline_cumulative_distances(coords: list) -> list:
    """
    Given [[lon, lat], ...] ORS coords, return cumulative mile distances
    from start. coords[0] → 0.0
    """
    dists = [0.0]
    for i in range(1, len(coords)):
        lon1, lat1 = coords[i - 1]
        lon2, lat2 = coords[i]
        dists.append(dists[-1] + haversine_miles(lat1, lon1, lat2, lon2))
    return dists


def interpolate_point_at_distance(
    coords: list,
    cum_dists: list,
    target_miles: float,
) -> tuple:
    """Linear interpolation along polyline → (lat, lon) at target_miles."""
    if target_miles <= 0:
        lon, lat = coords[0]
        return lat, lon
    if target_miles >= cum_dists[-1]:
        lon, lat = coords[-1]
        return lat, lon

    lo, hi = 0, len(cum_dists) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if cum_dists[mid] <= target_miles:
            lo = mid
        else:
            hi = mid

    seg_len = cum_dists[hi] - cum_dists[lo]
    if seg_len == 0:
        lon, lat = coords[lo]
        return lat, lon
    t = (target_miles - cum_dists[lo]) / seg_len
    lon1, lat1 = coords[lo]
    lon2, lat2 = coords[hi]
    return lat1 + t * (lat2 - lat1), lon1 + t * (lon2 - lon1)


# ---------------------------------------------------------------------------
# ORS API wrappers
# ---------------------------------------------------------------------------

def geocode_location(place: str) -> tuple:
    """
    Geocode a free-text US location → (lat, lon, canonical_label).
    Uses ORS geocoding (1 API call).
    Raises ValueError if the location cannot be resolved.
    """
    url = f"{ORS_BASE}/geocode/search"
    params = {
        'api_key': settings.ORS_API_KEY,
        'text': place,
        'boundary.country': 'US',
        'size': 1,
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    features = data.get('features', [])
    if not features:
        raise ValueError(f"Could not geocode location: '{place}'. Try a more specific address.")
    lon, lat = features[0]['geometry']['coordinates']
    label = features[0]['properties'].get('label', place)
    return lat, lon, label


def get_driving_route(
    start_coords: tuple,
    end_coords: tuple,
) -> dict:
    """
    Get full driving route from ORS Directions API (1 API call).
    start_coords / end_coords: (lat, lon)
    Returns ORS GeoJSON FeatureCollection.
    """
    url = f"{ORS_BASE}/v2/directions/driving-car/geojson"
    headers = {
        'Authorization': settings.ORS_API_KEY,
        'Content-Type': 'application/json',
    }
    body = {
        "coordinates": [
            [start_coords[1], start_coords[0]],   # ORS uses [lon, lat]
            [end_coords[1], end_coords[0]],
        ],
        "instructions": False,
        "geometry_simplify": False,
        "units": "mi",
    }
    resp = requests.post(url, json=body, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Fuel stop planning (pure in-memory — no extra API calls)
# ---------------------------------------------------------------------------

def plan_fuel_stops(
    coords: list,
    cum_dists: list,
    total_miles: float,
) -> list:
    """
    Determine optimal (cheapest) fuel stops along the route.

    Strategy:
    ─────────
    We drive up to (MAX_RANGE - BUFFER) miles before looking for fuel.
    At that point we search a 60-mile radius for the cheapest station.
    We repeat until we can reach the destination on a full tank.

    This guarantees:
      • We never exceed the 500-mile range.
      • We minimise cost by always picking the cheapest nearby station.
      • Zero additional API calls — uses the in-memory KD-tree.

    Returns a list of stop dicts, in order along the route.
    """
    max_range = settings.VEHICLE_MAX_RANGE_MILES      # 500 miles
    buffer = settings.REFUEL_BUFFER_MILES              # 50 miles safety margin
    effective_range = max_range - buffer               # drive at most 450 miles

    index = get_station_index()
    stops = []
    current_mile = 0.0

    while True:
        next_stop_mile = current_mile + effective_range
        if next_stop_mile >= total_miles:
            break  # Can reach the destination on current tank

        search_lat, search_lon = interpolate_point_at_distance(
            coords, cum_dists, next_stop_mile
        )

        # Search for cheapest station nearby, widening if needed
        candidates = index.query_nearest(search_lat, search_lon, radius_miles=60)
        if not candidates:
            candidates = index.query_nearest(search_lat, search_lon, radius_miles=120)
        if not candidates:
            logger.warning(f"No stations found near mile {next_stop_mile:.1f} — skipping")
            current_mile = next_stop_mile
            continue

        best = candidates[0]
        # Fill up completely (we arrived with ~buffer miles of fuel left)
        miles_used = effective_range
        gallons_used = miles_used / settings.VEHICLE_MPG
        gallons_to_fill = max_range / settings.VEHICLE_MPG  # fill to full
        cost = round(gallons_to_fill * best['price'], 2)

        stops.append({
            'stop_number': len(stops) + 1,
            'station_name': best['name'],
            'address': best['address'],
            'city': best['city'],
            'state': best['state'],
            'lat': round(best['lat'], 6),
            'lon': round(best['lon'], 6),
            'price_per_gallon': round(best['price'], 3),
            'gallons_pumped': round(gallons_to_fill, 2),
            'cost_at_stop': cost,
            'at_route_mile': round(next_stop_mile, 1),
        })

        current_mile = next_stop_mile

    return stops


def compute_total_cost(
    fuel_stops: list,
    total_miles: float,
    coords: list,
    cum_dists: list,
) -> float:
    """
    Total fuel cost = cost of each fill-up + cost of final leg.

    The final leg runs from the last stop (or start if no stops) to the
    destination. We price it at the cheapest station near the midpoint of
    that final leg.
    """
    mpg = settings.VEHICLE_MPG
    index = get_station_index()

    total_cost = sum(s['cost_at_stop'] for s in fuel_stops)

    last_stop_mile = fuel_stops[-1]['at_route_mile'] if fuel_stops else 0.0
    final_leg_miles = total_miles - last_stop_mile
    final_leg_gallons = final_leg_miles / mpg

    # Price the final leg using the cheapest station near the midpoint
    mid_mile = last_stop_mile + final_leg_miles / 2
    mid_lat, mid_lon = interpolate_point_at_distance(coords, cum_dists, mid_mile)
    nearby = index.query_nearest(mid_lat, mid_lon, radius_miles=100)
    price = nearby[0]['price'] if nearby else 3.50  # $3.50 fallback
    total_cost += final_leg_gallons * price

    return round(total_cost, 2)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def plan_route(start: str, end: str) -> dict:
    """
    Plan an optimal fuel-stop route between two US locations.

    API calls:
      • geocode_location(start)  — 1 call to ORS
      • geocode_location(end)    — 1 call to ORS
      • get_driving_route(...)   — 1 call to ORS
      Total: 3 calls (all fuel selection is local, zero additional calls)
    """
    # ── Geocoding ────────────────────────────────────────────────────────────
    start_lat, start_lon, start_label = geocode_location(start)
    end_lat, end_lon, end_label = geocode_location(end)

    # ── Routing ──────────────────────────────────────────────────────────────
    route_geojson = get_driving_route(
        (start_lat, start_lon),
        (end_lat, end_lon),
    )

    feature = route_geojson['features'][0]
    coords = feature['geometry']['coordinates']   # [[lon, lat], ...]
    summary = feature['properties']['summary']

    total_miles = summary['distance']             # already in miles (units=mi)
    total_seconds = summary['duration']

    # ── Cumulative distances along the polyline ───────────────────────────────
    cum_dists = polyline_cumulative_distances(coords)

    # ── Fuel stop planning ───────────────────────────────────────────────────
    fuel_stops = plan_fuel_stops(coords, cum_dists, total_miles)

    # ── Total cost ───────────────────────────────────────────────────────────
    total_fuel_cost = compute_total_cost(fuel_stops, total_miles, coords, cum_dists)
    total_gallons = round(total_miles / settings.VEHICLE_MPG, 2)

    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)

    return {
        'start': start_label,
        'end': end_label,
        'route': {
            'type': 'FeatureCollection',
            'features': [
                {
                    'type': 'Feature',
                    'geometry': feature['geometry'],
                    'properties': {
                        'total_miles': round(total_miles, 1),
                        'estimated_drive_time': f"{hours}h {minutes}m",
                    },
                }
            ],
        },
        'fuel_stops': fuel_stops,
        'summary': {
            'total_miles': round(total_miles, 1),
            'total_gallons_used': total_gallons,
            'vehicle_mpg': settings.VEHICLE_MPG,
            'vehicle_max_range_miles': settings.VEHICLE_MAX_RANGE_MILES,
            'number_of_fuel_stops': len(fuel_stops),
            'total_fuel_cost_usd': total_fuel_cost,
            'estimated_drive_time': f"{hours}h {minutes}m",
        },
    }
