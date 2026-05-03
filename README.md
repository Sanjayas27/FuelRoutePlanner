# Fuel Route Planner API

A Django REST API that calculates optimal fuel stops along any US driving route, selecting the cheapest stations based on real fuel price data.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your OpenRouteService API key (free at https://openrouteservice.org/dev/#/signup)
export ORS_API_KEY=your_key_here

# 3. (Optional but recommended) Pre-geocode all fuel stations for maximum accuracy
python manage.py geocode_stations

# 4. Start the server
python manage.py runserver
# or for production:
gunicorn fuel_route.wsgi:application --bind 0.0.0.0:8000
```

## API Endpoints

### `POST /api/route/`

Plan an optimal fuel-stop route between two US locations.

**Request Body:**
```json
{
  "start": "New York, NY",
  "end": "Los Angeles, CA"
}
```

**Response:**
```json
{
  "start": "New York, New York, United States",
  "end": "Los Angeles, California, United States",
  "route": {
    "type": "FeatureCollection",
    "features": [{
      "type": "Feature",
      "geometry": { "type": "LineString", "coordinates": [...] },
      "properties": {
        "total_miles": 2789.4,
        "estimated_drive_time": "39h 12m"
      }
    }]
  },
  "fuel_stops": [
    {
      "stop_number": 1,
      "station_name": "SHEETZ #770",
      "address": "I-76, EXIT 210",
      "city": "London",
      "state": "OH",
      "lat": 39.887,
      "lon": -83.448,
      "price_per_gallon": 2.999,
      "gallons_pumped": 50.0,
      "cost_at_stop": 149.95,
      "at_route_mile": 450.0
    }
  ],
  "summary": {
    "total_miles": 2789.4,
    "total_gallons_used": 278.94,
    "vehicle_mpg": 10,
    "vehicle_max_range_miles": 500,
    "number_of_fuel_stops": 5,
    "total_fuel_cost_usd": 867.23,
    "estimated_drive_time": "39h 12m"
  }
}
```

The `route.features[0].geometry` field is a GeoJSON LineString — paste it into [geojson.io](https://geojson.io) to visualize on a map.

### `GET /api/health/`

Returns server status and number of loaded fuel stations.

```json
{ "status": "ok", "fuel_stations_loaded": 7531 }
```

## Architecture & Design

### External API calls: **3 total per request** (target: ≤3)

| Call | Purpose | API |
|------|---------|-----|
| 1 | Geocode start location | ORS `/geocode/search` |
| 2 | Geocode end location | ORS `/geocode/search` |  
| 3 | Get driving route + polyline | ORS `/v2/directions/driving-car/geojson` |

All fuel stop selection uses **zero additional API calls** — the 8,151-station dataset is loaded into a **KD-tree spatial index** at startup and queried in O(log n) time.

### Fuel Stop Algorithm

1. Start at mile 0 with a full 500-mile tank
2. Every 450 miles (500 - 50 mile safety buffer), search for the cheapest station within 60 miles of our position on the route
3. Fill up completely at each stop
4. Repeat until we can reach the destination on a full tank
5. Price the final leg at the cheapest station near that segment's midpoint

### Station Geocoding (3-tier)

Since the CSV has city/state but no lat/lon, we geocode using:
1. **Embedded city dict** (~400 major US cities, instant)
2. **Interstate exit interpolation** — parses `I-40, EXIT 198` addresses and maps to coordinates using hardcoded interstate corridor data
3. **State centroid fallback** (worst case)
4. **Pre-built JSON cache** (run `python manage.py geocode_stations` for 99% accuracy)

### Performance

- Station index loads in ~0.3s at startup, stays in memory
- KD-tree nearest-neighbor queries take <1ms each
- Total response time dominated by ORS API latency (~1-2s)

## Vehicle Assumptions

| Parameter | Value |
|-----------|-------|
| Max range | 500 miles |
| Fuel economy | 10 MPG |
| Refuel buffer | 50 miles (refuel when 50 miles remain) |

## Tech Stack

- **Django 5.1** + **Django REST Framework 3.15**
- **OpenRouteService** (free routing + geocoding API)
- **scipy KDTree** for spatial station lookup
- **numpy** for vectorized coordinate math
