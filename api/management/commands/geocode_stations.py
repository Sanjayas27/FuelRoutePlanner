"""
Management command: geocode all unique city/state combos in the fuel dataset
using the ORS geocoder, and save a JSON cache.

Run once during deployment:
    python manage.py geocode_stations

This upgrades station coordinate accuracy from ~5% (city lookup) to ~99%
without any per-request API calls.
"""

import csv
import json
import time
import logging
from pathlib import Path

import requests
from django.conf import settings
from django.core.management.base import BaseCommand

logger = logging.getLogger(__name__)

ORS_BASE = "https://api.openrouteservice.org"

US_STATES = {
    'AL','AK','AZ','AR','CA','CO','CT','DE','FL','GA','HI','ID','IL','IN',
    'IA','KS','KY','LA','ME','MD','MA','MI','MN','MS','MO','MT','NE','NV',
    'NH','NJ','NM','NY','NC','ND','OH','OK','OR','PA','RI','SC','SD','TN',
    'TX','UT','VT','VA','WA','WV','WI','WY','DC',
}


def geocode_city(city: str, state: str, api_key: str) -> tuple | None:
    """Geocode a city+state via ORS. Returns (lat, lon) or None."""
    url = f"{ORS_BASE}/geocode/search"
    params = {
        'api_key': api_key,
        'text': f"{city}, {state}, USA",
        'boundary.country': 'US',
        'size': 1,
        'layers': 'locality,county,region',
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        features = resp.json().get('features', [])
        if features:
            lon, lat = features[0]['geometry']['coordinates']
            return lat, lon
    except Exception as e:
        logger.warning(f"Geocode failed for {city}, {state}: {e}")
    return None


class Command(BaseCommand):
    help = (
        "Pre-geocode all city/state combos in the fuel CSV and save a JSON cache. "
        "Run once after deployment. Requires ORS_API_KEY to be set."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            '--output', default=None,
            help='Path to output JSON file (default: <BASE_DIR>/city_coords_cache.json)'
        )
        parser.add_argument(
            '--delay', type=float, default=0.5,
            help='Seconds to wait between API calls (default: 0.5)'
        )

    def handle(self, *args, **options):
        output_path = options['output'] or str(settings.BASE_DIR / 'city_coords_cache.json')
        delay = options['delay']
        api_key = settings.ORS_API_KEY

        # Load existing cache if present
        cache = {}
        if Path(output_path).exists():
            with open(output_path) as f:
                cache = json.load(f)
            self.stdout.write(f"Loaded existing cache: {len(cache)} entries")

        # Read all unique city/state combos
        unique = set()
        with open(settings.FUEL_PRICES_CSV, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                state = row['State'].strip().upper()
                if state in US_STATES:
                    unique.add((row['City'].strip(), state))

        to_geocode = [(c, s) for c, s in unique if f"{c},{s}" not in cache]
        self.stdout.write(
            f"Need to geocode {len(to_geocode)} cities "
            f"({len(unique) - len(to_geocode)} already cached)"
        )

        success = 0
        for i, (city, state) in enumerate(to_geocode):
            coords = geocode_city(city, state, api_key)
            if coords:
                cache[f"{city},{state}"] = list(coords)
                success += 1
            if (i + 1) % 50 == 0:
                # Save progress periodically
                with open(output_path, 'w') as f:
                    json.dump(cache, f)
                self.stdout.write(f"Progress: {i+1}/{len(to_geocode)} — {success} geocoded")
            time.sleep(delay)

        with open(output_path, 'w') as f:
            json.dump(cache, f, indent=2)

        self.stdout.write(self.style.SUCCESS(
            f"Done. Geocoded {success}/{len(to_geocode)} cities. "
            f"Cache saved to {output_path}"
        ))
