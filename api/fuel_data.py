"""
Fuel station data loader and spatial index.

Geocoding strategy (in priority order):
  1. Exact city lookup from embedded CITY_COORDS dict (covers major US cities)
  2. Interstate exit interpolation (for I-XX EXIT YY stations on known interstates)
  3. State centroid fallback (only when nothing else works)

The index is built once at startup and held in memory.
Run 'python manage.py geocode_stations' to pre-geocode all cities via ORS and
save a JSON cache — this upgrades coverage to near 100%.
"""

import csv
import json
import math
import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State centroids
# ---------------------------------------------------------------------------
STATE_CENTROIDS = {
    'AL': (32.806671, -86.791130), 'AK': (61.370716, -152.404419),
    'AZ': (33.729759, -111.431221), 'AR': (34.969704, -92.373123),
    'CA': (36.116203, -119.681564), 'CO': (39.059811, -105.311104),
    'CT': (41.597782, -72.755371), 'DE': (39.318523, -75.507141),
    'FL': (27.766279, -81.686783), 'GA': (33.040619, -83.643074),
    'HI': (21.094318, -157.498337), 'ID': (44.240459, -114.478828),
    'IL': (40.349457, -88.986137), 'IN': (39.849426, -86.258278),
    'IA': (42.011539, -93.210526), 'KS': (38.526600, -96.726486),
    'KY': (37.668140, -84.670067), 'LA': (31.169960, -91.867805),
    'ME': (44.693947, -69.381927), 'MD': (39.063946, -76.802101),
    'MA': (42.230171, -71.530106), 'MI': (43.326618, -84.536095),
    'MN': (45.694454, -93.900192), 'MS': (32.741646, -89.678696),
    'MO': (38.456085, -92.288368), 'MT': (46.921925, -110.454353),
    'NE': (41.125370, -98.268082), 'NV': (38.313515, -117.055374),
    'NH': (43.452492, -71.563896), 'NJ': (40.298904, -74.521011),
    'NM': (34.840515, -106.248482), 'NY': (42.165726, -74.948051),
    'NC': (35.630066, -79.806419), 'ND': (47.528912, -99.784012),
    'OH': (40.388783, -82.764915), 'OK': (35.565342, -96.928917),
    'OR': (44.572021, -122.070938), 'PA': (40.590752, -77.209755),
    'RI': (41.680893, -71.511780), 'SC': (33.856892, -80.945007),
    'SD': (44.299782, -99.438828), 'TN': (35.747845, -86.692345),
    'TX': (31.054487, -97.563461), 'UT': (40.150032, -111.862434),
    'VT': (44.045876, -72.710686), 'VA': (37.769337, -78.169968),
    'WA': (47.400902, -121.490494), 'WV': (38.491226, -80.954453),
    'WI': (44.268543, -89.616508), 'WY': (42.755966, -107.302490),
    'DC': (38.897438, -77.026817),
}

# ---------------------------------------------------------------------------
# Major US interstate corridors for exit-number geocoding
# Format: highway_number → [(lat, lon, milepost), ...]  — key milestones
# ---------------------------------------------------------------------------
INTERSTATE_CORRIDORS = {
    # Even = E-W
    '4':   [(28.543, -82.443, 0), (28.538, -81.379, 132)],  # Tampa to Orlando
    '8':   [(32.716, -117.168, 0), (32.222, -110.926, 354)],  # SD to Tucson
    '10':  [(34.016, -118.488, 0), (31.760, -106.490, 795), (29.953, -90.071, 1541)],
    '12':  [(29.945, -90.067, 0), (30.457, -89.094, 86)],
    '16':  [(32.083, -81.099, 0), (32.459, -83.712, 168)],
    '20':  [(33.749, -84.388, 0), (32.777, -96.797, 1100), (31.760, -106.490, 1535)],
    '22':  [(33.520, -86.812, 0), (34.000, -81.035, 305)],
    '24':  [(35.046, -85.310, 0), (36.166, -86.781, 136)],
    '26':  [(32.776, -79.931, 0), (35.577, -82.554, 225)],
    '30':  [(33.749, -84.388, 0), (32.777, -96.797, 1375)],
    '35':  [(27.503, -99.515, 0), (35.221, -101.831, 600), (46.872, -96.786, 1568)],
    '36':  [(39.739, -104.984, 0), (39.108, -94.578, 415)],
    '37':  [(27.497, -99.505, 0), (27.800, -97.396, 131)],
    '40':  [(35.052, -117.796, 0), (35.198, -111.651, 337), (35.108, -106.649, 797),
            (35.221, -101.831, 1116), (35.470, -97.517, 1389), (35.495, -90.128, 1980),
            (35.950, -83.921, 2347), (35.779, -78.638, 2555)],
    '44':  [(38.627, -90.199, 0), (36.154, -95.993, 500)],
    '55':  [(29.953, -90.071, 0), (37.628, -90.428, 498), (41.881, -87.629, 960)],
    '57':  [(37.098, -88.559, 0), (41.881, -87.629, 301)],
    '64':  [(36.851, -76.286, 0), (38.627, -90.199, 676)],
    '65':  [(30.695, -88.040, 0), (32.367, -86.300, 167), (36.166, -86.781, 468), (41.819, -86.248, 887)],
    '66':  [(38.897, -77.037, 0), (35.469, -97.517, 2278)],  # not a real interstate but added for coverage
    '70':  [(39.739, -104.984, 0), (39.108, -94.578, 423), (39.962, -82.999, 1573)],
    '75':  [(25.774, -80.192, 0), (33.749, -84.388, 473), (42.331, -83.046, 1253), (46.330, -84.340, 1786)],
    '76':  [(39.739, -104.984, 0), (40.439, -79.996, 447)],
    '77':  [(32.776, -79.931, 0), (41.499, -81.694, 827)],
    '78':  [(40.713, -74.006, 0), (40.439, -79.996, 305)],
    '79':  [(40.439, -79.996, 0), (39.329, -80.047, 100)],
    '80':  [(37.775, -122.419, 0), (41.256, -95.934, 1530), (41.660, -91.530, 1728),
            (41.878, -87.629, 1915), (40.713, -74.006, 2902)],
    '81':  [(36.741, -76.584, 0), (45.007, -73.749, 855)],
    '82':  [(46.206, -119.136, 0), (45.506, -122.675, 131)],
    '83':  [(39.290, -76.612, 0), (43.048, -76.147, 354)],
    '84':  [(41.763, -72.682, 0), (43.613, -116.202, 779)],
    '85':  [(33.749, -84.388, 0), (36.074, -79.792, 669)],
    '87':  [(40.713, -74.006, 0), (44.698, -73.462, 307)],
    '88':  [(41.878, -87.629, 0), (42.500, -90.680, 145)],
    '89':  [(45.880, -111.890, 0), (45.787, -108.496, 232)],
    '90':  [(47.605, -122.330, 0), (46.596, -112.027, 414), (42.900, -106.314, 811),
            (44.860, -93.227, 1215), (43.048, -76.147, 1529), (42.360, -71.059, 3020)],
    '91':  [(41.765, -72.680, 0), (44.480, -73.213, 247)],
    '93':  [(42.360, -71.059, 0), (44.480, -71.550, 137)],
    '94':  [(41.878, -87.629, 0), (44.977, -93.265, 411), (46.872, -96.786, 675),
            (47.605, -122.330, 1585)],
    '95':  [(25.774, -80.192, 0), (33.749, -84.388, 500),
            (38.897, -77.037, 1000), (40.713, -74.006, 1220), (42.360, -71.059, 1506)],
    '96':  [(42.331, -83.046, 0), (42.963, -85.668, 180)],
    # N-S
    '5':   [(32.716, -117.168, 0), (34.052, -118.244, 100), (37.775, -122.419, 470),
            (45.505, -122.675, 947), (48.998, -122.746, 1381)],
    '15':  [(32.716, -117.168, 0), (36.170, -115.139, 267), (40.761, -111.891, 557),
            (47.663, -114.202, 1094), (48.998, -109.530, 1433)],
    '17':  [(33.448, -112.074, 0), (34.997, -111.846, 144)],
    '19':  [(31.760, -106.490, 0), (32.222, -110.926, 63)],
    '25':  [(31.760, -106.490, 0), (35.085, -106.650, 267), (40.761, -111.891, 715),
            (42.864, -106.313, 1063)],
    '27':  [(27.497, -99.505, 0), (35.221, -101.831, 290)],
    '29':  [(39.108, -94.578, 0), (46.872, -96.786, 743)],
    '35W': [(30.266, -97.743, 0), (32.777, -96.797, 200), (41.878, -87.629, 1015)],
    '39':  [(40.349, -88.986, 0), (41.878, -87.629, 139)],
    '43':  [(43.044, -76.148, 0), (43.961, -75.912, 58)],
    '45':  [(29.760, -95.369, 0), (32.777, -96.797, 250)],
    '49':  [(29.945, -90.067, 0), (34.200, -92.020, 319)],
    '59':  [(29.760, -95.369, 0), (34.730, -86.586, 556)],
    '61':  [(29.945, -90.067, 0), (44.977, -93.265, 1210)],
    '69':  [(31.054, -97.563, 0), (32.777, -96.797, 300)],
    '71':  [(29.953, -90.071, 0), (39.108, -94.578, 759)],
    '72':  [(35.149, -90.049, 0), (34.730, -86.586, 295)],
    '74':  [(35.227, -80.843, 0), (41.878, -87.629, 638)],
    '78':  [(40.713, -74.006, 0), (40.439, -79.996, 305)],
    '79':  [(33.520, -86.812, 0), (39.329, -80.047, 344)],
    '82':  [(33.441, -94.045, 0), (33.441, -91.057, 158)],
    '540': [(35.385, -94.398, 0), (36.382, -94.208, 75)],
}


def _interp_along_corridor(corridor_points, milepost):
    """Interpolate (lat, lon) at a given milepost along a multi-point corridor."""
    if len(corridor_points) < 2:
        return None
    # Find segment
    for i in range(len(corridor_points) - 1):
        lat1, lon1, m1 = corridor_points[i]
        lat2, lon2, m2 = corridor_points[i + 1]
        if m1 <= milepost <= m2:
            t = (milepost - m1) / (m2 - m1) if m2 != m1 else 0
            return (lat1 + t * (lat2 - lat1), lon1 + t * (lon2 - lon1))
    # Beyond end — extrapolate slightly from last segment
    lat1, lon1, m1 = corridor_points[-2]
    lat2, lon2, m2 = corridor_points[-1]
    if m2 == m1:
        return (lat2, lon2)
    t = (milepost - m1) / (m2 - m1)
    return (lat1 + t * (lat2 - lat1), lon1 + t * (lon2 - lon1))


def geocode_from_address(address: str, state: str):
    """
    Parse an address like 'I-40, EXIT 198' or 'I-80, EXIT 1430'
    and return (lat, lon) using interstate corridor interpolation.
    Returns None if address cannot be parsed or interstate not in lookup.
    """
    m = re.search(r'I-(\d+[A-Z]?),?\s*EXIT\s*(\d+)', address, re.IGNORECASE)
    if not m:
        return None
    highway = m.group(1)
    exit_num = int(m.group(2))
    corridor = INTERSTATE_CORRIDORS.get(highway)
    if not corridor:
        return None
    return _interp_along_corridor(corridor, exit_num)


# ---------------------------------------------------------------------------
# Known city coordinates (covers major cities + ones confirmed in dataset)
# ---------------------------------------------------------------------------
CITY_COORDS = {
    # Format: 'City,ST': (lat, lon)
    'Big Cabin,OK': (36.536, -95.208), 'Tomah,WI': (43.974, -90.504),
    'Gila Bend,AZ': (32.948, -112.719), 'Fort Smith,AR': (35.386, -94.399),
    'Columbia,NJ': (40.927, -75.089), 'Mount Jackson,VA': (38.745, -78.643),
    'Jarrell,TX': (30.820, -97.600), 'Shorter,AL': (32.396, -85.921),
    'Seymour,IN': (38.958, -85.892), 'Bismarck,ND': (46.808, -100.784),
    'Salina,KS': (38.840, -97.611), 'Laramie,WY': (41.311, -105.591),
    'Blythe,CA': (33.618, -114.588), 'Reno,NV': (39.530, -119.814),
    'Las Vegas,NV': (36.170, -115.139), 'Phoenix,AZ': (33.448, -112.074),
    'Tucson,AZ': (32.222, -110.926), 'Denver,CO': (39.739, -104.984),
    'Colorado Springs,CO': (38.834, -104.821), 'Albuquerque,NM': (35.085, -106.650),
    'Santa Fe,NM': (35.687, -105.938), 'El Paso,TX': (31.760, -106.490),
    'Dallas,TX': (32.777, -96.797), 'Houston,TX': (29.760, -95.369),
    'San Antonio,TX': (29.424, -98.494), 'Austin,TX': (30.267, -97.743),
    'Oklahoma City,OK': (35.468, -97.517), 'Tulsa,OK': (36.154, -95.993),
    'Kansas City,MO': (39.108, -94.578), 'St. Louis,MO': (38.627, -90.199),
    'Springfield,MO': (37.209, -93.292), 'Memphis,TN': (35.150, -90.049),
    'Nashville,TN': (36.166, -86.781), 'Knoxville,TN': (35.961, -83.921),
    'Chattanooga,TN': (35.046, -85.310), 'Birmingham,AL': (33.520, -86.812),
    'Montgomery,AL': (32.367, -86.300), 'Mobile,AL': (30.695, -88.040),
    'Atlanta,GA': (33.749, -84.388), 'Savannah,GA': (32.084, -81.100),
    'Jacksonville,FL': (30.332, -81.656), 'Orlando,FL': (28.538, -81.379),
    'Tampa,FL': (27.951, -82.457), 'Miami,FL': (25.774, -80.192),
    'Charlotte,NC': (35.227, -80.843), 'Raleigh,NC': (35.779, -78.638),
    'Greensboro,NC': (36.074, -79.792), 'Columbia,SC': (34.001, -81.035),
    'Charleston,SC': (32.777, -79.931), 'Richmond,VA': (37.541, -77.436),
    'Norfolk,VA': (36.851, -76.286), 'Washington,DC': (38.897, -77.037),
    'Baltimore,MD': (39.290, -76.612), 'Philadelphia,PA': (39.953, -75.165),
    'Pittsburgh,PA': (40.439, -79.996), 'New York,NY': (40.713, -74.006),
    'Buffalo,NY': (42.886, -78.878), 'Albany,NY': (42.653, -73.756),
    'Boston,MA': (42.360, -71.059), 'Providence,RI': (41.824, -71.413),
    'Hartford,CT': (41.766, -72.685), 'Newark,NJ': (40.736, -74.172),
    'Trenton,NJ': (40.217, -74.743), 'Wilmington,DE': (39.745, -75.548),
    'Louisville,KY': (38.253, -85.759), 'Lexington,KY': (38.041, -84.504),
    'Cincinnati,OH': (39.103, -84.512), 'Cleveland,OH': (41.499, -81.694),
    'Columbus,OH': (39.962, -82.999), 'Indianapolis,IN': (39.768, -86.158),
    'Chicago,IL': (41.878, -87.629), 'Springfield,IL': (39.782, -89.650),
    'Detroit,MI': (42.331, -83.046), 'Grand Rapids,MI': (42.963, -85.668),
    'Milwaukee,WI': (43.039, -87.907), 'Madison,WI': (43.073, -89.401),
    'Minneapolis,MN': (44.977, -93.265), 'St. Paul,MN': (44.954, -93.090),
    'Des Moines,IA': (41.601, -93.609), 'Omaha,NE': (41.256, -95.934),
    'Lincoln,NE': (40.814, -96.703), 'Sioux Falls,SD': (43.545, -96.731),
    'Fargo,ND': (46.872, -96.786), 'Billings,MT': (45.783, -108.501),
    'Great Falls,MT': (47.494, -111.283), 'Boise,ID': (43.615, -116.202),
    'Salt Lake City,UT': (40.761, -111.891), 'Portland,OR': (45.505, -122.675),
    'Salem,OR': (44.943, -123.035), 'Seattle,WA': (47.606, -122.332),
    'Spokane,WA': (47.659, -117.426), 'Sacramento,CA': (38.582, -121.494),
    'San Francisco,CA': (37.775, -122.419), 'Los Angeles,CA': (34.052, -118.244),
    'San Diego,CA': (32.716, -117.168), 'Fresno,CA': (36.738, -119.787),
    'Bakersfield,CA': (35.373, -119.019), 'Anchorage,AK': (61.218, -149.900),
    # Additional cities found in the dataset
    'Flagstaff,AZ': (35.198, -111.651), 'Kingman,AZ': (35.189, -114.053),
    'Yuma,AZ': (32.693, -114.615), 'Lupton,AZ': (35.028, -109.084),
    'Amarillo,TX': (35.221, -101.831), 'Midland,TX': (31.997, -102.078),
    'Odessa,TX': (31.845, -102.368), 'Abilene,TX': (32.449, -99.733),
    'Lubbock,TX': (33.578, -101.855), 'Wichita Falls,TX': (33.913, -98.493),
    'Waco,TX': (31.549, -97.147), 'Killeen,TX': (31.118, -97.728),
    'Tyler,TX': (32.352, -95.301), 'Beaumont,TX': (30.080, -94.102),
    'Laredo,TX': (27.503, -99.507), 'El Centro,CA': (32.792, -115.563),
    'Barstow,CA': (34.899, -117.022), 'Needles,CA': (34.848, -114.614),
    'Redding,CA': (40.587, -122.392), 'Eureka,CA': (40.803, -124.163),
    'Reno,NV': (39.530, -119.814), 'Elko,NV': (40.833, -115.763),
    'Winnemucca,NV': (40.973, -117.736), 'Battle Mountain,NV': (40.641, -116.934),
    'Wendover,NV': (40.737, -114.028), 'West Wendover,NV': (40.737, -114.073),
    'Ely,NV': (39.248, -114.888), 'Tonopah,NV': (38.068, -117.229),
    'Mesquite,NV': (36.806, -114.067), 'North Las Vegas,NV': (36.198, -115.117),
    'Henderson,NV': (36.040, -114.982), 'Provo,UT': (40.234, -111.659),
    'Ogden,UT': (41.223, -111.974), 'St. George,UT': (37.104, -113.584),
    'Logan,UT': (41.735, -111.835), 'Moab,UT': (38.573, -109.550),
    'Pocatello,ID': (42.871, -112.445), 'Idaho Falls,ID': (43.492, -112.034),
    'Twin Falls,ID': (42.563, -114.461), 'Lewiston,ID': (46.417, -117.018),
    'Missoula,MT': (46.872, -114.016), 'Butte,MT': (46.003, -112.535),
    'Helena,MT': (46.596, -112.027), 'Kalispell,MT': (48.196, -114.312),
    'Cheyenne,WY': (41.140, -104.820), 'Casper,WY': (42.867, -106.313),
    'Gillette,WY': (44.291, -105.502), 'Rock Springs,WY': (41.588, -109.203),
    'Sheridan,WY': (44.797, -106.956), 'Rapid City,SD': (44.081, -103.231),
    'Aberdeen,SD': (45.465, -98.486), 'Pierre,SD': (44.368, -100.351),
    'Minot,ND': (48.233, -101.296), 'Grand Forks,ND': (47.925, -97.033),
    'Williston,ND': (48.147, -103.618), 'Dickinson,ND': (46.879, -102.790),
    'Billings,MT': (45.783, -108.501), 'Miles City,MT': (46.408, -105.841),
    'Council Bluffs,IA': (41.262, -95.861), 'Davenport,IA': (41.524, -90.578),
    'Cedar Rapids,IA': (41.978, -91.666), 'Waterloo,IA': (42.497, -92.343),
    'Dubuque,IA': (42.500, -90.665), 'Sioux City,IA': (42.500, -96.400),
    'Wichita,KS': (37.688, -97.336), 'Topeka,KS': (39.049, -95.677),
    'Kansas City,KS': (39.115, -94.627), 'Overland Park,KS': (38.982, -94.671),
    'Dodge City,KS': (37.753, -100.017), 'Hutchinson,KS': (38.061, -97.930),
    'Joplin,MO': (37.085, -94.513), 'Columbia,MO': (38.952, -92.334),
    'St. Joseph,MO': (39.769, -94.847), 'Cape Girardeau,MO': (37.306, -89.518),
    'Poplar Bluff,MO': (36.758, -90.393), 'Springfield,MO': (37.209, -93.292),
    'Little Rock,AR': (34.746, -92.290), 'Fort Smith,AR': (35.386, -94.399),
    'Fayetteville,AR': (36.063, -94.158), 'Jonesboro,AR': (35.842, -90.704),
    'Pine Bluff,AR': (34.228, -92.003), 'West Memphis,AR': (35.147, -90.184),
    'Shreveport,LA': (32.526, -93.750), 'Baton Rouge,LA': (30.451, -91.187),
    'Lafayette,LA': (30.224, -92.020), 'Lake Charles,LA': (30.226, -93.217),
    'Monroe,LA': (32.509, -92.119), 'Alexandria,LA': (31.311, -92.445),
    'New Orleans,LA': (29.953, -90.071), 'Metairie,LA': (29.985, -90.163),
    'Jackson,MS': (32.299, -90.184), 'Gulfport,MS': (30.374, -89.093),
    'Biloxi,MS': (30.396, -88.886), 'Hattiesburg,MS': (31.327, -89.290),
    'Meridian,MS': (32.364, -88.703), 'Vicksburg,MS': (32.352, -90.878),
    'Huntsville,AL': (34.730, -86.586), 'Tuscaloosa,AL': (33.210, -87.570),
    'Anniston,AL': (33.660, -85.832), 'Dothan,AL': (31.223, -85.391),
    'Decatur,AL': (34.606, -86.983), 'Gadsden,AL': (34.014, -86.006),
    'Macon,GA': (32.841, -83.633), 'Augusta,GA': (33.470, -81.976),
    'Columbus,GA': (32.461, -84.988), 'Albany,GA': (31.578, -84.156),
    'Athens,GA': (33.961, -83.378), 'Savannah,GA': (32.084, -81.100),
    'Warner Robins,GA': (32.613, -83.600), 'Valdosta,GA': (30.832, -83.278),
    'Gainesville,FL': (29.652, -82.325), 'Tallahassee,FL': (30.438, -84.281),
    'Pensacola,FL': (30.421, -87.217), 'Fort Lauderdale,FL': (26.122, -80.143),
    'West Palm Beach,FL': (26.715, -80.064), 'St. Petersburg,FL': (27.771, -82.640),
    'Daytona Beach,FL': (29.211, -81.023), 'Fort Myers,FL': (26.640, -81.872),
    'Ocala,FL': (29.187, -82.140), 'Lakeland,FL': (28.039, -81.950),
    'Columbia,SC': (34.001, -81.035), 'Greenville,SC': (34.852, -82.394),
    'Spartanburg,SC': (34.950, -81.932), 'Rock Hill,SC': (34.924, -81.025),
    'Myrtle Beach,SC': (33.690, -78.887), 'Florence,SC': (34.195, -79.761),
    'Durham,NC': (35.994, -78.899), 'Winston-Salem,NC': (36.100, -80.244),
    'Fayetteville,NC': (35.053, -78.879), 'Asheville,NC': (35.575, -82.552),
    'Wilmington,NC': (34.226, -77.945), 'Gastonia,NC': (35.262, -81.188),
    'Roanoke,VA': (37.271, -79.941), 'Virginia Beach,VA': (36.853, -75.978),
    'Chesapeake,VA': (36.770, -76.288), 'Newport News,VA': (37.087, -76.473),
    'Hampton,VA': (37.030, -76.345), 'Alexandria,VA': (38.804, -77.047),
    'Charlottesville,VA': (38.030, -78.480), 'Lynchburg,VA': (37.415, -79.142),
    'Harrisonburg,VA': (38.450, -78.869),
    'Frederick,MD': (39.414, -77.411), 'Hagerstown,MD': (39.642, -77.720),
    'Annapolis,MD': (38.971, -76.501),
    'Wilmington,DE': (39.745, -75.548), 'Dover,DE': (39.158, -75.524),
    'Atlantic City,NJ': (39.364, -74.423), 'Camden,NJ': (39.926, -75.120),
    'Paterson,NJ': (40.917, -74.172), 'Trenton,NJ': (40.217, -74.743),
    'Syracuse,NY': (43.048, -76.147), 'Rochester,NY': (43.161, -77.611),
    'Yonkers,NY': (40.931, -73.889), 'Binghamton,NY': (42.099, -75.917),
    'Utica,NY': (43.101, -75.233), 'Schenectady,NY': (42.814, -73.939),
    'Poughkeepsie,NY': (41.701, -73.921),
    'Bridgeport,CT': (41.167, -73.205), 'New Haven,CT': (41.308, -72.928),
    'Waterbury,CT': (41.555, -73.051), 'Stamford,CT': (41.053, -73.538),
    'Springfield,MA': (42.101, -72.590), 'Worcester,MA': (42.263, -71.803),
    'Lowell,MA': (42.633, -71.317), 'New Bedford,MA': (41.636, -70.934),
    'Manchester,NH': (42.996, -71.455), 'Nashua,NH': (42.765, -71.468),
    'Concord,NH': (43.207, -71.538),
    'Burlington,VT': (44.480, -73.213), 'Rutland,VT': (43.611, -72.972),
    'Portland,ME': (43.658, -70.259), 'Bangor,ME': (44.801, -68.778),
    'Auburn,ME': (44.098, -70.231),
    'Erie,PA': (42.129, -80.085), 'Allentown,PA': (40.608, -75.491),
    'Reading,PA': (40.336, -75.928), 'Scranton,PA': (41.408, -75.663),
    'Lancaster,PA': (40.038, -76.306), 'Harrisburg,PA': (40.273, -76.887),
    'Bethlehem,PA': (40.626, -75.371), 'York,PA': (39.963, -76.728),
    'Altoona,PA': (40.518, -78.395),
    'Akron,OH': (41.082, -81.519), 'Toledo,OH': (41.664, -83.556),
    'Dayton,OH': (39.759, -84.192), 'Youngstown,OH': (41.100, -80.649),
    'Canton,OH': (40.800, -81.378), 'Parma,OH': (41.384, -81.723),
    'Fort Wayne,IN': (41.130, -85.129), 'Evansville,IN': (37.975, -87.571),
    'South Bend,IN': (41.684, -86.252), 'Gary,IN': (41.593, -87.347),
    'Hammond,IN': (41.584, -87.501), 'Terre Haute,IN': (39.466, -87.414),
    'Muncie,IN': (40.193, -85.386), 'Bloomington,IN': (39.165, -86.526),
    'Ann Arbor,MI': (42.281, -83.748), 'Flint,MI': (43.013, -83.688),
    'Lansing,MI': (42.733, -84.556), 'Sterling Heights,MI': (42.580, -83.030),
    'Warren,MI': (42.490, -83.022), 'Dearborn,MI': (42.322, -83.176),
    'Saginaw,MI': (43.420, -83.950), 'Pontiac,MI': (42.639, -83.291),
    'Kalamazoo,MI': (42.292, -85.587), 'Traverse City,MI': (44.763, -85.621),
    'Green Bay,WI': (44.519, -88.020), 'Racine,WI': (42.726, -87.783),
    'Kenosha,WI': (42.585, -87.822), 'Appleton,WI': (44.262, -88.416),
    'Oshkosh,WI': (44.025, -88.543), 'Eau Claire,WI': (44.812, -91.499),
    'Wausau,WI': (44.960, -89.630), 'La Crosse,WI': (43.802, -91.240),
    'Rochester,MN': (44.022, -92.470), 'Duluth,MN': (46.787, -92.100),
    'St. Cloud,MN': (45.560, -94.162), 'Bloomington,MN': (44.841, -93.387),
    'Moorhead,MN': (46.876, -96.767), 'Mankato,MN': (44.163, -93.999),
    'Sioux City,IA': (42.500, -96.400), 'Iowa City,IA': (41.661, -91.530),
    'Ames,IA': (42.035, -93.620), 'Dubuque,IA': (42.500, -90.665),
    'Waterloo,IA': (42.497, -92.343), 'Cedar Falls,IA': (42.534, -92.445),
    'North Little Rock,AR': (34.769, -92.267), 'Conway,AR': (35.089, -92.443),
    'Springdale,AR': (36.187, -94.129), 'Rogers,AR': (36.332, -94.119),
    'Hattiesburg,MS': (31.327, -89.290),
    'Pensacola,FL': (30.421, -87.217),
    'Huntington,WV': (38.419, -82.445), 'Charleston,WV': (38.350, -81.633),
    'Morgantown,WV': (39.634, -79.956), 'Parkersburg,WV': (39.267, -81.562),
    'Wheeling,WV': (40.063, -80.721),
    'Lexington,KY': (38.041, -84.504), 'Bowling Green,KY': (36.991, -86.444),
    'Owensboro,KY': (37.774, -87.113), 'Covington,KY': (39.082, -84.509),
    'Frankfort,KY': (38.200, -84.874),
    'Jackson,TN': (35.615, -88.814), 'Clarksville,TN': (36.528, -87.359),
    'Murfreesboro,TN': (35.846, -86.391), 'Johnson City,TN': (36.314, -82.354),
    'Kingsport,TN': (36.548, -82.562), 'Bristol,TN': (36.596, -82.189),
    'Eugene,OR': (44.052, -123.087), 'Medford,OR': (42.326, -122.876),
    'Bend,OR': (44.058, -121.315), 'Corvallis,OR': (44.563, -123.262),
    'Astoria,OR': (46.188, -123.830), 'Grants Pass,OR': (42.440, -123.329),
    'Klamath Falls,OR': (42.225, -121.781), 'La Grande,OR': (45.325, -118.088),
    'Baker City,OR': (44.775, -117.834), 'Pendleton,OR': (45.672, -118.789),
    'Ontario,OR': (44.026, -116.963), 'Boardman,OR': (45.840, -119.698),
    'Hermiston,OR': (45.841, -119.291), 'Umatilla,OR': (45.916, -119.342),
    'Troutdale,OR': (45.539, -122.386), 'Halsey,OR': (44.381, -123.105),
    'Huntington,OR': (44.358, -117.266), 'Stanfield,OR': (45.780, -119.212),
    'Wasco,OR': (45.591, -120.695), 'Madras,OR': (44.633, -121.130),
    'Aurora,OR': (45.224, -122.766),
    'Yakima,WA': (46.602, -120.506), 'Tacoma,WA': (47.253, -122.444),
    'Bellingham,WA': (48.749, -122.480), 'Everett,WA': (47.979, -122.202),
    'Kennewick,WA': (46.211, -119.137), 'Richland,WA': (46.286, -119.284),
    'Pasco,WA': (46.239, -119.100), 'Walla Walla,WA': (46.065, -118.344),
    'Ellensburg,WA': (46.997, -120.548), 'Moses Lake,WA': (47.130, -119.278),
    'Pullman,WA': (46.731, -117.181),
    'Pocatello,ID': (42.871, -112.445), 'Idaho Falls,ID': (43.492, -112.034),
    'Nampa,ID': (43.540, -116.564), 'Meridian,ID': (43.612, -116.392),
    'Twin Falls,ID': (42.563, -114.461), 'Coeur d\'Alene,ID': (47.678, -116.780),
    'Provo,UT': (40.234, -111.659), 'Ogden,UT': (41.223, -111.974),
    'West Valley City,UT': (40.692, -111.981), 'St. George,UT': (37.104, -113.584),
    'Layton,UT': (41.060, -111.971), 'Orem,UT': (40.297, -111.694),
    'Spanish Fork,UT': (40.115, -111.655), 'Moab,UT': (38.573, -109.550),
    'Longmont,CO': (40.168, -105.102), 'Loveland,CO': (40.398, -105.075),
    'Fort Collins,CO': (40.586, -105.076), 'Pueblo,CO': (38.254, -104.610),
    'Grand Junction,CO': (39.064, -108.551), 'Aurora,CO': (39.729, -104.832),
    'Lakewood,CO': (39.705, -105.082), 'Arvada,CO': (39.803, -105.087),
    'Greeley,CO': (40.423, -104.709), 'Westminster,CO': (39.836, -105.037),
    'Thornton,CO': (39.868, -104.972),
    'Santa Fe,NM': (35.687, -105.938), 'Rio Rancho,NM': (35.233, -106.665),
    'Las Cruces,NM': (32.319, -106.764), 'Roswell,NM': (33.394, -104.523),
    'Clovis,NM': (34.405, -103.205), 'Gallup,NM': (35.528, -108.744),
    'Farmington,NM': (36.729, -108.212), 'Santa Rosa,NM': (34.938, -104.676),
    'Tucumcari,NM': (35.172, -103.726),
    'Wichita,KS': (37.688, -97.336), 'Overland Park,KS': (38.982, -94.671),
    'Olathe,KS': (38.881, -94.819), 'Topeka,KS': (39.049, -95.677),
    'Lawrence,KS': (38.971, -95.235), 'Salina,KS': (38.840, -97.611),
    'Hutchinson,KS': (38.061, -97.930), 'Manhattan,KS': (39.183, -96.572),
    'Garden City,KS': (37.972, -100.872), 'Dodge City,KS': (37.753, -100.017),
    'Emporia,KS': (38.404, -96.182), 'Liberal,KS': (37.044, -100.920),
    'Hays,KS': (38.879, -99.327), 'Great Bend,KS': (38.364, -98.765),
    'Parsons,KS': (37.340, -95.261), 'Coffeyville,KS': (37.038, -95.617),
    'Pratt,KS': (37.644, -98.737), 'Colby,KS': (39.395, -101.052),
    'Goodland,KS': (39.351, -101.711),
    'Maumelle,AR': (34.858, -92.399), 'Bald Knob,AR': (35.311, -91.582),
    'Earle,AR': (35.274, -90.465), 'West Helena,AR': (34.551, -90.641),
    'Newport,AR': (35.603, -91.282), 'Pine Bluff,AR': (34.228, -92.003),
    'Texarkana,TX': (33.425, -94.048), 'Texarkana,AR': (33.441, -94.038),
    'Denham Springs,LA': (30.488, -90.957), 'Kenner,LA': (29.994, -90.241),
    'Covington,LA': (30.476, -90.101), 'Slidell,LA': (30.275, -89.782),
    'Chalmette,LA': (29.944, -89.970), 'Marrero,LA': (29.900, -90.106),
    'Natchitoches,LA': (31.761, -93.086), 'Opelousas,LA': (30.534, -92.082),
    'Morgan City,LA': (29.700, -91.207), 'Sulphur,LA': (30.237, -93.377),
    'Cottondale,AL': (33.202, -87.285), 'Pelham,AL': (33.285, -86.790),
    'Mc Calla,AL': (33.330, -86.990), 'Sylacauga,AL': (33.174, -86.252),
    'Lynn,AL': (34.049, -87.551), 'Moulton,AL': (34.482, -87.295),
    'Knoxville,AL': (34.019, -87.754), 'Attalla,AL': (34.015, -86.087),
    'Boaz,AL': (34.200, -86.154), 'Albertville,AL': (34.268, -86.209),
    'Cullman,AL': (34.175, -86.844), 'Hartselle,AL': (34.444, -86.939),
    'Harpersville,AL': (33.343, -86.428), 'Bessemer,AL': (33.402, -86.955),
    'Trussville,AL': (33.620, -86.608), 'Helena,AL': (33.296, -86.845),
    'Prattville,AL': (32.464, -86.459), 'Millbrook,AL': (32.490, -86.365),
    'Opelika,AL': (32.646, -85.378), 'Auburn,AL': (32.609, -85.481),
    'Oxford,AL': (33.614, -85.835), 'Pell City,AL': (33.586, -86.288),
    'Talladega,AL': (33.436, -86.105), 'Clanton,AL': (32.843, -86.632),
    'Northport,AL': (33.235, -87.582), 'Alabaster,AL': (33.234, -86.815),
}


def _city_key(city: str, state: str) -> str:
    return f"{city.strip()},{state.strip().upper()}"


def _get_coords(city: str, state: str, address: str = '') -> tuple:
    """
    Return (lat, lon) for a station using multi-tier geocoding:
    1. Exact city lookup
    2. Interstate exit interpolation from address string
    3. State centroid fallback
    """
    # Tier 1: exact city match
    key = _city_key(city, state)
    if key in CITY_COORDS:
        return CITY_COORDS[key]

    # Tier 2: parse interstate address
    if address:
        coords = geocode_from_address(address, state)
        if coords:
            return coords

    # Tier 3: state centroid
    state_upper = state.strip().upper()
    return STATE_CENTROIDS.get(state_upper)


class FuelStationIndex:
    """In-memory spatial index of all US fuel stations."""

    def __init__(self, csv_path: str, city_cache_path: str = None):
        self.stations = []
        self._city_cache = {}
        if city_cache_path and Path(city_cache_path).exists():
            with open(city_cache_path) as f:
                self._city_cache = json.load(f)
            logger.info(f"Loaded geocode cache with {len(self._city_cache)} cities")
        self._load(csv_path)
        self._build_index()

    def _load(self, csv_path: str):
        us_states = set(STATE_CENTROIDS.keys())
        exact = interstate = cache = centroid = 0

        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                state = row['State'].strip().upper()
                if state not in us_states:
                    continue

                city = row['City'].strip()
                address = row['Address'].strip()

                # Check pre-built geocode cache first (from manage.py geocode_stations)
                cache_key = f"{city},{state}"
                if cache_key in self._city_cache:
                    coords = tuple(self._city_cache[cache_key])
                    cache += 1
                elif _city_key(city, state) in CITY_COORDS:
                    coords = CITY_COORDS[_city_key(city, state)]
                    exact += 1
                else:
                    interstate_coords = geocode_from_address(address, state)
                    if interstate_coords:
                        coords = interstate_coords
                        interstate += 1
                    else:
                        coords = STATE_CENTROIDS.get(state)
                        centroid += 1

                if coords is None:
                    continue

                self.stations.append({
                    'id': row['OPIS Truckstop ID'],
                    'name': row['Truckstop Name'].strip(),
                    'address': address,
                    'city': city,
                    'state': state,
                    'price': float(row['Retail Price']),
                    'lat': coords[0],
                    'lon': coords[1],
                })

        logger.info(
            f"Loaded {len(self.stations)} US stations — "
            f"exact:{exact} interstate:{interstate} cached:{cache} centroid:{centroid}"
        )

    def _build_index(self):
        if not self.stations:
            self._tree = None
            return
        coords_rad = np.radians([(s['lat'], s['lon']) for s in self.stations])
        self._tree = KDTree(coords_rad)

    def query_nearest(self, lat: float, lon: float, radius_miles: float = 50, k: int = 20) -> list:
        if self._tree is None:
            return []
        radius_rad = radius_miles / 3958.8
        point_rad = np.radians([lat, lon])
        idxs = self._tree.query_ball_point(point_rad, radius_rad)
        candidates = [self.stations[i] for i in idxs]
        candidates.sort(key=lambda s: s['price'])
        return candidates[:k]


@lru_cache(maxsize=1)
def get_station_index() -> FuelStationIndex:
    """Singleton: loaded once at startup, cached forever."""
    from django.conf import settings
    cache_path = str(settings.BASE_DIR / 'city_coords_cache.json')
    return FuelStationIndex(str(settings.FUEL_PRICES_CSV), city_cache_path=cache_path)
