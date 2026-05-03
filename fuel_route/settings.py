import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = 'django-insecure-fuel-route-assessment-key-change-in-prod'
DEBUG = True
ALLOWED_HOSTS = ['*']

INSTALLED_APPS = [
    'django.contrib.contenttypes',
    'django.contrib.staticfiles',
    'django.contrib.auth',
    'rest_framework',
    'api',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.middleware.common.CommonMiddleware',
]

ROOT_URLCONF = 'fuel_route.urls'
WSGI_APPLICATION = 'fuel_route.wsgi.application'
DATABASES = {}
LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_TZ = True
STATIC_URL = '/static/'

REST_FRAMEWORK = {
    'DEFAULT_RENDERER_CLASSES': ['rest_framework.renderers.JSONRenderer'],
}

FUEL_PRICES_CSV = BASE_DIR / 'fuel_prices.csv'

# OpenRouteService free API key
ORS_API_KEY = os.environ.get('ORS_API_KEY', '5b3ce3597851110001cf62481a5c42e594be43aba11ffddf3dd25a25')

VEHICLE_MAX_RANGE_MILES = 500
VEHICLE_MPG = 10
REFUEL_BUFFER_MILES = 50
