from django.apps import AppConfig

class ApiConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'api'

    def ready(self):
        # Warm up the fuel station index at startup (not on each request)
        from .fuel_data import get_station_index
        get_station_index()
