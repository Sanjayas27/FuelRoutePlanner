import logging
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

from .routing import plan_route
from .fuel_data import get_station_index

logger = logging.getLogger(__name__)


class RouteView(APIView):
    """
    POST /api/route/
    Body: { "start": "New York, NY", "end": "Los Angeles, CA" }

    Returns optimal driving route with cheapest fuel stops and total cost.
    """

    def post(self, request):
        start = request.data.get('start', '').strip()
        end = request.data.get('end', '').strip()

        if not start or not end:
            return Response(
                {'error': 'Both "start" and "end" fields are required.'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            result = plan_route(start, end)
            return Response(result, status=status.HTTP_200_OK)
        except ValueError as e:
            return Response({'error': str(e)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as e:
            logger.exception("Route planning failed")
            return Response(
                {'error': f'Route planning failed: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


class HealthView(APIView):
    """GET /api/health/ — quick liveness check + station count."""

    def get(self, request):
        index = get_station_index()
        return Response({
            'status': 'ok',
            'fuel_stations_loaded': len(index.stations),
        })
