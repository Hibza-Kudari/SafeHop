from geopy.distance import geodesic


class GeofenceDetector:

    def __init__(self):

        # Demo Danger Zone
        self.center = (
            12.974300,
            77.597300
        )

        self.radius = 200  # meters

    def check_geofence(self, current_location):

        current = (
            current_location["latitude"],
            current_location["longitude"]
        )

        distance = geodesic(
            current,
            self.center
        ).meters

        inside = distance <= self.radius

        return {
            "inside_geofence": inside,
            "distance": round(distance, 2)
        }