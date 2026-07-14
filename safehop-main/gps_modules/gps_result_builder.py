import json


class GPSResultBuilder:

    def build_result(
        self,
        location,
        deviation_result,
        stop_result,
        geofence_result,
        gps_score
    ):

        result = {

    "module": "GPS",

    "timestamp": str(location["time"]),

    "current_location": {
        "latitude": float(location["latitude"]),
        "longitude": float(location["longitude"])
    },

    "speed": int(location["speed"]),

    "route_deviation": bool(deviation_result["deviation"]),

    "distance_from_route": float(deviation_result["distance"]),

    "unexpected_stop": bool(stop_result["unexpected_stop"]),

    "stop_duration": int(stop_result["stop_duration"]),

    "danger_zone": bool(geofence_result["inside_geofence"]),

    "distance_to_danger_zone": float(geofence_result["distance"]),

    "gps_alert_score": int(gps_score),

    "status": "ACTIVE"
}

        return result

    def save_result(self, result):

        with open("output/gps_result.json", "w") as file:
            json.dump(result, file, indent=4)