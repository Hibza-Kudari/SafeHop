import json
import os


class EventLogger:

    def __init__(self):

        self.file_path = "output/gps_events.json"

        self.previous_state = {
            "danger_zone": False,
            "route_deviation": False,
            "unexpected_stop": False
        }

        if not os.path.exists(self.file_path):
            with open(self.file_path, "w") as file:
                json.dump([], file)

    # ----------------------------------------------------
    # Save a single event into gps_events.json
    # ----------------------------------------------------
    def log_event(self, location, event_name, gps_score):

        with open(self.file_path, "r") as file:
            events = json.load(file)

        event = {
            "timestamp": str(location["time"]),
            "event": event_name,
            "latitude": float(location["latitude"]),
            "longitude": float(location["longitude"]),
            "speed": int(location["speed"]),
            "gps_score": int(gps_score)
        }

        events.append(event)

        with open(self.file_path, "w") as file:
            json.dump(events, file, indent=4)

    # ----------------------------------------------------
    # Detect state changes and log only once
    # ----------------------------------------------------
    def check_events(
        self,
        location,
        deviation_result,
        stop_result,
        geofence_result,
        gps_score
    ):

        # Enter Danger Zone
        if (
            geofence_result["inside_geofence"]
            and not self.previous_state["danger_zone"]
        ):
            self.log_event(location, "Entered Danger Zone", gps_score)

        # Exit Danger Zone
        elif (
            not geofence_result["inside_geofence"]
            and self.previous_state["danger_zone"]
        ):
            self.log_event(location, "Exited Danger Zone", gps_score)

        # Route Deviation Started
        if (
            deviation_result["deviation"]
            and not self.previous_state["route_deviation"]
        ):
            self.log_event(location, "Route Deviation Started", gps_score)

        # Route Recovered
        elif (
            not deviation_result["deviation"]
            and self.previous_state["route_deviation"]
        ):
            self.log_event(location, "Returned to Planned Route", gps_score)

        # Unexpected Stop Started
        if (
            stop_result["unexpected_stop"]
            and not self.previous_state["unexpected_stop"]
        ):
            self.log_event(location, "Unexpected Stop Started", gps_score)

        # Taxi Moving Again
        elif (
            not stop_result["unexpected_stop"]
            and self.previous_state["unexpected_stop"]
        ):
            self.log_event(location, "Taxi Moving Again", gps_score)

        # Update previous state
        self.previous_state["danger_zone"] = geofence_result["inside_geofence"]
        self.previous_state["route_deviation"] = deviation_result["deviation"]
        self.previous_state["unexpected_stop"] = stop_result["unexpected_stop"]