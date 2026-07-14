from geopy.distance import geodesic


class DeviationDetector:

    def __init__(self, threshold=100):
        self.threshold = threshold

    def check_deviation(self, current_location, planned_route):

        current = (
            current_location["latitude"],
            current_location["longitude"]
        )

        minimum_distance = float("inf")

        for _, row in planned_route.iterrows():

            planned = (
                row["Latitude"],
                row["Longitude"]
            )

            distance = geodesic(current, planned).meters

            if distance < minimum_distance:
                minimum_distance = distance

        deviation = minimum_distance > self.threshold

        return {
            "deviation": deviation,
            "distance": round(minimum_distance, 2)
        }