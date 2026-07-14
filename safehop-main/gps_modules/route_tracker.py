import pandas as pd


class RouteTracker:

    def __init__(self, route_file):
        self.route = pd.read_csv(route_file)

    def get_route(self):
        return self.route

    def get_route_coordinates(self):

        coordinates = []

        for _, row in self.route.iterrows():

            coordinates.append(
                (
                    row["Latitude"],
                    row["Longitude"]
                )
            )

        return coordinates