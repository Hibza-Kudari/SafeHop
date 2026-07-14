import folium


class MapVisualizer:

    def create_map(self,
                   current_location,
                   planned_route,
                   actual_route):

        taxi_map = folium.Map(
            location=current_location,
            zoom_start=15
        )

        # Planned Route (Blue)
        folium.PolyLine(
            planned_route,
            color="blue",
            weight=5,
            tooltip="Planned Route"
        ).add_to(taxi_map)

        # Actual Route (Red)
        folium.PolyLine(
            actual_route,
            color="red",
            weight=5,
            tooltip="Actual Route"
        ).add_to(taxi_map)

        # Taxi Marker
        folium.Marker(
            current_location,
            popup="Current Taxi Location",
            icon=folium.Icon(color="green", icon="car", prefix="fa")
        ).add_to(taxi_map)

        taxi_map.save("output/taxi_map.html")