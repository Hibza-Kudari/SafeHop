import pandas as pd
import time


class GPSReader:

    def __init__(self, file_path):
        self.data = pd.read_csv(file_path)
        self.current_index = 0

    def get_next_location(self):

        if self.current_index >= len(self.data):
            return None

        row = self.data.iloc[self.current_index]

        self.current_index += 1

        return {
            "time": row["time"],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "speed": row["speed"]
        }