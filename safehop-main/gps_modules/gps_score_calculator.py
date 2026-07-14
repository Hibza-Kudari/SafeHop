class GPSScoreCalculator:

    def calculate_score(
        self,
        deviation_result,
        stop_result,
        geofence_result
    ):

        score = 0

        if deviation_result["deviation"]:
            score += 40

        if stop_result["unexpected_stop"]:
            score += 20

        if geofence_result["inside_geofence"]:
            score += 30

        return score