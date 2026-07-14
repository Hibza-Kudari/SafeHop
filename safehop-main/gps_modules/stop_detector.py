class StopDetector:

    def __init__(self, stop_threshold=10):
        """
        stop_threshold = seconds
        """
        self.stop_threshold = stop_threshold
        self.stop_duration = 0

    def check_stop(self, speed, interval=2):

        if speed == 0:
            self.stop_duration += interval
        else:
            self.stop_duration = 0

        unexpected_stop = self.stop_duration >= self.stop_threshold

        return {
            "unexpected_stop": unexpected_stop,
            "stop_duration": self.stop_duration
        }