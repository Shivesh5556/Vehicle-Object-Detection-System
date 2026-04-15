import numpy as np

class SensorFusion:
    """
    Simulates a secondary sensor (e.g., LIDAR/radar).
    In a real system, replace simulate_sensor_detections()
    with actual sensor data parsing.
    """

    def __init__(self, noise_std=15, detection_prob=0.85):
        self.noise_std = noise_std          # position noise in pixels
        self.detection_prob = detection_prob

    def simulate_sensor_detections(self, camera_dets):
        """
        Given camera detections, simulate noisy sensor returns.
        Returns list of (cx, cy) sensor blobs.
        """
        sensor_hits = []
        for (x1, y1, x2, y2, *_) in camera_dets:
            if np.random.rand() < self.detection_prob:
                cx = (x1 + x2) / 2 + np.random.normal(0, self.noise_std)
                cy = (y1 + y2) / 2 + np.random.normal(0, self.noise_std)
                sensor_hits.append((cx, cy))
        return sensor_hits

    def fuse(self, camera_dets, sensor_hits, radius=60):
        """
        Each camera detection is marked as 'sensor-confirmed' if a
        sensor hit falls within `radius` pixels of its centre.
        Returns augmented detections with a 'confirmed' flag.
        """
        fused = []
        for det in camera_dets:
            x1, y1, x2, y2 = det[:4]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            confirmed = any(
                np.hypot(cx - sx, cy - sy) < radius
                for sx, sy in sensor_hits
            )
            fused.append((*det, confirmed))
        return fused