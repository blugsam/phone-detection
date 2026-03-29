import math
from typing import List, Tuple
from .app_types import PhoneData

class ViolationAnalyzer:
    def __init__(self, proximity_threshold: int = 100):
        self.proximity_threshold = proximity_threshold

    @staticmethod
    def _calc_distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def determine_status(self, 
                         phones: List[PhoneData], 
                         hand_points: List[Tuple[int, int]], 
                         ear_points: List[Tuple[int, int]]) -> str:
        if not phones:
            return "NORMAL"

        for phone in phones:
            px, py = phone.center
            
            for hx, hy in hand_points:
                if self._calc_distance((px, py), (hx, hy)) < self.proximity_threshold:
                    return "VIOLATION"
            
            for ex, ey in ear_points:
                if self._calc_distance((px, py), (ex, ey)) < self.proximity_threshold:
                    return "VIOLATION"
                    
        return "WARNING"