from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

@dataclass
class PhoneData:
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: Tuple[int, int]          # (cx, cy)
    confidence: float

@dataclass
class ProcessedFrameResult:
    frame: np.ndarray                 # frame
    status: str                       # "NORMAL", "WARNING", "VIOLATION"
    phones: List[PhoneData]           # phones array
    keypoints: List[Tuple[int, int]]  # bones
    current_violation_time: float     # violation duration
    total_violation_time: float       # overall violation duration