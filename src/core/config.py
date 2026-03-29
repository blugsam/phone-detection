from dataclasses import dataclass, field
from typing import List

@dataclass
class DetectionOptions:
    # vendor models path
    yolo_model_path: str = 'vendor/yolov8s.pt'
    pose_model_path: str = 'vendor/pose_landmarker_full.task'
    
    # YOLO settings
    yolo_confidence: float = 0.45 # confidence threshold for phone detection
    yolo_classes: List[int] = field(default_factory=lambda: [67])  # 67 - cell phone in 'COCO'
    
    # MediaPipe settings
    pose_visibility_threshold: float = 0.5 # The distance in pixels at which the phone is considered 'in hand' or 'at the ear'
    
    # appsettings
    proximity_threshold: int = 120 # The distance in pixels at which the phone is considered 'in hand' or 'at the ear'
    patience_seconds: float = 1.0 # Memory time (hysteresis), how many seconds we hold the violation status if the phone is lost due to the angle