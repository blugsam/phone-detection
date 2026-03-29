import time
import cv2
import numpy as np
from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .app_types import PhoneData, ProcessedFrameResult
from .config import DetectionOptions
from .analyzer import ViolationAnalyzer

class DetectionEngine:
    def __init__(self, options: DetectionOptions = None):
        self.options = options or DetectionOptions()
        self.yolo = YOLO(self.options.yolo_model_path)
        
        base_options = mp_python.BaseOptions(model_asset_path=self.options.pose_model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO
        )
        self.pose_estimator = vision.PoseLandmarker.create_from_options(options)
        
        self.analyzer = ViolationAnalyzer(proximity_threshold=self.options.proximity_threshold)
        
        self.current_status = "NORMAL"
        self.total_violation_time = 0.0
        self.violation_start_time = None
        self.last_frame_time = time.time()
        self.last_ts = 0

        # caching
        self.last_violation_seen = 0.0 
        self.patience_seconds = self.options.patience_seconds

    def process_frame(self, frame: np.ndarray, skip_logic: bool = False) -> ProcessedFrameResult:
        h, w, _ = frame.shape
        
        if not skip_logic:
            phones = self._detect_phones(frame)
            hand_pts, ear_pts, visual_pts = self._detect_body_landmarks(frame, w, h)
            
            raw_status = self.analyzer.determine_status(phones, hand_pts, ear_pts)
            current_time = time.time()
            
            if raw_status == "VIOLATION":
                self.last_violation_seen = current_time
                new_status = "VIOLATION"
            else:
                if (current_time - self.last_violation_seen) < self.patience_seconds:
                    new_status = "VIOLATION"
                else:
                    new_status = raw_status
            
            self._last_phones = phones
            self._last_visual_pts = visual_pts
        else:
            new_status = self.current_status
            phones = getattr(self, '_last_phones',[])
            visual_pts = getattr(self, '_last_visual_pts',[])

        self._update_stats(new_status)

        return ProcessedFrameResult(
            frame=frame,
            status=self.current_status,
            phones=phones,
            keypoints=visual_pts,
            current_violation_time=self._get_current_dur(),
            total_violation_time=self.total_violation_time
        )

    def _detect_phones(self, frame):
            res = self.yolo.predict(
                frame, 
                classes=self.options.yolo_classes, 
                verbose=False, 
                conf=self.options.yolo_confidence
            )[0]
            
            phones =[]
            for b in res.boxes:
                box = tuple(map(int, b.xyxy[0].tolist()))
                
                cx = int((box[0] + box[2]) / 2)
                cy = int((box[1] + box[3]) / 2)
                conf = float(b.conf[0])
                
                phones.append(PhoneData(bbox=box, center=(cx, cy), confidence=conf))
                
            return phones

    def _detect_body_landmarks(self, frame, w, h):
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.last_ts += 33 # 30fps
            res = self.pose_estimator.detect_for_video(mp_img, self.last_ts)
            
            h_pts, e_pts, v_pts = [], [],[]
            if res.pose_landmarks:
                # MediaPipe indices:
                # 7, 8 - ears
                # 15, 16 - wrists
                # 17, 18 - pinky
                # 19, 20 - index finger
                # 21, 22 - big finger
                points_to_check =[7, 8, 15, 16, 17, 18, 19, 20, 21, 22]
                
                for i in points_to_check:
                    lm = res.pose_landmarks[0][i]
                    if lm.visibility > self.options.pose_visibility_threshold:
                        pt = (int(lm.x * w), int(lm.y * h))
                        v_pts.append(pt)
                        if i < 10: 
                            e_pts.append(pt)
                        else: 
                            h_pts.append(pt)
                            
            return h_pts, e_pts, v_pts

    def _update_stats(self, new_status):
        now = time.time()
        dt = now - self.last_frame_time
        self.last_frame_time = now

        if new_status == "VIOLATION":
            if self.current_status != "VIOLATION":
                self.violation_start_time = now
            self.total_violation_time += dt
        else:
            self.violation_start_time = None
        
        self.current_status = new_status

    def _get_current_dur(self):
        return time.time() - self.violation_start_time if self.violation_start_time else 0