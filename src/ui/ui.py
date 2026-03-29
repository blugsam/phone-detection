import cv2
from core.app_types import ProcessedFrameResult

class VideoUI:
    def __init__(self, window_name="phone detection"):
        self.window_name = window_name
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 800, 600)

    def render(self, result: ProcessedFrameResult):
        frame = result.frame.copy()

        # draw phone
        for phone in result.phones:
            x1, y1, x2, y2 = phone.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f"Phone {phone.confidence:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        # draw body parts
        for pt in result.keypoints:
            cv2.circle(frame, pt, 5, (0, 255, 255), -1)

        # draw status
        cv2.rectangle(frame, (10, 10), (450, 130), (0, 0, 0), -1)

        color = (0, 255, 0) # green
        if result.status == "WARNING":
            color = (0, 165, 255) # orange
        elif result.status == "VIOLATION":
            color = (0, 0, 255) # red

        cv2.putText(frame, f"STATUS: {result.status}", (20, 45), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
        
        cv2.putText(frame, f"Current Violation: {result.current_violation_time:.1f} s", (20, 85), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Total Violation: {result.total_violation_time:.1f} s", (20, 115), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow(self.window_name, frame)

    def process_events(self) -> bool:
        key = cv2.waitKey(1) & 0xFF
        # quit on 'q' or ESC
        if key == ord('q') or key == 27:
            return False
        return True

    def close(self):
        cv2.destroyAllWindows()