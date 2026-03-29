import cv2
from core.engine import DetectionEngine
from ui.ui import VideoUI

def main():
    print("init")

    engine = DetectionEngine()
    
    ui = VideoUI()

    cap = cv2.VideoCapture(0)
    frame_counter = 0

    print("Press 'q' or ESC to exit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("End of the frame.")
            break

        frame_counter += 1
        skip_logic = (frame_counter % 3 != 0)

        result = engine.process_frame(frame, skip_logic=skip_logic)

        ui.render(result)

        if not ui.process_events():
            break

    cap.release()
    ui.close()
    print(f"Overall violation duration: {engine.total_violation_time:.1f} seconds.")

if __name__ == "__main__":
    main()