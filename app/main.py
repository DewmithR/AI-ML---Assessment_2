import argparse
import time
from collections import deque

import cv2


def format_confidence(confidence):
    confidence = float(confidence)
    if 0.0 <= confidence <= 1.0:
        confidence *= 100.0
    return f"{confidence:.0f}%"


def draw_predictions(frame, predictions, fps):
    # draw box + label
    for (x, y, w, h), label, confidence in predictions:
        text = f"{label} {format_confidence(confidence)}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        text_y = y - 10 if y >= 30 else y + 25
        cv2.putText(frame, text, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2,
                cv2.LINE_AA)
    return frame


def run_loop(model, camera_index=0):
    # lazy imports
    from app.face_detector import detect_faces
    from app.inference import predict, preprocess_face

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}. "
                           "Check the webcam / pass --camera N.")

    frame_times = deque(maxlen=30)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Stopped receiving frames from the camera.")
                break

            predictions = []
            for box in detect_faces(frame):
                tensor = preprocess_face(frame, box)
                if hasattr(tensor, "dim") and tensor.dim() == 3:
                    tensor = tensor.unsqueeze(0)
                label, confidence = predict(model, tensor)
                predictions.append((box, label, confidence))

            frame_times.append(time.time())
            if len(frame_times) >= 2:
                fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
            else:
                fps = 0.0

            cv2.imshow("FER - press q to quit", draw_predictions(frame, predictions, fps))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="checkpoints/final_model.pth",
        help="model weights to load (default: checkpoints/final_model.pth; "
             "use checkpoints/baseline_last.pth before Step 6)")
    parser.add_argument(
        "--camera", type=int, default=0,
        help="webcam index (default: 0)")
    args = parser.parse_args()

    from app.inference import load_model

    model = load_model(args.checkpoint)
    run_loop(model, camera_index=args.camera)


if __name__ == "__main__":
    main()
