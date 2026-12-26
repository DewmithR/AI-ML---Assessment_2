import argparse
import ctypes
import time
from collections import deque

import cv2
import numpy as np

WINDOW_NAME = "FER - q: quit, f: fullscreen"


def screen_size():
    """Primary monitor (width, height); fallback if unavailable."""
    try:
        return (ctypes.windll.user32.GetSystemMetrics(0),
                ctypes.windll.user32.GetSystemMetrics(1))
    except Exception:
        return (1280, 720)


def fit_window_size(frame_shape, screen_w, screen_h):
    """Initial window size that fits the screen while keeping the webcam aspect."""
    h, w = frame_shape[:2]
    max_w, max_h = int(screen_w * 0.9), int(screen_h * 0.85)
    scale = min(max_w / w, max_h / h)
    return max(1, int(w * scale)), max(1, int(h * scale))


def fit_frame(frame, width, height):
    """Letterbox the frame into (width, height) so it fills any window without distortion."""
    h, w = frame.shape[:2]
    if width <= 0 or height <= 0 or (w == width and h == height):
        return frame
    scale = min(width / w, height / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    canvas = np.zeros((height, width, 3), dtype=frame.dtype)
    x0, y0 = (width - nw) // 2, (height - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(
        frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas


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

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    win_size = None
    fullscreen = False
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

            display = draw_predictions(frame, predictions, fps)
            if win_size is None:
                win_size = fit_window_size(frame.shape, *screen_size())
                cv2.resizeWindow(WINDOW_NAME, *win_size)

            _, _, cw, ch = cv2.getWindowImageRect(WINDOW_NAME)
            cv2.imshow(WINDOW_NAME, fit_frame(
                display, cw if cw > 0 else win_size[0],
                ch if ch > 0 else win_size[1]))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                if not fullscreen:
                    cv2.resizeWindow(WINDOW_NAME, *win_size)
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
