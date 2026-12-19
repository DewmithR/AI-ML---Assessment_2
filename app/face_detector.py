
import cv2


# Load the Haar Cascade face detector
FACE_CASCADE_PATH = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)


def detect_faces(frame):
    """
    Detect faces in a video frame.

    Args:
        frame: Input frame from webcam.

    Returns:
        List of face bounding boxes (x, y, w, h).
        Returns an empty list if no faces are detected.
    """

    if frame is None or frame.size == 0:
        return []

    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar Cascade classifier.")

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect all faces in the frame
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # Return bounding boxes as a list of tuples
    return [
        (int(x), int(y), int(w), int(h))
        for (x, y, w, h) in faces
    ]
