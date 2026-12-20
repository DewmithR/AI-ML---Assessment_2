"""Face preprocessing and model inference for the real-time FER app.

Uses the same eval transform as validation/test so webcam input matches training evaluation.
"""

import cv2
import torch
from PIL import Image

from src.config import CLASS_NAMES, DEVICE
from src.data import get_eval_transform
from src.models import FERCNN

# Reuse one transform instance for every frame.
_EVAL_TRANSFORM = get_eval_transform()


def load_model(path, **model_kwargs):
    """Load a trained FERCNN checkpoint and return it in eval mode.

    Supports a plain state_dict or a checkpoint dict with 'model_state_dict'
    and optional 'model_config'. Pass model_kwargs for non-default architecture.
    """
    checkpoint = torch.load(path, map_location=DEVICE)

    model_config = {}
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        model_config = checkpoint.get("model_config") or {}
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        model_config = checkpoint.get("model_config") or {}
    else:
        state_dict = checkpoint

    if not isinstance(model_config, dict):
        model_config = {}

    model = FERCNN(**{**model_config, **model_kwargs}).to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_face(frame, box, margin=0.0):
    """Crop a detected face (x, y, w, h) from a BGR frame and return a (1, 1, 48, 48) tensor."""
    x, y, w, h = box
    pad_x, pad_y = int(w * margin), int(h * margin)

    # Clip to frame bounds.
    x1 = max(x - pad_x, 0)
    y1 = max(y - pad_y, 0)
    x2 = min(x + w + pad_x, frame.shape[1])
    y2 = min(y + h + pad_y, frame.shape[0])

    face = frame[y1:y2, x1:x2]
    if face.size == 0:
        raise ValueError(f"Empty face crop for box {box}")

    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    tensor = _EVAL_TRANSFORM(Image.fromarray(gray))
    return tensor.unsqueeze(0).to(DEVICE)


@torch.no_grad()
def predict(model, tensor):
    """Return (label, confidence) for one preprocessed face tensor."""
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)

    probs = torch.softmax(model(tensor.to(DEVICE)), dim=1)[0]
    conf, idx = torch.max(probs, dim=0)
    return CLASS_NAMES[idx.item()], float(conf.item())


if __name__ == "__main__":
    # Quick self-test (no webcam): python -m app.inference <checkpoint.pth> <image.jpg>
    import sys

    if len(sys.argv) != 3:
        sys.exit("Usage: python -m app.inference <checkpoint.pth> <image.jpg>")

    img = cv2.imread(sys.argv[2])
    if img is None:
        sys.exit(f"Could not read image: {sys.argv[2]}")

    h, w = img.shape[:2]
    net = load_model(sys.argv[1])
    x = preprocess_face(img, (0, 0, w, h))
    print("Input tensor:", tuple(x.shape))
    print("Prediction:", predict(net, x))
