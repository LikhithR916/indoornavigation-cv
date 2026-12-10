from __future__ import annotations
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=2)
def load_depth_model(model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"):
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError as exc:
        raise RuntimeError(
            "Depth estimation is optional. Install vision dependencies with pip install -r requirements-vision.txt."
        ) from exc
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
        return processor, model, device
    except Exception as exc:
        raise RuntimeError(f"Could not load depth model '{model_id}': {exc}") from exc


def estimate_relative_depth(image_rgb, model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"):
    """Return relative inverse-depth/proximity. Values are normalized, not metres."""
    import torch
    import torch.nn.functional as F

    processor, model, device = load_depth_model(model_id)
    inputs = processor(images=image_rgb, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        predicted = model(**inputs).predicted_depth
        predicted = F.interpolate(
            predicted.unsqueeze(1), size=image_rgb.shape[:2], mode="bicubic", align_corners=False
        )[0, 0]
        depth = predicted.cpu().numpy().astype(np.float32)
    low, high = np.percentile(depth, [2, 98])
    proximity = np.clip((depth - low) / max(float(high - low), 1e-6), 0, 1)
    return {"relative_depth": depth, "proximity": proximity, "model": model_id, "device": str(device)}
