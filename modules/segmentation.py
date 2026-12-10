from __future__ import annotations
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def load_segmentation_model(model_id: str = "nvidia/segformer-b0-finetuned-ade-512-512"):
    try:
        import torch
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
    except ImportError as exc:
        raise RuntimeError(
            "Segmentation is optional. Install vision dependencies with pip install -r requirements-vision.txt."
        ) from exc
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device).eval()  # type: ignore[arg-type]
        return processor, model, device
    except Exception as exc:
        raise RuntimeError(f"Could not load segmentation model '{model_id}': {exc}") from exc


def segment_image(image_rgb, model_id: str = "nvidia/segformer-b0-finetuned-ade-512-512"):
    import torch
    import torch.nn.functional as F

    processor, model, device = load_segmentation_model(model_id)
    inputs = processor(images=image_rgb, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        logits = model(**inputs).logits
        logits = F.interpolate(logits, size=image_rgb.shape[:2], mode="bilinear", align_corners=False)
        class_map = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    return {"class_map": class_map, "id2label": id2label, "model": model_id, "device": str(device)}


def walkable_class_ids(segmentation):
    terms = ("road", "sidewalk", "floor", "path", "pavement")
    return {
        class_id for class_id, name in segmentation["id2label"].items() if any(term in name.lower() for term in terms)
    }
