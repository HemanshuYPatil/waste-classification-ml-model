import io
import os
from typing import Dict

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from tensorflow.keras.applications import efficientnet

from src.utils import load_config, parse_config

app = FastAPI(title="Waste Classification API")
app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")

MODEL = None
CFG = None
CLASS_NAMES = None


def _load_model() -> None:
    global MODEL, CFG, CLASS_NAMES
    CFG = parse_config(load_config("configs/config.yaml"))
    model_path = os.getenv("MODEL_PATH", os.path.join(CFG.paths.models_dir, "best_model.keras"))
    if not os.path.exists(model_path):
        raise RuntimeError(f"Model not found at {model_path}")
    MODEL = tf.keras.models.load_model(model_path)
    CLASS_NAMES = CFG.labels.final_classes


@app.on_event("startup")
def startup_event() -> None:
    _load_model()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))


def _prepare_image(image: Image.Image, image_size: int) -> np.ndarray:
    image = image.convert("RGB")
    image = image.resize((image_size, image_size))
    arr = np.asarray(image).astype("float32")
    arr = efficientnet.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, float | str]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an image.")

    content = await file.read()
    try:
        image = Image.open(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read image.") from exc

    input_tensor = _prepare_image(image, CFG.training.image_size)
    probs = MODEL.predict(input_tensor, verbose=0)[0]
    confidence = float(np.max(probs))
    pred_idx = int(np.argmax(probs))
    label = CLASS_NAMES[pred_idx]

    if confidence < CFG.training.confidence_threshold:
        return {"prediction": "Unknown", "confidence": confidence}

    return {"prediction": label, "confidence": confidence}
