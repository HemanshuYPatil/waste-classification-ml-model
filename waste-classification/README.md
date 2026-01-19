# Waste Classification System

Production-ready waste classification pipeline using EfficientNetB0 (ImageNet pretrained) with training, evaluation, and a FastAPI inference service.

## Features
- End-to-end pipeline: preprocessing, training, evaluation, and API serving
- Class mapping to: Dry, Wet, Recyclable, Hazardous
- Robust augmentation for real-world conditions (blur/clutter/lighting)
- Class balancing via class weights
- Confidence thresholding (Unknown if confidence < 0.6)
- Optional TFLite export for edge deployment

## Dataset
Primary dataset: Garbage Classification Dataset (Kaggle, 12 classes)
https://www.kaggle.com/datasets/mostafaabla/garbage-classification

Expected directory structure (default in `configs/config.yaml`):
C:/Users/heman/Downloads/archive/garbage_classification/
  battery/
  biological/
  brown-glass/
  cardboard/
  clothes/
  green-glass/
  metal/
  paper/
  plastic/
  shoes/
  trash/
  white-glass/

## Class Mapping
Final output classes: Dry, Wet, Recyclable, Hazardous

Mapping is defined in `configs/config.yaml`. Current defaults:
- paper, cardboard -> Recyclable
- plastic, metal, brown-glass, green-glass, white-glass -> Recyclable
- biological -> Wet
- battery -> Hazardous
- trash, clothes, shoes -> Dry

You can adjust this mapping per local policies (e.g., map paper/cardboard to Dry).

## Setup
Install dependencies from `requirements.txt` in your environment (no install command included here per request).

## Preprocessing
Generate CSV splits and a dataset report:

```bash
python scripts/preprocess.py --config configs/config.yaml
```

Outputs:
- `outputs/splits/train.csv`
- `outputs/splits/val.csv`
- `outputs/splits/test.csv`
- `outputs/reports/dataset_report.json`

## Training
Train EfficientNetB0 with transfer learning and fine-tuning:

```bash
python scripts/train.py --config configs/config.yaml
```

Artifacts:
- `models/best_model.keras`
- `models/final_model.keras`
- `outputs/logs/training_log.csv`
- `outputs/logs/history.json`

## Evaluation
Evaluate on the test set and generate metrics and plots:

```bash
python scripts/evaluate.py --config configs/config.yaml --model models/best_model.keras
```

Reports:
- `outputs/reports/metrics.json`
- `outputs/reports/confusion_matrix.png`
- `outputs/reports/confidence_hist.png`

## API (FastAPI)
Start the API server:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open the web tester at:
- http://localhost:8000/

POST `/predict` with an image file (JPEG/PNG). Response:

```json
{
  "prediction": "Recyclable",
  "confidence": 0.92
}
```

If confidence < 0.6, returns:

```json
{
  "prediction": "Unknown",
  "confidence": 0.52
}
```

Optional environment variable:
- `MODEL_PATH` to override the default model path.

## TFLite Export (Optional)
Convert a trained model to TFLite:

```bash
python scripts/export_tflite.py --model models/best_model.keras --output models/waste_classifier.tflite
```

## Production Notes
- Inference speed depends on hardware; EfficientNetB0 is usually <500ms on modern CPU/GPU.
- Use the confidence threshold for uncertain predictions.
- Retraining is supported by updating the dataset directory and rerunning preprocessing/training.
- For mobile deployment, consider a MobileNetV2 variant (not included here).

## Project Layout
- `configs/config.yaml`: configuration and class mapping
- `scripts/preprocess.py`: create splits + dataset report
- `scripts/train.py`: transfer learning + fine-tuning
- `scripts/evaluate.py`: metrics + confusion matrix
- `scripts/export_tflite.py`: optional TFLite export
- `api/main.py`: FastAPI inference service
