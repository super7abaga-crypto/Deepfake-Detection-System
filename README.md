# DeepFake

An AI-powered multimedia authenticity detection system: a FastAPI backend, a
Pillow-based preprocessing pipeline, and a PyTorch image classifier trained on
FaceForensics++ frames.

## Layout

```
backend/      FastAPI app, routes and services
ml_models/    dataset splitting, torch datasets, model definitions, training scripts
```

## Running the API

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

`POST /upload-image` accepts jpg, jpeg, png and webp, validates the file, saves
it under `uploads/`, and returns the 224x224 RGB tensor-ready image dimensions.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite is offline: no pretrained weights are downloaded and no training data
is needed. Fixtures build throw-away images and clips with Pillow and OpenCV.

| File | Covers |
|---|---|
| `tests/test_image_service.py` | validation, 224x224 letterboxing, tensor conversion |
| `tests/test_video_service.py` | interval frame extraction, FaceForensics++ layout |
| `tests/test_split_dataset.py` | the 3/1/1 pair split and its reproducibility |
| `tests/test_dataset.py` | torch datasets, labels, augmentation, dataloaders |
| `tests/test_models.py` | the CNN and the frozen ResNet18 transfer model |
| `tests/test_api.py` | health endpoints and the upload route |
