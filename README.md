# Simple FastAPI for YOLOv11 (Ultralytics)

This tutorial walks through building a **standard, self-contained,
production-ready AI inference API** using **YOLOv11 from Ultralytics**,
served via **FastAPI + Uvicorn**, packaged cleanly for deployment.

The API:

-   Accepts image input
-   Runs YOLOv11 inference
-   Returns structured JSON with bounding boxes
-   Is ready for Docker and production deployment

------------------------------------------------------------------------

# 1. Project Structure

    yolo-api/
    │
    ├── app/
    │   ├── main.py
    │   ├── model.py
    │   └── schemas.py
    │
    ├── requirements.txt
    ├── environment.yml
    ├── Dockerfile
    └── README.md

------------------------------------------------------------------------

# 2. Create Conda Environment

## 2.1 Install Miniconda (if needed)

Download from: https://docs.conda.io/en/latest/miniconda.html

------------------------------------------------------------------------

## 2.2 Create Environment

``` bash
conda create -n yolo_api python=3.10 -y
conda activate yolo_api
```

------------------------------------------------------------------------

# 3. Install Dependencies

## 3.1 requirements.txt

``` txt
ultralytics==8.3.0
fastapi
uvicorn[standard]
pydantic
python-multipart
opencv-python
numpy
torch
```

Install:

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

# 4. Download YOLOv11 Model

``` bash
yolo detect predict model=yolo11n.pt source='https://ultralytics.com/images/bus.jpg'
```

This downloads the model into:

    ~/.cache/ultralytics/

You can also manually load `yolo11n.pt`.

------------------------------------------------------------------------

# 5. Build the Inference Wrapper

## app/model.py

``` python
from ultralytics import YOLO
import numpy as np

class YOLOModel:

    def __init__(self, model_path: str = "yolo11n.pt"):
        self.model = YOLO(model_path)

    def predict(self, image: np.ndarray):
        results = self.model(image, verbose=False)[0]

        detections = []

        if results.boxes is not None:
            boxes = results.boxes

            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                name = self.model.names[cls]

                detections.append({
                    "bbox": {
                        "x1": xyxy[0],
                        "y1": xyxy[1],
                        "x2": xyxy[2],
                        "y2": xyxy[3],
                    },
                    "confidence": conf,
                    "class_id": cls,
                    "class_name": name
                })

        return detections
```

------------------------------------------------------------------------

# 6. Define API Schemas

## app/schemas.py

``` python
from pydantic import BaseModel
from typing import List

class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

class Detection(BaseModel):
    bbox: BBox
    confidence: float
    class_id: int
    class_name: str

class PredictionResponse(BaseModel):
    detections: List[Detection]
```

------------------------------------------------------------------------

# 7. Build FastAPI Server

## app/main.py

``` python
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
import cv2

from app.model import YOLOModel
from app.schemas import PredictionResponse

app = FastAPI(title="YOLOv11 Detection API")

model = YOLOModel("yolo11n.pt")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    detections = model.predict(image)

    return {"detections": detections}
```

------------------------------------------------------------------------

# 8. Run Locally

``` bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
What this means:

- app.main:app → folder app, file main.py, variable app

- --host 0.0.0.0 → allow external access

- --port 8000 → run on port 8000

Open in browser:

http://localhost:8000/docs

Swagger UI will load and let you test the API.


------------------------------------------------------------------------

# 9. Example Request

Using curl:

``` bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@image.jpg"
```

What this does:

- -X POST → send a POST request

- URL → endpoint /predict

- -H "accept: application/json" → expect JSON response

- -H "Content-Type: multipart/form-data" → sending a file

- -F "file=@image.jpg" → upload image.jpg as form field named file

- It returns JSON with detected bounding boxes.


Response:

``` json
{
  "detections": [
    {
      "bbox": { "x1": 123.4, "y1": 45.6, "x2": 300.1, "y2": 400.2 },
      "confidence": 0.91,
      "class_id": 0,
      "class_name": "person"
    }
  ]
}
```

------------------------------------------------------------------------

# 10. Production Hardening

## 10.1 Use Gunicorn with Uvicorn Workers

``` bash
pip install gunicorn
```

Run:

``` bash
gunicorn app.main:app \
  -k uvicorn.workers.UvicornWorker \
  --workers 2 \
  --bind 0.0.0.0:8000
```

------------------------------------------------------------------------

## 10.2 Add Logging

Inside `main.py`:

```python
import logging

# Configure global logging settings
# INFO level means:
#   - INFO messages and above (WARNING, ERROR, CRITICAL) will be shown
#   - DEBUG messages will NOT be shown
logging.basicConfig(level=logging.INFO)

# Create a logger specific to this file/module
# __name__ becomes the module name (for example: app.main)
logger = logging.getLogger(__name__)
```

What this does

- Enables structured logging in your API

- Allows you to log messages like:

```
logger.info("Model loaded successfully")
logger.error("Prediction failed")
```

Why this matters

- Useful for debugging

- Required in production

- Integrates with Docker logs, Kubernetes, cloud logging systems


Example Usage
```python
logger.info("Server started")
logger.info("Received prediction request")
logger.warning("Invalid file type uploaded")
logger.error("Model inference failed")
```


Logging Levels

- logger.debug() → detailed debugging info
- logger.info() → normal runtime events
- logger.warning() → something unexpected but not fatal
- logger.error() → serious problem
- logger.critical() → major failure


Example Inside Endpoint


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    logger.info(f"Received file: {file.filename}")

    if not file.content_type.startswith("image/"):
        logger.warning("Non-image file uploaded")
        raise HTTPException(status_code=400, detail="File must be an image")

    logger.info("Running inference")
```
    
Logs will appear in the terminal where the server is running.


------------------------------------------------------------------------

## 10.3 Add Timeouts and Limits

Use reverse proxy like:

-   Nginx
-   Traefik
-   AWS ALB

Limit:

-   Max upload size
-   Timeout
-   Rate limiting

------------------------------------------------------------------------

# 11. Docker Deployment

## Dockerfile

``` dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8000

CMD ["gunicorn", "app.main:app",
     "-k", "uvicorn.workers.UvicornWorker",
     "--workers", "2",
     "--bind", "0.0.0.0:8000"]
```

Build:

``` bash
docker build -t yolo-api .
```

Run:

``` bash
docker run -p 8000:8000 yolo-api
```

------------------------------------------------------------------------

# 12. Production Checklist

## Reliability

-   Health endpoint
-   Structured logging
-   Error handling
-   Model loaded at startup

## Security

-   Disable docs in production
-   Use HTTPS
-   Validate file types
-   Add authentication

## Performance

-   Warm up model on startup
-   Consider TorchScript or TensorRT for acceleration
-   Use GPU container if needed

## Scalability

-   Deploy behind load balancer
-   Horizontal scaling
-   Kubernetes ready

------------------------------------------------------------------------

# 13. Optional: GPU Deployment

Use CUDA base image:

``` dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04
```

Run with:

``` bash
docker run --gpus all -p 8000:8000 yolo-api
```

------------------------------------------------------------------------

# Final Result

You now have:

-   Clean Conda environment
-   Wrapped YOLOv11 inference
-   Proper API schema
-   Production-ready FastAPI app
-   Docker container
-   Scalable deployment design

If you want, next we can extend this to:

-   Batch inference endpoint
-   Async processing queue
-   S3 image ingestion
-   Kubernetes deployment YAML
-   CI/CD pipeline setup
