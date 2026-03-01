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