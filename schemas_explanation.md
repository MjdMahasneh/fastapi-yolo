## What is a Schema?

A **schema** defines:
- What fields exist  
- Their types  
- The exact API response structure  

Used by FastAPI to:
- Validate data  
- Enforce types  
- Auto-generate API docs  


## What is Pydantic?

**Pydantic** is a Python library used by FastAPI to define schemas.

It:
- Validates types
- Parses data
- Ensures structured responses

Install:

```bash
pip install pydantic
```

## Example Schema

```python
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


Use in FastAPI:

```python
@app.post("/predict", response_model=PredictionResponse)
async def predict():
    return {
        "detections": [
            {
                "bbox": {"x1": 1, "y1": 2, "x2": 3, "y2": 4},
                "confidence": 0.9,
                "class_id": 0,
                "class_name": "person"
            }
        ]
    }
```
