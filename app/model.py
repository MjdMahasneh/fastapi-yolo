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