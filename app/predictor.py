import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "driver_behavior_final_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"


class DriverBehaviorPredictor:
    def __init__(self) -> None:
        self.model = load_model(MODEL_PATH)
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            self.class_names = json.load(f)

    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        image = image.convert("RGB")
        image = image.resize((224, 224))
        img_array = np.array(image, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        return img_array

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        processed = self.preprocess_image(image)
        predictions = self.model.predict(processed, verbose=0)[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = self.class_names[predicted_index]
        confidence = float(predictions[predicted_index])

        all_predictions = {
            self.class_names[i]: float(predictions[i])
            for i in range(len(self.class_names))
        }

        sorted_predictions = dict(
            sorted(all_predictions.items(), key=lambda item: item[1], reverse=True)
        )

        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 6),
            "all_predictions": sorted_predictions,
        }


predictor = DriverBehaviorPredictor()