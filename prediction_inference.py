import numpy as np
from tensorflow.keras.models import load_model
from typing import Tuple

def make_prediction(model_path: str, image_data: np.ndarray) -> Tuple[float, str]:
    """Make a prediction using a trained model"""
    model = load_model(model_path)
    prediction = model.predict(image_data)
    class_index = np.argmax(prediction)
    return prediction[0][class_index], 'class_' + str(class_index)