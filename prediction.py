
import numpy as np
import tensorflow as tf
from keras.layers import Dense
from pathlib import Path

from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

CLASS_NAMES = [
    "Apple_Bad",
    "Apple_Good",
    "Apple_Mixed",
    "Banana_Bad",
    "Banana_Good",
    "Banana_Mixed",
    "Mango_Grade_A",
    "Mango_Grade_B",
    "Mango_Grade_C",
    "Orange_Bad",
    "Orange_Good",
    "Orange_Mixed"
]

MODEL_PATHS = {
    "EfficientNetB0": MODEL_DIR / "fruit_grading_model_compatible.keras",
    "MobileNetV2": MODEL_DIR / "mobilenetv2_fruit_grading_model_compatible.keras",
    "ResNet50": MODEL_DIR / "resnet50_fruit_grading_model_compatible.keras"
}

class CompatibleDense(Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)



def load_models():
    models = {}

    preprocess_functions = {
        "EfficientNetB0": efficientnet_preprocess,
        "MobileNetV2": mobilenet_preprocess,
        "ResNet50": resnet_preprocess
    }

    for name, path in MODEL_PATHS.items():
        print(f"Loading {name}...")

        models[name] = tf.keras.models.load_model(
            path,
            compile=False,
            safe_mode=False,
            custom_objects={
                "preprocess_input": preprocess_functions[name]
            }
        )

    return models

def predict_fruit(image_path, models):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    results = {}

    for model_name, model in models.items():
        predictions = model.predict(image_array, verbose=0)[0]

        class_index = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[class_index]
        confidence = float(predictions[class_index]) * 100

        if predicted_class.startswith("Mango_Grade_"):
            fruit = "Mango"
            quality = predicted_class.replace(
                "Mango_Grade_", "Grade "
            )
        else:
            fruit, quality = predicted_class.split("_", 1)

        results[model_name] = {
            "fruit": fruit,
            "quality": quality,
            "class_name": predicted_class,
            "confidence": round(confidence, 2)
        }

    return results