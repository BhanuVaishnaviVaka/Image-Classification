"""Fashion-MNIST demo. Train first using python train.py."""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
import gradio as gr
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
model_path = BASE / "models" / "fashion_cnn.keras"
if not model_path.exists():
    raise FileNotFoundError("Train the CNN first: python train.py")
model = tf.keras.models.load_model(model_path)
with (BASE / "models" / "class_names.json").open() as file:
    class_names = json.load(file)

def predict(image):
    if image is None:
        return {}
    image = ImageOps.grayscale(image)
    image = ImageOps.contain(image, (28, 28))
    canvas = Image.new("L", (28, 28), color=0)
    canvas.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))
    features = np.asarray(canvas, dtype=np.float32).reshape(1, 28, 28, 1) / 255.0
    probs = model.predict(features, verbose=0)[0]
    return {name: float(probs[i]) for i, name in enumerate(class_names)}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Fashion image"),
    outputs=gr.Label(num_top_classes=3, label="Predicted labels"),
    title="Fashion-MNIST CNN Image Classification",
    description=("Best with 28×28 grayscale garment images on black backgrounds. "
                 "Not designed for general smartphone photos; confidence is not calibrated.")
)
if __name__ == "__main__":
    demo.launch()
