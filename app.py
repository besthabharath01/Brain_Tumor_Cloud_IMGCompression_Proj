from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import os
from PIL import Image
from compression_utils import compress_image

# -------------------------
# Initialize Flask App
# -------------------------

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------------------------
# Load Trained Model
# -------------------------

model = tf.keras.models.load_model("models/custom_cnn_model")

# -------------------------
# Prediction Function
# -------------------------

def predict_image(img_path):

    img = Image.open(img_path).resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    if prediction[0][0] > 0.5:
        return "Tumor Detected"
    else:
        return "No Tumor Detected"

# -------------------------
# Routes
# -------------------------

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    reduction = None
    original_size = None
    compressed_size = None

    if request.method == "POST":

        file = request.files["mri"]

        # Save original image
        original_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(original_path)

        # Compress image
        compressed_path = os.path.join(
            UPLOAD_FOLDER, "compressed_" + file.filename
        )

        original_size, compressed_size, reduction = compress_image(
            original_path, compressed_path
        )

        # Predict using compressed image
        prediction = predict_image(compressed_path)

    return render_template(
        "index.html",
        prediction=prediction,
        reduction=reduction,
        original_size=original_size,
        compressed_size=compressed_size
    )

# -------------------------

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)