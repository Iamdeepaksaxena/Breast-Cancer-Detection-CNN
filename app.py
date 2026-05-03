from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import base64
import io

app = Flask(__name__)

model = load_model('models/cnn_model.keras')
class_labels = ['Benign', 'Malignant']


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']

    # Read image
    img = Image.open(file).convert('RGB')
    img = img.resize((224, 224))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prob = model.predict(img_array)[0][0]
    pred_class = 1 if prob >= 0.5 else 0

    # 🔥 Convert image to base64 (for preview without saving)
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()

    return render_template(
        'result.html',
        prediction=class_labels[pred_class],
        probability=round(prob, 4),
        img_data=img_str
    )


if __name__ == "__main__":
    app.run(debug=True)