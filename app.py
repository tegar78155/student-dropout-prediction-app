from flask import Flask, render_template, request
import numpy as np
import pickle
from tensorflow.keras.models import load_model

app = Flask(__name__)

# =============================
# LOAD MODEL & FILE
# =============================
model = load_model("model_dropout.h5")
scaler = pickle.load(open("scaler.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))
samples = pickle.load(open("samples.pkl", "rb"))
feature_names = pickle.load(open("feature_names.pkl", "rb"))

# =============================
# HOME
# =============================
@app.route("/")
def home():
    return render_template("index.html", samples=samples)


# =============================
# PREDICT
# =============================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        pilihan = request.form["sample"]

        # ambil data sample
        sample_data = samples[pilihan]

        # urutkan sesuai feature model
        values = [sample_data[col] for col in feature_names]

        data = np.array(values).reshape(1, -1)

        # scaling
        data_scaled = scaler.transform(data)

        # prediksi
        prediction = model.predict(data_scaled)[0]

        result_index = np.argmax(prediction)
        result_label = label_encoder.inverse_transform([result_index])[0]

        confidence = round(float(np.max(prediction)) * 100, 2)

        # probability tiap kelas
        probabilities = []
        for label, prob in zip(label_encoder.classes_, prediction):
            probabilities.append({
                "label": label,
                "value": round(float(prob) * 100, 2)
            })

        # ambil sebagian data buat tampil
        preview_data = list(sample_data.items())[:12]

        return render_template(
            "index.html",
            samples=samples,
            pilihan=pilihan,
            prediction_text=result_label,
            confidence=confidence,
            probabilities=probabilities,
            preview_data=preview_data
        )

    except Exception as e:
        return render_template(
            "index.html",
            samples=samples,
            error=str(e)
        )


# =============================
# RUN APP
# =============================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)