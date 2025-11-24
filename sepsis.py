from flask import Flask, render_template, request, jsonify, redirect, url_for
import numpy as np
import pandas as pd
import tensorflow as tf
import os

MODEL_PATH = "sepsis_gru_model.h5"

app = Flask(__name__)

# ---------------------------
#   LOAD MODEL
# ---------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)
input_shape = model.input_shape
print("✅ Loaded model with input shape:", input_shape)


# ---------------------------
#   HELPER FUNCTIONS
# ---------------------------

def clean_input(arr):
    """Detect and replace NaN or Inf values."""
    nan_count = np.isnan(arr).sum()
    inf_count = np.isinf(arr).sum()

    if nan_count > 0 or inf_count > 0:
        print(f"⚠️ Found {nan_count} NaN and {inf_count} Inf values. Replacing with 0.")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    return arr, nan_count, inf_count


def prepare_input_from_list(values):
    """Convert manual comma-separated values into model input array."""
    arr = np.array(values, dtype=float)

    if len(input_shape) == 3:
        _, timesteps, features = input_shape
        if arr.size == features:
            arr = arr.reshape((1, 1, features))
            if timesteps and timesteps != 1:
                pad = np.zeros((1, timesteps - 1, features))
                arr = np.concatenate([arr, pad], axis=1)[:, :timesteps, :]
        elif arr.size == timesteps * features:
            arr = arr.reshape((1, timesteps, features))
        else:
            raise ValueError(f"Expected {features} features or {timesteps * features} total values, got {arr.size}")
    elif len(input_shape) == 2:
        _, features = input_shape
        if arr.size != features:
            raise ValueError(f"Expected {features} features, got {arr.size}")
        arr = arr.reshape((1, features))
    else:
        arr = arr.reshape((1, -1))

    arr, nan_count, inf_count = clean_input(arr)
    return arr, nan_count, inf_count


# ---------------------------
#   OPTION 3  — SMART CSV HANDLING
# ---------------------------
def prepare_input_from_csv(df):
    """Compress or pad CSV data to fit model input (12×41)."""
    arr = df.values.astype(float)
    _, timesteps, features = input_shape
    rows = arr.shape[0]

    if rows > timesteps:
        # Average rows into 12 time steps
        step = rows // timesteps
        arr = np.array([arr[i * step:(i + 1) * step].mean(axis=0) for i in range(timesteps)])
        print(f"📉 Compressed {rows} rows into {timesteps} averaged steps.")
    elif rows < timesteps:
        # Pad with zeros if fewer
        pad = np.zeros((timesteps - rows, features))
        arr = np.vstack((pad, arr))
        print(f"📈 Padded {rows} rows to {timesteps} timesteps.")

    arr = arr.reshape((1, timesteps, features))
    arr, nan_count, inf_count = clean_input(arr)
    return arr, nan_count, inf_count


# ---------------------------
#   ROUTES
# ---------------------------

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict-ui")
def predict_ui():
    shape_readable = {"model_input_shape": input_shape}
    features = None
    if len(input_shape) == 3:
        _, timesteps, n_features = input_shape
        features = {"timesteps": timesteps, "features": n_features}
    elif len(input_shape) == 2:
        _, n_features = input_shape
        features = {"timesteps": None, "features": n_features}
    return render_template("index.html", shape=shape_readable, features=features)


@app.route("/predict", methods=["POST"])
def predict():
    """Main prediction logic"""
    mode = request.form.get("mode", "csv")
    try:
        nan_count, inf_count = 0, 0

        if mode == "single":
            raw_values = request.form.get("values", "").strip()
            if not raw_values:
                return redirect(url_for("predict_ui"))
            parts = [float(x) for x in raw_values.split(",") if x.strip() != ""]
            x, nan_count, inf_count = prepare_input_from_list(parts)
        else:
            if "csvfile" not in request.files:
                return "No file uploaded", 400
            f = request.files["csvfile"]
            df = pd.read_csv(f)
            print("📄 CSV shape:", df.shape)
            x, nan_count, inf_count = prepare_input_from_csv(df)

        print("✅ Input shape to model:", x.shape)
        preds = model.predict(x)
        print("✅ Raw output:", preds)

        if np.isnan(preds).any():
            print("⚠️ Model returned NaN values!")

        prob = float(preds.ravel()[0])
        label = int(prob >= 0.5)

        result = {
            "prob": prob,
            "label": label,
            "nan_count": int(nan_count),
            "inf_count": int(inf_count)
        }

        print("✅ Prediction successful:", result)
        return render_template("result.html", result=result)

    except Exception as e:
        print("❌ Error during prediction:", e)
        return f"Error preparing/predicting: {str(e)}", 400


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API endpoint for JSON input"""
    body = request.get_json(force=True)
    if body is None:
        return jsonify({"error": "JSON required"}), 400
    try:
        nan_count, inf_count = 0, 0

        if "csv" in body:
            df = pd.read_json(body["csv"], orient="split")
            x, nan_count, inf_count = prepare_input_from_csv(df)
        elif "values" in body:
            values = body["values"]
            x, nan_count, inf_count = prepare_input_from_list(values)
        else:
            return jsonify({"error": "Provide 'values' list or 'csv' data"}), 400

        preds = model.predict(x)
        prob = float(preds.ravel()[0])
        label = int(prob >= 0.5)

        return jsonify({
            "prob": prob,
            "label": label,
            "nan_count": int(nan_count),
            "inf_count": int(inf_count)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ---------------------------
#   MAIN
# ---------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
