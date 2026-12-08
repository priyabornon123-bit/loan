from flask import Flask, request, jsonify
import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

app = Flask(__name__)

# Custom classes/functions required to unpickle svmprepropick.pkl
class ModifiedLabelEncoder(LabelEncoder):
    def fit_transform(self, y, *args, **kwargs):
        return super().fit_transform(y).reshape(-1, 1)

    def transform(self, y, *args, **kwargs):
        return super().transform(y).reshape(-1, 1)

def divide_by_12(x):
    return x / 12

def same(x):
    return x

# Load preprocessor and trained SVM model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "..", "svmprepropick.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "..", "svc_model.pkl")

preprocessor = None
model = None

def load_artifacts():
    global preprocessor, model
    if preprocessor is None and os.path.exists(PREPROCESSOR_PATH):
        with open(PREPROCESSOR_PATH, "rb") as f:
            preprocessor = pickle.load(f)
    if model is None and os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        load_artifacts()
        if preprocessor is None or model is None:
            return jsonify({
                "error": "Model files (svmprepropick.pkl or svc_model.pkl) not found in project root."
            }), 500

        data = request.get_json()

        # Build DataFrame matching the training columns
        # Note: Your ColumnTransformer includes 'Loan_Status (Approved)', so we pass a dummy 'Y'
        input_df = pd.DataFrame([{
            "Gender": data.get("Gender", "Male"),
            "Married": data.get("Married", "Yes"),
            "Dependents": str(data.get("Dependents", "0")),
            "Education": data.get("Education", "Graduate"),
            "Self_Employed": data.get("Self_Employed", "No"),
            "ApplicantIncome": float(data.get("ApplicantIncome", 0)),
            "CoapplicantIncome": float(data.get("CoapplicantIncome", 0)),
            "LoanAmount": float(data.get("LoanAmount", 128)),
            "Loan_Amount_Term": float(data.get("Loan_Amount_Term", 360)),
            "Credit_History": float(data.get("Credit_History", 1.0)),
            "Property_Area": data.get("Property_Area", "Urban"),
            "Loan_Status (Approved)": "Y"
        }])

        # Transform features and drop the dummy target column (last column)
        processed = preprocessor.transform(input_df)
        features = processed[:, :-1]

        prediction = model.predict(features)[0]
        result = "Approved" if int(prediction) == 1 else "Rejected"

        return jsonify({
            "prediction": int(prediction),
            "status": result
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})
