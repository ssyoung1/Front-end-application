from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__)
CORS(app)

MODEL_FILENAME = "salary_model.joblib"
MODEL_PATH = os.path.join(os.path.dirname(__file__), MODEL_FILENAME)

model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"Could not load model from {MODEL_PATH}: {e}")
        model = None
else:
    print(f"Model file {MODEL_FILENAME} not found. Using dummy model instead.")


EDUCATION_MAP = {
    "High School": 0,
    "Associate's Degree": 1,
    "Bachelor's Degree": 2,
    "Master's Degree": 3,
    "PhD": 4,
}

JOB_TITLE_MAP = {
    "Data Analyst": 0,
    "Data Scientist": 1,
    "Software Engineer": 2,
    "Manager": 3,
}

COMPANY_SIZE_MAP = {
    "Small (1-50 employees)": 0,
    "Medium (51-250 employees)": 1,
    "Large (251-1000 employees)": 2,
    "Enterprise (1000+ employees)": 3,
}


@app.route("/")
def home():
    return jsonify(
        {
            "message": "Salary prediction API is running for Sophia Young.",
            "endpoints": {"predict": "/predict"},
            "azure_url": "https://syoung-salary-api.azurewebsites.net"
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "No JSON body received."}), 400

    education_level = data.get("education_level")
    job_title = data.get("job_title")
    company_size = data.get("company_size")
    years_experience = data.get("years_experience")

    missing = [
        name for name, value in [
            ("education_level", education_level),
            ("job_title", job_title),
            ("company_size", company_size),
            ("years_experience", years_experience),
        ] if value in (None, "")
    ]
    if missing:
        return jsonify({"error": f"Missing required field(s): {', '.join(missing)}"}), 400

    try:
        years_experience = float(years_experience)
    except ValueError:
        return jsonify({"error": "years_experience must be numeric."}), 400

    try:
        edu_code = EDUCATION_MAP[education_level]
        job_code = JOB_TITLE_MAP[job_title]
        company_code = COMPANY_SIZE_MAP[company_size]
    except KeyError as e:
        return jsonify({"error": f"Unknown category value: {e}"}), 400

    X = np.array([[edu_code, job_code, company_code, years_experience]])

    if model is not None:
        try:
            y_pred = model.predict(X)[0]
            predicted_salary = float(y_pred)
            note = "prediction from trained model"
        except Exception as e:
            print(f"Error during model prediction: {e}")
            predicted_salary = 50000 + 5000 * years_experience
            note = "prediction from dummy formula because model failed"
    else:
        predicted_salary = 50000 + 5000 * years_experience
        note = "prediction from dummy formula (no model file loaded)"

    return jsonify(
        {
            "predicted_salary": predicted_salary,
            "details": {
                "education_level": education_level,
                "job_title": job_title,
                "company_size": company_size,
                "years_experience": years_experience,
            },
            "note": note,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
