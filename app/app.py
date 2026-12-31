
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load saved models
regression_model = joblib.load(MODEL_DIR / "regression_model.pkl")
classification_model = joblib.load(MODEL_DIR / "classification_model.pkl")
clustering_model = joblib.load(MODEL_DIR / "clustering_model.pkl")
clustering_preprocessor = joblib.load(
    MODEL_DIR / "clustering_preprocessor.pkl"
)

# Categorical input options
categorical_options = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["U", "R"],
    "famsize": ["LE3", "GT3"],
    "Pstatus": ["T", "A"],
    "Mjob": ["teacher", "health", "services", "at_home", "other"],
    "Fjob": ["teacher", "health", "services", "at_home", "other"],
    "reason": ["home", "reputation", "course", "other"],
    "guardian": ["mother", "father", "other"],
    "schoolsup": ["yes", "no"],
    "famsup": ["yes", "no"],
    "paid": ["yes", "no"],
    "activities": ["yes", "no"],
    "nursery": ["yes", "no"],
    "higher": ["yes", "no"],
    "internet": ["yes", "no"],
    "romantic": ["yes", "no"],
}

# Numerical fields and their valid ranges
numerical_fields = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 93),
}


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        try:
            student = {}

            # Read categorical values
            for field, options in categorical_options.items():
                value = request.form.get(field)

                if value not in options:
                    raise ValueError(f"Invalid value for {field}")

                student[field] = value

            # Read numerical values
            for field, (minimum, maximum) in numerical_fields.items():
                value = int(request.form.get(field, ""))

                if not minimum <= value <= maximum:
                    raise ValueError(
                        f"{field} must be between {minimum} and {maximum}"
                    )

                student[field] = value

            # Preserve the original model feature order
            input_df = pd.DataFrame([student])

            # Enforce the feature order used during training
            input_df = input_df.reindex(
            columns=regression_model.feature_names_in_
            )
            # 1. Grade prediction
            predicted_grade = float(
                regression_model.predict(input_df)[0]
            )

            # 2. At-risk prediction
            risk_prediction = int(
                classification_model.predict(input_df)[0]
            )

            risk_probability = None
            if hasattr(classification_model, "predict_proba"):
                probabilities = classification_model.predict_proba(input_df)[0]
                classes = classification_model.classes_           
                risk_index = list(classes).index(1)
                risk_probability = float(probabilities[risk_index]) * 100

            # 3. Student clustering
            cluster_input = clustering_preprocessor.transform(input_df)
            cluster = int(clustering_model.predict(cluster_input)[0])

            result = {
                "grade": round(predicted_grade, 2),
                "risk": "At Risk" if risk_prediction == 1 else "Not At Risk",
                "risk_probability": (
                    round(risk_probability, 1)
                    if risk_probability is not None else None
                ),
                "cluster": cluster,
            }

        except (ValueError, TypeError) as exc:
            error = str(exc)
        except (ValueError, TypeError) as exc:
            error = str(exc)

        except Exception:
            app.logger.exception("Student prediction failed")
            error = "Something went wrong while analyzing the student."

    return render_template(
        "index.html",
        categorical_options=categorical_options,
        numerical_fields=numerical_fields,
        result=result,
        error=error,
    )


if __name__ == "__main__":      
        app.run(debug=False)