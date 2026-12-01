"""Local educational diamond regression service with JSON and HTML interfaces."""
from flask import Flask, request, render_template, jsonify
import pandas as pd
from src.diamond_ml import NUMERIC, CATEGORIES
from src.pipelines.prediction_pipeline import PredictPipeline

def create_app(model_path=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    predictor = PredictPipeline(model_path)

    @app.get("/")
    def home_page():
        return render_template("form.html", numeric=NUMERIC, categories=CATEGORIES)

    @app.get("/health")
    def health():
        ready = predictor.path.is_file()
        return jsonify(status="artifact_present" if ready else "model_missing"), 200 if ready else 503

    @app.route("/predict", methods=["GET", "POST"])
    def predict_datapoint():
        if request.method == "GET":
            return home_page()
        is_json = request.is_json
        payload = request.get_json(silent=True) if is_json else request.form.to_dict()

        def error(message, status):
            if is_json:
                return jsonify(error=message), status
            return render_template("form.html", numeric=NUMERIC, categories=CATEGORIES, error=message), status

        if not isinstance(payload, dict):
            return error("Expected one object with diamond features.", 400)
        try:
            value = float(predictor.predict(pd.DataFrame([payload]))[0])
        except (ValueError, TypeError, KeyError) as exc:
            return error(str(exc), 400)
        except FileNotFoundError:
            return error("Model not available; train and configure a trusted artifact.", 503)
        except Exception:
            app.logger.exception("Prediction failed")
            return error("Prediction service unavailable.", 503)
        if is_json:
            return jsonify(predicted_price=round(value, 2), note="Educational estimate in dataset target units")
        return render_template("form.html", numeric=NUMERIC, categories=CATEGORIES, final_result=round(value, 2))

    return app

application = create_app()
app = application

if __name__ == "__main__":
    app.run(host="127.0.0.1", debug=False)
