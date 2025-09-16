
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

# Initialize the Flask app
app = Flask(__name__)

# --- Model Loading ---
# Get the absolute path to the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
# Join this path with the filename
model_path = os.path.join(script_dir, 'churn_model_pipeline.pkl')
# Load the model from the full path
model = joblib.load(model_path)


# --- Route for the Home Page ---
@app.route('/')
def home():
    """Renders the main page."""
    return render_template('index.html')


# --- Route for the Prediction ---
@app.route('/predict', methods=['POST'])
def predict():
    """Handles the form submission and makes a prediction."""
    # Get form data
    form_data = request.form.to_dict()

    # Convert numeric fields from string to float/int
    form_data['tenure'] = int(form_data['tenure'])
    form_data['SeniorCitizen'] = int(form_data['SeniorCitizen'])
    form_data['MonthlyCharges'] = float(form_data['MonthlyCharges'])
    form_data['TotalCharges'] = float(form_data['TotalCharges'])

    # Convert the dictionary into a DataFrame for the model
    input_df = pd.DataFrame([form_data])

    # Make prediction
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)

    # Prepare results for rendering
    if prediction[0] == 1:
        result_text = "Prediction: The customer is likely to CHURN."
        confidence = prediction_proba[0][1]
        confidence_text = f"Confidence Score: {confidence:.2%}"
        result_class = "result-churn"
    else:
        result_text = "Prediction: The customer is likely to STAY."
        confidence = prediction_proba[0][0]
        confidence_text = f"Confidence Score: {confidence:.2%}"
        result_class = "result-stay"

    # Render the page again with the prediction results
    return render_template('index.html', 
                           prediction_text=result_text,
                           confidence_score=confidence_text,
                           result_class=result_class)


if __name__ == '__main__':
    app.run(debug=True)