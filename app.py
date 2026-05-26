from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model
model = pickle.load(open("models/model.pkl", "rb"))

# Load feature names
features = pickle.load(open("models/features.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

# @app.route("/predict", methods=["POST"])
@app.route("/predict", methods=["POST"])
def predict():

    input_data = {

        'area': float(request.form['area']),
        'bedrooms': float(request.form['bedrooms']),
        'bathrooms': float(request.form['bathrooms']),
        'stories': float(request.form['stories']),
        'parking': float(request.form['parking']),

        'mainroad_yes': 1 if request.form['mainroad'] == 'yes' else 0,

        'guestroom_yes': 1 if request.form['guestroom'] == 'yes' else 0,

        'basement_yes': 1 if request.form['basement'] == 'yes' else 0
    }

    input_df = pd.DataFrame([input_data])

    for col in features:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[features]

    prediction = model.predict(input_df)

    output = round(prediction[0], 2)

    return render_template(
        "index.html",
        prediction_text=f"Predicted House Price: {output}"
    )

if __name__ == "__main__":
    app.run(debug=True)