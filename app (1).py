# app.py

import numpy as np
from flask import Flask, request, render_template
import joblib
import requests

app = Flask(__name__)

# Load model
model = joblib.load("power_prediction.sav")


@app.route('/')
def home():
    return render_template("intro.html")


@app.route('/predict')
def predict():
    return render_template("predict.html")


@app.route('/windapi', methods=['POST'])
def windapi():
    city = request.form.get('city')

    # Replace with your API key
    apikey = "7fc6898fb5145118de13163270861eaf"

    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={apikey}&units=metric"

    response = requests.get(url)
    data = response.json()

    temp = data["main"]["temp"]
    humidity = data["main"]["humidity"]
    pressure = data["main"]["pressure"]
    wind_speed = data["wind"]["speed"]

    return render_template("predict.html",
                           temp=temp,
                           humidity=humidity,
                           pressure=pressure,
                           wind_speed=wind_speed)


@app.route('/y_predict', methods=['POST'])
def y_predict():

    theoretical_power = float(request.form['theoretical'])
    wind_speed = float(request.form['windspeed'])

    input_data = np.array([[theoretical_power, wind_speed]])

    prediction = model.predict(input_data)

    output = prediction[0]

    return render_template("predict.html",
                           prediction_text=f"Predicted Energy Output: {output:.2f} kW")


if __name__ == "__main__":
    app.run(debug=True)
