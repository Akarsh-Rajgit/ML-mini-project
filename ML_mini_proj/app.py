from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            gender = int(request.form['gender'])
            age = float(request.form['age'])
            height = float(request.form['height'])
            weight = float(request.form['weight'])
            duration = float(request.form['duration'])
            heart_rate = float(request.form['heart_rate'])
            body_temp = float(request.form['body_temp'])
            
            features = np.array([[gender, age, height, weight, duration, heart_rate, body_temp]])
            
            prediction = model.predict(features)
            calories_burned = round(prediction[0], 2)
            
            return render_template('index.html', prediction_text=f'🔥 {calories_burned} kcal burned')
            
        except Exception as e:
            return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)