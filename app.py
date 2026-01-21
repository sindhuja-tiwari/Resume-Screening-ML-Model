from flask import Flask, render_template, request, jsonify
from main import ResumeScreener
import os

app = Flask(__name__)
screener = ResumeScreener()

# Load or train model on startup
MODEL_PATH = 'resume_screener.pkl'
KAGGLE_DATA_PATH = 'UpdatedResumeDataSet.csv'

if os.path.exists(MODEL_PATH):
    print("Loading existing model...")
    screener.load_model(MODEL_PATH)
elif os.path.exists(KAGGLE_DATA_PATH):
    print("Training new model from Kaggle data...")
    screener.train_from_kaggle(KAGGLE_DATA_PATH)
    screener.save_model(MODEL_PATH)
else:
    print("WARNING: No model or training data found!")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/score', methods=['POST'])
def score_resume():
    try:
        data = request.get_json()
        resume_text = data.get('resume_text', '')
        
        if not resume_text.strip():
            return jsonify({'error': 'Resume text cannot be empty'}), 400
        
        result = screener.score_resume(resume_text)
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)