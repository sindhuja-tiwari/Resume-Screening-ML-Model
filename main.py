import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import pickle
import warnings
warnings.filterwarnings('ignore')

class ResumeScreener:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=500,
            ngram_range=(1, 2),
            stop_words='english'
        )
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10
        )
        self.is_trained = False
        
    def preprocess_text(self, text):
        """Clean and preprocess resume text"""
        if not isinstance(text, str):
            return ""
        
        text = text.lower()
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'http\S+|www.\S+', '', text)
        text = re.sub(r'\+?\d[\d\s\-\(\)]+', '', text)
        text = re.sub(r'[^a-zA-Z0-9\s\+\#\.]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def extract_features(self, resume_text):
        """Extract features from resume"""
        features = {}
        
        skills = {
            'python': ['python', 'django', 'flask', 'pandas', 'numpy'],
            'java': ['java', 'spring', 'hibernate', 'maven'],
            'web': ['html', 'css', 'javascript', 'react', 'angular', 'vue'],
            'database': ['sql', 'mysql', 'postgresql', 'mongodb', 'nosql'],
            'cloud': ['aws', 'azure', 'gcp', 'cloud', 'docker', 'kubernetes'],
            'ml': ['machine learning', 'deep learning', 'tensorflow', 'pytorch', 'scikit'],
            'soft_skills': ['leadership', 'communication', 'teamwork', 'agile', 'scrum']
        }
        
        text_lower = resume_text.lower()
        
        for category, keywords in skills.items():
            features[f'{category}_count'] = sum(1 for kw in keywords if kw in text_lower)
        
        features['has_masters'] = 1 if any(x in text_lower for x in ['masters', 'msc', 'm.s.', 'mba']) else 0
        features['has_bachelors'] = 1 if any(x in text_lower for x in ['bachelor', 'bsc', 'b.s.', 'b.tech', 'b.e.']) else 0
        features['has_phd'] = 1 if any(x in text_lower for x in ['phd', 'ph.d', 'doctorate']) else 0
        features['years_mentioned'] = len(re.findall(r'\d+\s*(?:year|yr)', text_lower))
        features['word_count'] = len(resume_text.split())
        
        return features
    
    def train_from_kaggle(self, csv_path):
        """
        Train model from Kaggle resume dataset
        Expected CSV format: 'Resume' or 'resume_text' column and 'Category' or 'label' column
        """
        print(f"Loading data from {csv_path}...")
        df = pd.read_csv(csv_path)
        
        # Handle different column names from Kaggle datasets
        if 'Resume' in df.columns:
            df['resume_text'] = df['Resume']
        elif 'Resume_str' in df.columns:
            df['resume_text'] = df['Resume_str']
        
        if 'Category' in df.columns:
            # Convert categories to binary (you can customize this)
            df['label'] = df['Category'].apply(lambda x: 1 if x in ['Data Science', 'Python Developer', 'Java Developer'] else 0)
        
        print(f"Loaded {len(df)} resumes")
        print(f"Categories: {df['Category'].unique() if 'Category' in df.columns else 'N/A'}")
        
        print("\nPreprocessing resumes...")
        df['cleaned_text'] = df['resume_text'].apply(self.preprocess_text)
        
        print("Extracting features...")
        feature_list = []
        for idx, row in df.iterrows():
            features = self.extract_features(row['cleaned_text'])
            feature_list.append(features)
        
        features_df = pd.DataFrame(feature_list)
        
        print("Vectorizing text...")
        text_features = self.vectorizer.fit_transform(df['cleaned_text'])
        
        X_combined = np.hstack([text_features.toarray(), features_df.values])
        y = df['label'].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_combined, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print("Training model...")
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        print("\nModel Performance:")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        self.is_trained = True
        return self
    
    def score_resume(self, resume_text):
        """Score a single resume"""
        if not self.is_trained:
            raise ValueError("Model must be trained first!")
        
        cleaned = self.preprocess_text(resume_text)
        features = self.extract_features(cleaned)
        features_df = pd.DataFrame([features])
        
        text_features = self.vectorizer.transform([cleaned])
        X_combined = np.hstack([text_features.toarray(), features_df.values])
        
        score = self.model.predict_proba(X_combined)[0][1]
        prediction = self.model.predict(X_combined)[0]
        
        return {
            'score': float(score),
            'prediction': int(prediction),
            'recommendation': 'Qualified' if prediction == 1 else 'Not Qualified'
        }
    
    def save_model(self, filepath='resume_screener.pkl'):
        """Save the trained model"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model!")
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'model': self.model
            }, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='resume_screener.pkl'):
        """Load a trained model"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.model = data['model']
            self.is_trained = True
        print(f"Model loaded from {filepath}")

from flask import Flask, render_template, request, jsonify
import os

app = Flask(__name__)
screener = ResumeScreener()

# Load or train model on startup
MODEL_PATH = 'resume_screener.pkl'
KAGGLE_DATA_PATH = 'UpdatedResumeDataSet.csv'  # Update with your Kaggle dataset path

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
