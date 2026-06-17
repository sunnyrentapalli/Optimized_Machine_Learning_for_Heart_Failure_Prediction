from flask import Flask, request, render_template, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from PIL import Image
import io
import os
import numpy as np
import joblib
from datetime import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///heart_attack_app.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    full_name = db.Column(db.String(100), nullable=False)
    age = db.Column(db.Integer)
    gender = db.Column(db.String(10))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    predictions = db.relationship('PredictionHistory', backref='user', lazy=True)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    prediction_type = db.Column(db.String(20), nullable=False)  # 'image' or 'features'
    result = db.Column(db.Text, nullable=False)
    risk_percentage = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # For feature predictions
    age = db.Column(db.Integer)
    sex = db.Column(db.Integer)
    cp = db.Column(db.Integer)
    trestbps = db.Column(db.Integer)
    chol = db.Column(db.Integer)
    thalach = db.Column(db.Integer)

# Authentication decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Lazy-loaded models
_keras_model = None
_model_risk = None
_scaler = None


def ensure_keras_model():
    """Load Keras model on demand."""
    global _keras_model
    if _keras_model is None:
        from tensorflow.keras.models import load_model as _load_model
        _keras_model = _load_model('heart_attack_model.h5')


def ensure_feature_models():
    global _model_risk, _scaler
    if _model_risk is None or _scaler is None:
        _model_risk = joblib.load('risk_model.pkl')
        _scaler = joblib.load('scaler.pkl')


def predict_image(pil_img):
    ensure_keras_model()
    img = pil_img.resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    arr /= 255.0
    recon = _keras_model.predict(arr)
    mse = float(np.mean((arr - recon) ** 2))
    return mse


@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


@app.route('/register', methods=['GET', 'POST'])
def register():
    print(f"DEBUG - Method: {request.method}")
    if request.method == 'POST':
        print("DEBUG - POST request received")
        print(f"DEBUG - Form data: {dict(request.form)}")
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        full_name = request.form.get('full_name')
        age = request.form.get('age')
        gender = request.form.get('gender')
        
        # Validation
        print(f"DEBUG - Form values: username='{username}', email='{email}', password='{password}', full_name='{full_name}'")
        if not username or not email or not password or not full_name:
            print(f"DEBUG - Missing fields: username={bool(username)}, email={bool(email)}, password={bool(password)}, full_name={bool(full_name)}")
            flash('All required fields must be filled', 'error')
            return render_template('register.html')
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return render_template('register.html')
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'error')
            return render_template('register.html')
        
        # Create new user
        user = User(
            username=username,
            email=email,
            full_name=full_name,
            age=int(age) if age else None,
            gender=gender if gender else None
        )
        user.set_password(password)
        
        try:
            db.session.add(user)
            db.session.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            flash('Registration failed. Please try again.', 'error')
            return render_template('register.html')
    
    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if not username or not password:
            flash('Please enter username and password', 'error')
            return render_template('login.html')
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash(f'Welcome back, {user.full_name}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
            return render_template('login.html')
    
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))


@app.route('/dashboard')
@login_required
def dashboard():
    user = User.query.get(session['user_id'])
    predictions = PredictionHistory.query.filter_by(user_id=user.id).order_by(PredictionHistory.created_at.desc()).limit(10).all()
    
    # Statistics
    total_predictions = PredictionHistory.query.filter_by(user_id=user.id).count()
    image_predictions = PredictionHistory.query.filter_by(user_id=user.id, prediction_type='image').count()
    feature_predictions = PredictionHistory.query.filter_by(user_id=user.id, prediction_type='features').count()
    
    return render_template('dashboard.html', 
                         user=user, 
                         predictions=predictions,
                         total_predictions=total_predictions,
                         image_predictions=image_predictions,
                         feature_predictions=feature_predictions)


@app.route('/upload_file', methods=['GET', 'POST'])
@login_required
def upload_file():
    if request.method == 'POST':
        f = request.files.get('file')
        if not f or f.filename == '':
            return render_template('upload_file.html', error='Please upload a file')
        try:
            img = Image.open(io.BytesIO(f.read())).convert('RGB')
            mse = predict_image(img)
        except Exception as e:
            return f'Error processing image: {e}', 500
        threshold = 0.05
        if mse < threshold:
            result = '🚨 Critical Heart Attack Risk Detected! Seek Medical Help Immediately!'
        else:
            result = '✅ No Heart Attack Risk Detected. Maintain a Healthy Lifestyle!'
        
        # Save prediction to database
        prediction = PredictionHistory(
            user_id=session['user_id'],
            prediction_type='image',
            result=result,
            risk_percentage=float(mse * 100) if mse < threshold else 0.0
        )
        db.session.add(prediction)
        db.session.commit()
        
        return render_template('result.html', result=result)
    return render_template('upload_file.html')


@app.route('/predict_features', methods=['POST'])
@login_required
def predict_features():
    try:
        age = int(request.form['age'])
        sex = int(request.form['sex'])
        cp = int(request.form['cp'])
        trestbps = int(request.form['trestbps'])
        chol = int(request.form['chol'])
        thalach = int(request.form['thalach'])
    except Exception as e:
        return f'Bad input: {e}', 400
    try:
        ensure_feature_models()
        data = [[age, sex, cp, trestbps, chol, thalach]]
        data_scaled = _scaler.transform(data)
        prob = _model_risk.predict_proba(data_scaled)[0][1]
    except Exception as e:
        return f'Feature model error: {e}', 500
    percentage = round(prob * 100, 2)
    result = f'Your estimated heart attack risk is {percentage}%.'
    
    # Save prediction to database
    prediction = PredictionHistory(
        user_id=session['user_id'],
        prediction_type='features',
        result=result,
        risk_percentage=percentage,
        age=age,
        sex=sex,
        cp=cp,
        trestbps=trestbps,
        chol=chol,
        thalach=thalach
    )
    db.session.add(prediction)
    db.session.commit()
    
    return render_template('feature_result.html', result=result, percentage=percentage)


@app.route('/predict_features_page')
@login_required
def predict_features_page():
    return render_template('upload_file.html')


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(host='127.0.0.1', port=8080, debug=False)
