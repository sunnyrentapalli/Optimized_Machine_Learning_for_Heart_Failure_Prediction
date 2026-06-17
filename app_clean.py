from flask import Flask, request, render_template, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import numpy as np

# Lazy-loaded heavy items
keras_model = None
from PIL import Image
import io
import joblib
import os

app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///site.db'
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# placeholders for heavy models
model_risk = None
scaler = None


def ensure_feature_models():
    global model_risk, scaler
    if model_risk is None or scaler is None:
        model_risk = joblib.load('risk_model.pkl')
        scaler = joblib.load('scaler.pkl')


def ensure_keras_model():
    global keras_model
    if keras_model is None:
        # import inside function to avoid startup overhead
        from tensorflow.keras.models import load_model as _load_model
        keras_model = _load_model('heart_attack_model.h5')


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(20), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(60), nullable=False)
    role = db.Column(db.String(20), nullable=False)
    predictions = db.relationship('Prediction', backref='user', lazy=True)
    messages_sent = db.relationship('Message', foreign_keys='Message.sender_id', backref='sender', lazy=True)
    messages_received = db.relationship('Message', foreign_keys='Message.receiver_id', backref='receiver', lazy=True)


class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    type = db.Column(db.String(20), nullable=False)
    result = db.Column(db.Text, nullable=False)
    date = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)


class Message(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    sender_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    receiver_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    content = db.Column(db.Text, nullable=False)
    date = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)


with app.app_context():
    db.create_all()


def predict_image(pil_img):
    ensure_keras_model()
    img = pil_img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    reconstructed = keras_model.predict(img_array)
    mse = np.mean((img_array - reconstructed) ** 2)
    return float(mse)


@app.route('/')
def index():
    return redirect('/upload_file')


@app.route('/upload_file', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            flash('Please upload a file')
            return redirect(request.url)
        img = Image.open(io.BytesIO(file.read())).convert('RGB')
        try:
            mse = predict_image(img)
        except Exception as e:
            app.logger.error(f'Image prediction error: {e}')
            flash('Server error during image prediction')
            return redirect(request.url)
        threshold = 0.05
        if mse < threshold:
            result = '🚨 Critical Heart Attack Risk Detected! Seek Medical Help Immediately!'
        else:
            result = '✅ No Heart Attack Risk Detected. Maintain a Healthy Lifestyle!'
        if current_user.is_authenticated:
            prediction = Prediction(user_id=current_user.id, type='image', result=result)
            db.session.add(prediction)
            db.session.commit()
        return render_template('result.html', result=result)
    return render_template('upload_file.html')


@app.route('/predict_features', methods=['POST'])
def predict_features():
    age = int(request.form['age'])
    sex = int(request.form['sex'])
    cp = int(request.form['cp'])
    trestbps = int(request.form['trestbps'])
    chol = int(request.form['chol'])
    thalach = int(request.form['thalach'])
    try:
        ensure_feature_models()
        data = [[age, sex, cp, trestbps, chol, thalach]]
        data_scaled = scaler.transform(data)
        prob = model_risk.predict_proba(data_scaled)[0][1]
    except Exception as e:
        app.logger.error(f'Feature prediction error: {e}')
        flash('Server error during feature prediction')
        return redirect(url_for('upload_file'))
    percentage = round(prob * 100, 2)
    result = f'Your estimated heart attack risk is {percentage}%.'
    if current_user.is_authenticated:
        prediction = Prediction(user_id=current_user.id, type='feature', result=result)
        db.session.add(prediction)
        db.session.commit()
    return render_template('feature_result.html', result=result, percentage=percentage)


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        role = request.form['role']
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
        user = User(username=username, email=email, password=hashed_password, role=role)
        db.session.add(user)
        db.session.commit()
        flash('Account created!', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Login failed', 'danger')
    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))


@app.route('/dashboard')
@login_required
def dashboard():
    if current_user.role == 'patient':
        predictions = Prediction.query.filter_by(user_id=current_user.id).all()
        messages = Message.query.filter_by(receiver_id=current_user.id).all()
        return render_template('dashboard.html', predictions=predictions, messages=messages)
    elif current_user.role == 'doctor':
        patients = User.query.filter_by(role='patient').all()
        return render_template('dashboard.html', patients=patients)
    elif current_user.role == 'admin':
        users = User.query.all()
        return render_template('dashboard.html', users=users)


@app.route('/send_message/<int:receiver_id>', methods=['GET', 'POST'])
@login_required
def send_message(receiver_id):
    if request.method == 'POST':
        content = request.form['content']
        message = Message(sender_id=current_user.id, receiver_id=receiver_id, content=content)
        db.session.add(message)
        db.session.commit()
        flash('Message sent!', 'success')
        return redirect(url_for('dashboard'))
    return render_template('send_message.html')


@app.route('/view_predictions/<int:user_id>')
@login_required
def view_predictions(user_id):
    predictions = Prediction.query.filter_by(user_id=user_id).all()
    return render_template('view_predictions.html', predictions=predictions)


if __name__ == '__main__':
    app.run(debug=False, port=8080)
