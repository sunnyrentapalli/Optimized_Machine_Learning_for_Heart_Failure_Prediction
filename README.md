# Heart Attack Prediction System

## Project Overview

A comprehensive Flask-based web application for heart attack prediction using both medical image analysis and clinical feature assessment. The system includes user authentication, role-based dashboards, and dual prediction models.

## Features

- **Dual Prediction Models**: 
  - Image-based prediction using Autoencoder neural network
  - Feature-based prediction using Random Forest classifier
- **User Authentication**: Multi-role system (Patient, Doctor, Admin)
- **Role-based Dashboards**: Different interfaces for each user type
- **Real-time Predictions**: Immediate feedback on heart attack risk
- **Message System**: Doctor-to-patient communication
- **Responsive UI**: Clean, modern interface with animations

## Algorithms & Models

### 1. Image Prediction Model (Autoencoder)
- **Type**: Convolutional Autoencoder Neural Network
- **Purpose**: Anomaly detection for medical images
- **Input**: 224x224 medical images (X-rays, DICOM converted to PNG)
- **Output**: Reconstruction error (MSE) for anomaly detection
- **Threshold**: 0.05 (tunable based on validation)
- **Architecture**: Encoder-Decoder structure with convolutional layers

### 2. Feature Prediction Model (Random Forest)
- **Type**: Ensemble Learning - Random Forest Classifier
- **Purpose**: Risk assessment based on clinical features
- **Input**: 6 key clinical parameters
- **Output**: Probability score (0-100%)
- **Features Used**:
  - Age (20-80 years)
  - Sex (0=Female, 1=Male)
  - Chest Pain Type (1-4 scale)
  - Resting Blood Pressure (90-200 mm Hg)
  - Cholesterol (100-600 mg/dl)
  - Max Heart Rate (70-220 bpm)

## Dataset

### Image Dataset
- **Source**: DICOM TO PNG directory
- **Format**: Medical chest X-ray images
- **Preprocessing**: Resized to 224x224, normalized to [0,1]
- **Training**: One-class training on heart attack cases only
- **Augmentation**: Applied for robustness

### Feature Dataset
- **Source**: Clinical heart disease dataset
- **Features**: 14 clinical parameters (6 used in prediction)
- **Preprocessing**: StandardScaler normalization
- **Split**: Train-test separation for validation

## Project Structure

```
archive (1)/
├── app_clean.py              # Main Flask application
├── models/
│   ├── heart_attack_model.h5  # Autoencoder model
│   ├── risk_model.pkl        # Random Forest model
│   └── scaler.pkl           # Feature scaler
├── templates/               # HTML templates
│   ├── base.html
│   ├── upload_file.html
│   ├── result.html
│   ├── feature_result.html
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   ├── send_message.html
│   └── view_predictions.html
├── DICOM TO PNG/         # Medical image dataset
├── site.db               # SQLite database
└── train_risk.py          # Feature model training script
```

## Installation & Setup

### Prerequisites
```bash
pip install flask flask-sqlalchemy flask-login werkzeug
pip install tensorflow scikit-learn numpy joblib
```

### Running the Application
```bash
python app_clean.py
```
- **Default Port**: 8080
- **Debug Mode**: Disabled for production
- **Database**: SQLite (auto-created on first run)

## User Roles & Permissions

### Patient
- Upload medical images for prediction
- Input clinical features for risk assessment
- View personal prediction history
- Receive messages from doctors
- Access personal dashboard

### Doctor
- View all patient data
- Send messages to patients
- Access patient prediction history
- Manage patient communications

### Admin
- View all user accounts
- System-wide user management
- Monitor application usage
- Access all prediction data

## API Endpoints

### Public Routes
- `GET /` - Redirect to upload page
- `GET /upload_file` - Main prediction interface
- `POST /upload_file` - Image prediction
- `POST /predict_features` - Feature prediction
- `GET /login` - User login
- `POST /login` - Authenticate user
- `GET /register` - User registration
- `POST /register` - Create new account

### Protected Routes (Login Required)
- `GET /dashboard` - Role-based dashboard
- `GET /logout` - User logout
- `GET /send_message/<id>` - Send message interface
- `POST /send_message/<id>` - Send message
- `GET /view_predictions/<id>` - View user predictions

## Model Performance

### Autoencoder Model
- **Training Loss**: Reconstruction error minimization
- **Validation**: Threshold optimization at 0.05 MSE
- **Inference Speed**: ~50ms per image
- **Accuracy**: High sensitivity for anomaly detection

### Random Forest Model
- **Training Accuracy**: ~85% on validation set
- **Features Importance**: Age and cholesterol most significant
- **Cross-validation**: 5-fold CV for robustness
- **Inference Speed**: <10ms per prediction

## Technical Details

### Image Processing Pipeline
1. Load image (224x224 resize)
2. Normalize pixel values to [0,1]
3. Convert to numpy array
4. Add batch dimension
5. Autoencoder reconstruction
6. Calculate MSE (Mean Squared Error)
7. Compare against threshold

### Feature Processing Pipeline
1. Collect 6 clinical parameters
2. Apply StandardScaler transformation
3. Random Forest prediction
4. Extract probability for class 1
5. Convert to percentage (0-100%)
6. Format result message

## Security Considerations

- **Password Hashing**: PBKDF2 with SHA-256
- **Session Management**: Flask-Login secure sessions
- **Input Validation**: Form validation on all inputs
- **SQL Injection Prevention**: SQLAlchemy ORM usage
- **File Upload Security**: File type and size validation

## Future Enhancements

- [ ] Real-time model monitoring
- [ ] Batch prediction capabilities
- [ ] Export prediction reports
- [ ] Integration with hospital systems
- [ ] Mobile-responsive design
- [ ] Multi-language support
- [ ] Advanced visualization charts

## Contributing

1. Fork the repository
2. Create feature branch
3. Implement changes with tests
4. Submit pull request
5. Ensure code follows project standards

## License

This project is for educational and research purposes. Medical applications require proper validation and regulatory compliance.

## Contact & Support

For technical issues or questions regarding the heart attack prediction system, please refer to the project documentation or create an issue in the repository.

---

**⚠️ Medical Disclaimer**: This system is for educational purposes only and should not be used for actual medical diagnosis. Always consult qualified healthcare professionals for medical concerns.
