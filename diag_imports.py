import sys
import os
from pathlib import Path

project_root = Path(__file__).parent
print('Project root:', project_root)

def try_step(name, fn):
    print(f'-- START {name}')
    try:
        fn()
        print(f'-- OK   {name}')
    except Exception as e:
        print(f'-- FAIL {name}:', repr(e))
        raise

# 1) basic imports
try_step('flask', lambda: __import__('flask'))
try_step('flask_sqlalchemy', lambda: __import__('flask_sqlalchemy'))
try_step('flask_login', lambda: __import__('flask_login'))
try_step('joblib', lambda: __import__('joblib'))
try_step('sklearn', lambda: __import__('sklearn'))
try_step('numpy', lambda: __import__('numpy'))

# 2) check model files exist
risk_path = project_root / 'risk_model.pkl'
scaler_path = project_root / 'scaler.pkl'
keras_path = project_root / 'heart_attack_model.h5'
print('risk_model exists:', risk_path.exists(), risk_path)
print('scaler exists:', scaler_path.exists(), scaler_path)
print('keras model exists:', keras_path.exists(), keras_path)

# 3) try loading joblib models
import joblib
try_step('load risk_model.pkl', lambda: joblib.load(str(risk_path)))
try_step('load scaler.pkl', lambda: joblib.load(str(scaler_path)))

# 4) try import tensorflow but do NOT load the keras model yet
try_step('tensorflow import', lambda: __import__('tensorflow'))

print('\nDiagnostics complete')
