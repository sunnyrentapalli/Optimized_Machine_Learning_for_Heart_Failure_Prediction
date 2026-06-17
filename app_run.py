# Minimal runner to start the Flask app safely.
# This imports the existing app object from app_clean.py if it's valid.
try:
    from app_clean import app
except Exception as e:
    print('Failed to import app from app_clean.py:', e)
    raise

if __name__ == '__main__':
    app.run(debug=False, port=8080)
