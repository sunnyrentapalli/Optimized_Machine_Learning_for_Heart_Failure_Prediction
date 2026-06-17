from app_fixed import app, db
from app_fixed import User, PredictionHistory

# Create database tables
with app.app_context():
    print("Creating database tables...")
    db.create_all()
    print("Database tables created successfully!")

# Optional: Create a test user
with app.app_context():
    # Check if admin user already exists
    admin_user = User.query.filter_by(username='admin').first()
    if not admin_user:
        admin = User(
            username='admin',
            email='admin@example.com',
            full_name='Administrator',
            age=30,
            gender='Male'
        )
        admin.set_password('admin123')
        db.session.add(admin)
        db.session.commit()
        print("Admin user created successfully!")
        print("Username: admin")
        print("Password: admin123")
    else:
        print("Admin user already exists.")

print("\nDatabase initialization complete!")
print("You can now run the application with: python app_fixed.py")
