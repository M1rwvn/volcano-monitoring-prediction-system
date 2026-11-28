# Volcano Monitoring System

A Flask-based web application for monitoring and predicting volcanic activity using machine learning models.

## Features

- User authentication (login/register)
- Real-time volcanic activity monitoring
- Multiple machine learning models for prediction
- Anomaly detection and alerting
- Historical data tracking
- Interactive visualizations
- Email notifications for alerts

## Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd volcano-monitoring
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Configuration

1. Update the email configuration in `app.py`:
```python
EMAIL_CONFIG = {
    'sender': 'your-email@example.com',
    'password': 'your-email-password',
    'smtp_server': 'smtp.example.com',
    'smtp_port': 587,
    'admin_email': 'admin@example.com'
}
```

2. Adjust the thresholds in `app.py` if needed:
```python
THRESHOLDS = {
    'earthquake': 6.0,
    'gas': 80,
    'swelling': 5.0
}
```

## Running the Application

1. Start the Flask development server:
```bash
python app.py
```

2. Open your web browser and navigate to:
```
http://localhost:5000
```

## Usage

1. Register a new account or login with existing credentials
2. Navigate to the "Make Prediction" page
3. Enter the current volcanic activity measurements
4. View the predictions and any detected anomalies
5. Check the history page for past predictions
6. Monitor model performance in the models page

## Security Notes

- The application uses secure password hashing
- Session management is implemented
- Email alerts are sent for critical events
- All user data is stored securely

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details. 
## Screenshots

From actually running `app.py`:

![The dashboard: six active models, empty state before any prediction is made](docs/screenshots/dashboard.png)

![The prediction form: earthquake magnitude, gas level, ground swelling, temperature, seismic energy and deformation](docs/screenshots/predict-form.png)

![The models page: all six classifiers report 100% on every metric. Those perfect scores come from the app's own synthetic training data, so they say more about the data than about real-world accuracy](docs/screenshots/models.png)

Known issue found while taking these: submitting the web prediction form fails with a database error (`prediction.user_id` must not be null - the web route does not set it; the JWT API route does).
