import os
import io
import json
import time
import atexit
import secrets
import socket
import smtplib
import logging
import redis
import psutil
import requests
import base64
import webbrowser

from datetime import datetime
from threading import Timer
from functools import wraps
from logging.handlers import RotatingFileHandler
from apscheduler.schedulers.background import BackgroundScheduler

import numpy as np
import matplotlib.pyplot as plt

from flask import (
    Flask, render_template_string, request, redirect, url_for, 
    flash, session
)
from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate
from flask_restful import Api, Resource
from flask_cors import CORS
from flask_login import (
    LoginManager, UserMixin,
    login_user, login_required, logout_user, current_user
)
from flask_jwt_extended import (
    JWTManager, create_access_token,
    jwt_required, get_jwt_identity
)
from werkzeug.security import generate_password_hash, check_password_hash
from prometheus_client import Counter, Histogram, generate_latest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# ─── Flask App & Config ───────────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = secrets.token_hex(32)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///volcano_monitor.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['JWT_SECRET_KEY'] = secrets.token_hex(32)

# ─── Extensions ───────────────────────────────────────────────────────────────
db           = SQLAlchemy(app)
migrate      = Migrate(app, db)
api          = Api(app)
CORS(app)
jwt          = JWTManager(app)

login_manager = LoginManager(app)
login_manager.login_view = 'login'

redis_client = redis.Redis(host='localhost', port=6379, db=0)

# ─── Logging ─────────────────────────────────────────────────────────────────
handler = RotatingFileHandler('volcano_prediction.log', maxBytes=1e6, backupCount=3)
handler.setLevel(logging.INFO)
app.logger.addHandler(handler)

# ─── Prometheus Metrics ─────────────────────────────────────────────────────
PREDICTION_COUNTER = Counter('prediction_total', 'Total number of predictions made')
PREDICTION_LATENCY = Histogram('prediction_latency_seconds', 'Time spent processing predictions')
SYSTEM_MEMORY     = Histogram('system_memory_usage_bytes', 'System memory usage')
SYSTEM_CPU        = Histogram('system_cpu_usage_percent', 'System CPU usage')

# ─── Constants ────────────────────────────────────────────────────────────────
THRESHOLDS = {
    'earthquake': 6.0,
    'gas':        80,
    'swelling':   5.0
}

MODEL_NAMES = {
    'dt':  'Decision Tree',
    'lr':  'Logistic Regression',
    'rf':  'Random Forest',
    'gb':  'Gradient Boosting',
    'svm': 'Support Vector Machine',
    'nn':  'Neural Network'
}

# ─── Database Models ─────────────────────────────────────────────────────────
class User(UserMixin, db.Model):
    id            = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(80), unique=True, nullable=False)
    email         = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    organization  = db.Column(db.String(100))
    role          = db.Column(db.String(20), default='user')  # user, admin, researcher
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)
    last_login    = db.Column(db.DateTime)
    is_active     = db.Column(db.Boolean, default=True)
    predictions   = db.relationship('Prediction', backref='user', lazy=True)
    alerts        = db.relationship('Alert', backref='user', lazy=True)
    def __repr__(self):
        return f'<User {self.username}>'

class Prediction(db.Model):
    id               = db.Column(db.Integer, primary_key=True)
    user_id          = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    timestamp        = db.Column(db.DateTime, default=datetime.utcnow)
    features         = db.Column(db.JSON, nullable=False)
    predictions      = db.Column(db.JSON, nullable=False)
    anomalies        = db.Column(db.JSON, nullable=False)
    plot_url         = db.Column(db.String(500))
    confidence_score = db.Column(db.Float)
    model_used       = db.Column(db.String(50))

class Alert(db.Model):
    id          = db.Column(db.Integer, primary_key=True)
    user_id     = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    timestamp   = db.Column(db.DateTime, default=datetime.utcnow)
    severity    = db.Column(db.String(20))  # low, medium, high, critical
    message     = db.Column(db.Text)
    is_read     = db.Column(db.Boolean, default=False)
    alert_type  = db.Column(db.String(50))  # anomaly, system, security

class Model(db.Model):
    id            = db.Column(db.Integer, primary_key=True)
    name          = db.Column(db.String(50), unique=True)
    type          = db.Column(db.String(50))
    parameters    = db.Column(db.JSON)
    metrics       = db.Column(db.JSON)
    last_trained  = db.Column(db.DateTime)
    is_active     = db.Column(db.Boolean, default=True)

class SystemHealth(db.Model):
    id               = db.Column(db.Integer, primary_key=True)
    timestamp        = db.Column(db.DateTime, default=datetime.utcnow)
    cpu_usage        = db.Column(db.Float)
    memory_usage     = db.Column(db.Float)
    disk_usage       = db.Column(db.Float)
    network_usage    = db.Column(db.Float)
    active_users     = db.Column(db.Integer)
    predictions_count= db.Column(db.Integer)
    alerts_count     = db.Column(db.Integer)

def fix_legacy_schema():
    """The committed instance/volcano_monitor.db was created before user_id became
    nullable, so SQLite still enforces NOT NULL there and any insert without a
    user fails (the web /predict form has no logged-in user to attach).
    Rebuild those tables to match the models, keeping existing rows."""
    if db.engine.dialect.name != 'sqlite':
        return
    from sqlalchemy import inspect
    for table in ('prediction', 'alert'):
        insp = inspect(db.engine)
        if table not in insp.get_table_names():
            continue
        cols = {c['name']: c for c in insp.get_columns(table)}
        uid = cols.get('user_id')
        if uid is None or uid['nullable']:
            continue
        names = ', '.join(f'"{c}"' for c in cols)
        with db.engine.begin() as conn:
            conn.exec_driver_sql(f'ALTER TABLE "{table}" RENAME TO "{table}__old"')
            db.metadata.tables[table].create(bind=conn)
            conn.exec_driver_sql(
                f'INSERT INTO "{table}" ({names}) SELECT {names} FROM "{table}__old"')
            conn.exec_driver_sql(f'DROP TABLE "{table}__old"')
        app.logger.info('Rebuilt %s with a nullable user_id (legacy schema)', table)

with app.app_context():
    db.create_all()
    fix_legacy_schema()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ─── Training Data & Model Pipelines ────────────────────────────────────────
def initialize_training_data():
    np.random.seed(42)
    eq = np.concatenate([np.random.normal(7.5,1,50), np.random.normal(3.2,0.5,50)])
    gas = np.concatenate([np.random.normal(90,10,50), np.random.normal(40,5,50)])
    sw = np.concatenate([np.random.normal(6.0,0.5,50), np.random.normal(2.0,0.3,50)])
    tmp = np.concatenate([np.random.normal(500,50,50), np.random.normal(300,30,50)])
    se = np.concatenate([np.random.normal(1e6,1e5,50), np.random.normal(1e4,1e3,50)])
    df = np.concatenate([np.random.normal(15,2,50), np.random.normal(5,1,50)])
    y  = np.concatenate([np.ones(50), np.zeros(50)])
    X  = np.column_stack([eq, gas, sw, tmp, se, df])
    return X, y

X_base, y_base = initialize_training_data()
X_train, X_test, y_train, y_test = train_test_split(X_base, y_base, test_size=0.2, random_state=42)

models = {
    'dt':  make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=42)),
    'lr':  make_pipeline(StandardScaler(), LogisticRegression(random_state=42)),
    'rf':  make_pipeline(StandardScaler(), RandomForestClassifier(random_state=42)),
    'gb':  make_pipeline(StandardScaler(), GradientBoostingClassifier(random_state=42)),
    'svm': make_pipeline(StandardScaler(), SVC(random_state=42, probability=True)),
    'nn':  make_pipeline(StandardScaler(), MLPClassifier(random_state=42, hidden_layer_sizes=(100,50)))
}

for m in models.values():
    m.fit(X_train, y_train)

model_metrics = {}
for nm, m in models.items():
    y_pred = m.predict(X_test)
    model_metrics[nm] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred)
    }

# ─── Helper Functions ────────────────────────────────────────────────────────
def send_alert_email(subject, message, recipient=None):
    cfg = {
        'sender':       'volcano.monitor@example.com',
        'password':     'email_password',
        'smtp_server':  'smtp.example.com',
        'smtp_port':    587,
        'admin_email':  'admin@example.com'
    }
    try:
        to = recipient or cfg['admin_email']
        msg = smtplib.SMTP(cfg['smtp_server'], cfg['smtp_port'])
        msg.starttls()
        msg.login(cfg['sender'], cfg['password'])
        full = f"From: {cfg['sender']}\r\nTo: {to}\r\nSubject: {subject}\r\n\r\n{message}"
        msg.sendmail(cfg['sender'], to, full)
        msg.quit()
        app.logger.info(f"Alert email sent to {to}")
    except Exception as e:
        app.logger.error(f"Email failed: {e}")

def generate_plot(features):
    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(12,5))
    main = features[:3]
    labels = ['Earthquake','Gases','Swelling']
    thresh = [THRESHOLDS['earthquake'], THRESHOLDS['gas'], THRESHOLDS['swelling']]
    colors = ['red' if v>t else 'green' for v,t in zip(main,thresh)]
    ax1.bar(labels, main, color=colors)
    for i,(v,t) in enumerate(zip(main,thresh)):
        ax1.axhline(t, linestyle='--', color='black')
        ax1.text(i, v+0.1, f"{v:.2f}", ha='center')
    ax1.set_title("Main Indicators")

    extra = features[3:]
    e_labels = ['Temperature','Seismic E','Deformation']
    e_thresh = [400,5e5,10]
    colors = ['red' if v>t else 'green' for v,t in zip(extra,e_thresh)]
    ax2.bar(e_labels, extra, color=colors)
    for i,(v,t) in enumerate(zip(extra,e_thresh)):
        ax2.axhline(t, linestyle='--', color='black')
        ax2.text(i, v+0.1, f"{v:.2f}", ha='center')
    ax2.set_title("Additional Indicators")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return data

def check_anomalies(f):
    a=[]
    if f[0]>10: a.append(f"Extreme EQ {f[0]:.2f}")
    elif f[0]>THRESHOLDS['earthquake']:
        a.append(f"High EQ {f[0]:.2f}")
    if f[1]>120: a.append(f"Dangerous gas {f[1]:.2f}")
    elif f[1]>THRESHOLDS['gas']:
        a.append(f"Elevated gas {f[1]:.2f}")
    if f[2]>8: a.append(f"Critical swelling {f[2]:.2f}")
    elif f[2]>THRESHOLDS['swelling']:
        a.append(f"Significant swelling {f[2]:.2f}")
    if f[3]>600: a.append(f"Dangerous temp {f[3]:.2f}")
    if f[4]>1e6: a.append(f"High seismic {f[4]:.2e}")
    if f[5]>20: a.append(f"Extreme deformation {f[5]:.2f}")
    return a

def save_prediction_to_history(user_id, feats, preds):
    hist_path = 'historical_data.json'
    try:
        with open(hist_path,'r') as f: hist = json.load(f)
    except: hist = {'features':[], 'labels':[], 'timestamps':[]}
    hist['features'].append(feats)
    hist['labels'].append(int(any(p['prediction']==1 for p in preds.values())))
    hist['timestamps'].append(datetime.utcnow().isoformat())
    with open(hist_path,'w') as f: json.dump(hist,f)

# ─── Periodic Jobs ───────────────────────────────────────────────────────────
def retrain_models():
    try:
        with open('historical_data.json','r') as f:
            hist = json.load(f)
    except:
        return
    if len(hist['features']) > 100:
        X_all = np.vstack([X_base, np.array(hist['features'])])
        y_all = np.concatenate([y_base, np.array(hist['labels'])])
        Xtr, Xte, ytr, yte = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
        for m in models.values(): m.fit(Xtr, ytr)
        for nm,m in models.items():
            yp = m.predict(Xte)
            model_metrics[nm].update({
                'accuracy': accuracy_score(yte, yp),
                'precision': precision_score(yte, yp),
                'recall': recall_score(yte, yp),
                'f1': f1_score(yte, yp)
            })
        app.logger.info("Retrained with new data")
    else:
        app.logger.debug("Not enough new data to retrain")

def monitor_system_health():
    cpu = psutil.cpu_percent()
    mem = psutil.virtual_memory().percent
    disk = psutil.disk_usage('/').percent
    net = sum(psutil.net_io_counters()[:2]) / 1024**2
    SYSTEM_CPU.observe(cpu)
    SYSTEM_MEMORY.observe(psutil.virtual_memory().used)
    h = SystemHealth(
        cpu_usage=cpu,
        memory_usage=mem,
        disk_usage=disk,
        network_usage=net,
        active_users=User.query.filter_by(is_active=True).count(),
        predictions_count=Prediction.query.count(),
        alerts_count=Alert.query.count()
    )
    db.session.add(h)
    db.session.commit()

sched = BackgroundScheduler(daemon=True)
sched.add_job(retrain_models, 'interval', hours=24)
sched.add_job(monitor_system_health, 'interval', minutes=5)
sched.start()
atexit.register(lambda: sched.shutdown())

# ─── JWT & Auth Routes ───────────────────────────────────────────────────────
@app.route('/api/auth/register', methods=['POST'])
def api_register():
    d = request.get_json() or {}
    if not all(k in d for k in ('username','email','password')):
        return {'error':'Missing fields'}, 400
    if User.query.filter_by(username=d['username']).first():
        return {'error':'Username exists'}, 400
    if User.query.filter_by(email=d['email']).first():
        return {'error':'Email exists'}, 400
    pwd = generate_password_hash(d['password'])
    u = User(username=d['username'], email=d['email'], password_hash=pwd,
             organization=d.get('organization'))
    db.session.add(u); db.session.commit()
    tok = create_access_token(identity=u.id)
    return {'access_token':tok}, 201

@app.route('/api/auth/login', methods=['POST'])
def api_login():
    d = request.get_json() or {}
    if 'username' not in d or 'password' not in d:
        return {'error':'Required'}, 400
    u = User.query.filter_by(username=d['username']).first()
    if not u or not check_password_hash(u.password_hash, d['password']):
        return {'error':'Bad creds'}, 401
    u.last_login = datetime.utcnow()
    db.session.commit()
    return {'access_token': create_access_token(identity=u.id)}, 200

# ─── REST API Resources ─────────────────────────────────────────────────────
class PredictionResource(Resource):
    @jwt_required()
    def post(self):
        data = request.get_json() or {}
        feats = data.get('features')
        if not feats:
            return {'error':'features required'}, 400
        mdl = data.get('model','rf')
        if mdl not in models:
            return {'error':'unknown model'}, 400

        start = time.time()
        proba = models[mdl].predict_proba([feats])[0]
        pred  = int(proba[1] > 0.5)
        info  = {'prediction':pred, 'probability':float(proba[1])}
        PREDICTION_LATENCY.observe(time.time()-start)
        PREDICTION_COUNTER.inc()

        anomalies = check_anomalies(feats)
        plot_data = generate_plot(feats)
        save_prediction_to_history(get_jwt_identity(), feats, info)

        p = Prediction(
            user_id=get_jwt_identity(), features=feats,
            predictions=info, anomalies=anomalies,
            plot_url=plot_data, model_used=mdl,
            confidence_score=info['probability']
        )
        db.session.add(p); db.session.commit()
        return info, 200

class ModelResource(Resource):
    @jwt_required()
    def get(self, model_name):
        if model_name not in model_metrics:
            return {'error':'Not found'}, 404
        return {'metrics':model_metrics[model_name]}, 200

class AlertResource(Resource):
    @jwt_required()
    def get(self):
        u = get_jwt_identity()
        alerts = Alert.query.filter_by(user_id=u, is_read=False).order_by(Alert.timestamp.desc()).all()
        return {'alerts':[{
            'id':a.id,'severity':a.severity,
            'message':a.message,'timestamp':a.timestamp.isoformat(),
            'type':a.alert_type
        } for a in alerts]}, 200

    @jwt_required()
    def post(self):
        data = request.get_json() or {}
        ids = data.get('alert_ids')
        if not ids:
            return {'error':'IDs required'}, 400
        Alert.query.filter(Alert.user_id==get_jwt_identity(), Alert.id.in_(ids))\
             .update({'is_read':True}, synchronize_session=False)
        db.session.commit()
        return {'message':'Marked read'}, 200

class SystemHealthResource(Resource):
    @jwt_required()
    def get(self):
        if current_user.role != 'admin':
            return {'error':'admin only'}, 403
        h = SystemHealth.query.order_by(SystemHealth.timestamp.desc()).first()
        if not h:
            return {'error':'No data'}, 404
        return {
            'cpu':h.cpu_usage,'mem':h.memory_usage,'disk':h.disk_usage,
            'net':h.network_usage,'active_users':h.active_users,
            'preds':h.predictions_count,'alerts':h.alerts_count,
            'ts':h.timestamp.isoformat()
        }, 200

api.add_resource(PredictionResource,      '/api/predict')
api.add_resource(ModelResource,           '/api/models/<string:model_name>')
api.add_resource(AlertResource,           '/api/alerts')
api.add_resource(SystemHealthResource,    '/api/system/health')

@app.route('/metrics')
def metrics():
    return generate_latest()

# ─── Web Routes & Templates (inline for brevity) ──────────────────────────────
NAV_MENU = '''
<nav class="navbar navbar-expand-lg navbar-dark bg-dark mb-4">
    <div class="container">
        <a class="navbar-brand" href="/dashboard">Volcano Monitor</a>
        <button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#navbarNav">
            <span class="navbar-toggler-icon"></span>
        </button>
        <div class="collapse navbar-collapse" id="navbarNav">
            <ul class="navbar-nav">
                <li class="nav-item">
                    <a class="nav-link" href="/dashboard">Dashboard</a>
                </li>
                <li class="nav-item">
                    <a class="nav-link" href="/predict">Make Prediction</a>
                </li>
                <li class="nav-item">
                    <a class="nav-link" href="/history">History</a>
                </li>
                <li class="nav-item">
                    <a class="nav-link" href="/models">Models</a>
                </li>
            </ul>
        </div>
    </div>
</nav>
'''

DASHBOARD_TEMPLATE = NAV_MENU + '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Volcano Monitoring Dashboard</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.0/font/bootstrap-icons.css">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body { background-color: #f8f9fc; font-family: 'Nunito', sans-serif; }
        .hero-section {
            background: linear-gradient(rgba(0, 0, 0, 0.6), rgba(0, 0, 0, 0.6)), url('https://images.unsplash.com/photo-1614313913007-45c881319f5f?ixlib=rb-4.0.3');
            background-size: cover;
            background-position: center;
            color: white;
            padding: 100px 0;
            margin-bottom: 30px;
        }
        .stat-card {
            border-radius: 15px;
            transition: transform 0.3s;
            margin-bottom: 20px;
        }
        .stat-card:hover { transform: translateY(-5px); }
        .chart-container {
            background: white;
            border-radius: 15px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 0 15px rgba(0,0,0,0.1);
        }
    </style>
</head>
<body>
    <div class="hero-section text-center">
        <div class="container">
            <h1 class="display-4 mb-4">Volcano Monitoring System</h1>
            <p class="lead">Real-time monitoring and prediction of volcanic activity</p>
        </div>
    </div>

    <div class="container">
        <div class="row mb-4">
            <div class="col-md-3">
                <div class="card stat-card bg-primary text-white">
                    <div class="card-body">
                        <h5 class="card-title">Total Predictions</h5>
                        <h2 class="card-text">{{ predictions|length }}</h2>
                        <i class="bi bi-graph-up"></i>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card stat-card bg-success text-white">
                    <div class="card-body">
                        <h5 class="card-title">Safe Status</h5>
                        <h2 class="card-text">{{ predictions|selectattr('predictions', 'none')|list|length }}</h2>
                        <i class="bi bi-check-circle"></i>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card stat-card bg-warning text-white">
                    <div class="card-body">
                        <h5 class="card-title">Warnings</h5>
                        <h2 class="card-text">{{ alert_count }}</h2>
                        <i class="bi bi-exclamation-triangle"></i>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card stat-card bg-info text-white">
                    <div class="card-body">
                        <h5 class="card-title">Active Models</h5>
                        <h2 class="card-text">6</h2>
                        <i class="bi bi-cpu"></i>
                    </div>
                </div>
            </div>
        </div>

        <div class="row">
            <div class="col-md-8">
                <div class="chart-container">
                    <h4>Recent Activity</h4>
                    <canvas id="activityChart"></canvas>
                </div>
                <div class="card">
                    <div class="card-header">
                        <h5 class="mb-0">Recent Predictions</h5>
                    </div>
                    <div class="card-body">
                        <div class="table-responsive">
                            <table class="table">
                                <thead>
                                    <tr>
                                        <th>Time</th>
                                        <th>Status</th>
                                        <th>Confidence</th>
                                        <th>Details</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {% for pred in predictions %}
                                    <tr>
                                        <td>{{ pred.timestamp }}</td>
                                        <td>
                                            {% if pred.predictions.rf.prediction == 1 %}
                                            <span class="badge bg-danger">Warning</span>
                                            {% else %}
                                            <span class="badge bg-success">Safe</span>
                                            {% endif %}
                                        </td>
                                        <td>{{ "%.1f"|format(pred.predictions.rf.probability * 100) }}%</td>
                                        <td>
                                            <button class="btn btn-sm btn-primary" data-bs-toggle="modal" data-bs-target="#predictionModal{{ loop.index }}">
                                                View
                                            </button>
                                        </td>
                                    </tr>
                                    {% endfor %}
                                </tbody>
                            </table>
                        </div>
                    </div>
                </div>
            </div>
            <div class="col-md-4">
                <img src="https://images.unsplash.com/photo-1614313913007-45c881319f5f?ixlib=rb-4.0.3" class="img-fluid rounded mb-4" alt="Volcano">
                <div class="card alert-card">
                    <div class="card-header bg-danger text-white">
                        <h5 class="mb-0">Active Alerts</h5>
                    </div>
                    <div class="card-body">
                        {% if alert_count > 0 %}
                            <div class="alert alert-danger">
                                <i class="bi bi-exclamation-triangle-fill"></i>
                                {{ alert_count }} active warnings
                            </div>
                        {% else %}
                            <div class="alert alert-success">
                                <i class="bi bi-check-circle-fill"></i>
                                No active warnings
                            </div>
                        {% endif %}
                    </div>
                </div>
                <div class="chart-container">
                    <h4>Model Performance</h4>
                    <canvas id="modelChart"></canvas>
                </div>
            </div>
        </div>
    </div>

    {% for pred in predictions %}
    <div class="modal fade" id="predictionModal{{ loop.index }}" tabindex="-1">
        <div class="modal-dialog modal-lg">
            <div class="modal-content">
                <div class="modal-header">
                    <h5 class="modal-title">Prediction Details</h5>
                    <button type="button" class="btn-close" data-bs-dismiss="modal"></button>
                </div>
                <div class="modal-body">
                    <div class="row">
                        <div class="col-md-6">
                            <h6>Features</h6>
                            <ul class="list-group">
                                <li class="list-group-item">Earthquake: {{ "%.2f"|format(pred.features[0]) }}</li>
                                <li class="list-group-item">Gas: {{ "%.2f"|format(pred.features[1]) }}</li>
                                <li class="list-group-item">Swelling: {{ "%.2f"|format(pred.features[2]) }}</li>
                                <li class="list-group-item">Temperature: {{ "%.2f"|format(pred.features[3]) }}</li>
                            </ul>
                        </div>
                        <div class="col-md-6">
                            <h6>Model Predictions</h6>
                            <ul class="list-group">
                                {% for name, p in pred.predictions.items() %}
                                <li class="list-group-item">
                                    {{ p.model_name }}: 
                                    {% if p.prediction == 1 %}
                                    <span class="badge bg-danger">Warning</span>
                                    {% else %}
                                    <span class="badge bg-success">Safe</span>
                                    {% endif %}
                                    ({{ "%.1f"|format(p.probability * 100) }}%)
                                </li>
                                {% endfor %}
                            </ul>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    {% endfor %}

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        const activityCtx = document.getElementById('activityChart').getContext('2d');
        new Chart(activityCtx, {
            type: 'line',
            data: {
                labels: {{ predictions|map(attribute='timestamp')|list|tojson }},
                datasets: [{
                    label: 'Earthquake Magnitude',
                    data: {{ predictions|map(attribute='features')|map(attribute='0')|list|tojson }},
                    borderColor: 'rgb(255, 99, 132)',
                    tension: 0.1
                }, {
                    label: 'Gas Level',
                    data: {{ predictions|map(attribute='features')|map(attribute='1')|list|tojson }},
                    borderColor: 'rgb(54, 162, 235)',
                    tension: 0.1
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: {
                        position: 'top',
                    }
                }
            }
        });

        const modelCtx = document.getElementById('modelChart').getContext('2d');
        new Chart(modelCtx, {
            type: 'radar',
            data: {
                labels: ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
                datasets: [{
                    label: 'Random Forest',
                    data: [0.95, 0.92, 0.94, 0.93],
                    fill: true,
                    backgroundColor: 'rgba(54, 162, 235, 0.2)',
                    borderColor: 'rgb(54, 162, 235)',
                    pointBackgroundColor: 'rgb(54, 162, 235)',
                    pointBorderColor: '#fff',
                    pointHoverBackgroundColor: '#fff',
                    pointHoverBorderColor: 'rgb(54, 162, 235)'
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: {
                        position: 'top',
                    }
                }
            }
        });
    </script>
</body>
</html>
'''

PREDICTION_FORM_TEMPLATE = NAV_MENU + '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Make Prediction - Volcano Monitoring</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body>
    <div class="container mt-5">
        <h2>Make a New Prediction</h2>
        <form method="POST" class="mt-4">
            <div class="row">
                <div class="col-md-6">
                    <div class="mb-3">
                        <label for="earthquake" class="form-label">Earthquake Magnitude</label>
                        <input type="number" step="0.1" class="form-control" id="earthquake" name="earthquake" required>
                    </div>
                    <div class="mb-3">
                        <label for="gas" class="form-label">Gas Level (ppm)</label>
                        <input type="number" step="0.1" class="form-control" id="gas" name="gas" required>
                    </div>
                    <div class="mb-3">
                        <label for="swelling" class="form-label">Ground Swelling (cm)</label>
                        <input type="number" step="0.1" class="form-control" id="swelling" name="swelling" required>
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="mb-3">
                        <label for="temperature" class="form-label">Temperature (°C)</label>
                        <input type="number" step="0.1" class="form-control" id="temperature" name="temperature" required>
                    </div>
                    <div class="mb-3">
                        <label for="seismic_energy" class="form-label">Seismic Energy (J)</label>
                        <input type="number" step="0.1" class="form-control" id="seismic_energy" name="seismic_energy" required>
                    </div>
                    <div class="mb-3">
                        <label for="deformation" class="form-label">Deformation (mm)</label>
                        <input type="number" step="0.1" class="form-control" id="deformation" name="deformation" required>
                    </div>
                </div>
            </div>
            <button type="submit" class="btn btn-primary">Make Prediction</button>
        </form>
    </div>
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
'''

PREDICTION_RESULT_TEMPLATE = NAV_MENU + '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Prediction Results - Volcano Monitoring</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body>
    <div class="container mt-5">
        <h2>Prediction Results</h2>
        
        {% if anomalies %}
        <div class="alert alert-warning mt-4">
            <h4>Anomalies Detected:</h4>
            <ul>
                {% for anomaly in anomalies %}
                <li>{{ anomaly }}</li>
                {% endfor %}
            </ul>
        </div>
        {% endif %}
        
        <div class="row mt-4">
            <div class="col-md-6">
                <h3>Model Predictions</h3>
                <div class="table-responsive">
                    <table class="table">
                        <thead>
                            <tr>
                                <th>Model</th>
                                <th>Prediction</th>
                                <th>Confidence</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for name, pred in predictions.items() %}
                            <tr>
                                <td>{{ pred.model_name }}</td>
                                <td>
                                    {% if pred.prediction == 1 %}
                                    <span class="badge bg-danger">Eruption Likely</span>
                                    {% else %}
                                    <span class="badge bg-success">No Eruption</span>
                                    {% endif %}
                                </td>
                                <td>{{ "%.2f"|format(pred.probability * 100) }}%</td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>
                </div>
            </div>
            <div class="col-md-6">
                <h3>Visualization</h3>
                <img src="data:image/png;base64,{{ plot_url }}" class="img-fluid" alt="Feature Visualization">
            </div>
        </div>
        
        <div class="mt-4">
            <a href="/predict" class="btn btn-primary">Make Another Prediction</a>
            <a href="/history" class="btn btn-secondary">View History</a>
        </div>
    </div>
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
'''

HISTORY_TEMPLATE = NAV_MENU + '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Prediction History - Volcano Monitoring</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body>
    <div class="container mt-5">
        <h2>Prediction History</h2>
        
        {% if predictions %}
        <div class="table-responsive mt-4">
            <table class="table">
                <thead>
                    <tr>
                        <th>Date</th>
                        <th>Features</th>
                        <th>Predictions</th>
                        <th>Actions</th>
                    </tr>
                </thead>
                <tbody>
                    {% for pred in predictions %}
                    <tr>
                        <td>{{ pred.timestamp }}</td>
                        <td>
                            <ul class="list-unstyled">
                                <li>Earthquake: {{ "%.2f"|format(pred.features[0]) }}</li>
                                <li>Gas: {{ "%.2f"|format(pred.features[1]) }}</li>
                                <li>Swelling: {{ "%.2f"|format(pred.features[2]) }}</li>
                            </ul>
                        </td>
                        <td>
                            {% for name, p in pred.predictions.items() %}
                            <div>
                                {{ p.model_name }}: 
                                {% if p.prediction == 1 %}
                                <span class="badge bg-danger">Eruption</span>
                                {% else %}
                                <span class="badge bg-success">No Eruption</span>
                                {% endif %}
                                ({{ "%.2f"|format(p.probability * 100) }}%)
                            </div>
                            {% endfor %}
                        </td>
                        <td>
                            <a href="/predict?id={{ pred.id }}" class="btn btn-sm btn-primary">View Details</a>
                        </td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
        {% else %}
        <div class="alert alert-info mt-4">
            No predictions found in history.
        </div>
        {% endif %}
        
        <div class="mt-4">
            <a href="/predict" class="btn btn-primary">Make New Prediction</a>
        </div>
    </div>
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
'''

MODELS_TEMPLATE = NAV_MENU + '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Model Performance - Volcano Monitoring</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body>
    <div class="container mt-5">
        <h2>Model Performance</h2>
        
        <div class="row mt-4">
            {% for name, metrics in model_metrics.items() %}
            <div class="col-md-6 mb-4">
                <div class="card">
                    <div class="card-header">
                        <h3 class="card-title">{{ model_names[name] }}</h3>
                    </div>
                    <div class="card-body">
                        <div class="row">
                            <div class="col-6">
                                <h5>Accuracy</h5>
                                <div class="progress">
                                    <div class="progress-bar" role="progressbar" style="width: {{ metrics.accuracy * 100 }}%">
                                        {{ "%.2f"|format(metrics.accuracy * 100) }}%
                                    </div>
                                </div>
                            </div>
                            <div class="col-6">
                                <h5>Precision</h5>
                                <div class="progress">
                                    <div class="progress-bar bg-success" role="progressbar" style="width: {{ metrics.precision * 100 }}%">
                                        {{ "%.2f"|format(metrics.precision * 100) }}%
                                    </div>
                                </div>
                            </div>
                        </div>
                        <div class="row mt-3">
                            <div class="col-6">
                                <h5>Recall</h5>
                                <div class="progress">
                                    <div class="progress-bar bg-info" role="progressbar" style="width: {{ metrics.recall * 100 }}%">
                                        {{ "%.2f"|format(metrics.recall * 100) }}%
                                    </div>
                                </div>
                            </div>
                            <div class="col-6">
                                <h5>F1 Score</h5>
                                <div class="progress">
                                    <div class="progress-bar bg-warning" role="progressbar" style="width: {{ metrics.f1 * 100 }}%">
                                        {{ "%.2f"|format(metrics.f1 * 100) }}%
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            {% endfor %}
        </div>
    </div>
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
'''

@app.route('/')
def index():
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
def dashboard():
    recent = Prediction.query.order_by(Prediction.timestamp.desc()).limit(5).all()
    alert_count = sum(1 for p in recent if any(
        p.predictions.get(m,'') and p.predictions[m]['prediction']==1 
        for m in p.predictions))
    return render_template_string(DASHBOARD_TEMPLATE,
                                predictions=recent,
                                alert_count=alert_count)

@app.route('/predict', methods=['GET','POST'])
def predict():
    if request.method=='POST':
        feats = [float(request.form[f]) for f in (
            'earthquake','gas','swelling',
            'temperature','seismic_energy','deformation'
        )]
        preds = {}
        for nm,m in models.items():
            proba = m.predict_proba([feats])[0]
            pr    = int(proba[1]>0.5)
            preds[nm] = {
                'model_name':MODEL_NAMES[nm],
                'prediction':pr,
                'probability':float(proba[1])
            }
        anomalies = check_anomalies(feats)
        plot_data = generate_plot(feats)
        save_prediction_to_history(None, feats, preds)
        p = Prediction(
            user_id=current_user.id if current_user.is_authenticated else None,
            features=feats,
            predictions=preds, 
            anomalies=anomalies,
            plot_url=plot_data, 
            model_used='rf',
            confidence_score=preds['rf']['probability']
        )
        db.session.add(p); db.session.commit()
        if any(v['prediction']==1 for v in preds.values()):
            msg = "\n".join(anomalies) or "No anomalies"
            send_alert_email("Eruption Predicted!", msg)
        return render_template_string(
            PREDICTION_RESULT_TEMPLATE,
            features=feats, predictions=preds,
            anomalies=anomalies, plot_url=plot_data
        )
    return render_template_string(PREDICTION_FORM_TEMPLATE)

@app.route('/history')
def history():
    preds = Prediction.query.order_by(Prediction.timestamp.desc()).all()
    return render_template_string(HISTORY_TEMPLATE, predictions=preds)

@app.route('/models')
def models_view():
    return render_template_string(MODELS_TEMPLATE,
                                model_metrics=model_metrics,
                                model_names=MODEL_NAMES)

def open_browser():
    webbrowser.open_new('http://127.0.0.1:5000/')

if __name__ == '__main__':
    Timer(1, open_browser).start()
    app.run(debug=True)
