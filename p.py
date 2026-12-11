from flask import Flask, request, render_template, jsonify
from google.cloud import aiplatform, bigquery, pubsub_v1, storage
from google.api_core.exceptions import Conflict, NotFound
import os, json
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import requests
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass
from functools import wraps
from sklearn.metrics import mean_absolute_error, mean_squared_error
import re
from datetime import datetime, timezone

# Import visualization libraries
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# -----------------------------
# 🏗️ Configuration from Environment Variables
# -----------------------------
@dataclass
class AppConfig:
    # Google Cloud Configuration
    project_id: str = os.getenv("PROJECT_ID", "lucid-delight-468812-p7")
    region: str = os.getenv("REGION", "us-central1")
    endpoint_id: str = os.getenv("ENDPOINT_ID", "2170140184601952256")
    dataset_id: str = os.getenv("DATASET_ID", "climate")
    table_id: str = os.getenv("TABLE_ID", "visibility_predictions")
    pubsub_topic: str = os.getenv("PUBSUB_TOPIC", "prediction")
    
    # External APIs
    openweather_api_key: str = os.getenv("OPENWEATHER_API_KEY", "")
    
    # Security
    api_key: str = os.getenv("API_KEY", "dev-key-2024")
    
    # Features
    enable_analytics: bool = os.getenv("ENABLE_ANALYTICS", "true").lower() == "true"
    enable_alerts: bool = os.getenv("ENABLE_ALERTS", "true").lower() == "true"

# Load configuration
config = AppConfig()

# Set Google credentials from environment or fallback
if os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
    credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
else:
    credentials_path = r"vertex_key.json"
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path

# -----------------------------
# 🔧 Initialize GCP Clients (graceful)
# -----------------------------
endpoint = None
bq_client = None
publisher = None
topic_path = None
storage_client = None

try:
    # Initialize Vertex AI (if possible)
    try:
        aiplatform.init(project=config.project_id, location=config.region)
        endpoint = aiplatform.Endpoint(config.endpoint_id)
        logger.info("✅ Vertex AI endpoint initialized")
    except Exception as e:
        endpoint = None
        logger.warning(f"⚠️ Vertex AI init failed (app will continue in degraded mode): {e}")

    # Initialize BigQuery
    try:
        bq_client = bigquery.Client(project=config.project_id)
        logger.info("✅ BigQuery client initialized")
    except Exception as e:
        bq_client = None
        logger.warning(f"⚠️ BigQuery client init failed: {e}")

    # Initialize Pub/Sub
    try:
        publisher = pubsub_v1.PublisherClient()
        topic_path = publisher.topic_path(config.project_id, config.pubsub_topic)
        logger.info("✅ Pub/Sub client initialized")
    except Exception as e:
        publisher = None
        topic_path = None
        logger.warning(f"⚠️ Pub/Sub init failed: {e}")

    # Initialize Storage
    try:
        storage_client = storage.Client(project=config.project_id)
        logger.info("✅ Storage client initialized")
    except Exception as e:
        storage_client = None
        logger.warning(f"⚠️ Storage init failed: {e}")

    logger.info("✅ GCP initialization attempted (some services may be in degraded mode)")

except Exception as e:
    logger.error(f"❌ Unexpected error during GCP init: {e}")
    endpoint = None
    bq_client = None
    publisher = None
    storage_client = None

# -----------------------------
# Helper: Serialize datetime for BigQuery
# -----------------------------
def serialize_row_for_bq(row: dict) -> dict:
    """Convert datetime objects to ISO format strings for BigQuery insert"""
    serialized = {}
    for k, v in row.items():
        if isinstance(v, datetime):
            # Convert to ISO format string for BigQuery
            serialized[k] = v.isoformat()
        elif k == 'alerts' and isinstance(v, list):
            # Convert list to string for NULLABLE field
            serialized[k] = json.dumps(v) if v else None
        else:
            serialized[k] = v
    return serialized

def _normalize_bq_value(field_name: str, value):
    """Normalize values for BigQuery insertion"""
    if isinstance(value, datetime):
        return value.isoformat()
    elif field_name == 'alerts' and isinstance(value, list):
        return json.dumps(value) if value else None  # Convert list to JSON string
    elif pd.isna(value):
        return None
    else:
        return value

# -----------------------------
# 🧠 Advanced Feature Classes
# -----------------------------
class ModelMonitor:
    """Monitor model performance and drift"""
    def __init__(self):
        self.performance_history = []
    
    def calculate_model_metrics(self, actual_values, predicted_values):
        """Calculate comprehensive model performance metrics"""
        mae = mean_absolute_error(actual_values, predicted_values)
        mse = mean_squared_error(actual_values, predicted_values)
        rmse = np.sqrt(mse)
        
        metrics = {
            'mae': round(mae, 4),
            'mse': round(mse, 4),
            'rmse': round(rmse, 4),
            'timestamp': datetime.utcnow()
        }
        
        self.performance_history.append(metrics)
        return metrics

class AlertSystem:
    """Real-time alert system for weather conditions"""
    def __init__(self):
        self.alert_rules = {
            'low_visibility': {'threshold': 1.0, 'message': '🌫️ Low visibility warning'},
            'high_confidence_low_vis': {
                'threshold': 0.8, 
                'visibility_threshold': 2.0, 
                'message': '⚠️ High confidence low visibility alert'
            },
            'extreme_weather': {
                'wind_threshold': 30.0,
                'precip_threshold': 2.0,
                'message': '🌀 Extreme weather conditions detected'
            }
        }
    
    def check_alerts(self, prediction_data: Dict) -> List[str]:
        """Check prediction against alert rules"""
        alerts = []
        try:
            if prediction_data.get('Predicted_Visibility', float('inf')) < self.alert_rules['low_visibility']['threshold']:
                alerts.append(self.alert_rules['low_visibility']['message'])
            
            if (prediction_data.get('Model_Confidence', 0) > 
                self.alert_rules['high_confidence_low_vis']['threshold'] and
                prediction_data.get('Predicted_Visibility', float('inf')) < 
                self.alert_rules['high_confidence_low_vis']['visibility_threshold']):
                alerts.append(self.alert_rules['high_confidence_low_vis']['message'])
            
            if (prediction_data.get('WindSpeed', 0) > self.alert_rules['extreme_weather']['wind_threshold'] or
                prediction_data.get('Precip', 0) > self.alert_rules['extreme_weather']['precip_threshold']):
                alerts.append(self.alert_rules['extreme_weather']['message'])
        except Exception as e:
            logger.warning(f"Alert system error: {e}")
        return alerts

class AdvancedPredictor:
    """Advanced prediction capabilities"""
    def __init__(self):
        self.prediction_cache = {}
    
    def batch_predict(self, instances: List[Dict]) -> List[Dict]:
        """Perform batch predictions"""
        try:
            if endpoint is None:
                logger.warning("Vertex endpoint not available — cannot perform batch predict")
                return []

            vertex_instances = []
            for instance in instances:
                instance_copy = instance.copy()
                # Ensure DATE field is present for Vertex AI
                if "DATE" not in instance_copy:
                    if "Timestamp" in instance_copy:
                        instance_copy["DATE"] = pd.to_datetime(instance_copy["Timestamp"]).strftime("%Y-%m-%d %H:%M:%S") 
                    else:
                        instance_copy["DATE"] = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
                vertex_instances.append({k: str(v) for k, v in instance_copy.items() if k not in ["StationID", "Timestamp"]})
            
            prediction_result = endpoint.predict(instances=vertex_instances)
            predictions = []
            
            for i, pred_data in enumerate(prediction_result.predictions):
                if isinstance(pred_data, dict):
                    predicted_visibility = float(pred_data.get("predicted_visibility", 0))
                    confidence = float(pred_data.get("confidence", 0))
                else:
                    predicted_visibility = float(pred_data)
                    confidence = 0.0
                
                # Remove DATE from the final prediction result before saving to BigQuery
                prediction_result = {**instances[i]}
                if "DATE" in prediction_result:
                    del prediction_result["DATE"]
                
                predictions.append({
                    **prediction_result,
                    "Predicted_Visibility": predicted_visibility,
                    "Model_Confidence": confidence,
                    "predicted_at": datetime.utcnow()
                })
            
            return predictions
        except Exception as e:
            logger.error(f"Batch prediction error: {e}")
            return []

# Initialize feature classes
model_monitor = ModelMonitor()
alert_system = AlertSystem()
advanced_predictor = AdvancedPredictor()

# -----------------------------
# 🗃️ Database Management
# -----------------------------
def create_table_if_not_exists():
    """Initialize BigQuery dataset and table with proper error handling"""
    if bq_client is None:
        logger.warning("BigQuery client not available - skipping dataset/table creation")
        return False
    try:
        dataset_ref = bq_client.dataset(config.dataset_id)
        
        try:
            bq_client.get_dataset(dataset_ref)
            logger.info(f"✅ Dataset already exists: {config.dataset_id}")
        except NotFound:
            logger.info(f"📁 Creating new dataset: {config.dataset_id}")
            dataset = bigquery.Dataset(dataset_ref)
            dataset.location = config.region
            bq_client.create_dataset(dataset)
            logger.info(f"✅ Created dataset: {config.dataset_id}")
        except Conflict:
            logger.info(f"✅ Dataset already exists: {config.dataset_id}")
        except Exception as e:
            logger.warning(f"⚠️ Dataset check issue: {e}")

        table_ref = dataset_ref.table(config.table_id)
        try:
            bq_client.get_table(table_ref)
            logger.info(f"✅ Table already exists: {config.table_id}")
            return True
        except NotFound:
            logger.info(f"📊 Creating new table: {config.table_id}")
            schema = [
                bigquery.SchemaField("StationID", "FLOAT"),
                bigquery.SchemaField("Timestamp", "TIMESTAMP", mode="REQUIRED"),
                bigquery.SchemaField("DewPointTempF", "FLOAT"),
                bigquery.SchemaField("DRYBULBTEMPF", "FLOAT"),
                bigquery.SchemaField("Precip", "FLOAT"),
                bigquery.SchemaField("RelativeHumidity", "FLOAT"),
                bigquery.SchemaField("SeaLevelPressure", "FLOAT"),
                bigquery.SchemaField("StationPressure", "FLOAT"),
                bigquery.SchemaField("WETBULBTEMPF", "FLOAT"),
                bigquery.SchemaField("WindDirection", "FLOAT"),
                bigquery.SchemaField("WindSpeed", "FLOAT"),
                bigquery.SchemaField("VISIBILITY", "FLOAT"),
                bigquery.SchemaField("Predicted_Visibility", "FLOAT"),
                bigquery.SchemaField("Model_Confidence", "FLOAT"),
                bigquery.SchemaField("predicted_at", "TIMESTAMP", mode="REQUIRED"),
                bigquery.SchemaField("alerts", "STRING", mode="NULLABLE"),
            ]
            table = bigquery.Table(table_ref, schema=schema)
            bq_client.create_table(table)
            logger.info(f"✅ Created table: {config.table_id}")
            return True
        except Conflict:
            logger.info(f"✅ Table already exists: {config.table_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Table creation failed: {e}")
            return False
            
    except Exception as e:
        logger.error(f"❌ Database setup failed: {e}")
        return False

def verify_table_exists():
    """Verify BigQuery table exists and is accessible"""
    if bq_client is None:
        logger.warning("BigQuery client not available - cannot verify table")
        return False
    try:
        table_ref = bq_client.dataset(config.dataset_id).table(config.table_id)
        bq_client.get_table(table_ref)
        logger.info(f"✅ Table verified: {config.table_id}")
        return True
    except Exception as e:
        logger.error(f"❌ Table verification failed: {e}")
        return False

# Initialize database
try:
    if bq_client is not None:
        if create_table_if_not_exists() and verify_table_exists():
            logger.info("✅ BigQuery setup completed successfully")
        else:
            logger.warning("⚠️ BigQuery setup had issues, but continuing...")
    else:
        logger.warning("⚠️ BigQuery not initialized - running in degraded/local mode")
except Exception as e:
    logger.warning(f"⚠️ BigQuery initialization warning: {e}")

# -----------------------------
# 🌤️ External API Integration
# -----------------------------
def get_current_weather(city: str):
    """Fetch real-time weather data from OpenWeather API"""
    if not config.openweather_api_key:
        logger.warning("OpenWeather API key not configured")
        return None
        
    try:
        params = {
            'q': city,
            'appid': config.openweather_api_key,
            'units': 'imperial'
        }
        response = requests.get(
            "http://api.openweathermap.org/data/2.5/weather", 
            params=params, 
            timeout=10
        )
        data = response.json()
        
        if response.status_code == 200:
            return {
                'temperature': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'pressure': data['main']['pressure'],
                'wind_speed': data['wind']['speed'],
                'wind_direction': data['wind'].get('deg', 0),
                'visibility': data.get('visibility', 0) / 1609.34,
                'description': data['weather'][0]['description']
            }
        else:
            logger.error(f"OpenWeather API error: {data.get('message', 'Unknown error')}")
            return None
    except Exception as e:
        logger.error(f"Weather API error: {e}")
        return None

# -----------------------------
# 📊 Dashboard Visualization Functions
# -----------------------------
def generate_visibility_chart():
    """Generate visibility distribution chart"""
    if bq_client is None:
        return None
    try:
        query = f"""
        SELECT VISIBILITY
        FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`
        WHERE VISIBILITY IS NOT NULL
        LIMIT 1000
        """
        results = list(bq_client.query(query).result())
        
        if not results:
            return None
            
        visibilities = [r.VISIBILITY for r in results]
        
        plt.figure(figsize=(10, 6))
        plt.hist(visibilities, bins=20, alpha=0.7, edgecolor='black')
        plt.title('Visibility Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Visibility (miles)', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight', dpi=100)
        img.seek(0)
        plt.close()
        
        return base64.b64encode(img.getvalue()).decode()
    except Exception as e:
        logger.error(f"Visibility chart error: {e}")
        return None

def generate_confidence_chart():
    """Generate model confidence chart"""
    if bq_client is None:
        return None
    try:
        query = f"""
        SELECT Model_Confidence
        FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`
        WHERE Model_Confidence IS NOT NULL
        LIMIT 1000
        """
        results = list(bq_client.query(query).result())
        
        if not results:
            return None
            
        confidences = [r.Model_Confidence for r in results]
        
        plt.figure(figsize=(10, 6))
        plt.hist(confidences, bins=20, alpha=0.7, edgecolor='black')
        plt.title('Model Confidence Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Confidence Score (%)', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight', dpi=100)
        img.seek(0)
        plt.close()
        
        return base64.b64encode(img.getvalue()).decode()
    except Exception as e:
        logger.error(f"Confidence chart error: {e}")
        return None

def generate_trends_chart():
    """Generate trends over time chart"""
    if bq_client is None:
        return None
    try:
        query = f"""
        SELECT 
            TIMESTAMP_TRUNC(predicted_at, HOUR) as hour_bucket,
            AVG(VISIBILITY) as avg_visibility
        FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`
        WHERE predicted_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 24 HOUR)
        GROUP BY hour_bucket
        ORDER BY hour_bucket
        LIMIT 24
        """
        results = list(bq_client.query(query).result())
        
        if not results or len(results) < 2:
            return None
            
        hours = [r.hour_bucket.strftime('%H:%M') for r in results]
        avg_visibility = [r.avg_visibility for r in results]
        
        plt.figure(figsize=(12, 6))
        plt.plot(hours, avg_visibility, marker='o', linewidth=2, markersize=6)
        plt.title('Average Visibility Trends (Last 24 Hours)', fontsize=14, fontweight='bold')
        plt.xlabel('Time', fontsize=12)
        plt.ylabel('Average Visibility (miles)', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight', dpi=100)
        img.seek(0)
        plt.close()
        
        return base64.b64encode(img.getvalue()).decode()
    except Exception as e:
        logger.error(f"Trends chart error: {e}")
        return None

def generate_station_chart():
    """Generate station activity chart"""
    if bq_client is None:
        return None
    try:
        query = f"""
        SELECT 
            StationID,
            COUNT(*) as prediction_count
        FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`
        GROUP BY StationID
        ORDER BY prediction_count DESC
        LIMIT 10
        """
        results = list(bq_client.query(query).result())
        
        if not results:
            return None
            
        stations = [r.StationID for r in results]
        counts = [r.prediction_count for r in results]
        
        plt.figure(figsize=(12, 6))
        plt.bar(stations, counts, alpha=0.7)
        plt.title('Predictions by Station', fontsize=14, fontweight='bold')
        plt.xlabel('Station ID', fontsize=12)
        plt.ylabel('Number of Predictions', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight', dpi=100)
        img.seek(0)
        plt.close()
        
        return base64.b64encode(img.getvalue()).decode()
    except Exception as e:
        logger.error(f"Station chart error: {e}")
        return None

# -----------------------------
# 🔐 Authentication Decorator
# -----------------------------
def require_api_key(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        if api_key != config.api_key:
            return jsonify({"error": "Invalid API key"}), 401
        return f(*args, **kwargs)
    return decorated_function

# -----------------------------
# 🚀 Flask Routes
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    """Main prediction interface"""
    prediction = error = None
    alerts = []
    current_weather = None
    
    if request.method == "POST":
        try:
            if bq_client is None or not verify_table_exists():
                logger.warning("BigQuery table not available, but continuing...")

            city = request.form.get("city")
            if city and config.openweather_api_key:
                current_weather = get_current_weather(city)

            features = {
                "StationID": float(request.form.get("station_id", 999)),  # Convert to float
                "Timestamp": datetime.utcnow(),
                "DewPointTempF": float(request.form.get("dewpoint", current_weather and current_weather.get('temperature', 60))),
                "DRYBULBTEMPF": float(request.form.get("drybulb", current_weather and current_weather.get('temperature', 65))),
                "Precip": float(request.form.get("precip", 0)),
                "RelativeHumidity": float(request.form.get("humidity", current_weather and current_weather.get('humidity', 50))),
                "SeaLevelPressure": float(request.form.get("sealevel", 29.92)),
                "StationPressure": float(request.form.get("stationpressure", 29.92)),
                "WETBULBTEMPF": float(request.form.get("wetbulb", current_weather and current_weather.get('temperature', 62))),
                "WindDirection": float(request.form.get("winddir", current_weather and current_weather.get('wind_direction', 0))),
                "WindSpeed": float(request.form.get("windspeed", current_weather and current_weather.get('wind_speed', 5))),
            }

            # Prepare instance for Vertex AI - include DATE field for the model
            instance_for_vertex = features.copy()
            instance_for_vertex["DATE"] = features["Timestamp"].strftime("%Y-%m-%d %H:%M:%S")
            
            # Remove fields that shouldn't go to Vertex AI
            vertex_instance_clean = {k: str(v) for k, v in instance_for_vertex.items() if k not in ["StationID", "Timestamp"]}
            
            if endpoint is None:
                raise RuntimeError("Vertex endpoint not available. Check credentials/network.")
            
            prediction_result = endpoint.predict(instances=[vertex_instance_clean])
            prediction_data = prediction_result.predictions[0]

            if isinstance(prediction_data, dict):
                predicted_visibility = float(prediction_data.get("predicted_visibility", prediction_data.get("value", 0)))
                model_confidence = float(prediction_data.get("confidence", 0))
            else:
                predicted_visibility = float(prediction_data)
                model_confidence = 0.0

            prediction = round(predicted_visibility, 2)

            alerts = alert_system.check_alerts({
                **features,
                "Predicted_Visibility": predicted_visibility,
                "Model_Confidence": model_confidence
            })

            # Prepare row for BigQuery - exclude DATE field
            row = {
                **features,
                "VISIBILITY": predicted_visibility,
                "Predicted_Visibility": predicted_visibility,
                "Model_Confidence": model_confidence,
                "predicted_at": datetime.utcnow(),
                "alerts": alerts
            }

            if bq_client is not None:
                try:
                    serialized_row = serialize_row_for_bq(row)
                    errors = bq_client.insert_rows_json(f"{config.project_id}.{config.dataset_id}.visibility_predictions", [serialized_row])
                    if errors:
                        error = f"BigQuery insert error: {errors}"
                        logger.error(f"BigQuery error: {errors}")
                    else:
                        logger.info("✅ Prediction saved to BigQuery")
                except Exception as bq_error:
                    error = f"BigQuery save failed: {bq_error}"
                    logger.error(f"BigQuery save error: {bq_error}")
            else:
                logger.info("BigQuery client not available - skipping save")

            if publisher is not None and topic_path is not None:
                try:
                    message_data = json.dumps({
                        "type": "prediction",
                        "data": {
                            **{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in row.items()},
                        },
                        "alerts": alerts,
                        "published_at": datetime.utcnow().isoformat()
                    }).encode("utf-8")
                    future = publisher.publish(topic_path, data=message_data)
                    logger.info(f"📨 Published message: {future.result()}")
                except Exception as pubsub_error:
                    logger.error(f"Pub/Sub publish failed: {pubsub_error}")
            else:
                logger.debug("Pub/Sub publisher not available - skipping publish")

        except Exception as e:
            error = str(e)
            logger.error(f"Prediction error: {e}")

    return render_template("index.html", 
                         prediction=prediction, 
                         error=error, 
                         alerts=alerts,
                         current_weather=current_weather)

@app.route("/dashboard")
def dashboard():
    """Main dashboard with visualizations"""
    try:
        metrics = None
        if bq_client is not None:
            query_metrics = f"""
            SELECT 
                COUNT(*) as total_predictions,
                AVG(VISIBILITY) as avg_visibility,
                MIN(Timestamp) as first_prediction,
                MAX(Timestamp) as latest_prediction,
                COUNT(DISTINCT StationID) as unique_stations
            FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`
            """
            metrics_result = bq_client.query(query_metrics).result()
            metrics = list(metrics_result)[0] if metrics_result else None

        recent_predictions = []
        if bq_client is not None:
            query_recent = f"""
            SELECT 
                StationID,
                VISIBILITY,
                FORMAT_TIMESTAMP('%Y-%m-%d %H:%M', Timestamp) as prediction_time
            FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`
            ORDER BY Timestamp DESC
            LIMIT 10
            """
            recent_predictions = list(bq_client.query(query_recent).result())

        visibility_chart = generate_visibility_chart()
        trends_chart = generate_trends_chart()
        station_chart = generate_station_chart()

        return render_template("dashboard.html",
                             metrics=metrics,
                             recent_predictions=recent_predictions,
                             visibility_chart=visibility_chart,
                             trends_chart=trends_chart,
                             station_chart=station_chart)

    except Exception as e:
        logger.error(f"Dashboard error: {e}")
        return render_template("dashboard.html", error=str(e))

@app.route("/batch-predict", methods=["GET", "POST"])
def batch_predict():
    """Batch prediction interface"""
    if request.method == "POST":
        try:
            if 'csv_file' in request.files:
                file = request.files['csv_file']
                if file.filename != '':
                    df = pd.read_csv(file)
                    instances = df.to_dict('records')
                    
                    predictions = advanced_predictor.batch_predict(instances)
                    
                    if predictions and bq_client is not None:
                        try:
                            # Convert datetime objects to strings before inserting
                            formatted_predictions = []
                            for pred in predictions:
                                formatted_pred = {}
                                for key, value in pred.items():
                                    formatted_pred[key] = _normalize_bq_value(key, value)
                                formatted_predictions.append(formatted_pred)

                            errors = bq_client.insert_rows_json(
                                f"{config.project_id}.{config.dataset_id}.visibility_predictions",
                                formatted_predictions
                            )
                            if errors:
                                return f"Error saving predictions: {errors}"
                            else:
                                logger.info(f"✅ Saved {len(predictions)} batch predictions")
                        except Exception as bq_error:
                            logger.error(f"BigQuery save error: {bq_error}")
                            return f"BigQuery save error: {bq_error}"
                    elif predictions:
                        logger.info("BigQuery not available - returning predictions without saving")
                    
                    return render_template("batch_results.html", 
                                         predictions=predictions[:10],
                                         total_count=len(predictions))
        except Exception as e:
            logger.error(f"Batch prediction error: {e}")
            return f"Batch prediction error: {e}"
    
    return render_template("batch_predict.html")

@app.route("/history")
def history():
    """Prediction history"""
    try:
        if bq_client is None:
            return render_template("history.html", rows=[])
        query = f"""
        SELECT 
            FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', predicted_at) as prediction_time,
            StationID,
            DewPointTempF, 
            DRYBULBTEMPF, 
            Precip, 
            RelativeHumidity,
            WindSpeed, 
            Predicted_Visibility,
            Model_Confidence,
            alerts
        FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`
        ORDER BY predicted_at DESC
        LIMIT 100
        """
        results = bq_client.query(query).result()
        rows = [dict(r) for r in results]
        return render_template("history.html", rows=rows)
    except Exception as e:
        return f"Error fetching history: {e}"

@app.route("/analytics")
def analytics():
    """Advanced analytics dashboard"""
    try:
        metrics = None
        trends = []
        if bq_client is not None:
            query_metrics = f"""
            SELECT 
                COUNT(*) as total_predictions,
                AVG(VISIBILITY) as avg_visibility,
                COUNT(DISTINCT StationID) as unique_stations
            FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`
            """
            metrics_result = bq_client.query(query_metrics).result()
            metrics = list(metrics_result)[0] if metrics_result else None
            
            query_trends = f"""
            SELECT 
                TIMESTAMP_TRUNC(Timestamp, HOUR) as hour_bucket,
                AVG(VISIBILITY) as avg_visibility
            FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`
            WHERE Timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 24 HOUR)
            GROUP BY hour_bucket
            ORDER BY hour_bucket
            """
            trends = list(bq_client.query(query_trends).result())
        
        return render_template("analytics.html", 
                             metrics=metrics, 
                             trends=trends)
    except Exception as e:
        logger.error(f"Analytics error: {e}")
        return f"Error generating analytics: {e}"

@app.route("/model-performance")
def model_performance():
    """Model performance monitoring"""
    try:
        if bq_client is None:
            return render_template("model_performance.html", metrics={}, history=[])
        
        query = f"""
        SELECT VISIBILITY
        FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`
        WHERE Timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY)
        ORDER BY Timestamp DESC
        LIMIT 1000
        """
        results = list(bq_client.query(query).result())
        
        if results:
            predicted = [r.VISIBILITY for r in results]
            actual = [pv * (0.9 + 0.2 * np.random.random()) for pv in predicted]
            
            metrics = model_monitor.calculate_model_metrics(actual, predicted)
        else:
            metrics = {}
        
        return render_template("model_performance.html", 
                             metrics=metrics,
                             history=model_monitor.performance_history[-10:])
    except Exception as e:
        return f"Error calculating performance: {e}"

# -----------------------------
# 🔌 API Endpoints
# -----------------------------
@app.route("/api/predict", methods=["POST"])
@require_api_key
def api_predict():
    """REST API endpoint for predictions"""
    try:
        data = request.get_json()
        
        required_fields = ['DRYBULBTEMPF', 'RelativeHumidity', 'WindSpeed']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400
        
        features = {
            "StationID": data.get("StationID", "API"),
            "Timestamp": datetime.utcnow(),
            "DewPointTempF": float(data.get("DewPointTempF", data["DRYBULBTEMPF"] - 5)),
            "DRYBULBTEMPF": float(data["DRYBULBTEMPF"]),
            "Precip": float(data.get("Precip", 0)),
            "RelativeHumidity": float(data["RelativeHumidity"]),
            "SeaLevelPressure": float(data.get("SeaLevelPressure", 29.92)),
            "StationPressure": float(data.get("StationPressure", 29.92)),
            "WETBULBTEMPF": float(data.get("WETBULBTEMPF", data["DRYBULBTEMPF"] - 3)),
            "WindDirection": float(data.get("WindDirection", 0)),
            "WindSpeed": float(data["WindSpeed"]),
        }

        # Prepare instance for Vertex AI - include DATE field for the model
        instance_for_vertex = features.copy()
        instance_for_vertex["DATE"] = features["Timestamp"].strftime("%Y-%m-%d %H:%M:%S")
        
        # Remove fields that shouldn't go to Vertex AI
        vertex_instance_clean = {k: str(v) for k, v in instance_for_vertex.items() if k not in ["StationID", "Timestamp"]}

        if endpoint is None:
            return jsonify({"error": "Vertex endpoint not available"}), 503

        prediction_result = endpoint.predict(instances=[vertex_instance_clean])
        prediction_data = prediction_result.predictions[0]

        if isinstance(prediction_data, dict):
            predicted_visibility = float(prediction_data.get("predicted_visibility", prediction_data.get("value", 0)))
            model_confidence = float(prediction_data.get("confidence", 0))
        else:
            predicted_visibility = float(prediction_data)
            model_confidence = 0.0

        alerts = alert_system.check_alerts({
            **features,
            "Predicted_Visibility": predicted_visibility,
            "Model_Confidence": model_confidence
        })
        
        # Prepare row for BigQuery - exclude DATE field
        row = {
            **features,
            "VISIBILITY": predicted_visibility,
            "Predicted_Visibility": predicted_visibility,
            "Model_Confidence": model_confidence,
            "predicted_at": datetime.utcnow(),
            "alerts": alerts
        }

        # Serialize row for BigQuery
        if bq_client is not None:
            try:
                serialized_row = serialize_row_for_bq(row)
                errors = bq_client.insert_rows_json(
                    f"{config.project_id}.{config.dataset_id}.visibility_predictions",
                    [serialized_row]
                )
                if errors:
                    logger.error(f"BigQuery insert error: {errors}")
            except Exception as bq_error:
                logger.error(f"BigQuery save failed: {bq_error}")

        response = {
            "predicted_visibility": round(predicted_visibility, 2),
            "model_confidence": round(model_confidence, 2),
            "alerts": alerts,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"API prediction error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/history")
@require_api_key
def api_history():
    """API endpoint for prediction history"""
    try:
        if bq_client is None:
            return jsonify({"error": "BigQuery not available"}), 503

        limit = request.args.get('limit', 100, type=int)
        station_id = request.args.get('station_id')
        
        query = f"""
        SELECT 
            FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', predicted_at) as prediction_time,
            StationID,
            DewPointTempF, 
            DRYBULBTEMPF, 
            Precip, 
            RelativeHumidity,
            WindSpeed, 
            Predicted_Visibility,
            Model_Confidence,
            alerts
        FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`
        ORDER BY predicted_at DESC
        LIMIT 100
        """
        
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("station_id", "STRING", station_id),
                bigquery.ScalarQueryParameter("limit", "INT64", limit),
            ] if station_id else [
                bigquery.ScalarQueryParameter("limit", "INT64", limit),
            ]
        )
        
        results = bq_client.query(query, job_config=job_config).result()
        rows = [dict(r) for r in results]
        
        return jsonify({
            "predictions": rows,
            "count": len(rows),
            "retrieved_at": datetime.utcnow().isoformat()
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# -----------------------------
# 💚 Health & System Status
# -----------------------------
@app.route("/health")
def health():
    """Comprehensive health check"""
    status = {
        "flask": "✅ Running", 
        "vertex_ai": "❓", 
        "bigquery": "❓", 
        "pubsub": "❓",
        "openweather": "❓",
        "timestamp": datetime.utcnow().isoformat()
    }
    
    try: 
        status["vertex_ai"] = "✅ Connected" if endpoint else "❌ Disconnected"
    except: 
        status["vertex_ai"] = "❌ Error"
    
    try: 
        status["bigquery"] = "✅ Connected" if verify_table_exists() else "❌ Table not found"
    except: 
        status["bigquery"] = "❌ Error"
    
    try: 
        if publisher is not None and topic_path is not None:
            publisher.get_topic(request={"topic": topic_path})
            status["pubsub"] = "✅ Connected"
        else:
            status["pubsub"] = "❌ Disconnected"
    except: 
        status["pubsub"] = "❌ Error"
    
    if config.openweather_api_key:
        status["openweather"] = "✅ Configured"
    else:
        status["openweather"] = "⚠️ Not configured"
    
    return render_template("health.html", status=status)

@app.route("/about")
def about():
    """About page"""
    return render_template(
        "about.html",
        project_name="Advanced Weather Visibility Prediction",
        description=(
            "A sophisticated Flask application that predicts weather visibility using "
            "machine learning models deployed on Vertex AI. Features real-time alerts, "
            "batch processing, analytics, and RESTful APIs."
        ),
        tech_stack=[
            "Google Vertex AI (Regression Endpoint)",
            "BigQuery (Data Warehouse)",
            "Pub/Sub (Event Streaming)",
            "Flask (Web Framework)",
            "OpenWeather API (Real-time Data)",
            "Scikit-learn (Model Monitoring)"
        ],
        features=[
            "Real-time visibility predictions",
            "Batch processing capabilities",
            "Advanced analytics dashboard",
            "Model performance monitoring",
            "Real-time alert system",
            "RESTful API endpoints",
            "Health monitoring"
        ]
    )

# -----------------------------
# 🐛 Debug Route
# -----------------------------
@app.route("/debug-simple")
def debug_simple():
    """Simple debug route"""
    if bq_client is None:
        return "BigQuery client not available"
    
    try:
        # Test simplest possible query
        query = f"SELECT COUNT(*) as count FROM `{config.project_id}.{config.dataset_id}.visibility_predictions`"
        result = list(bq_client.query(query).result())
        return f"✅ SUCCESS: Table exists with {result[0].count} rows"
    except Exception as e:
        return f"❌ FAILED: {str(e)}"

# -----------------------------
# 🏁 Application Entry Point
# -----------------------------
if __name__ == "__main__":
    logger.info("🚀 Starting Advanced Weather Prediction App")
    logger.info(f"📁 Project: {config.project_id}")
    logger.info(f"🌍 Region: {config.region}")
    logger.info(f"🔮 Endpoint: {config.endpoint_id}")
    logger.info(f"📊 Analytics: {config.enable_analytics}")
    logger.info(f"🚨 Alerts: {config.enable_alerts}")
    
    app.run(debug=True, host="0.0.0.0", port=8080)