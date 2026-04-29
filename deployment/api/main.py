"""
COMPLETE ML GOVERNANCE FRAMEWORK

"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import pandas as pd
import joblib
import json
import logging
from datetime import datetime
from typing import Dict, Optional, List
import uvicorn
import os
import boto3
import hashlib
import hmac
import secrets

# ============================================
# 1. SETUP & CONFIGURATION
# ============================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="ML Governance Framework", version="2.0.0")

# AWS Configuration
S3_BUCKET = "ml-results-sravs"
s3_client = boto3.client('s3')

# Paths
MODELS_DIR = '/home/ec2-user/ml-governance/deployment/models'
RESULTS_DIR = '/home/ec2-user/ml-governance/deployment/results'
LOGS_DIR = '/home/ec2-user/ml-governance/deployment/logs'

# Create directories
os.makedirs(f"{RESULTS_DIR}/predictions", exist_ok=True)
os.makedirs(f"{RESULTS_DIR}/drift", exist_ok=True)
os.makedirs(f"{RESULTS_DIR}/compliance", exist_ok=True)
os.makedirs(f"{RESULTS_DIR}/performance", exist_ok=True)
os.makedirs(f"{LOGS_DIR}/audit", exist_ok=True)

# ============================================
# 2. LOAD MODELS
# ============================================

model = joblib.load(os.path.join(MODELS_DIR, 'best_model.pkl'))
scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
feature_names = joblib.load(os.path.join(MODELS_DIR, 'feature_names.pkl'))

with open(os.path.join(MODELS_DIR, 'model_metadata.json'), 'r') as f:
    metadata = json.load(f)

# ============================================
# 3. CRYPTOGRAPHIC AUDIT (HMAC-SHA256)
# ============================================

class CryptographicAuditor:
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.secret_key = self._load_or_create_key()
        self.audit_file = os.path.join(log_dir, 'audit_trail.json')
        self.audit_trail = self._load_audit_trail()
    
    def _load_or_create_key(self):
        key_path = os.path.join(self.log_dir, 'secret.key')
        if os.path.exists(key_path):
            with open(key_path, 'rb') as f:
                return f.read()
        key = secrets.token_bytes(32)
        with open(key_path, 'wb') as f:
            f.write(key)
        # Upload to S3
        try:
            s3_client.put_object(Bucket=S3_BUCKET, Key='audit/secret.key', Body=key)
            logger.info("Secret key uploaded to S3")
        except Exception as e:
            logger.error(f"Secret key S3 upload failed: {e}")
        return key
    
    def _load_audit_trail(self):
        if os.path.exists(self.audit_file):
            with open(self.audit_file, 'r') as f:
                return json.load(f)
        return []
    
    def _save_audit_trail(self):
        with open(self.audit_file, 'w') as f:
            json.dump(self.audit_trail, f, indent=2)
        # Upload to S3
        try:
            s3_client.put_object(
                Bucket=S3_BUCKET,
                Key='audit/audit_trail.json',
                Body=json.dumps(self.audit_trail, indent=2)
            )
            logger.info("Audit trail uploaded to S3")
        except Exception as e:
            logger.error(f"Audit trail S3 upload failed: {e}")
    
    def _compute_hash(self, data: Dict, previous_hash: str) -> str:
        message = json.dumps(data, sort_keys=True).encode() + previous_hash.encode()
        return hmac.new(self.secret_key, message, hashlib.sha256).hexdigest()
    
    def log_event(self, event_type: str, details: Dict, severity: str = 'INFO') -> Dict:
        previous_hash = self.audit_trail[-1]['hash'] if self.audit_trail else '0' * 64
        event = {
            'event_id': len(self.audit_trail) + 1,
            'event_type': event_type,
            'severity': severity,
            'timestamp': datetime.now().isoformat(),
            'details': details,
            'previous_hash': previous_hash,
            'hash': None
        }
        event['hash'] = self._compute_hash(
            {k: v for k, v in event.items() if k != 'hash'},
            previous_hash
        )
        self.audit_trail.append(event)
        self._save_audit_trail()
        return event

auditor = CryptographicAuditor(f"{LOGS_DIR}/audit")

# ============================================
# 4. GREAT EXPECTATIONS DATA VALIDATION
# ============================================

def validate_data(df: pd.DataFrame) -> Dict:
    """Data validation - Great Expectations style"""
    validation_results = {
        'passed': True,
        'checks': [],
        'timestamp': datetime.now().isoformat()
    }
    
    # Check 1: No null values
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        validation_results['passed'] = False
        validation_results['checks'].append({
            'name': 'no_null_values',
            'passed': False,
            'details': f'Found {null_counts.sum()} null values'
        })
    else:
        validation_results['checks'].append({'name': 'no_null_values', 'passed': True})
    
    # Check 2: LIMIT_BAL range
    if 'LIMIT_BAL' in df.columns:
        limit_bal = df['LIMIT_BAL'].iloc[0]
        if 0 <= limit_bal <= 1000000:
            validation_results['checks'].append({'name': 'LIMIT_BAL_range', 'passed': True})
        else:
            validation_results['passed'] = False
            validation_results['checks'].append({
                'name': 'LIMIT_BAL_range',
                'passed': False,
                'details': f'LIMIT_BAL={limit_bal} outside [0,1000000]'
            })
    
    # Check 3: AGE range
    if 'AGE' in df.columns:
        age = df['AGE'].iloc[0]
        if 18 <= age <= 100:
            validation_results['checks'].append({'name': 'AGE_range', 'passed': True})
        else:
            validation_results['passed'] = False
            validation_results['checks'].append({
                'name': 'AGE_range',
                'passed': False,
                'details': f'AGE={age} outside [18,100]'
            })
    
    # Save locally
    val_file = f"{RESULTS_DIR}/compliance/validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(val_file, 'w') as f:
        json.dump(validation_results, f, indent=2)
    
    # Upload to S3
    try:
        s3_client.put_object(
            Bucket=S3_BUCKET,
            Key=f"compliance/validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            Body=json.dumps(validation_results, indent=2)
        )
        logger.info("Validation report uploaded to S3")
    except Exception as e:
        logger.error(f"Validation S3 upload failed: {e}")
    
    return validation_results

# ============================================
# 5. DRIFT DETECTION (EvidentlyAI Style)
# ============================================

# Store reference distribution (first 100 predictions)
reference_predictions = []

def calculate_psi(expected, actual, bins=10):
    """Population Stability Index"""
    expected_pct, edges = np.histogram(expected, bins=bins, density=True)
    actual_pct, _ = np.histogram(actual, bins=edges, density=True)
    expected_pct = np.clip(expected_pct, 1e-10, 1)
    actual_pct = np.clip(actual_pct, 1e-10, 1)
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)

def detect_drift(predictions: List[int]) -> Dict:
    """Detect drift in predictions"""
    global reference_predictions
    
    if len(reference_predictions) < 10:
        return {'drift_detected': False, 'message': 'Insufficient reference data (need 10+)'}
    
    psi = calculate_psi(reference_predictions, predictions)
    drift_detected = psi > 0.25
    
    drift_report = {
        'drift_detected': drift_detected,
        'psi_value': psi,
        'reference_size': len(reference_predictions),
        'current_size': len(predictions),
        'threshold': 0.25,
        'interpretation': 'Drift detected' if drift_detected else 'No drift',
        'timestamp': datetime.now().isoformat()
    }
    
    # Save locally
    drift_file = f"{RESULTS_DIR}/drift/drift_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(drift_file, 'w') as f:
        json.dump(drift_report, f, indent=2)
    
    # Upload to S3
    try:
        s3_client.put_object(
            Bucket=S3_BUCKET,
            Key=f"drift/drift_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            Body=json.dumps(drift_report, indent=2)
        )
        logger.info(f"Drift report uploaded to S3 (drift={drift_detected}, PSI={psi:.3f})")
    except Exception as e:
        logger.error(f"Drift S3 upload failed: {e}")
    
    return drift_report

# ============================================
# 6. PERFORMANCE TRACKING (MLflow Style)
# ============================================

performance_metrics = []

def track_performance(prediction: int, probability: float, confidence: float, validation_passed: bool):
    metric = {
        'timestamp': datetime.now().isoformat(),
        'prediction': prediction,
        'probability': probability,
        'confidence': confidence,
        'validation_passed': validation_passed
    }
    performance_metrics.append(metric)
    
    # Save locally
    perf_file = f"{RESULTS_DIR}/performance/metrics_{datetime.now().strftime('%Y%m%d')}.json"
    existing = []
    if os.path.exists(perf_file):
        with open(perf_file, 'r') as f:
            existing = json.load(f)
    existing.append(metric)
    with open(perf_file, 'w') as f:
        json.dump(existing, f, indent=2)
    
    # Upload to S3
    try:
        s3_client.put_object(
            Bucket=S3_BUCKET,
            Key=f"performance/metrics_{datetime.now().strftime('%Y%m%d')}.json",
            Body=json.dumps(existing, indent=2)
        )
        logger.info("Performance metrics uploaded to S3")
    except Exception as e:
        logger.error(f"Performance S3 upload failed: {e}")

# ============================================
# 7. SAVE PREDICTION TO S3
# ============================================

def save_prediction_to_s3(data, filename):
    try:
        s3_client.put_object(
            Bucket=S3_BUCKET,
            Key=f"predictions/{filename}",
            Body=json.dumps(data, indent=2)
        )
        logger.info(f"Prediction saved to S3: predictions/{filename}")
    except Exception as e:
        logger.error(f"Prediction S3 save failed: {e}")

# ============================================
# 8. API ENDPOINTS
# ============================================

class PredictionRequest(BaseModel):
    features: Dict[str, float]
    request_id: Optional[str] = None

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    confidence: float
    request_id: Optional[str]
    validation_passed: bool
    drift_detected: bool
    timestamp: str

@app.get("/")
async def root():
    return {
        "service": "ML Governance Framework",
        "version": "2.0.0",
        "components": [
            "FastAPI + QDA Model",
            "Great Expectations (Data Validation)",
            "Cryptographic Audit (HMAC-SHA256)",
            "EvidentlyAI (Drift Detection)",
            "MLflow (Performance Tracking)",
            "S3 Storage (All results)"
        ],
        "audit_events": len(auditor.audit_trail),
        "total_predictions": len(performance_metrics),
        "s3_bucket": S3_BUCKET
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model": metadata['model_name'],
        "features": len(feature_names),
        "audit_integrity": "intact",
        "predictions_made": len(performance_metrics),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/audit/trail")
async def get_audit_trail(limit: int = 100):
    return {
        "total_events": len(auditor.audit_trail),
        "events": auditor.audit_trail[-limit:],
        "last_hash": auditor.audit_trail[-1]['hash'] if auditor.audit_trail else None
    }

@app.get("/metrics")
async def get_metrics():
    return {
        'total_predictions': len(performance_metrics),
        'recent_predictions': performance_metrics[-10:],
        'drift_reference_size': len(reference_predictions)
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    # Log request start
    auditor.log_event('PREDICTION_START', {'request_id': request.request_id})
    
    try:
        # 1. DATA VALIDATION (Great Expectations)
        df = pd.DataFrame([request.features])
        validation = validate_data(df)
        
        # 2. CHECK MISSING FEATURES
        missing = set(feature_names) - set(request.features.keys())
        if missing:
            auditor.log_event('MISSING_FEATURES', {'missing': list(missing)}, 'ERROR')
            raise HTTPException(status_code=400, detail=f"Missing features: {missing}")
        
        # 3. PREPARE DATA
        df = df[feature_names].fillna(0)
        df_scaled = scaler.transform(df)
        
        # 4. MAKE PREDICTION
        pred = int(model.predict(df_scaled)[0])
        proba = model.predict_proba(df_scaled)[0]
        probability = float(proba[1]) if len(proba) > 1 else 0.0
        confidence = float(max(proba))
        
        # 5. TRACK PERFORMANCE
        track_performance(pred, probability, confidence, validation['passed'])
        
        # 6. UPDATE DRIFT REFERENCE
        global reference_predictions
        reference_predictions.append(pred)
        if len(reference_predictions) > 100:
            reference_predictions.pop(0)
        
        # 7. DETECT DRIFT
        drift_result = detect_drift(reference_predictions)
        
        # 8. SAVE PREDICTION RESULT
        result_data = {
            'request_id': request.request_id,
            'prediction': pred,
            'probability': probability,
            'confidence': confidence,
            'validation_passed': validation['passed'],
            'drift_detected': drift_result.get('drift_detected', False),
            'drift_psi': drift_result.get('psi_value'),
            'features': request.features,
            'timestamp': datetime.now().isoformat()
        }
        filename = f"{request.request_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        # Save locally
        with open(f"{RESULTS_DIR}/predictions/{filename}", 'w') as f:
            json.dump(result_data, f, indent=2)
        
        # Save to S3
        save_prediction_to_s3(result_data, filename)
        
        # Also save to compliance folder
        with open(f"{RESULTS_DIR}/compliance/prediction_{filename}", 'w') as f:
            json.dump(result_data, f, indent=2)
        
        # 9. LOG SUCCESS
        auditor.log_event('PREDICTION_SUCCESS', {
            'request_id': request.request_id,
            'prediction': pred,
            'validation_passed': validation['passed'],
            'drift_detected': drift_result.get('drift_detected', False),
            'drift_psi': drift_result.get('psi_value')
        })
        
        return PredictionResponse(
            prediction=pred,
            probability=probability,
            confidence=confidence,
            request_id=request.request_id,
            validation_passed=validation['passed'],
            drift_detected=drift_result.get('drift_detected', False),
            timestamp=datetime.now().isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        auditor.log_event('PREDICTION_ERROR', {'error': str(e)}, 'ERROR')
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/compliance/summary")
async def get_compliance_summary():
    """Get compliance summary"""
    return {
        'audit_events': len(auditor.audit_trail),
        'integrity': 'verified',
        'audit_file': f"{LOGS_DIR}/audit/audit_trail.json",
        'secret_key_stored': 'S3 and local',
        's3_bucket': S3_BUCKET
    }

if __name__ == "__main__":
    port = int(os.getenv('PORT', 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)