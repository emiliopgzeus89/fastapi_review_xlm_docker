
import sys
from pathlib import Path

# Agregar la carpeta raíz del proyecto
ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

# ==========================================
# 1. PRUEBA DEL ENDPOINT PRINCIPAL
# ==========================================

def test_home():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert "mensaje" in data
    assert data["modelo"] == "XLM-RoBERTa"


# ==========================================
# 2. PRUEBA DEL ESTADO DE LA API
# ==========================================

def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["modelo_cargado"] is True


# ==========================================
# 3. PRUEBA DE PREDICCIÓN
# ==========================================

def test_predict():

    datos = {
        "comentario": "El servicio fue excelente y la comida deliciosa"
    }

    response = client.post("/predict", json=datos)

    assert response.status_code == 200

    data = response.json()

    assert "prediccion" in data
    assert "confianza" in data
    assert "tiempo_inferencia" in data
    assert "version_modelo" in data
    assert "request_id" in data

    assert 0 <= data["confianza"] <= 1
    assert data["tiempo_inferencia"] >= 0


# ==========================================
# 4. PRUEBA DE COMENTARIO VACÍO
# ==========================================

def test_predict_empty_comment():

    datos = {
        "comentario": "   "
    }

    response = client.post("/predict", json=datos)

    assert response.status_code == 400


# ==========================================
# 5. PRUEBA DE VALIDACIÓN DE DATOS
# ==========================================

def test_predict_invalid_data():

    datos = {
        "comentario": ""
    }

    response = client.post("/predict", json=datos)

    assert response.status_code == 422


# ==========================================
# 6. PRUEBA DEL IDENTIFICADOR DE SOLICITUD
# ==========================================

def test_request_id():

    datos = {
        "comentario": "La atención fue muy buena"
    }

    response = client.post("/predict", json=datos)

    assert response.status_code == 200

    assert "X-Request-ID" in response.headers

    assert (
        response.headers["X-Request-ID"]
        == response.json()["request_id"]
    )


# ==========================================
# 7. PRUEBA DE MÉTRICAS PROMETHEUS
# ==========================================

def test_prometheus_metrics():

    response = client.get("/metrics")

    assert response.status_code == 200

    contenido = response.text

    assert "api_requests_total" in contenido
    assert "api_request_duration_seconds" in contenido
    assert "model_predictions_total" in contenido
    assert "model_prediction_confidence" in contenido
