import pickle
import logging
import time
import uuid

from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    make_asgi_app
)

# =====================================================
# 1. CONFIGURACIÓN DE LOGS
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("monitoring")

# =====================================================
# 2. INICIALIZACIÓN DE FASTAPI
# =====================================================

app = FastAPI(
    title="API de Clasificación de Reseñas",
    description="API de análisis de sentimiento con XLM-RoBERTa y monitoreo MLOps",
    version="2.0.0"
)

# =====================================================
# 3. CARGA DEL MODELO
# =====================================================

RUTA_MODELO = (
    Path(__file__).parent
    / "modelos_exportados"
    / "XLM_RoBERTa.pkl"
)

with open(RUTA_MODELO, "rb") as archivo:
    modelo = pickle.load(archivo)

VERSION_MODELO = "1.0.0"

# =====================================================
# 4. DEFINICIÓN DE MÉTRICAS PROMETHEUS
# =====================================================

REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total de solicitudes recibidas",
    ["method", "endpoint", "status"]
)

REQUEST_LATENCY = Histogram(
    "api_request_duration_seconds",
    "Duración de las solicitudes HTTP",
    ["endpoint"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 3, 5, 10)
)

PREDICTION_COUNT = Counter(
    "model_predictions_total",
    "Total de predicciones por etiqueta",
    ["prediction"]
)

PREDICTION_CONFIDENCE = Histogram(
    "model_prediction_confidence",
    "Distribución de confianza de las predicciones",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
)

ERROR_COUNT = Counter(
    "model_errors_total",
    "Total de errores durante la inferencia",
    ["error_type"]
)

MODEL_INFO = Gauge(
    "model_info",
    "Información de la versión del modelo",
    ["version"]
)

MODEL_INFO.labels(version=VERSION_MODELO).set(1)

# =====================================================
# 5. MIDDLEWARE DE MONITOREO
# =====================================================

@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    inicio = time.perf_counter()

    request_id = str(uuid.uuid4())

    request.state.request_id = request_id

    status = 500

    try:
        response = await call_next(request)
        status = response.status_code

        response.headers["X-Request-ID"] = request_id

        return response

    except Exception:
        ERROR_COUNT.labels(error_type="http_exception").inc()
        logger.exception(
            "Error HTTP no controlado | request_id=%s",
            request_id
        )
        raise

    finally:
        duracion = time.perf_counter() - inicio

        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=str(status)
        ).inc()

        REQUEST_LATENCY.labels(
            endpoint=request.url.path
        ).observe(duracion)

        logger.info(
            "Solicitud HTTP | request_id=%s | method=%s | endpoint=%s | status=%s | duration=%.4f",
            request_id,
            request.method,
            request.url.path,
            status,
            duracion
        )

# =====================================================
# 6. EXPOSICIÓN DE MÉTRICAS
# =====================================================

metrics_app = make_asgi_app()

app.mount("/metrics", metrics_app)

# =====================================================
# 7. ESTRUCTURA DE SOLICITUD
# =====================================================

class Solicitud(BaseModel):
    comentario: str = Field(min_length=1)

# =====================================================
# 8. ENDPOINT PRINCIPAL
# =====================================================

@app.get("/")
def home():

    return {
        "mensaje": "API de clasificación de reseñas funcionando",
        "modelo": "XLM-RoBERTa",
        "version": VERSION_MODELO
    }

# =====================================================
# 9. ENDPOINT DE SALUD
# =====================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "modelo_cargado": modelo is not None,
        "version_modelo": VERSION_MODELO
    }

# =====================================================
# 10. ENDPOINT DE PREDICCIÓN
# =====================================================

@app.post("/predict")
def predict(datos: Solicitud, request: Request):

    comentario = datos.comentario.strip()

    request_id = request.state.request_id

    if not comentario:
        ERROR_COUNT.labels(error_type="empty_comment").inc()

        raise HTTPException(
            status_code=400,
            detail="El comentario no puede estar vacío"
        )

    try:

        inicio_inferencia = time.perf_counter()

        resultado = modelo(comentario)

        tiempo_inferencia = (
            time.perf_counter() - inicio_inferencia
        )

        prediccion = resultado[0]["label"]
        confianza = float(resultado[0]["score"])

        # Registrar métricas del modelo

        PREDICTION_COUNT.labels(
            prediction=prediccion
        ).inc()

        PREDICTION_CONFIDENCE.observe(confianza)

        logger.info(
            "Predicción generada | request_id=%s | prediction=%s | confidence=%.4f | inference_time=%.4f",
            request_id,
            prediccion,
            confianza,
            tiempo_inferencia
        )

        return {
            "comentario": comentario,
            "prediccion": prediccion,
            "confianza": round(confianza, 4),
            "tiempo_inferencia": round(tiempo_inferencia, 4),
            "version_modelo": VERSION_MODELO,
            "request_id": request_id,
            "resultado_completo": resultado
        }

    except Exception as error:

        ERROR_COUNT.labels(
            error_type="inference_error"
        ).inc()

        logger.exception(
            "Error de inferencia | request_id=%s",
            request_id
        )

        raise HTTPException(
            status_code=500,
            detail="Error al procesar el comentario"
        )
