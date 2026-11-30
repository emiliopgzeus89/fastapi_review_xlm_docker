
import os
import json
import hashlib
import mlflow

from pathlib import Path
from datetime import datetime, timezone


# ==========================================
# 1. CONFIGURACIÓN
# ==========================================

RUTA_BASE = Path(__file__).resolve().parent.parent

RUTA_MODELO = (
    RUTA_BASE
    / "modelos_exportados"
    / "XLM_RoBERTa.pkl"
)

RUTA_MANIFIESTO = (
    RUTA_BASE
    / "mlflow"
    / "modelo_metadata.json"
)

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

NOMBRE_EXPERIMENTO = "API_XLM_RoBERTa"


# ==========================================
# 2. VERIFICAR MODELO
# ==========================================

if not RUTA_MODELO.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo: {RUTA_MODELO}"
    )


# ==========================================
# 3. CALCULAR HASH SHA256
# ==========================================

def calcular_hash(ruta):

    sha256 = hashlib.sha256()

    with open(ruta, "rb") as archivo:

        for bloque in iter(
            lambda: archivo.read(8 * 1024 * 1024),
            b""
        ):
            sha256.update(bloque)

    return sha256.hexdigest()


hash_modelo = calcular_hash(RUTA_MODELO)

tamano_modelo = RUTA_MODELO.stat().st_size


# ==========================================
# 4. CREAR MANIFIESTO
# ==========================================

metadatos = {
    "nombre_modelo": "XLM-RoBERTa",
    "version": "1.0.0",
    "framework": "Transformers",
    "formato": "pickle",
    "archivo": "XLM_RoBERTa.pkl",
    "hash_sha256": hash_modelo,
    "tamano_bytes": tamano_modelo,
    "tipo_registro": "modelo_previamente_entrenado",
    "fecha_registro": datetime.now(
        timezone.utc
    ).isoformat()
}

with open(
    RUTA_MANIFIESTO,
    "w",
    encoding="utf-8"
) as archivo:

    json.dump(
        metadatos,
        archivo,
        indent=4,
        ensure_ascii=False
    )


# ==========================================
# 5. CONFIGURAR MLFLOW
# ==========================================

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

mlflow.set_experiment(NOMBRE_EXPERIMENTO)


# ==========================================
# 6. REGISTRAR EXPERIMENTO
# ==========================================

with mlflow.start_run(
    run_name="Registro_XLM_RoBERTa"
) as run:

    print("Iniciando registro en MLflow...", flush=True)

    # Parámetros

    mlflow.log_param(
        "modelo",
        "XLM-RoBERTa"
    )

    mlflow.log_param(
        "version_modelo",
        "1.0.0"
    )

    mlflow.log_param(
        "framework",
        "Transformers"
    )

    mlflow.log_param(
        "formato",
        "pickle"
    )

    mlflow.log_param(
        "sha256",
        hash_modelo
    )

    # Métricas técnicas

    mlflow.log_metric(
        "tamano_modelo_bytes",
        tamano_modelo
    )

    # Etiquetas

    mlflow.set_tag(
        "estado",
        "registrado"
    )

    mlflow.set_tag(
        "tipo_registro",
        "modelo_previamente_entrenado"
    )

    mlflow.set_tag(
        "evaluacion_predictiva",
        "pendiente"
    )

    # Registrar manifiesto ligero

    mlflow.log_artifact(
        str(RUTA_MANIFIESTO),
        artifact_path="metadatos"
    )

    print("Experimento registrado correctamente.", flush=True)

    print(f"Run ID: {run.info.run_id}", flush=True)

    print(f"SHA256: {hash_modelo}", flush=True)

    print(f"Tamaño: {tamano_modelo} bytes", flush=True)