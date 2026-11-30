import os
import mlflow

from pathlib import Path


# ==========================================
# 1. CONFIGURACIÓN
# ==========================================

RUTA_BASE = Path(__file__).resolve().parent.parent

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

NOMBRE_EXPERIMENTO = "API_XLM_RoBERTa"

NOMBRE_REGISTRO = "XLM-RoBERTa-Referencia"


# ==========================================
# 2. MODELO DE REFERENCIA
# ==========================================

class ModeloReferencia(mlflow.pyfunc.PythonModel):

    def predict(self, context, model_input, params=None):

        return [
            "REFERENCIA: pesos originales no incluidos. "
            "Este modelo no realiza inferencia XLM-RoBERTa."
            for _ in model_input
        ]


# ==========================================
# 3. CONFIGURAR MLFLOW
# ==========================================

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

mlflow.set_experiment(NOMBRE_EXPERIMENTO)


# ==========================================
# 4. REGISTRAR MODELO
# ==========================================

with mlflow.start_run(
    run_name="Registro_Model_Registry_XLM_RoBERTa"
) as run:

    mlflow.set_tag(
        "tipo_modelo",
        "modelo_referencia"
    )

    mlflow.set_tag(
        "modelo_original_incluido",
        "false"
    )

    mlflow.set_tag(
        "estado",
        "NO_APTO_PARA_INFERENCIA"
    )

    mlflow.set_tag(
        "framework_original",
        "Transformers"
    )

    model_info = mlflow.pyfunc.log_model(
        name="xlm_roberta_referencia",
        python_model=ModeloReferencia(),
        registered_model_name=NOMBRE_REGISTRO,
        input_example=["Texto de prueba"],
        pip_requirements=[
            "mlflow==3.5.0"
        ],
        await_registration_for=60
    )

    print("Modelo registrado correctamente.")
    print(f"Run ID: {run.info.run_id}")
    print(f"Model URI: {model_info.model_uri}")
    print(f"Registro: {NOMBRE_REGISTRO}")
