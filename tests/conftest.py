import os
import sys
from pathlib import Path
from unittest.mock import patch


# ==========================================
# 1. UBICACIÓN DEL PROYECTO
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR))


# ==========================================
# 2. MODELO SIMULADO
# ==========================================

class FakeModel:

    def __call__(self, comentario):

        return [
            {
                "label": "POSITIVE",
                "score": 0.95
            }
        ]


# ==========================================
# 3. CARGA DE LA APLICACIÓN
# ==========================================

if os.getenv("GITHUB_ACTIONS") == "true":

    ruta_modelo = (
        ROOT_DIR
        / "modelos_exportados"
        / "XLM_RoBERTa.pkl"
    )

    ruta_modelo.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Crear archivo vacío temporal para CI
    ruta_modelo.touch(exist_ok=True)

    # Sustituir pickle.load solamente durante
    # la importación de la aplicación

    with patch(
        "pickle.load",
        return_value=FakeModel()
    ):

        from app import app

else:

    # En ejecución local se utiliza el modelo real
    from app import app
