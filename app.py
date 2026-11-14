
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
from pathlib import Path

# Inicializar la API
app = FastAPI(
    title="API de Clasificación de Reseñas",
    description="API para detectar el sentimiento de una reseña utilizando XLM-RoBERTa",
    version="1.0.0"
)

# Ruta del modelo preentrenado
RUTA_MODELO = (
    Path(__file__).parent
    / "modelos_exportados"
    / "XLM_RoBERTa.pkl"
)

# Cargar el modelo
with open(RUTA_MODELO, "rb") as archivo:
    modelo = pickle.load(archivo)


# Estructura de los datos recibidos
class Solicitud(BaseModel):
    comentario: str


# Endpoint principal
@app.get("/")
def home():
    return {
        "mensaje": "API de clasificación de reseñas funcionando",
        "modelo": "XLM-RoBERTa"
    }


# Endpoint para realizar predicciones
@app.post("/predict")
def predict(datos: Solicitud):

    # Validar que exista un comentario
    comentario = datos.comentario.strip()

    if not comentario:
        raise HTTPException(
            status_code=400,
            detail="El comentario no puede estar vacío"
        )

    try:
        # Ejecutar el modelo sobre la reseña
        resultado = modelo(comentario)

        # Extraer la etiqueta y confianza
        prediccion = resultado[0]["label"]
        confianza = resultado[0]["score"]

        return {
            "comentario": comentario,
            "prediccion": prediccion,
            "confianza": round(confianza, 4),
            "resultado_completo": resultado
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Error al procesar el comentario: {str(error)}"
        )
