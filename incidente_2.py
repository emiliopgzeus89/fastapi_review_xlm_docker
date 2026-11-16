import requests
from concurrent.futures import ThreadPoolExecutor

URL = "http://localhost:8000/predict"

comentarios = [
    "La comida estuvo excelente y el servicio fue maravilloso.",
    "La atención fue muy mala y no volvería a este restaurante.",
    "El lugar tiene buen ambiente y precios razonables."
] * 200

def enviar(comentario):
    try:
        return requests.post(
            URL,
            json={"comentario": comentario},
            timeout=60
        ).status_code
    except Exception as e:
        return str(e)

with ThreadPoolExecutor(max_workers=10) as executor:
    resultados = list(executor.map(enviar, comentarios))

print("Solicitudes ejecutadas:", len(resultados))
print("Respuestas recibidas:", len(resultados))