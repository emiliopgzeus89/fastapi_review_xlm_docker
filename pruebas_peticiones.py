import requests
import time

URL = "http://localhost:8000/predict"

comentarios = [
    "La comida estuvo excelente.",
    "El restaurante fue maravilloso.",
    "La atención fue pésima.",
    "No volvería a comer aquí.",
    "El servicio fue bueno.",
    "La comida estaba deliciosa.",
    "El restaurante es muy malo.",
    "Una experiencia fantástica."
]

for i in range(50):

    comentario = comentarios[i % len(comentarios)]

    respuesta = requests.post(
        URL,
        json={"comentario": comentario}
    )

    print(
        f"Solicitud {i+1}: "
        f"HTTP {respuesta.status_code}"
    )

    time.sleep(0.5)
