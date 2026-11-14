
# Imagen base
FROM python:3.10-slim

# Variables de entorno
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Directorio de trabajo
WORKDIR /app

# Copiar dependencias
COPY requirements.txt .

# Actualizar pip
RUN pip install --no-cache-dir --upgrade pip

# Instalar PyTorch exclusivamente para CPU
RUN pip install --no-cache-dir torch==2.12.1 \
    --index-url https://download.pytorch.org/whl/cpu

# Instalar dependencias de la API y Transformers
RUN pip install --no-cache-dir -r requirements.txt

# Copiar aplicación y modelo
COPY app.py .
COPY modelos_exportados/ ./modelos_exportados/

# Puerto de la API
EXPOSE 8000

# Ejecutar FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]