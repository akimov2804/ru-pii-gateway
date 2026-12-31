FROM python:3.13-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pii pii
USER nobody
CMD ["uvicorn", "pii.gateway:app", "--host", "0.0.0.0", "--port", "8080"]
