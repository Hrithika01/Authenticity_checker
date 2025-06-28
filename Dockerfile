FROM python:3.11-slim-buster
WORKDIR /app

COPY requirement.txt .
COPY config.json .

RUN pip install --upgrade pip
RUN pip --default-timeout=120 install --no-cache-dir -r requirement.txt

RUN mkdir -p model_artifacts
COPY . /app

EXPOSE 8000

CMD ["uvicorn", "predictor:app", "--host", "0.0.0.0", "--port", "8000"]
