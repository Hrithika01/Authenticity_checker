# Profile_Authenticity_Checker
# Authenticity Prediction API

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docker Pulls](https://img.shields.io/docker/pulls/your-dockerhub-username/authenticity-api?label=Docker%20Pulls&color=blue)](https://hub.docker.com/r/your-dockerhub-username/authenticity-api) 
## Table of Contents

* [Overview](#overview)
* [Features](#features)
* [Technology Stack](#technology-stack)
* [Project Structure](#project-structure)
* [Getting Started](#getting-started)
    * [Prerequisites](#prerequisites)
    * [Local Setup](#local-setup)
    * [Docker Deployment](#docker-deployment)
* [API Endpoints](#api-endpoints)
    * [Predict Authenticity (`POST /predict`)](#predict-authenticity-post-predict)
    * [Health Check (`GET /health`)](#health-check-get-health)
    * [Version Info (`GET /version`)](#version-info-get-version)
* [Configuration](#configuration)
* [Logging](#logging)
* [Contributing](#contributing)
* [License](#license)
* [Contact](#contact)

## Overview

The Authenticity Prediction API is a robust service built with FastAPI that assesses the genuineness of user profiles based on their textual content (headline and bio). It employs a sophisticated hybrid machine learning model, combining the deep contextual understanding of DistilBERT with traditional NLP features like TF-IDF, Flesch Reading Ease scores, and buzzword analysis.

Beyond just a score, the API provides an interpretable verdict ("authentic", "likely\_fabricated", or "borderline"), a concise reason for the decision, and flags specific fields that exhibit suspicious characteristics, leveraging LIME for explainability. This makes it an invaluable tool for content moderation, fraud detection, or enhancing user trust on platforms.

## Features

* **Hybrid ML Model:** Integrates a fine-tuned DistilBERT model with traditional features (TF-IDF, Readability, Buzzword Overlap) for comprehensive authenticity assessment.
* **Interpretable Predictions:** Delivers a clear authenticity score, a categorical verdict, and a human-readable reason, enhancing transparency.
* **Explainable AI (XAI) with LIME:** Utilizes LIME to highlight specific words or phrases that contribute positively or negatively to the prediction, providing actionable insights.
* **Automated Field Flagging:** Automatically identifies and flags `headline` or `bio` fields that exhibit suspicious patterns (e.g., high buzzword density, low readability, or LIME-identified fabricated terms).
* **High-Performance API:** Built on FastAPI, ensuring efficient request handling and automatic interactive API documentation (Swagger UI / ReDoc).
* **Containerized Deployment:** Includes a `Dockerfile` for seamless packaging and deployment across various environments.
* **Version Tracking:** Dedicated endpoint to query the deployed model and configuration versions for better operational transparency.

## Technology Stack

* **Python:** The core programming language.
* **FastAPI:** High-performance web framework for building APIs.
* **Pydantic:** Data validation and settings management (integrated with FastAPI).
* **PyTorch:** Deep learning framework for the DistilBERT model.
* **Hugging Face Transformers:** Provides the DistilBERT model and tokenizer.
* **Scikit-learn:** Used for TF-IDF vectorization and data scaling (StandardScaler).
* **Textstat:** Calculates text readability scores (Flesch Reading Ease).
* **LIME:** For model interpretability and generating explanations.
* **Joblib:** For efficient serialization and deserialization of model artifacts.
* **Uvicorn:** ASGI server for running the FastAPI application.

## Project Structure

├── Dockerfile                  # Defines the Docker image for the application
├── main.py                     # Main FastAPI application entry point
├── requirements.txt            # Lists all Python dependencies
├── config.json                 # Configuration file for thresholds, buzzwords, and versions
└── model_artifacts/            # Directory containing all trained model assets
├── model.pth               # PyTorch model state dictionary (weights)
├── vectorizer.pkl          # Serialized TF-IDF vectorizer
├── readability_scaler.pkl  # Serialized StandardScaler for readability scores
├── overlap_scaler.pkl      # Serialized StandardScaler for buzzword overlap scores
└── distilbert_tokenizer/   # Local directory for DistilBERT tokenizer files
├── vocab.txt           # Tokenizer vocabulary
└── tokenizer_config.json # Tokenizer configuration
## Getting Started

Follow these instructions to set up and run the Authenticity Prediction API.

### Prerequisites

Ensure you have the following installed on your system:

* **Python 3.9+**
* **pip** (Python package installer)
* **Docker** (highly recommended for deployment)

### Local Setup

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/your-username/authenticity-prediction-api.git](https://github.com/your-username/authenticity-prediction-api.git)
    cd authenticity-prediction-api
    ```
    *(Replace `https://github.com/your-username/authenticity-prediction-api.git` with the actual repository URL)*

2.  **Create and Activate a Virtual Environment (Recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate   # On Windows: .\venv\Scripts\activate
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Obtain Model Artifacts:**
    This repository expects pre-trained model artifacts and a `config.json` file to be present in the `model_artifacts/` directory and the project root, respectively. **These files are crucial for the API's functionality.**

    *If you are provided with these files separately, place them as per the `Project Structure` section above.*
    *(If this is a development repository where training occurs, you would typically have a separate script for model training and saving these artifacts.)*

    Verify the presence of:
    * `model_artifacts/model.pth`
    * `model_artifacts/vectorizer.pkl`
    * `model_artifacts/readability_scaler.pkl`
    * `model_artifacts/overlap_scaler.pkl`
    * `model_artifacts/distilbert_tokenizer/` (containing `vocab.txt` and `tokenizer_config.json`)
    * `config.json`

5.  **Run the API Locally:**
    ```bash
    uvicorn main:app --host 0.0.0.0 --port 8001 --reload
    ```
    * The `--reload` flag is useful for development as it restarts the server on code changes. Remove it for production environments.
    * The API will be accessible at `http://localhost:8001`.
    * The interactive API documentation (Swagger UI) will be available at `http://localhost:8001/docs`.
    * The ReDoc documentation will be available at `http://localhost:8001/redoc`.

### Docker Deployment

For a robust and portable deployment, Docker is highly recommended.

1.  **Ensure Project Structure:**
    Confirm that your `Dockerfile`, `main.py`, `requirements.txt`, `config.json`, and the `model_artifacts/` directory are all in the root directory of your project.

2.  **Build the Docker Image:**
    Open your terminal in the project's root directory and execute:
    ```bash
    docker build -t authenticity-api .
    ```
    * `-t authenticity-api`: Tags the image with a human-readable name `authenticity-api`.
    * `.`: Specifies that the build context is the current directory.

    This process will download the base Python image, install all dependencies, and copy your application code and model artifacts into the image.

3.  **Run the Docker Container:**
    Once the image is built, start a container from it:
    ```bash
    docker run -d -p 8001:8001 --name authenticity-predictor authenticity-api
    ```
    * `-d`: Runs the container in detached mode (in the background).
    * `-p 8001:8001`: Maps host port `8001` to container port `8001`. You can change the host port (e.g., `-p 5000:8001` to access on `http://localhost:5000`).
    * `--name authenticity-predictor`: Assigns a convenient name to your running container.
    * `authenticity-api`: The name of the Docker image to use.

    Your API should now be running within the Docker container, accessible via the mapped host port (e.g., `http://localhost:8001`).

**Docker Management Commands:**
* **Check running containers:** `docker ps`
* **View container logs:** `docker logs authenticity-predictor`
* **Stop the container:** `docker stop authenticity-predictor`
* **Remove the container (after stopping):** `docker rm authenticity-predictor`
* **Remove the Docker image (after stopping and removing any containers using it):** `docker rmi authenticity-api`

## API Endpoints

### Predict Authenticity (`POST /predict`)

Analyzes the provided user profile text and returns an authenticity assessment.

* **URL:** `/predict`
* **Method:** `POST`
* **Request Body (`application/json`):**
    ```json
    {
      "user_id": "user_alpha_123",
      "headline": "A highly motivated, results-driven professional.",
      "bio": "Passionate about leveraging cutting-edge solutions to drive transformative growth and achieve tangible outcomes in dynamic environments."
    }
    ```
    * `user_id` (string, required): A unique identifier for the user profile.
    * `headline` (string, required): The user's profile headline.
    * `bio` (string, required): The user's profile biography.

* **Success Response (`200 OK`, `application/json`):**
    ```json
    {
      "user_id": "user_alpha_123",
      "authenticity_score": 0.2185,
      "verdict": "likely_fabricated",
      "reason": "Content shows signs of fabrication or exaggeration. Suspicious terms include: highly motivated, results-driven, passionate, leveraging, cutting-edge, transformative, tangible outcomes, dynamic. High density of generic buzzwords (8 detected). Low readability score (38.75), indicating unusual phrasing. Average readability (38.75).",
      "flagged_fields": ["headline", "bio"]
    }
    ```
    * `authenticity_score` (float): A value between 0.0 and 1.0, where higher scores indicate greater authenticity.
    * `verdict` (string): The categorical assessment: `"authentic"`, `"likely_fabricated"`, or `"borderline"`.
    * `reason` (string): A descriptive explanation for the verdict, incorporating insights from LIME and feature analysis.
    * `flagged_fields` (list of strings): A list indicating which input fields (`"headline"`, `"bio"`) were identified as suspicious.

* **Error Response (`500 Internal Server Error`, `application/json`):**
    ```json
    {
      "detail": "Prediction failed: An unexpected error occurred."
    }
    ```

### Health Check (`GET /health`)

Checks the operational status of the API and verifies that all necessary models are loaded.

* **URL:** `/health`
* **Method:** `GET`
* **Success Response (`200 OK`, `application/json`):**
    ```json
    {
      "status": "healthy",
      "message": "API is running and model is loaded"
    }
    ```

### Version Info (`GET /version`)

Provides details about the deployed model and configuration versions.

* **URL:** `/version`
* **Method:** `GET`
* **Success Response (`200 OK`, `application/json`):**
    ```json
    {
      "model_version": "1.0.0",
      "config_version": "1.0.0"
    }
    ```
    *(Values are loaded from `config.json`)*

## Configuration

The API's behavior is customizable via the `config.json` file. This file must be present in the project's root directory.

```json
{
  "verdict_thresholds": {
    "authentic": 0.75,
    "fabricated": 0.35
  },
  "common_spam_phrases": [
    "highly motivated", "innovative", "results-driven", "impactful",
    "synergistic", "value-added", "proactive", "cutting-edge",
    "scalable", "robust", "seamless", "transformative", "holistic",
    "optimizing", "leveraging", "disruptive", "empowering",
    "fostering", "driving", "propelling", "leading", "strategic",
    "visionary", "growth-hacker", "thought-leader", "agile", "scrum",
    "excel", "drive", "deliver", "maximize", "optimize", "spearhead",
    "pioneer", "revolutionize", "transform", "impact", "catalyst",
    "facilitator", "architect", "subject matter expert",
    "thought leadership", "industry leader", "best-in-class",
    "world-class", "mission-critical", "high-impact",
    "bleeding-edge", "state-of-the-art", "passionate about",
    "passion for", "eager to apply", "contribute to",
    "dynamic environment", "unparalleled value", "maximize stakeholder",
    "complex problem spaces", "tangible outcomes",
    "pioneering advancements", "proven track record",
    "exceeding expectations", "transformative technologies",
    "intricate algorithms", "profound understanding",
    "practical deployment", "spearheaded multiple initiatives",
    "adeptness in", "complex problem spaces",
    "fostering innovation", "achieving tangible outcomes",
    "contribute to pioneering advancements", "technological landscape",
    "client-centric", "solution-oriented", "cross-functional",
    "interdisciplinary", "resource optimization"
  ],
  "model_version": "1.0.0",
  "config_version": "1.0.0"
}
verdict_thresholds: Defines the score cut-offs for "authentic" and "fabricated" verdicts. Scores falling in between are "borderline".
common_spam_phrases: A customizable list of buzzwords used in the overlap feature. Update this list to reflect common undesirable phrases in your specific domain.
model_version & config_version: Informational fields for tracking the versions of the deployed model and configuration.
Logging
The application utilizes Python's built-in logging module. All significant events, including successful model loading, configuration issues, and prediction errors, are logged to the console (standard output). This is particularly useful for monitoring the API's health and diagnosing issues in production environments.

Contributing
We welcome contributions to enhance this project! If you have suggestions, bug reports, or want to contribute code, please follow these steps:

Fork the repository.
Create a new branch (git checkout -b feature/your-feature-name).
Make your changes and ensure they adhere to the project's coding style.
Write clear and concise commit messages.
Push your branch (git push origin feature/your-feature-name).
Open a Pull Request with a detailed description of your changes.