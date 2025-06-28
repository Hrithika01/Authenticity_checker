import os
import json
import logging
import torch
import torch.nn as nn
import numpy as np
import re
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from transformers import DistilBertTokenizerFast, DistilBertModel
from textstat import flesch_reading_ease
from lime.lime_text import LimeTextExplainer
import joblib
from typing import List, Optional

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define paths for model artifacts
MODEL_DIR = "model_artifacts"
MODEL_PATH = os.path.join(MODEL_DIR, "model.pth")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "distilbert_tokenizer")
READABILITY_SCALER_PATH = os.path.join(MODEL_DIR, "readability_scaler.pkl")
OVERLAP_SCALER_PATH = os.path.join(MODEL_DIR, "overlap_scaler.pkl")
CONFIG_FILE = "config.json"

# FastAPI app
app = FastAPI(title="Authenticity Prediction API", description="Predicts authenticity of user profiles using a hybrid TF-IDF and DistilBERT model.")

# New Pydantic model for the nested 'profile_data'
class ProfileData(BaseModel):
    headline: Optional[str] = ""
    bio: Optional[str] = ""

# Updated Input model for FastAPI to include 'profile_data'
class ProfileInput(BaseModel):
    user_id: str
    profile_data: ProfileData

# Output model for FastAPI
class PredictionOutput(BaseModel):
    user_id: str
    authenticity_score: float
    verdict: str
    reason: str
    flagged_fields: List[str]

# Check if all required artifacts exist
def check_artifacts_exist():
    required_files = [
        MODEL_PATH,
        VECTORIZER_PATH,
        READABILITY_SCALER_PATH,
        OVERLAP_SCALER_PATH,
        os.path.join(TOKENIZER_PATH, "vocab.txt"),
        os.path.join(TOKENIZER_PATH, "tokenizer_config.json"),
    ]
    missing = [f for f in required_files if not os.path.exists(f)]
    if not os.path.isdir(TOKENIZER_PATH):
        missing.append(TOKENIZER_PATH)
    return missing

# Load configuration
try:
    with open(CONFIG_FILE, 'r') as f:
        config = json.load(f)
        
    logger.info(f"✅ Configuration loaded from {CONFIG_FILE}")
except FileNotFoundError:
    logger.warning(f"❌ Error: {CONFIG_FILE} not found. Using default configuration.")
    config = {
        "verdict_thresholds": {
            "authentic": 0.75,
            "fabricated": 0.35
        },
        "common_spam_phrases": [
            "highly motivated", "innovative", "results-driven", "impactful", "synergistic",
            "value-added", "proactive", "cutting-edge", "scalable", "robust", "seamless",
            "transformative", "holistic", "optimizing", "leveraging", "disruptive",
            "empowering", "fostering", "driving", "propelling", "leading", "strategic",
            "visionary", "growth-hacker", "thought-leader", "agile", "scrum", "excel",
            "drive", "deliver", "maximize", "optimize", "spearhead", "pioneer",
            "revolutionize", "transform", "impact", "catalyst", "facilitator", "architect",
            "subject matter expert", "thought leadership", "industry leader",
            "best-in-class", "world-class", "mission-critical", "high-impact",
            "bleeding-edge", "state-of-the-art", "passionate about", "passion for",
            "eager to apply", "contribute to", "dynamic environment", "unparalleled value",
            "maximize stakeholder", "complex problem spaces", "tangible outcomes",
            "pioneering advancements", "proven track record", "exceeding expectations",
            "transformative technologies", "intricate algorithms", "profound understanding",
            "practical deployment", "spearheaded multiple initiatives", "adeptness in",
            "complex problem spaces", "fostering innovation", "achieving tangible outcomes",
            "contribute to pioneering advancements", "technological landscape",
            "client-centric", "solution-oriented", "cross-functional", "interdisciplinary",
            "resource optimization"
        ],
        "model_version": "1.0.0",
        "config_version": "1.0.0",
        "enable_partial_profile_fallback": True # Default to True if config file is missing
    }
except json.JSONDecodeError as e:
    logger.error(f"❌ Error decoding {CONFIG_FILE}: {e}. Falling back to default configuration and unknown versions.")
    config = {
        "verdict_thresholds": {"authentic": 0.75, "fabricated": 0.35},
        "common_spam_phrases": [],
        "enable_partial_profile_fallback": True
    }
except Exception as e:
    logger.error(f"❌ An unexpected error occurred while loading config: {e}. Falling back to default configuration and unknown versions.")
    config = {
        "verdict_thresholds": {"authentic": 0.75, "fabricated": 0.35},
        "common_spam_phrases": [],
        "enable_partial_profile_fallback": True
    }

# Access thresholds and buzzwords
authentic_threshold = config['verdict_thresholds']['authentic']
fabricated_threshold = config['verdict_thresholds']['fabricated']

# Compile buzzwords into regex patterns
compiled_buzzword_patterns = [
    re.compile(r'\b' + re.escape(phrase) + r'\b', re.IGNORECASE) 
    for phrase in config.get('common_spam_phrases', [])
]

# Get fallback setting
ENABLE_PARTIAL_PROFILE_FALLBACK = config.get("enable_partial_profile_fallback", True)

# Function to count buzzword overlap using regex
def count_buzzword_overlap(text, compiled_patterns):
    overlap_count = 0
    for pattern in compiled_patterns:
        overlap_count += len(list(pattern.finditer(text)))
    return overlap_count

# Model class definition
class TfidfBERTClassifier(nn.Module):
    def __init__(self, extra_dim, num_labels=2):
        super(TfidfBERTClassifier, self).__init__()
        self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(768 + extra_dim, num_labels)

    def forward(self, input_ids, attention_mask, extra, labels=None):
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = bert_output.last_hidden_state[:, 0, :]
        combined = torch.cat((cls_output, extra), dim=1)
        logits = self.classifier(self.dropout(combined))
        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)
        return {'loss': loss, 'logits': logits}

# Load model artifacts
missing_artifacts = check_artifacts_exist()
if missing_artifacts:
    error_msg = f"Missing artifacts: {', '.join(missing_artifacts)}. Please ensure all files are in {MODEL_DIR}."
    logger.error(f"❌ {error_msg}")
    raise FileNotFoundError(error_msg)

try:
    logger.info("✅ Loading model artifacts...")
    vectorizer = joblib.load(VECTORIZER_PATH)
    tokenizer = DistilBertTokenizerFast.from_pretrained(TOKENIZER_PATH)
    readability_scaler = joblib.load(READABILITY_SCALER_PATH)
    overlap_scaler = joblib.load(OVERLAP_SCALER_PATH)
    
    # Initialize model with extra_dim=302 (300 TF-IDF features + 1 readability + 1 overlap)
    model = TfidfBERTClassifier(extra_dim=302)
    # Load model weights with map_location to handle CPU-only environments
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    
    # Set device and evaluation mode
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    logger.info(f"✅ Model loaded successfully on {device}")
except Exception as e:
    logger.error(f"❌ Failed to load model artifacts: {e}")
    raise Exception(f"Failed to load model artifacts: {str(e)}. Please ensure all files are in {MODEL_DIR}.")

# Initialize LIME explainer
class_names_for_lime = ['likely_fabricated', 'authentic']
explainer = LimeTextExplainer(class_names=class_names_for_lime)

# LIME-compatible predictor function (now with batching for efficiency)
def lime_predict_proba(texts):
    # Prepare TF-IDF features for all texts in a batch
    tfidf_features_batch = vectorizer.transform(texts).toarray()

    # Prepare readability and overlap features for all texts
    readability_scores_raw = np.array([flesch_reading_ease(t) for t in texts]).reshape(-1, 1)
    overlap_scores_raw = np.array([count_buzzword_overlap(t, compiled_buzzword_patterns) for t in texts]).reshape(-1, 1)

    readability_scores_scaled = readability_scaler.transform(readability_scores_raw)
    overlap_scores_scaled = overlap_scaler.transform(overlap_scores_raw)

    extra_features_batch_np = np.hstack((
        tfidf_features_batch,
        readability_scores_scaled,
        overlap_scores_scaled
    ))
    extra_features_batch_tensor = torch.tensor(extra_features_batch_np, dtype=torch.float32).to(device)

    # Tokenize all texts in a batch
    inputs = tokenizer(texts, return_tensors="pt", truncation=True, padding="max_length", max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'], extra=extra_features_batch_tensor)
        logits = outputs['logits']
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    
    return probs

# Check authenticity function
def check_authenticity(user_id: str, headline: str, bio: str):
    # Ensure fields are strings, even if they come as None
    headline = headline if headline is not None else ""
    bio = bio if bio is not None else ""

    text = f"{headline} {bio}".strip() # Combine and strip extra spaces

    # --- START OF MODIFIED FALLBACK LOGIC WITH 400 STATUS ---
    # Case 1: No text provided at all, and fallback is disabled.
    if not text and not ENABLE_PARTIAL_PROFILE_FALLBACK:
        logger.warning(f"User {user_id}: Both headline and bio are empty. Fallback disabled. Raising 400.")
        raise HTTPException(
            status_code=400,
            detail="Insufficient profile data: Both headline and bio are empty, and partial profile fallback is disabled."
        )
    
    # Case 2: Fallback is disabled, and only one of the fields is present.
    if not ENABLE_PARTIAL_PROFILE_FALLBACK:
        if (headline and not bio) or (bio and not headline):
            logger.warning(f"User {user_id}: Only one of headline or bio is provided. Fallback disabled. Raising 400.")
            raise HTTPException(
                status_code=400,
                detail="Insufficient profile data: Only one of headline or bio is present, and partial profile fallback is disabled. Both fields are required for prediction."
            )
    # --- END OF MODIFIED FALLBACK LOGIC WITH 400 STATUS ---

    reason_parts_initial = []

    # Preprocessing
    tfidf_features_input = vectorizer.transform([text]).toarray()
    readability_score_input_raw = flesch_reading_ease(text)
    overlap_score_input_raw = count_buzzword_overlap(text, compiled_buzzword_patterns)
    
    readability_score_input_scaled = readability_scaler.transform(np.array([[readability_score_input_raw]]))
    overlap_score_input_scaled = overlap_scaler.transform(np.array([[overlap_score_input_raw]]))
    
    extra_features_input_np = np.hstack((
        tfidf_features_input,
        readability_score_input_scaled,
        overlap_score_input_scaled
    ))
    
    inputs_on_device = tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=128)
    inputs_on_device = {k: v.to(device) for k, v in inputs_on_device.items()}
    extra_features_input_tensor = torch.tensor(extra_features_input_np, dtype=torch.float32).to(device)
    
    # Inference
    with torch.no_grad():
        outputs = model(input_ids=inputs_on_device['input_ids'], attention_mask=inputs_on_device['attention_mask'], extra=extra_features_input_tensor)
        logits = outputs['logits']
        prob = torch.softmax(logits, dim=1)
        authenticity_score = round(prob[0][1].item(), 4)
    
    # LIME explanation (only if text is not empty, as LIME on empty text is not useful)
    explanation = None
    if text.strip():
        try:
            explanation = explainer.explain_instance(
                text,
                classifier_fn=lime_predict_proba,
                labels=[0, 1],
                num_features=7,
                num_samples=300
            )
        except Exception as e:
            logger.error(f"Error generating LIME explanation for user {user_id}: {e}")
    
    # Construct verdict, reason, and flagged fields
    verdict = ""
    reason_parts = reason_parts_initial
    flagged_fields = []
    
    if authenticity_score >= authentic_threshold:
        verdict = "authentic"
    elif authenticity_score <= fabricated_threshold:
        verdict = "likely_fabricated"
    else:
        verdict = "borderline"
    
    if verdict == "authentic":
        reason_parts.append("Content appears genuine and original.")
        if explanation:
            positive_features = [word for word, weight in explanation.as_list(label=1) if weight > 0.05]
            if positive_features:
                reason_parts.append(f"Key authentic indicators: {', '.join(positive_features)}.")
    else: # This covers "likely_fabricated" and "borderline" cases
        if verdict == "likely_fabricated":
            reason_parts.append("Content shows signs of fabrication or exaggeration.")
        elif verdict == "borderline":
            reason_parts.append("Authenticity is borderline.")

        # LIME-based flagging for non-authentic cases (fabricated and borderline)
        if explanation:
            negative_features = [word for word, weight in explanation.as_list(label=0) if weight > 0.05]
            if negative_features:
                if verdict == "likely_fabricated":
                    reason_parts.append(f"Suspicious terms include: {', '.join(negative_features)}.")
                else: # borderline
                    reason_parts.append(f"Potential suspicious terms: {', '.join(negative_features)}.")

                for feature in negative_features:
                    feature_pattern = re.compile(r'\b' + re.escape(feature) + r'\b', re.IGNORECASE)
                    if headline and feature_pattern.search(headline):
                        if "headline" not in flagged_fields: flagged_fields.append("headline")
                    if bio and feature_pattern.search(bio):
                        if "bio" not in flagged_fields: flagged_fields.append("bio")
            
            # For borderline, also add features that contribute to either class but are significant
            if verdict == "borderline":
                mixed_features = [word for word, weight in explanation.as_list(label=1) if abs(weight) > 0.03]
                if mixed_features:
                    current_reason_str = " ".join(reason_parts).lower()
                    new_mixed_features = [f for f in mixed_features if f.lower() not in current_reason_str]
                    if new_mixed_features:
                        reason_parts.append(f"Presence of mixed signals, with key terms: {', '.join(new_mixed_features)}.")

        # Buzzword-based flagging (applies to fabricated and borderline)
        if overlap_score_input_raw > 5:
            reason_parts.append(f"High density of generic buzzwords ({int(overlap_score_input_raw)} detected).")
            headline_buzzwords_count = count_buzzword_overlap(headline, compiled_buzzword_patterns)
            bio_buzzwords_count = count_buzzword_overlap(bio, compiled_buzzword_patterns)
           
            if headline_buzzwords_count > 0 and (headline_buzzwords_count >= bio_buzzwords_count or not bio):
                if "headline" not in flagged_fields: flagged_fields.append("headline")
            if bio_buzzwords_count > 0 and (bio_buzzwords_count > headline_buzzwords_count or not headline):
                 if "bio" not in flagged_fields: flagged_fields.append("bio")
            if headline_buzzwords_count > 0 and bio_buzzwords_count > 0 and abs(headline_buzzwords_count - bio_buzzwords_count) <= 1:
                if "headline" not in flagged_fields: flagged_fields.append("headline")
                if "bio" not in flagged_fields: flagged_fields.append("bio")

        elif 3 < overlap_score_input_raw <= 5: 
            reason_parts.append(f"Moderate buzzword usage ({int(overlap_score_input_raw)} detected).")
            if headline and count_buzzword_overlap(headline, compiled_buzzword_patterns) > 0:
                if "headline" not in flagged_fields: flagged_fields.append("headline")
            if bio and count_buzzword_overlap(bio, compiled_buzzword_patterns) > 0:
                if "bio" not in flagged_fields: flagged_fields.append("bio")

        # Readability-based flagging (applies to fabricated and borderline)
        if readability_score_input_raw < 40:
            reason_parts.append(f"Low readability score ({readability_score_input_raw:.2f}), indicating unusual phrasing.")
            if bio and "bio" not in flagged_fields: flagged_fields.append("bio")
        elif 40 <= readability_score_input_raw < 60:
            reason_parts.append(f"Average readability ({readability_score_input_raw:.2f}).")
            if bio and "bio" not in flagged_fields: flagged_fields.append("bio")
            
    final_reason = " ".join(reason_parts).strip()
    if not final_reason:
        if verdict == "authentic": final_reason = "Content appears genuine."
        elif verdict == "likely_fabricated": final_reason = "Content shows signs of fabrication."
        else: final_reason = "Content has unclear authenticity."
    
    return {
        "user_id": user_id,
        "authenticity_score": authenticity_score,
        "verdict": verdict,
        "reason": final_reason,
        "flagged_fields": list(set(flagged_fields))
    }

@app.get("/version")
async def get_version_info():
    return {
        "model_version": config.get("model_version", "Unknown"),
        "config_version": config.get("config_version", "Unknown")
    }


# FastAPI endpoint
@app.post("/check-profile", response_model=PredictionOutput)
async def predict_authenticity(input_data: ProfileInput):
    try:
        result = check_authenticity(
            input_data.user_id,
            input_data.profile_data.headline,
            input_data.profile_data.bio
        )
        return result
    except HTTPException as e: # Catch HTTPException specifically
        logger.error(f"Client error during prediction for user {input_data.user_id}: {e.detail}")
        raise e # Re-raise the HTTPException
    except Exception as e:
        logger.error(f"Unexpected error during prediction for user {input_data.user_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed due to an internal server error: {str(e)}")

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "API is running and model is loaded"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)