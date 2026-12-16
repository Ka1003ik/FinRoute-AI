"""FastAPI production serving endpoint for FinRoute AI ensemble classifier."""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Union

import joblib
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.evaluation.threshold_optimizer import apply_per_class_thresholds, PerClassThresholds
from src.features.bert_tokenizer import MAX_TOKEN_LENGTH, TextBatchCollator
from src.models.ensemble import EnsembleClassifier, EnsembleConfig


# Global model instance
ensemble_model: Optional[EnsembleClassifier] = None
MODEL_LOADED = False
START_TIME = time.time()


class PredictionRequest(BaseModel):
    """Request model for single prediction."""
    text: str = Field(..., min_length=1, max_length=5000, description="Complaint narrative text")
    return_probabilities: bool = Field(default=False, description="Return class probabilities")


class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions."""
    texts: List[str] = Field(..., min_items=1, max_items=100, description="List of complaint narratives")
    return_probabilities: bool = Field(default=False, description="Return class probabilities")


class PredictionResponse(BaseModel):
    """Response model for single prediction."""
    predicted_product: str
    confidence: float
    probabilities: Optional[dict[str, float]] = None
    is_ambiguous: bool = False
    top_2_products: Optional[List[str]] = None


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[PredictionResponse]
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    uptime_seconds: float
    model_loaded: bool
    model_info: dict


def load_model_artifacts():
    """Load all model artifacts from v3 outputs."""
    root = Path(__file__).resolve().parents[3]  # Go up to project root

    # Paths to v3 artifacts
    classical_path = root / "outputs" / "experiments" / "v3" / "classical" / "model" / "classical_best.joblib"
    distilbert_path = root / "models" / "transformer" / "distilbert_product_classifier_v3"
    validation_csv = root / "data" / "processed" / "splits_v3" / "validation.csv"

    # Verify files exist
    if not classical_path.exists():
        raise FileNotFoundError(f"Classical model not found: {classical_path}")
    if not distilbert_path.exists():
        raise FileNotFoundError(f"DistilBERT model not found: {distilbert_path}")
    if not validation_csv.exists():
        raise FileNotFoundError(f"Validation CSV not found: {validation_csv}")

    # Labels (must match training)
    labels = [
        "Bank account or service",
        "Credit card",
        "Credit reporting",
        "Debt collection",
        "Debt or credit management",
        "Loan",
        "Money transfer or virtual currency",
        "Mortgage",
        "Payday loan",
        "Prepaid card",
        "Student loan",
    ]

    # Load classical bundle to get labels
    classical_bundle = joblib.load(classical_path)
    actual_labels = [str(label) for label in classical_bundle["classifier"].classes_]

    # Create ensemble config
    config = EnsembleConfig(
        classical_weight=0.4,
        distilbert_weight=0.6,
        use_per_class_thresholds=True,
        threshold_strategy="global_coordinate_ascent",
    )

    # Create ensemble classifier
    ensemble = EnsembleClassifier(
        classical_model_path=classical_path,
        distilbert_model_path=distilbert_path,
        labels=actual_labels,
        config=config,
    )

    # Fit thresholds on validation data
    import pandas as pd
    val_df = pd.read_csv(
        validation_csv,
        usecols=["Consumer complaint narrative", "Product"],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    val_texts = val_df["Consumer complaint narrative"].tolist()
    val_labels = val_df["Product"].tolist()

    ensemble.fit_thresholds(val_texts, val_labels)

    return ensemble, actual_labels


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global ensemble_model, MODEL_LOADED, START_TIME

    START_TIME = time.time()

    try:
        ensemble_model, labels = load_model_artifacts()
        MODEL_LOADED = True
        print(f"✓ Model loaded successfully with {len(labels)} classes")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        MODEL_LOADED = False

    yield

    # Cleanup
    ensemble_model = None
    MODEL_LOADED = False


app = FastAPI(
    title="FinRoute AI - CFPB Complaint Classifier",
    description="Production API for 11-class financial product complaint classification using ensemble of classical ML and DistilBERT",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if MODEL_LOADED else "degraded",
        uptime_seconds=time.time() - START_TIME,
        model_loaded=MODEL_LOADED,
        model_info={
            "ensemble_type": "Classical TF-IDF + DistilBERT",
            "num_classes": 11,
            "classical_weight": 0.4,
            "distilbert_weight": 0.6,
            "threshold_optimization": "global_coordinate_ascent",
        },
    )


@app.get("/model/info")
async def model_info():
    """Get detailed model information."""
    if not MODEL_LOADED or ensemble_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "labels": ensemble_model.labels,
        "config": {
            "classical_weight": ensemble_model.config.classical_weight,
            "distilbert_weight": ensemble_model.config.distilbert_weight,
            "use_per_class_thresholds": ensemble_model.config.use_per_class_thresholds,
            "threshold_strategy": ensemble_model.config.threshold_strategy,
        },
        "thresholds": (
            {label: float(ensemble_model.thresholds.thresholds[label])
             for label in ensemble_model.labels}
            if ensemble_model.thresholds is not None else None
        ),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Single prediction endpoint."""
    if not MODEL_LOADED or ensemble_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Get probabilities
        probs = ensemble_model.predict_proba([request.text])
        probs = probs[0]

        # Get prediction with thresholds
        preds = ensemble_model.predict([request.text])
        pred_idx = preds[0]
        predicted_product = ensemble_model.labels[pred_idx]
        confidence = float(probs[pred_idx])

        # Check ambiguity (top-2 margin)
        sorted_probs = np.sort(probs)[::-1]
        top_2_margin = sorted_probs[0] - sorted_probs[1]
        top_2_indices = np.argsort(probs)[::-1][:2]
        top_2_products = [ensemble_model.labels[i] for i in top_2_indices]
        is_ambiguous = top_2_margin < 0.15  # Default margin threshold

        response = PredictionResponse(
            predicted_product=predicted_product,
            confidence=confidence,
            is_ambiguous=is_ambiguous,
            top_2_products=top_2_products,
        )

        if request.return_probabilities:
            response.probabilities = {
                label: float(probs[i])
                for i, label in enumerate(ensemble_model.labels)
            }

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """Batch prediction endpoint."""
    if not MODEL_LOADED or ensemble_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(request.texts) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 texts per batch")

    try:
        start_time = time.time()

        # Get probabilities
        probs = ensemble_model.predict_proba(request.texts)

        # Get predictions with thresholds
        preds = ensemble_model.predict(request.texts)

        processing_time = (time.time() - start_time) * 1000

        predictions = []
        for i, (pred_idx, prob_row) in enumerate(zip(preds, probs)):
            predicted_product = ensemble_model.labels[pred_idx]
            confidence = float(prob_row[pred_idx])

            # Check ambiguity
            sorted_probs = np.sort(prob_row)[::-1]
            top_2_margin = sorted_probs[0] - sorted_probs[1]
            top_2_indices = np.argsort(prob_row)[::-1][:2]
            top_2_products = [ensemble_model.labels[j] for j in top_2_indices]
            is_ambiguous = top_2_margin < 0.15

            pred_response = PredictionResponse(
                predicted_product=predicted_product,
                confidence=confidence,
                is_ambiguous=is_ambiguous,
                top_2_products=top_2_products,
            )

            if request.return_probabilities:
                pred_response.probabilities = {
                    label: float(prob_row[j])
                    for j, label in enumerate(ensemble_model.labels)
                }

            predictions.append(pred_response)

        return BatchPredictionResponse(
            predictions=predictions,
            processing_time_ms=processing_time,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


# Run with: uvicorn src.serving.main:app --host 0.0.0.0 --port 8000
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)