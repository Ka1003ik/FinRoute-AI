"""FastAPI application for calibrated FinRoute AI complaint routing."""

from __future__ import annotations

from contextlib import asynccontextmanager
import hmac
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.recommendations import get_suggested_actions

if TYPE_CHECKING:
    from src.inference import Predictor


MAX_BATCH_SIZE = 32
MAX_TEXT_LENGTH = 20_000
READINESS_TEXT = "FinRoute API readiness check."
DEFAULT_MODEL_NAME = "distilbert-v3"


class PredictRequest(BaseModel):
    """A single complaint or a bounded batch of complaint narratives."""

    model_config = ConfigDict(extra="forbid")

    text: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LENGTH)] | None = None
    texts: list[Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LENGTH)]] | None = None
    top_k: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def validate_payload(self) -> "PredictRequest":
        if (self.text is None) == (self.texts is None):
            raise ValueError("Provide exactly one of 'text' or 'texts'.")
        entries = [self.text] if self.text is not None else self.texts
        if self.texts is not None and not 1 <= len(self.texts) <= MAX_BATCH_SIZE:
            raise ValueError(f"'texts' must contain between 1 and {MAX_BATCH_SIZE} items.")
        if any(not entry.strip() for entry in entries or []):
            raise ValueError("Complaint text cannot be blank.")
        return self


class TopKPrediction(BaseModel):
    label: str
    confidence: float


class Prediction(BaseModel):
    label: str
    confidence: float
    top_k_predictions: list[TopKPrediction]
    confidence_margin: float
    margin_threshold: float
    ambiguous: bool
    escalated: bool
    routing_decision: str


class PredictResponse(BaseModel):
    predictions: list[Prediction]


class BankComplaint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complaint_id: Annotated[str, Field(min_length=1, max_length=128)]
    text: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LENGTH)]

    @field_validator("complaint_id", mode="before")
    @classmethod
    def normalize_complaint_id(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


class BankClassificationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complaints: Annotated[
        list[BankComplaint], Field(min_length=1, max_length=MAX_BATCH_SIZE)
    ]
    top_k: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def validate_complaints(self) -> "BankClassificationRequest":
        ids = [complaint.complaint_id.strip() for complaint in self.complaints]
        if any(not complaint_id for complaint_id in ids):
            raise ValueError("Complaint IDs cannot be blank.")
        if len(set(ids)) != len(ids):
            raise ValueError("Complaint IDs must be unique within a request.")
        if any(not complaint.text.strip() for complaint in self.complaints):
            raise ValueError("Complaint text cannot be blank.")
        return self


class BankComplaintPrediction(BaseModel):
    complaint_id: str
    label: str
    confidence: float
    top_k_predictions: list[TopKPrediction]
    confidence_margin: float
    margin_threshold: float
    requires_human_review: bool
    recommended_queue: str
    suggested_actions: list[str]


class BankClassificationResponse(BaseModel):
    predictions: list[BankComplaintPrediction]


class HealthResponse(BaseModel):
    status: str
    model: str
    labels: int


def _read_model_labels(predictor: Any) -> list[str]:
    model_dir = getattr(predictor, "model_dir", None)
    if model_dir is not None:
        mapping_path = Path(model_dir) / "label_mapping.json"
        try:
            mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Unable to read saved model labels: {mapping_path}") from exc
        labels = mapping.get("labels") if isinstance(mapping, dict) else None
    else:
        labels = getattr(predictor, "labels", None)

    if not isinstance(labels, list) or not labels or not all(
        isinstance(label, str) and label for label in labels
    ):
        raise RuntimeError("The prediction model must expose a non-empty list of labels.")
    return labels


def _model_name(predictor: Any) -> str:
    model_dir = getattr(predictor, "model_dir", None)
    if model_dir is None or Path(model_dir).name == "distilbert_product_classifier_v3":
        return DEFAULT_MODEL_NAME
    return Path(model_dir).name


def get_api_predictor() -> Predictor:
    """Return the shared predictor configured by the inference factory."""
    from src.inference import get_predictor as get_shared_predictor

    return get_shared_predictor()


def create_app(
    predictor: Any | None = None,
    *,
    api_key: str | None = None,
) -> FastAPI:
    """Create the API; callers may inject an already constructed predictor."""

    def authenticate_client(
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> None:
        expected_key = api_key if api_key is not None else os.environ.get("FINROUTE_API_KEY")
        if not expected_key:
            raise HTTPException(
                status_code=503,
                detail="Prediction API authentication is not configured.",
            )
        if x_api_key is None or not hmac.compare_digest(x_api_key, expected_key):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_predictor = predictor if predictor is not None else get_api_predictor()
        shared_predict = None
        if predictor is None:
            from src.inference import predict as shared_predict

        labels = _read_model_labels(active_predictor)
        if shared_predict is None:
            active_predictor.predict(READINESS_TEXT, top_k=1)
        else:
            shared_predict(READINESS_TEXT, top_k=1)
        app.state.predictor = active_predictor
        app.state.shared_predict = shared_predict
        app.state.label_count = len(labels)
        app.state.model_name = _model_name(active_predictor)
        yield

    application = FastAPI(
        title="FinRoute AI Prediction API",
        description="Classify complaint narratives and flag uncertain routing for human review.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse, tags=["operations"])
    def health(request: Request) -> HealthResponse:
        predictor_instance = getattr(request.app.state, "predictor", None)
        label_count = getattr(request.app.state, "label_count", None)
        if predictor_instance is None or label_count is None:
            raise HTTPException(status_code=503, detail="Prediction model is not ready.")
        return HealthResponse(
            status="ok",
            model=request.app.state.model_name,
            labels=label_count,
        )

    def run_predictions(
        texts: list[str],
        top_k: int,
        request: Request,
        *,
        use_shared_predict: bool = False,
    ) -> list[dict[str, Any]]:
        predictor_instance = getattr(request.app.state, "predictor", None)
        label_count = getattr(request.app.state, "label_count", None)
        if predictor_instance is None or label_count is None:
            raise HTTPException(status_code=503, detail="Prediction model is not ready.")
        if top_k > label_count:
            raise HTTPException(
                status_code=422,
                detail=f"top_k cannot exceed the number of labels ({label_count}).",
            )

        try:
            shared_predict = getattr(request.app.state, "shared_predict", None)
            if use_shared_predict and callable(shared_predict):
                predictions = [shared_predict(texts[0], top_k=top_k)]
            else:
                predict_batch = getattr(predictor_instance, "predict_batch", None)
                if callable(predict_batch):
                    predictions = predict_batch(texts, top_k=top_k)
                else:
                    predictions = [
                        predictor_instance.predict(text, top_k=top_k)
                        for text in texts
                    ]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return predictions

    @application.post(
        "/predict",
        response_model=PredictResponse,
        tags=["inference"],
        dependencies=[Depends(authenticate_client)],
    )
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        texts = [payload.text] if payload.text is not None else payload.texts
        predictions = run_predictions(
            texts or [],
            payload.top_k,
            request,
            use_shared_predict=payload.text is not None,
        )
        return PredictResponse(
            predictions=[
                Prediction(
                    label=result["label"],
                    confidence=result["confidence"],
                    top_k_predictions=[
                        TopKPrediction(label=item["label"], confidence=item["score"])
                        for item in result["top_k"]
                    ],
                    confidence_margin=result["margin"],
                    margin_threshold=result["margin_threshold"],
                    ambiguous=result["requires_review"],
                    escalated=result["requires_review"],
                    routing_decision=(
                        "human_review" if result["requires_review"] else "auto_route"
                    ),
                )
                for result in predictions
            ]
        )

    @application.post(
        "/v1/complaints/classify",
        response_model=BankClassificationResponse,
        tags=["bank integration"],
        summary="Classify complaints submitted by an authenticated bank backend",
        dependencies=[Depends(authenticate_client)],
    )
    def classify_bank_complaints(
        payload: BankClassificationRequest,
        request: Request,
    ) -> BankClassificationResponse:
        label_count = getattr(request.app.state, "label_count", None)
        if label_count is None:
            raise HTTPException(status_code=503, detail="Prediction model is not ready.")
        if payload.top_k > label_count:
            raise HTTPException(
                status_code=422,
                detail=f"top_k cannot exceed the number of labels ({label_count}).",
            )

        results = run_predictions(
            [complaint.text for complaint in payload.complaints],
            payload.top_k,
            request,
        )
        return BankClassificationResponse(
            predictions=[
                BankComplaintPrediction(
                    complaint_id=complaint.complaint_id,
                    label=result["label"],
                    confidence=result["confidence"],
                    top_k_predictions=[
                        TopKPrediction(label=item["label"], confidence=item["score"])
                        for item in result["top_k"]
                    ],
                    confidence_margin=result["margin"],
                    margin_threshold=result["margin_threshold"],
                    requires_human_review=result["requires_review"],
                    recommended_queue=(
                        "human_review" if result["requires_review"] else result["label"]
                    ),
                    suggested_actions=list(get_suggested_actions(result["label"])),
                )
                for complaint, result in zip(payload.complaints, results, strict=True)
            ]
        )

    return application


app = create_app()
