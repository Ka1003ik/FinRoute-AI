from __future__ import annotations

from typing import Any


def predict(text: str, *, top_k: int = 3) -> dict[str, Any]:
    from src.inference.predictor import predict as predictor_predict

    return predictor_predict(text, top_k=top_k)


def predict_batch(texts: list[str], *, top_k: int = 3) -> list[dict[str, Any]]:
    from src.inference import get_predictor

    return get_predictor().predict_batch(texts, top_k=top_k)
