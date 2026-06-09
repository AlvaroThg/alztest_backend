import re
from functools import lru_cache
from typing import Any

import numpy as np

from app.models.model_loader import load_emotion_model
from app.config.settings import get_settings
from app.schemas.prediction import EmotionInput, EmotionPredictionResponse


def preprocess(text: str) -> str:
    normalized = text.lower().strip()
    normalized = re.sub(r"https?://\S+|www\.\S+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def _get_pipeline(bundle: Any) -> Any:
    if isinstance(bundle, dict) and "pipeline" in bundle:
        return bundle["pipeline"]

    return bundle


def _predict_sklearn_emotion(
    payload: EmotionInput,
    bundle: Any,
) -> EmotionPredictionResponse:
    pipe = _get_pipeline(bundle)
    classes = pipe.classes_

    clean = preprocess(payload.text)
    proba = pipe.predict_proba([clean])[0]
    pred = str(pipe.predict([clean])[0])

    sorted_idx = np.argsort(proba)[::-1]
    ranking = [(str(classes[i]), round(float(proba[i]), 4)) for i in sorted_idx]

    return EmotionPredictionResponse(
        texto=payload.text,
        emocion_predicha=pred,
        probabilidades=ranking,
    )


@lru_cache
def _load_goemotions_runtime(
    translator_name: str,
    classifier_name: str,
) -> tuple[Any, Any, Any]:
    import torch
    from transformers import MarianMTModel, MarianTokenizer, pipeline

    translator_tok = MarianTokenizer.from_pretrained(translator_name)
    translator_model = MarianMTModel.from_pretrained(translator_name)
    translator_model.eval()

    classifier = pipeline(
        "text-classification",
        model=classifier_name,
        top_k=None,
        device=-1,
    )

    return translator_tok, translator_model, classifier


def _translate_es_en(text: str, translator_tok: Any, translator_model: Any) -> str:
    import torch

    inputs = translator_tok([text], return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        tokens = translator_model.generate(**inputs)

    return str(translator_tok.decode(tokens[0], skip_special_tokens=True))


def _predict_goemotions(
    payload: EmotionInput,
    bundle: dict[str, Any],
) -> EmotionPredictionResponse:
    translator_name = str(bundle["translator_name"])
    classifier_name = str(bundle["classifier_name"])
    en_to_es = bundle.get("en_to_es", {})
    threshold = float(bundle.get("threshold", 0.10))
    use_translator = get_settings().emotion_use_translator

    if use_translator:
        translator_tok, translator_model, classifier = _load_goemotions_runtime(
            translator_name,
            classifier_name,
        )
        text_en = _translate_es_en(payload.text, translator_tok, translator_model)
    else:
        classifier = _load_goemotions_classifier(classifier_name)
        text_en = payload.text

    results = classifier(text_en[:512])[0]
    results.sort(key=lambda result: result["score"], reverse=True)

    ranking = [
        (str(en_to_es.get(result["label"], result["label"])), round(float(result["score"]), 4))
        for result in results
    ]
    detected = [(emotion, score) for emotion, score in ranking if score >= threshold]
    if not detected and ranking:
        detected = [ranking[0]]

    predicted = detected[0][0] if detected else "neutral"

    return EmotionPredictionResponse(
        texto=payload.text,
        emocion_predicha=predicted,
        probabilidades=ranking,
        traduccion_en=text_en,
        emociones_detectadas=detected,
        top_5=ranking[:5],
    )


def predict_emotion(payload: EmotionInput) -> EmotionPredictionResponse:
    bundle = load_emotion_model()

    if isinstance(bundle, dict) and {"translator_name", "classifier_name"}.issubset(bundle):
        return _predict_goemotions(payload, bundle)

    return _predict_sklearn_emotion(payload, bundle)


@lru_cache
def _load_goemotions_classifier(classifier_name: str) -> Any:
    from transformers import pipeline

    return pipeline(
        "text-classification",
        model=classifier_name,
        top_k=None,
        device=-1,
    )
