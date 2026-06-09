from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from app.config.settings import get_settings


def ensure_sklearn_pickle_compatibility() -> None:
    from sklearn.compose import _column_transformer
    from sklearn.impute import SimpleImputer

    if not hasattr(_column_transformer, "_RemainderColsList"):
        # Compatibility shim for pipelines pickled with scikit-learn 1.6.x.
        class _RemainderColsList(list):
            pass

        _RemainderColsList.__module__ = "sklearn.compose._column_transformer"
        _column_transformer._RemainderColsList = _RemainderColsList

    if not hasattr(SimpleImputer, "_fill_dtype"):
        SimpleImputer._fill_dtype = property(
            lambda self: getattr(self, "_fit_dtype", None)
        )


def patch_loaded_sklearn_model(model: Any) -> Any:
    seen: set[int] = set()

    def patch_object(value: Any) -> None:
        object_id = id(value)
        if object_id in seen:
            return

        seen.add(object_id)

        if (
            value.__class__.__name__ == "SimpleImputer"
            and not hasattr(value, "_fill_dtype")
            and hasattr(value, "_fit_dtype")
        ):
            value._fill_dtype = value._fit_dtype

        for child in getattr(value, "__dict__", {}).values():
            if isinstance(child, dict):
                for item in child.values():
                    patch_object(item)
            elif isinstance(child, (list, tuple)):
                for item in child:
                    patch_object(item)
            elif hasattr(child, "__dict__"):
                patch_object(child)

    patch_object(model)
    return model


@lru_cache
def load_model_from_path(configured_path: str, expected_filename: str) -> Any:
    model_path = Path(configured_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encontro el modelo en {model_path}. "
            f"Coloca el modelo como {expected_filename} o configura la variable de entorno correspondiente."
        )

    ensure_sklearn_pickle_compatibility()
    model = joblib.load(model_path)
    return patch_loaded_sklearn_model(model)


def load_model() -> Any:
    return load_model_from_path(get_settings().model_path, "final_model.joblib")


def load_emotion_model() -> Any:
    return load_model_from_path(
        get_settings().emotion_model_path,
        "emotion_go28_meta.joblib",
    )


def get_model_status() -> dict[str, str | bool]:
    model_path = Path(get_settings().model_path)

    return {
        "configured_path": str(model_path),
        "exists": model_path.exists(),
        "filename": model_path.name,
    }


def get_emotion_model_status() -> dict[str, str | bool]:
    model_path = Path(get_settings().emotion_model_path)

    return {
        "configured_path": str(model_path),
        "exists": model_path.exists(),
        "filename": model_path.name,
    }
