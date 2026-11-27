"""Preparación común de las pruebas.

Las pruebas usan una base SQLite temporal en lugar de Postgres y un servicio
de voz a texto falso, así corren en cualquier computadora sin internet.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]

# Debe ir antes de importar la app: la configuración se lee al importarla.
os.environ.update(
    {
        "SECRET_KEY": "clave-solo-para-pruebas-0123456789abcdef",
        "ADMIN_USERNAME": "admin",
        "ADMIN_PASSWORD": "contrasena-de-prueba",
        "MODEL_PATH": str(BACKEND_ROOT / "models" / "alztest_model.json"),
        "SPEECH_TO_TEXT_API_KEY": "",
    }
)

HEALTHY_DESCRIPTION = (
    "En la cocina hay un niño parado arriba de un banquito que se está por caer. "
    "Está sacando galletas de un frasco que está en el armario y le pasa una a la niña, "
    "que estira la mano. La mujer, que parece la madre, seca un plato con un trapo "
    "mientras el agua se desborda del fregadero y moja el piso. Por la ventana, con "
    "cortinas, se ve el jardín. Ella está distraída y no se da cuenta de nada."
)

DECLINE_DESCRIPTION = (
    "Eh, bueno. Hay un, un chico. Arriba. Eh, ¿cómo se llama? La cosa esa. "
    "Mmm, él agarra eso. Y ella. Ella está ahí. Eh, no me sale la palabra. "
    "Está ahí, ahí con las cosas. Eh, mmm. El chico agarra eso. No sé qué más."
)


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    """Un cliente HTTP contra la app real, con base de datos temporal."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'pruebas.db'}")

    from fastapi.testclient import TestClient

    from app.config import get_settings
    from app.main import create_app

    get_settings.cache_clear()
    with TestClient(create_app()) as client:
        yield client
    get_settings.cache_clear()
