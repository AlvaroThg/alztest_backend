import base64

from app.api.dependencies import get_speech_to_text
from tests.conftest import DECLINE_DESCRIPTION, HEALTHY_DESCRIPTION

PERSON = {"age": 58, "sex": "female"}


class FakeSpeechToText:
    """Simula el servicio de voz a texto: siempre "escucha" el mismo texto."""

    def __init__(self, transcript: str) -> None:
        self.transcript = transcript

    async def transcribe(self, audio: bytes, audio_format: str) -> str:
        return self.transcript


def fake_audio() -> str:
    return base64.b64encode(b"\x00" * 5_000).decode()


def test_health_reports_the_model(api_client):
    body = api_client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_version"]


def test_text_screening_returns_a_traffic_light(api_client):
    response = api_client.post("/screenings/text", json={**PERSON, "text": HEALTHY_DESCRIPTION})

    assert response.status_code == 200
    body = response.json()
    assert body["risk_level"] == "green"
    assert [group["key"] for group in body["signal_groups"]] == ["vocabulary", "fluency", "content"]
    assert body["model_is_demo"] is True
    assert len(body["screening_id"]) == 36  # un UUID


def test_too_short_text_gets_a_friendly_message(api_client):
    response = api_client.post("/screenings/text", json={**PERSON, "text": "Un niño."})
    assert response.status_code == 422
    assert "al menos" in response.json()["detail"]


def test_audio_screening_uses_speech_to_text(api_client):
    api_client.app.dependency_overrides[get_speech_to_text] = lambda: FakeSpeechToText(DECLINE_DESCRIPTION)

    response = api_client.post(
        "/screenings/audio", json={**PERSON, "audio_base64": fake_audio(), "audio_format": "webm"}
    )

    assert response.status_code == 200
    assert response.json()["risk_level"] == "red"


def test_audio_without_api_key_explains_what_to_do(api_client):
    response = api_client.post(
        "/screenings/audio", json={**PERSON, "audio_base64": fake_audio(), "audio_format": "webm"}
    )
    assert response.status_code == 503
    assert "escribir" in response.json()["detail"]


def test_broken_audio_is_rejected(api_client):
    response = api_client.post(
        "/screenings/audio", json={**PERSON, "audio_base64": "esto no es base64!", "audio_format": "webm"}
    )
    assert response.status_code == 400


def test_admin_panel_needs_login(api_client):
    assert api_client.get("/admin/summary").status_code == 401


def test_admin_sees_the_saved_screenings(api_client):
    api_client.post("/screenings/text", json={**PERSON, "text": HEALTHY_DESCRIPTION})

    login = api_client.post("/auth/login", json={"username": "admin", "password": "contrasena-de-prueba"})
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    summary = api_client.get("/admin/summary", headers=headers).json()
    assert summary["total"] == 1
    assert summary["by_risk_level"] == {"green": 1}

    page = api_client.get("/admin/screenings", headers=headers).json()
    assert page["items"][0]["input_mode"] == "text"

    model = api_client.get("/admin/model", headers=headers).json()
    assert len(model["features"]) == 10


def test_wrong_password_is_rejected(api_client):
    response = api_client.post("/auth/login", json={"username": "admin", "password": "otra"})
    assert response.status_code == 401
