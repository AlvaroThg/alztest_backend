import base64
import csv
import io

from app.api.dependencies import get_speech_to_text
from app.ml.dataset_contract import COLUMNS
from app.ml.features import FEATURE_NAMES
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
    assert len(model["features"]) == len(FEATURE_NAMES)


def test_wrong_password_is_rejected(api_client):
    response = api_client.post("/auth/login", json={"username": "admin", "password": "otra"})
    assert response.status_code == 401


def admin_headers(api_client) -> dict[str, str]:
    login = api_client.post("/auth/login", json={"username": "admin", "password": "contrasena-de-prueba"})
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


def test_text_is_not_stored_without_consent(api_client):
    screening_id = api_client.post("/screenings/text", json={**PERSON, "text": HEALTHY_DESCRIPTION}).json()[
        "screening_id"
    ]
    detail = api_client.get(f"/admin/screenings/{screening_id}", headers=admin_headers(api_client)).json()
    assert detail["transcript"] is None
    assert detail["has_transcript"] is False


def test_text_is_stored_with_consent(api_client):
    response = api_client.post(
        "/screenings/text", json={**PERSON, "text": HEALTHY_DESCRIPTION, "allow_text_storage": True}
    )
    detail = api_client.get(
        f"/admin/screenings/{response.json()['screening_id']}", headers=admin_headers(api_client)
    ).json()
    assert detail["transcript"] == HEALTHY_DESCRIPTION
    assert set(detail["features"]) == set(FEATURE_NAMES)


def test_voice_test_stores_the_transcript_never_the_audio(api_client):
    api_client.app.dependency_overrides[get_speech_to_text] = lambda: FakeSpeechToText(DECLINE_DESCRIPTION)
    response = api_client.post(
        "/screenings/audio",
        json={**PERSON, "audio_base64": fake_audio(), "audio_format": "webm", "allow_text_storage": True},
    )
    detail = api_client.get(
        f"/admin/screenings/{response.json()['screening_id']}", headers=admin_headers(api_client)
    ).json()
    assert detail["transcript"] == DECLINE_DESCRIPTION
    assert detail["input_mode"] == "audio"


def test_signals_outside_the_known_range_are_flagged_for_the_panel(api_client):
    """La descripción de prueba con deterioro es extrema a propósito: sale del rango conocido."""
    api_client.post("/screenings/text", json={**PERSON, "text": DECLINE_DESCRIPTION})
    headers = admin_headers(api_client)

    row = api_client.get("/admin/screenings", headers=headers).json()["items"][0]
    assert row["out_of_range_count"] > 0
    assert api_client.get("/admin/summary", headers=headers).json()["with_out_of_range"] == 1


def test_labeled_tests_are_exported_in_the_dataset_format(api_client):
    headers = admin_headers(api_client)
    for text in (HEALTHY_DESCRIPTION, HEALTHY_DESCRIPTION, DECLINE_DESCRIPTION):
        screening_id = api_client.post(
            "/screenings/text", json={**PERSON, "text": text, "allow_text_storage": True}
        ).json()["screening_id"]
        group = "simulado" if text == DECLINE_DESCRIPTION else "control"
        labeled = api_client.put(
            f"/admin/screenings/{screening_id}/label",
            json={"label_group": group, "participant_ref": "  alvaro "},
            headers=headers,
        )
        assert labeled.status_code == 200
        assert labeled.json()["participant_ref"] == "alvaro"
    # Una prueba sin consentimiento no se exporta aunque tenga etiqueta.
    without_text = api_client.post("/screenings/text", json={**PERSON, "text": HEALTHY_DESCRIPTION}).json()
    api_client.put(
        f"/admin/screenings/{without_text['screening_id']}/label", json={"label_group": "control"}, headers=headers
    )

    export = api_client.get("/admin/export/dataset.csv", headers=headers)
    assert export.status_code == 200
    rows = list(csv.DictReader(io.StringIO(export.text)))
    assert tuple(rows[0]) == COLUMNS
    assert len(rows) == 3
    assert {row["participant_id"] for row in rows} == {"alvaro"}
    assert [row["session"] for row in rows] == ["1", "2", "3"]
    assert {row["channel"] for row in rows} == {"typed"}
    assert {row["source"] for row in rows} == {"alztest-live"}
    assert [row["label"] for row in rows] == ["0", "0", "1"]

    summary = api_client.get("/admin/summary", headers=headers).json()
    assert summary["with_transcript"] == 3
    assert summary["labeled"] == 3


def test_invalid_label_is_rejected(api_client):
    screening_id = api_client.post("/screenings/text", json={**PERSON, "text": HEALTHY_DESCRIPTION}).json()[
        "screening_id"
    ]
    response = api_client.put(
        f"/admin/screenings/{screening_id}/label", json={"label_group": "enfermo"}, headers=admin_headers(api_client)
    )
    assert response.status_code == 422


def test_admin_can_delete_a_test(api_client):
    headers = admin_headers(api_client)
    screening_id = api_client.post("/screenings/text", json={**PERSON, "text": HEALTHY_DESCRIPTION}).json()[
        "screening_id"
    ]
    assert api_client.delete(f"/admin/screenings/{screening_id}", headers=headers).status_code == 204
    assert api_client.get(f"/admin/screenings/{screening_id}", headers=headers).status_code == 404
    assert api_client.get("/admin/screenings/no-es-un-id", headers=headers).status_code == 404


def test_new_admin_routes_need_login(api_client):
    assert api_client.get("/admin/export/dataset.csv").status_code == 401
    assert api_client.put("/admin/screenings/x/label", json={"label_group": "control"}).status_code == 401
