from __future__ import annotations

import httpx

from app.config.settings import get_settings


async def transcribe_audio(audio_base64: str, audio_format: str = "wav") -> str:
    settings = get_settings()

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{settings.openai_base_url}/responses",
            headers={
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.openai_model,
                "input_audio": {
                    "data": audio_base64,
                    "format": audio_format,
                },
                "prompt": (
                    "Transcribe the following Spanish audio into English text. "
                    "IMPORTANT: Preserve all speech disfluencies exactly as they occur: "
                    "stuttering, word repetitions (e.g., 'the the water'), false starts, "
                    "filled pauses (um, uh), silent pauses, and self-corrections. "
                    "Do NOT clean up or normalize the speech. "
                    "Maintain the natural flow and imperfections of the spoken language."
                ),
            },
        )
        response.raise_for_status()
        data = response.json()

    text_parts = []
    for item in data.get("output", []):
        if item.get("type") == "message":
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    text_parts.append(content["text"])

    return " ".join(text_parts) if text_parts else ""
