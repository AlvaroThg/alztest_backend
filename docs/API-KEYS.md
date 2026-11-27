# Qué clave de API usar y dónde sacarla

alztest necesita **una sola** clave: la de **voz a texto** (pasar la grabación a texto). El análisis del lenguaje no usa ninguna IA externa: lo hace el modelo propio de alztest dentro del servidor.

> La clave de Gemini que estaba en el `.env` ya no se usa y fue borrada del archivo. **Revocala** en https://aistudio.google.com/apikey para que nadie más pueda usarla.

## Qué necesita alztest de un servicio de voz a texto
1. Buen español, con acentos latinoamericanos.
2. Que **no limpie** el habla: las muletillas y repeticiones son señales que medimos.
3. Que acepte el audio del navegador (webm o mp4) sin convertirlo.
4. Que sea compatible con la API de OpenAI: así cambiar de proveedor es cambiar 3 líneas del `.env`.
5. Barato: cada prueba dura unos 90 segundos.

## Comparación (precios de las páginas oficiales, consultadas el 27 nov 2026)
| Proveedor y modelo | Precio | 90 s de audio | Compatible sin cambiar código | Nota |
|---|---|---|---|---|
| **Groq, `whisper-large-v3`** ⭐ | US$ 0,111 / hora | ≈ US$ 0,003 | Sí | Acepta `language` y `prompt` (sirve para conservar muletillas). Cobra mínimo 10 s por pedido |
| Groq, `whisper-large-v3-turbo` | US$ 0,04 / hora | ≈ US$ 0,001 | Sí | Más rápido y barato, un poco menos preciso |
| OpenAI, `gpt-transcribe` | US$ 0,0045 / min | ≈ US$ 0,007 | Sí (cambiar URL y modelo) | La guía de OpenAI menciona conservar muletillas con `prompt` |
| OpenAI, `gpt-4o-mini-transcribe` | ≈ US$ 0,003 / min | ≈ US$ 0,005 | Sí | **No usar:** OpenAI lo apaga el 26 feb 2027 |
| Deepgram, Nova-3 | US$ 0,0043 / min | ≈ US$ 0,006 | No (otra API, habría que escribir un adaptador) | US$ 200 de crédito gratis que no vence |
| Google, Gemini 3.5 Transcribe | ≈ US$ 0,003 / min | ≈ US$ 0,005 | No (habría que escribir un adaptador) | Tiene nivel gratuito |

**Costo del piloto:** unas 87 pruebas × 1,5 min ≈ 130 minutos de audio. Con Groq `whisper-large-v3` son unos **US$ 0,24 en total**.

## Recomendación: Groq
Es la opción más barata y funciona sin tocar código. Whisper es un modelo abierto muy usado, y el español está entre los idiomas con menor tasa de error según su paper original (Radford et al., 2022).

1. Entrá a https://console.groq.com y creá una cuenta.
2. Andá a **API Keys** → **Create API Key** y copiala (se muestra una sola vez).
3. Pegala en el `.env` del backend (o en Dokploy → Environment):
   ```
   SPEECH_TO_TEXT_API_KEY=gsk_...tu_clave...
   SPEECH_TO_TEXT_BASE_URL=https://api.groq.com/openai/v1
   SPEECH_TO_TEXT_MODEL=whisper-large-v3
   ```
4. Reiniciá la API y revisá que `GET /health` diga `"speech_to_text_configured": true`.

### Si preferís OpenAI
Clave en https://platform.openai.com/api-keys y:
```
SPEECH_TO_TEXT_API_KEY=sk-...
SPEECH_TO_TEXT_BASE_URL=https://api.openai.com/v1
SPEECH_TO_TEXT_MODEL=gpt-transcribe
```

## ¿Y la traducción?
Solo hace falta si se entrena el modelo con DementiaBank (en inglés). La misma clave de Groq sirve: poné `TRANSLATION_API_KEY` igual a la anterior. Con el modelo en español incluido, dejala vacía.

## Privacidad
El audio viaja al proveedor para transcribirse. alztest **no guarda** ni el audio ni el texto. Antes de usarlo con personas reales, revisá la política de retención de datos del proveedor elegido y mencionala en el aviso de privacidad de la web.

## Fuentes
- Groq, precios y parámetros: https://console.groq.com/docs/speech-to-text
- OpenAI, precios: https://developers.openai.com/api/docs/pricing · retiros: https://developers.openai.com/api/docs/deprecations · muletillas: https://developers.openai.com/api/docs/guides/speech-to-text
- Deepgram: https://deepgram.com/pricing
- Google: https://aistudio.google.com/docs/pricing
