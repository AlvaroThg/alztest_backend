# CogniScan Backend

Backend Python separado para cargar un pipeline entrenado y exponer predicciones.

## Estructura

- `app/main.py`: API FastAPI.
- `app/config`: configuración de entorno.
- `app/models`: carga del modelo entrenado.
- `app/schemas`: contratos de entrada y salida.
- `app/services`: lógica de predicción.
- `scripts/test_prediction.py`: prueba manual con el paciente de ejemplo.
- `models/`: carpeta esperada para `final_model.joblib` local.
- `models/weights/`: carpeta opcional para pesos o artefactos adicionales.

## Endpoints

- `GET /health`: confirma que la API esta levantada.
- `GET /model/status`: muestra si el archivo configurado en `MODEL_PATH` existe.
- `GET /model/status/emotion`: muestra si el archivo configurado en `EMOTION_MODEL_PATH` existe.
- `POST /predict`: recibe los datos del paciente y devuelve diagnostico y probabilidad.
- `POST /predict/emotion`: recibe texto en español y devuelve la emocion predicha con ranking de probabilidades.

## Uso con Docker

Coloca el pipeline entrenado en:

```bash
cogniscan_backend/models/final_model.joblib
```

Para el clasificador de emociones GoEmotions, coloca los metadatos en:

```bash
cogniscan_backend/models/emotion_go28_meta.joblib
```

Este clasificador carga en runtime los modelos de Hugging Face indicados en el
joblib, por lo que el primer arranque puede descargar `Helsinki-NLP/opus-mt-es-en`
y `SamLowe/roberta-base-go_emotions`.

Si el modelo necesita pesos separados, guardalos en:

```bash
cogniscan_backend/models/weights/
```

Levantar servicios:

```bash
docker compose up --build
```

Ejecutar el caso de prueba:

```bash
docker compose --profile test run --rm backend-test
```
