# alztest_backend

API de **alztest**: cribado temprano por el lenguaje. La persona describe una imagen durante 90 segundos y la API devuelve un semáforo. **No es un diagnóstico.**

Hecha con FastAPI, PostgreSQL y un modelo propio de regresión logística guardado como JSON legible.

## Levantarla en tu computadora
```bash
cp .env.example .env          # completá SECRET_KEY, ADMIN_PASSWORD y SPEECH_TO_TEXT_API_KEY
docker compose up --build     # API en http://localhost:8988  ·  documentación en /docs
```

## Rutas
| Ruta | Para qué |
|---|---|
| `GET /health` | Saber si la API está viva y qué modelo cargó |
| `POST /screenings/audio` | Prueba por voz (`audio_base64`, `audio_format`, `age`, `sex`) |
| `POST /screenings/text` | Prueba escrita (`text`, `age`, `sex`) |
| `POST /auth/login` | Entrar al panel (devuelve un token) |
| `GET /admin/summary` · `/admin/screenings` · `/admin/model` | Panel (requiere token) |

## Carpetas
```
app/          la API (ver docs/COMO-FUNCIONA.md)
training/     generar el dataset, convertir DementiaBank y entrenar
data/         dataset sintético + su ficha (DATASHEET.md)
models/       modelo entrenado (JSON) + su ficha (MODEL_CARD.md)
tests/        pruebas automáticas (pytest)
docs/         cómo funciona, claves de API y despliegue en Dokploy
```

## Reentrenar el modelo
```bash
pip install -r training/requirements.txt
python -m training.generate_synthetic_dataset   # opcional: regenera data/alztest_synthetic_es_v1.csv
python -m training.train_model                  # escribe models/alztest_model.json
```

## Documentos
- [Cómo funciona](docs/COMO-FUNCIONA.md)
- [Qué clave de API usar](docs/API-KEYS.md)
- [Despliegue en Dokploy](docs/DOKPLOY.md)
- [Ficha del modelo](models/MODEL_CARD.md) · [Ficha del dataset](data/DATASHEET.md)
