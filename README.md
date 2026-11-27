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
| `POST /screenings/audio` | Prueba por voz (`audio_base64`, `audio_format`, `age`, `sex`, `allow_text_storage`) |
| `POST /screenings/text` | Prueba escrita (`text`, `age`, `sex`, `allow_text_storage`) |
| `POST /auth/login` | Entrar al panel (devuelve un token) |
| `GET /admin/summary` · `/admin/screenings` · `/admin/model` | Panel (requiere token) |
| `GET` · `DELETE /admin/screenings/{id}` | Ver una prueba (con su texto, si hubo consentimiento) o borrarla |
| `PUT /admin/screenings/{id}/label` | Etiquetarla para entrenar: `control`, `deterioro` o `simulado`, y un apodo |
| `GET /admin/export/dataset.csv` | Pruebas con texto y etiqueta, en el formato de entrenamiento |

## Carpetas
```
app/          la API (ver docs/COMO-FUNCIONA.md)
training/     generar el dataset, convertir DementiaBank y entrenar
data/         dataset sintético + su ficha (DATASHEET.md) + informe de realismo
models/       modelo entrenado (JSON) + su ficha (MODEL_CARD.md)
tests/        pruebas automáticas (pytest)
docs/         cómo funciona, claves de API y despliegue en Dokploy
```

## Reentrenar el modelo
```bash
pip install -r training/requirements.txt
python -m training.generate_synthetic_dataset   # opcional: regenera data/alztest_synthetic_es_v2.csv
python -m training.check_realism --dataset data/alztest_synthetic_es_v2.csv   # ¿se parece a lo publicado?
python -m training.train_model                  # escribe models/alztest_model.json y models/MODEL_CARD.md

# Sumando pruebas reales etiquetadas (panel → «Exportar dataset», guardado en data/alztest_live.csv)
python -m training.train_model --dataset data/alztest_synthetic_es_v2.csv --dataset data/alztest_live.csv
```

## Documentos
- [Cómo funciona](docs/COMO-FUNCIONA.md)
- [Qué clave de API usar](docs/API-KEYS.md)
- [Despliegue en Dokploy](docs/DOKPLOY.md)
- [Ficha del modelo](models/MODEL_CARD.md) · [Ficha del dataset](data/DATASHEET.md) · [Informe de realismo](data/REALISMO-synthetic-v2.md)
