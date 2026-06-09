# DetectAI Backend

Backend Python para cargar el modelo de deteccion de demencia basado en habla y exponer predicciones via API.

## Estructura

- `app/main.py`: API FastAPI.
- `app/config`: configuracion de entorno.
- `app/models`: carga del modelo entrenado (`detect_ai_model.pkl`).
- `app/schemas`: contratos de entrada y salida.
- `app/services`: logica de prediccion.
- `app/db`: modelos de base de datos, sesion e inicializacion.
- `app/auth`: autenticacion JWT para endpoints admin.
- `app/api`: rutas administrativas protegidas.
- `scripts/test_prediction.py`: prueba manual con el paciente de ejemplo.
- `models/`: carpeta esperada para `detect_ai_model.pkl`.

## Endpoints

- `GET /health`: confirma que la API esta levantada.
- `GET /model/status`: muestra si el archivo configurado en `MODEL_PATH` existe.
- `POST /predict`: recibe los 6 features del paciente y devuelve diagnostico y probabilidad.
- `POST /auth/login`: autenticacion de administrador (devuelve JWT).
- `GET /auth/me`: informacion del administrador autenticado.

### Endpoints Admin (requieren JWT)

- `GET /admin/stats/predictions`: estadisticas de predicciones.
- `GET /admin/stats/overview`: resumen general del sistema.
- `GET /admin/stats/model-info`: metadatos del modelo cargado.
- `GET /admin/predictions`: listado paginado de predicciones.

## Uso con Docker

Coloca el pipeline entrenado en:

```bash
cogniscan_backend/models/detect_ai_model.pkl
```

Levantar servicios:

```bash
docker compose up --build
```

Ejecutar el caso de prueba:

```bash
docker compose --profile test run --rm backend-test
```
