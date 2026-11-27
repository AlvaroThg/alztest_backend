# Ficha del modelo: `alztest_model.json` (versión `es-synthetic-2.0.0`)

> Archivo generado por `training/train_model.py`. No editar a mano: se reescribe en cada entrenamiento.

Formato basado en *Model Cards for Model Reporting* (Mitchell et al., 2019).

> **Aviso:** Entrenado mayormente con datos SINTÉTICOS. Sirve para demostrar el producto, no para orientar decisiones de salud. El 100% de las descripciones son sintéticas (ver `data/DATASHEET.md`). Antes de usarlo para orientar a personas hay que reentrenarlo con datos clínicos y validarlo con profesionales.

## Qué hace
Recibe la descripción de la lámina «Cookie Theft» y devuelve qué tan marcadas están las señales de lenguaje asociadas a deterioro cognitivo, de 0 a 1, y un color de semáforo. **No diagnostica.**

## Cómo funciona
1. `app/ml/features.py` mide 9 señales del texto. Ninguna depende de la puntuación: los puntos los pone quien transcribe (Whisper, la persona o un transcriptor), no quien habla.
2. Cada valor se acota al rango que el modelo vio al entrenar (ver *Guarda* abajo).
3. Cada señal se estandariza: (valor − promedio) / desvío.
4. Una **regresión logística** suma las señales con un peso cada una y convierte el total en probabilidad.

Todo está en el JSON: promedios, desvíos, pesos, rangos y cortes. Se puede verificar a mano.

### Guarda contra valores nunca vistos
Cada señal guarda su rango de entrenamiento (percentiles 0,5 a 99,5). Si una prueba trae un valor fuera de ese rango, se usa el borde del rango y la prueba queda marcada en el panel. La persona ve su resultado normal. Si muchas pruebas reales salen marcadas, el modelo está viendo habla distinta de la que aprendió y conviene reentrenar.

### Qué NO usa y por qué
- **Edad y sexo.** En DementiaBank el grupo con deterioro es mayor: un modelo con edad aprendería «más edad = más riesgo» y diría poco del lenguaje.
- **Largo de las frases.** Lo usaba la versión 1. Dependía de la puntuación del transcriptor y, con habla real, una sola señal decidía todo el resultado.

## Datos
| | |
|---|---|
| Archivos | `alztest_synthetic_es_v2.csv` |
| Descripciones usadas | 1504 (798 personas) |
| Con deterioro | 48% |
| Por fuente | synthetic-v2: 1504 |
| Por canal | synthetic: 1504 |
| Descartadas por cortas | 2 |
| Descartadas por ser simulaciones | 0 |

## Cómo se entrenó
1. 80% de las **personas** para entrenar y 20% para la prueba final. Se separa por persona, no por grabación, para que nadie quede en los dos lados (fuga de datos).
2. Validación cruzada de 5 grupos, también por persona, para elegir la regularización (C = 1,00). La logística rindió AUC 0,845 y un bosque aleatorio 0,829.
3. Los cortes del semáforo se eligieron con predicciones sobre datos no vistos:
   - **ámbar desde 0,248:** detecta al menos 9 de cada 10 personas con deterioro;
   - **rojo desde 0,636:** como mucho 1 de cada 10 personas sin deterioro recibe rojo.
4. La prueba final se mide una sola vez, al final.

## Resultados en la prueba final (301 descripciones nunca vistas)
| Métrica | Valor |
|---|---|
| AUC | 0,810 |
| Puntaje de Brier (menor es mejor) | 0,176 |
| Sensibilidad con el corte ámbar | 87% |
| Especificidad con el corte rojo | 88% |

| | Verde | Ámbar | Rojo |
|---|---|---|---|
| Sin deterioro | 46% | 43% | 12% |
| Con deterioro | 13% | 27% | 60% |

Como referencia, con datos reales de DementiaBank y señales del lenguaje parecidas, la literatura informa una precisión de alrededor de 75% a 82% (Luz et al., 2020; Fraser et al., 2016). Los datos sintéticos de la versión 2 se calibraron para que las diferencias entre grupos tengan el tamaño publicado (ver `data/REALISMO-synthetic-v2.md`), pero siguen siendo sintéticos.

## Pesos aprendidos (signo = hacia dónde empuja)
| Señal | Peso | Lectura | Rango conocido |
|---|---|---|---|
| Detalles de la imagen | -0,95 | Menos «detalles de la imagen» → más señales | 0,062 a 1,000 |
| Palabras vagas | +0,69 | Más «palabras vagas» → más señales | 0,000 a 0,122 |
| Pronombres | +0,54 | Más «pronombres» → más señales | 0,000 a 0,125 |
| Palabras que no salen | +0,47 | Más «palabras que no salen» → más señales | 0,000 a 4,224 |
| Muletillas | +0,38 | Más «muletillas» → más señales | 0,000 a 0,082 |
| Variedad de palabras | -0,28 | Menos «variedad de palabras» → más señales | 0,701 a 0,931 |
| Palabras con contenido | -0,24 | Menos «palabras con contenido» → más señales | 0,361 a 0,554 |
| Eficiencia al describir | +0,14 | Más «eficiencia al describir» → más señales ⚠️ opuesto a la literatura: se superpone con otra señal y el modelo lo usa como ajuste, no como indicador por sí solo | 1,124 a 19,048 |
| Repeticiones | +0,09 | Más «repeticiones» → más señales | 0,000 a 0,053 |

Dirección esperada según la literatura: `training/realism_targets.json`.

## Para reentrenar
```bash
# Con el dataset sintético (por defecto)
python -m training.train_model

# Sumando las pruebas reales etiquetadas desde el panel (/admin → Exportar dataset)
python -m training.train_model --dataset data/alztest_synthetic_es_v2.csv --dataset data/alztest_live.csv

# Con DementiaBank (en inglés: la API traduce antes de medir; configurar TRANSLATION_API_KEY)
python -m training.convert_dementiabank --input ruta/Pitt/Cookie --output data/dementiabank.csv
python -m training.train_model --dataset data/dementiabank.csv --language en --version en-pitt-1.0.0
```
