# Ficha del modelo: `alztest_model.json` (versión `es-synthetic-1.0.0`)

Formato basado en *Model Cards for Model Reporting* (Mitchell et al., 2019).

> **Aviso:** este modelo aprendió de datos **sintéticos** (ver `data/DATASHEET.md`). Sirve para demostrar el producto. Antes de usarlo con personas reales hay que reentrenarlo con datos clínicos y validarlo con profesionales.

## Qué hace
Recibe la descripción de la lámina «Cookie Theft» (texto en español) y devuelve qué tan marcadas están las señales de lenguaje asociadas a deterioro cognitivo, de 0 a 1, y un color de semáforo. **No diagnostica.**

## Cómo funciona
1. `app/ml/features.py` mide 10 señales del texto (variedad de palabras, largo de frases, muletillas, repeticiones, palabras vagas, pronombres, frases como «¿cómo se llama?», detalles de la imagen nombrados...).
2. Cada señal se estandariza: (valor − promedio) / desvío.
3. Una **regresión logística** suma las señales con un peso cada una y convierte el total en probabilidad.

Todo está en el JSON: promedios, desvíos, pesos y cortes. Se puede verificar a mano.

### Por qué regresión logística
- Con cientos de ejemplos, un modelo simple y regularizado generaliza mejor que uno complejo. En la validación cruzada rindió más que un bosque aleatorio (AUC 0,879 contra 0,858).
- Se puede explicar señal por señal. El 33% de los encuestados dijo no entender cómo funciona la IA: tiene que poder explicarse.
- Entrega probabilidades razonables sin ajustes extra (puntaje de Brier de 0,118 en la prueba final).

### Qué NO usa y por qué
- **Edad y sexo.** En DementiaBank el grupo con deterioro es mayor: un modelo con edad aprendería «más edad = más riesgo» y diría poco del lenguaje. Además, alztest apunta a personas de 40 a 75 años, más jóvenes que los corpus.

## Cómo se entrenó (`training/train_model.py`)
1. 80% de las **personas** para entrenar y 20% para la prueba final. Se separa por persona, no por grabación, para que nadie esté en los dos lados (fuga de datos).
2. Validación cruzada de 5 grupos, también por persona, para elegir la regularización (C = 0,1).
3. Los cortes del semáforo se eligieron con predicciones sobre datos no vistos:
   - **ámbar desde 0,248:** detecta al menos 9 de cada 10 personas con deterioro;
   - **rojo desde 0,566:** como mucho 1 de cada 10 personas sin deterioro recibe rojo.
4. La prueba final se mide una sola vez, al final.

## Resultados en la prueba final (116 descripciones nunca vistas)
| Métrica | Valor |
|---|---|
| AUC | 0,908 |
| Puntaje de Brier (menor es mejor) | 0,118 |
| Sensibilidad con el corte ámbar | 89% |
| Especificidad con el corte rojo | 94% |

| | Verde | Ámbar | Rojo |
|---|---|---|---|
| Personas sin deterioro | 71% | 23% | 6% |
| Personas con deterioro | 11% | 22% | 67% |

Son números **sobre datos sintéticos** y por eso optimistas. Como referencia, con datos reales de DementiaBank y señales del lenguaje parecidas, la literatura informa una precisión de alrededor de 75% a 82% (75% en la línea base lingüística de ADReSS, Luz et al., 2020; 82% en Fraser et al., 2016).

## Pesos aprendidos (signo = hacia dónde empuja)
| Señal | Peso | Lectura |
|---|---|---|
| Largo de las frases | −0,73 | Frases más cortas → más señales |
| Repeticiones | +0,62 | Más repeticiones → más señales |
| Palabras que no salen | +0,53 | Más «¿cómo se llama?» → más señales |
| Detalles de la imagen | −0,41 | Menos detalles → más señales |
| Palabras vagas | +0,31 | Más «cosa», «eso» → más señales |
| Muletillas | +0,30 | Más «eh», «mmm» → más señales |
| Variedad de palabras | −0,23 | Menos variedad → más señales |
| Pronombres | +0,19 | Más «él», «ella» → más señales |
| Eficiencia al describir | +0,12 | Débil; se superpone con «Detalles de la imagen» |
| Palabras con contenido | +0,09 | Débil |

Todos los pesos grandes tienen el signo que predice la literatura.

## Para reentrenar con datos reales
```bash
python -m training.convert_dementiabank --input ruta/Pitt/Cookie --output data/dementiabank.csv
python -m training.train_model --dataset data/dementiabank.csv --language en --real-data --version en-pitt-1.0.0
```
Con un modelo en inglés, la API traduce la descripción antes de medirla (configurar `TRANSLATION_API_KEY`).
