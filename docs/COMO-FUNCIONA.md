# Cómo funciona el backend de alztest

## El recorrido de una prueba
1. La persona graba 90 segundos describiendo la lámina (o la escribe).
2. **Voz a texto** (`app/adapters/speech_to_text.py`): el audio va a Whisper (Groq) y vuelve como texto en español, *con* sus muletillas.
3. **Señales del lenguaje** (`app/ml/features.py`): se miden 9 señales del texto. Ninguna depende de la puntuación.
4. **Modelo** (`app/ml/risk_model.py`): cada señal se acota al rango que el modelo vio al entrenar y una regresión logística las convierte en un número entre 0 y 1. Si alguna señal estaba fuera de rango, la prueba queda marcada.
5. **Semáforo** (`app/domain/risk.py`): ese número se traduce a verde, ámbar o rojo con los cortes elegidos en el entrenamiento.
6. **Se guarda** el resultado (`app/adapters/screening_repository.py`). El audio, nunca. El texto, solo si la persona marcó la casilla de consentimiento.
7. Se devuelve el semáforo y, para explicar el resultado, 3 grupos de señales: variedad de palabras, fluidez y detalles de la imagen.

## Las 9 señales
| Señal | Cómo se mide | Por qué importa |
|---|---|---|
| Variedad de palabras | Palabras distintas ÷ palabras, en ventanas de 25 (MATTR) | El vocabulario se empobrece (Fraser et al., 2016). La ventana evita castigar a quien habla mucho (Covington y McFall, 2010) |
| Palabras con contenido | Palabras que no son artículos, preposiciones, etc. ÷ palabras | Menos información por frase |
| Pronombres | «él», «ella», «eso»... ÷ palabras | Se nombra menos y se señala más (Fraser et al., 2016) |
| Palabras vagas | «cosa», «algo», «ahí»... ÷ palabras | «Habla vacía» (Nicholas et al., 1985) |
| Muletillas | «eh», «mmm»... ÷ palabras | Dudas al buscar la palabra |
| Repeticiones | Misma palabra dos veces seguidas ÷ palabras | Bloqueos y reinicios |
| Palabras que no salen | «¿cómo se llama?», «no me sale»... por cada 100 palabras | Dificultad para encontrar palabras (anomia) |
| Detalles de la imagen | Elementos clave nombrados ÷ 16 | Se omite información de la escena (Croisile et al., 1996; Giles et al., 1996) |
| Eficiencia al describir | Elementos clave por cada 100 palabras | Hablar mucho y decir poco |

Las listas de palabras están en `app/ml/lexicon.py`, en español y en inglés.

### Por qué no hay «largo de las frases»
La versión 1 la tenía. Pero los puntos los pone quien transcribe (Whisper, la persona que escribe o un transcriptor humano), no quien habla. El dataset de entrenamiento tenía en promedio, como máximo, 10,5 palabras por frase, y una descripción fluida escrita de corrido tiene unas 20 (19,75 en el ejemplo que se midió): con eso, esa sola señal llevaba la probabilidad a ~0. Se quitó, y una prueba automática verifica que quitar o cambiar la puntuación no cambia ninguna señal (`tests/test_features.py`).

### La guarda contra valores nunca vistos
Una regresión logística extrapola sin límite. Por eso el modelo guarda el rango de cada señal en el entrenamiento (percentiles 0,5 a 99,5). Un valor afuera se reemplaza por el borde del rango y la prueba se marca. La persona ve su resultado normal y el panel muestra qué porcentaje de las pruebas sale de rango: si es alto, el habla real se está alejando de los datos de entrenamiento y conviene reentrenar.

## Cómo se nutre el modelo con pruebas reales
```
prueba con la casilla marcada ──► se guarda el texto (nunca el audio)
            │
            ▼
panel /admin: el equipo etiqueta  ──► control · deterioro · simulado (+ apodo de quien la hizo)
            │
            ▼
«Exportar dataset (CSV)» ──► mismo formato que el sintético y DementiaBank (app/ml/dataset_contract.py)
            │
            ▼
python -m training.check_realism --dataset data/alztest_live.csv     (¿se parece a lo publicado?)
python -m training.train_model --dataset data/alztest_synthetic_es_v2.csv --dataset data/alztest_live.csv
            │
            ▼
nuevo models/alztest_model.json + MODEL_CARD.md (con métricas por fuente) ──► commit, push, deploy
```
- El **apodo** importa: si las 20 pruebas de una persona se reparten entre entrenamiento y prueba final, el modelo «reconoce» su forma de hablar y las métricas mienten.
- **«Simulado»** es para cuando alguien del equipo imita el habla con deterioro. Se guarda, pero el entrenamiento lo deja afuera salvo con `--include-simulated`: una imitación no es habla con deterioro.
- La migración de la base es automática al arrancar la API (`app/db/session.py`): solo agrega columnas, nunca borra.

## Por qué está ordenado así (arquitectura)
El código está en **capas**: cada capa solo conoce a la de abajo, y lo externo (internet, base de datos) queda en los bordes. Es la idea de la arquitectura hexagonal (de puertos y adaptadores), en versión simple:

```
api/        ← HTTP: recibe pedidos y devuelve respuestas
services/   ← casos de uso: qué pasa cuando alguien hace la prueba
domain/ ml/ ← reglas puras: señales, modelo, semáforo (no saben de HTTP ni SQL)
adapters/   ← lo externo: voz a texto, traducción, base de datos
```

Qué se gana:
- **Cambiar de proveedor de voz** es escribir otra clase con `transcribe()`. Nada más cambia (principio abierto/cerrado).
- **Probar sin internet:** las pruebas reemplazan el servicio de voz por uno falso (inversión de dependencias).
- **Cada archivo hace una sola cosa** (responsabilidad única): por ejemplo, `risk.py` solo sabe de colores.

### Escalabilidad
- La API **no guarda estado** en memoria (salvo el modelo, que es igual para todos). Se pueden correr varias copias detrás del balanceador de Dokploy.
- El modelo es un JSON de 3 KB: cargarlo es instantáneo y no hace falta GPU.
- Lo lento es la transcripción, que ocurre afuera (Groq). Si un día hay mucha demanda, el siguiente paso es encolar las pruebas (por ejemplo, con Redis y un *worker*) y avisar el resultado cuando esté listo.

## Pruebas
```bash
python -m venv .venv && .venv/Scripts/activate      # en Linux/Mac: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```
Cubren las señales (incluida la independencia de la puntuación), la fórmula del modelo y la guarda de rangos, el semáforo, el conversor de DementiaBank, el contrato de datos, el realismo del dataset sintético, la migración de la base y la API completa: consentimiento, etiquetas, exportación y borrado (con una base SQLite temporal).

## Referencias
- Ahmed, S. et al. (2013). Connected speech as a marker of disease progression in autopsy-proven Alzheimer's disease. *Brain*, 136(12), 3727-3737.
- Becker, J. T. et al. (1994). The natural history of Alzheimer's disease: description of study cohort and accuracy of diagnosis. *Archives of Neurology*, 51(6), 585-594.
- Boschi, V. et al. (2017). Connected speech in neurodegenerative language disorders: a review. *Frontiers in Psychology*, 8, 269.
- Covington, M. A. y McFall, J. D. (2010). Cutting the Gordian knot: The moving-average type-token ratio (MATTR). *Journal of Quantitative Linguistics*, 17(2), 94-100.
- Croisile, B. et al. (1996). Comparative study of oral and written picture description in patients with Alzheimer's disease. *Brain and Language*, 53(1), 1-19.
- Fraser, K. C., Meltzer, J. A. y Rudzicz, F. (2016). Linguistic features identify Alzheimer's disease in narrative speech. *Journal of Alzheimer's Disease*, 49(2), 407-422.
- Gebru, T. et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12), 86-92.
- Giles, E., Patterson, K. y Hodges, J. R. (1996). Performance on the Boston Cookie Theft picture description task in patients with early dementia of the Alzheimer's type: missing information. *Aphasiology*, 10(4), 395-408.
- Goodglass, H. y Kaplan, E. (1972). *The Assessment of Aphasia and Related Disorders*. Lea & Febiger.
- Luz, S. et al. (2020). Alzheimer's Dementia Recognition through Spontaneous Speech: The ADReSS Challenge. *Interspeech 2020*.
- Mitchell, M. et al. (2019). Model cards for model reporting. *FAT\* 2019*.
- Mueller, K. D., Hermann, B., Mecollari, J. y Turkstra, L. S. (2018). Connected speech and language in mild cognitive impairment and Alzheimer's disease: A review of picture description tasks. *Journal of Clinical and Experimental Neuropsychology*, 40(9), 917-939.
- Nicholas, M. et al. (1985). Empty speech in Alzheimer's disease and fluent aphasia. *Journal of Speech and Hearing Research*, 28(3), 405-410.
- Radford, A. et al. (2022). Robust speech recognition via large-scale weak supervision (Whisper). arXiv:2212.04356.
- Sirts, K., Piguet, O. y Johnson, M. (2017). Idea density for predicting Alzheimer's disease from transcribed speech. *CoNLL 2017*. arXiv:1706.04473.
