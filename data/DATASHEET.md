# Ficha del dataset: `alztest_synthetic_es_v1.csv`

Formato basado en *Datasheets for Datasets* (Gebru et al., 2021).

## En una frase
586 descripciones **sintéticas**, en español, de la lámina «Cookie Theft», de 320 personas inventadas (control o con deterioro cognitivo). Sirve para entrenar y probar alztest sin esperar el acceso a DementiaBank. **No sirve para sacar conclusiones de salud.**

## Por qué existe
DementiaBank (TalkBank) es la referencia clínica, pero hay que pedir acceso, está en inglés y su licencia no permite redistribuirlo. Este dataset permite:
- entrenar el modelo de punta a punta con el mismo código que usará el dataset real;
- probar la API y la web con textos realistas;
- enseñar el método (validación por persona, elección de cortes) sin datos sensibles.

## Cómo se creó
Con `training/generate_synthetic_dataset.py` (semilla 2026, se puede regenerar idéntico):
1. Se crea cada persona con un **grado de deterioro** (0 a 1) y un **estilo propio** que no depende del grupo (qué tan detallista es, cuánto duda). Así hay personas sanas que dudan mucho y personas con deterioro leve que describen bien: los grupos se superponen, como en la realidad.
2. La descripción se arma con frases sobre los hechos de la escena. A mayor deterioro, el script aplica con más probabilidad los patrones documentados:

| Patrón | Fuente |
|---|---|
| Nombra menos elementos de la imagen | Croisile et al., 1996; Giles et al., 1996 |
| Palabras vacías y pronombres sin referente («la cosa esa», «ella») | Nicholas et al., 1985 |
| Más muletillas, repeticiones y «¿cómo se llama?» | Fraser et al., 2016; Boschi et al., 2017 |
| Frases más cortas y fragmentadas | Ahmed et al., 2013 |
| Vuelve a contar lo que ya dijo | Fraser et al., 2016 |

## Columnas
| Columna | Qué es |
|---|---|
| `sample_id` | Id de la descripción (`P0001-S1`) |
| `participant_id` | Id de la persona. **Clave para separar entrenamiento y prueba por persona** |
| `session` | 1 a 3 sesiones por persona, como en DementiaBank |
| `age`, `sex` | Edad 40 a 90 y sexo. El grupo con deterioro es en promedio mayor (igual que en Pitt). El modelo **no** usa estas columnas |
| `group`, `label` | `control` = 0, `deterioro` = 1 |
| `language` | `es` |
| `transcript` | La descripción, con puntuación de transcripción automática |
| `source` | `synthetic-v1` |

## Números
- 586 filas, 320 personas; 40% de las filas con deterioro.
- Mediana de palabras: 97 (control) y 90 (deterioro). 6 descripciones tienen menos de 20 palabras y se descartan al entrenar, igual que la API las rechaza.

## Límites (leer antes de usar)
- Las reglas vienen de estudios en inglés, adaptadas al español. No se validaron con hablantes bolivianos.
- Las plantillas son finitas: un modelo puede aprender el «estilo» del generador. Por eso las métricas sobre este dataset son **optimistas** frente a datos reales.
- No hay variación de acento, ruido de audio ni errores de transcripción.

## Datasets reales para reemplazarlo
| Dataset | Idioma | Acceso | Nota |
|---|---|---|---|
| DementiaBank Pitt, tarea Cookie Theft (Becker et al., 1994) | Inglés | Membresía gratuita de TalkBank para investigación; licencia CC BY-NC-SA 3.0 | El original. `training/convert_dementiabank.py` lo convierte |
| ADReSS / ADReSSo (Luz et al., 2020, 2021) | Inglés | Mismo trámite (sale de Pitt) | Ya viene balanceado por edad y sexo: recomendado |
| DementiaBank, colecciones en español | Español | Mismo trámite | Sin verificar si incluyen la tarea Cookie Theft; revisar el listado de TalkBank |
| Swedish Cookie-Theft Corpus (LREC 2018) | Sueco | Sin verificar | Misma lámina |
| MultiConAD (arXiv 2502.19208) | Varios | Sin verificar; se arma con datasets existentes | Unifica corpus para detección temprana |

Para entrenar con cualquiera, el CSV necesita como mínimo `participant_id`, `transcript` y `label`.
