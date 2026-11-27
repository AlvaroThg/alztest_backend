# Ficha del dataset: `alztest_synthetic_es_v2.csv`

Formato basado en *Datasheets for Datasets* (Gebru et al., 2021).

## En una frase
1506 descripciones **sintéticas**, en español, de la lámina «Cookie Theft», de 800 personas inventadas (control o con deterioro cognitivo), calibradas para que las diferencias entre grupos tengan el tamaño publicado para DementiaBank. Sirve para entrenar y probar alztest sin esperar el acceso a datos reales. **No sirve para sacar conclusiones de salud.**

## Por qué existe
DementiaBank (TalkBank) es la referencia clínica, pero hay que pedir acceso, está en inglés y su licencia no permite redistribuirlo. Este dataset permite:
- entrenar el modelo de punta a punta con el mismo código que usará el dataset real;
- probar la API y la web con textos con el estilo de una transcripción automática;
- enseñar el método (validación por persona, elección de cortes) sin datos sensibles.

## Qué cambió respecto de la versión 1 (y por qué)
La versión 1 (`alztest_synthetic_es_v1.csv`, sigue en el historial de git) tenía dos problemas, medidos con `training/check_realism.py`:
1. **Frases cortísimas** (de 2 a 10 palabras; promedio máximo por descripción: 10,5). Una descripción fluida escrita de corrido tiene unas 20 palabras por frase (19,75 en el ejemplo que se midió). Con eso, la señal «largo de las frases» llevaba a probabilidad ~0 a cualquiera que hablara de corrido. La señal se quitó y ninguna señal depende ya de la puntuación (ver `app/ml/features.py`).
2. **Diferencias entre grupos que no se parecían a lo publicado:** cumplía 5 de 12 objetivos. Descripciones demasiado cortas y parejas (90 ± 27 palabras, cuando lo publicado es 114 ± 59), y algunas diferencias exageradas (repeticiones, d = +0,98).

La versión 2 cumple **12 de 12** objetivos: ver `data/REALISMO-synthetic-v2.md`.

## Cómo se creó
Con `training/generate_synthetic_dataset.py` (semilla 2026, 800 personas; se regenera idéntico):
1. Cada persona tiene un **grado de deterioro** (0 en el grupo control; de leve a marcado en el otro) y un **estilo propio** que no depende del grupo: cuánto habla, qué tan detallista es, cuánto duda, cuánto usa pronombres. Los grupos se superponen, como en la realidad.
2. **Largo:** distribución lognormal con el promedio y el desvío publicados para DementiaBank (Fraser et al., 2016, p. 410: control 114,4 ± 59,5 palabras; AD 104,3 ± 59,0).
3. **Contenido:** la persona cuenta hechos de la escena (más hechos si habla más, menos con deterioro) y rellena hasta su largo con detalles sin elementos clave, con frases vacías («y él está ahí con eso») o volviendo a contar algo. Con deterioro, el relleno es más vacío.
4. **Cómo lo dice:** pronombres después de nombrar a alguien, palabras vagas, muletillas, repeticiones y frases como «¿cómo se llama?», con una probabilidad que sube con el deterioro.
5. **Canal:** el texto sale con el estilo de Whisper (frases largas unidas con comas). SUPUESTO sin fuente: Whisper conserva el 70% de las muletillas cuando se le pide no limpiar el habla.
6. **Edad, sexo y sesiones** como en DementiaBank (Fraser et al., 2016, Tabla 1; Sirts et al., 2017, Tabla 4).

Los parámetros están todos juntos al principio del script (`GeneratorParameters`) y se ajustaron hasta cumplir los objetivos con tres semillas distintas (2026, 7 y 99).

## Contra qué se calibró
`training/realism_targets.json` tiene cada objetivo con su fuente:

| Qué | Objetivo | Fuente |
|---|---|---|
| Palabras por descripción | Control 114,4 ± 59,5; AD 104,3 ± 59,0 | Fraser et al., 2016, p. 410 |
| Pronombres, palabras con contenido, variedad, repeticiones | Tamaño de efecto `d` derivado de la correlación con el diagnóstico | Fraser et al., 2016, Tabla 2 (medidas parecidas, no idénticas) |
| Muletillas, palabras vagas, palabras que no salen, detalles | Solo la dirección publicada, con un tamaño entre chico y el máximo de la Tabla 2 | Revisión de Mueller et al., 2018, Tabla 1 |
| Nombrar cada elemento de la imagen | r promedio entre −0,14 y −0,23 | Derivado de Fraser et al., 2016, Tabla 2 (ver el archivo de objetivos) |

## Columnas (contrato de datos: `app/ml/dataset_contract.py`)
| Columna | Qué es |
|---|---|
| `sample_id` | Id de la descripción (`S0001-S1`) |
| `participant_id` | Id de la persona. **Clave para separar entrenamiento y prueba por persona** |
| `session` | Sesiones por persona: 2,47 en promedio en el grupo control y 1,50 con deterioro (DementiaBank: 2,46 y 1,52) |
| `age`, `sex` | Edad media 66,3 (control) y 71,9 (deterioro); varones 40% y 34%. El modelo **no** usa estas columnas |
| `group`, `label` | `control` = 0, `deterioro` = 1 |
| `language` | `es` |
| `transcript` | La descripción, con el estilo de una transcripción de Whisper |
| `source` | `synthetic-v2` |
| `channel` | `synthetic` |

## Números
- 1506 filas, 800 personas (486 con deterioro y 314 control); 48% de las filas con deterioro.
- Palabras sin muletillas: mediana 102 (control) y 87 (deterioro); promedio 117,7 y 98,7.
- 2 descripciones tienen menos de 20 palabras y se descartan al entrenar, igual que la API las rechaza.

## Límites (leer antes de usar)
- Los objetivos vienen de DementiaBank: inglés, transcripción humana, adultos de EE. UU. Que valgan para el español hablado en Bolivia y transcripto por Whisper es un **supuesto**.
- Varias medidas publicadas no son idénticas a las nuestras (por ejemplo, Honoré frente a MATTR). Se usaron como aproximación.
- Las plantillas son finitas: un modelo puede aprender el «estilo» del generador. Cumplir los objetivos hace al dataset más creíble, no lo vuelve evidencia clínica.
- No hay variación de acento, ruido de audio ni errores de transcripción reales.

## Cómo se reemplaza por datos reales
Toda fuente se convierte al mismo contrato y se entrena junta o por separado:

```bash
# Pruebas reales de alztest (texto con consentimiento + etiqueta puesta en el panel)
#   /admin → «Exportar dataset (CSV)» → guardar como data/alztest_live.csv
python -m training.check_realism --dataset data/alztest_live.csv      # ¿se parece a lo publicado?
python -m training.train_model --dataset data/alztest_synthetic_es_v2.csv --dataset data/alztest_live.csv

# DementiaBank
python -m training.convert_dementiabank --input ruta/Pitt/Cookie --output data/dementiabank.csv
python -m training.check_realism --dataset data/dementiabank.csv      # sirve para validar los objetivos
```

El entrenamiento informa las métricas **por fuente**, para ver si el modelo rinde igual con datos reales que con sintéticos.

| Dataset | Idioma | Acceso | Nota |
|---|---|---|---|
| DementiaBank Pitt, tarea Cookie Theft (Becker et al., 1994) | Inglés | Membresía gratuita de TalkBank para investigación; licencia CC BY-NC-SA 3.0 | El original. `training/convert_dementiabank.py` lo convierte |
| ADReSS / ADReSSo (Luz et al., 2020, 2021) | Inglés | Mismo trámite (sale de Pitt) | Ya viene balanceado por edad y sexo: recomendado |
| DementiaBank, colecciones en español | Español | Mismo trámite | Sin verificar si incluyen la tarea Cookie Theft; revisar el listado de TalkBank |
| Pruebas de alztest con consentimiento | Español | Propias | Las etiquetas «control»/«deterioro» solo valen si se conoce el diagnóstico. Las imitaciones del equipo van como «simulado» y no se usan para entrenar salvo con `--include-simulated` |
