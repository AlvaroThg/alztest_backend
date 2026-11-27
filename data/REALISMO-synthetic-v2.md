# Informe de realismo: `alztest_synthetic_es_v2.csv`

Generado por `python -m training.check_realism`. Compara el dataset con lo publicado sobre DementiaBank (Cookie Theft). Los objetivos y sus fuentes están en `training/realism_targets.json`.

**Resultado: 12 de 12 objetivos cumplidos** (1504 descripciones medidas, 2 descartadas por cortas).

| Medida | En este dataset | Objetivo | ¿Cumple? |
|---|---|---|---|
| Palabras por descripción (control) | 117.7 (DE 63.7) | 114.4 ± 12 (DE 59.5 ± 15) | ✅ |
| Palabras por descripción (deterioro) | 99.0 (DE 54.8) | 104.3 ± 12 (DE 59.0 ± 15) | ✅ |
| Variedad de palabras | d = -0.50 | d = -0.52 ± 0.25 | ✅ |
| Palabras con contenido | d = -0.48 | d = -0.56 ± 0.25 | ✅ |
| Pronombres | d = +0.86 | d = +0.75 ± 0.25 | ✅ |
| Repeticiones | d = +0.40 | d = +0.39 ± 0.3 | ✅ |
| Palabras vagas | d = +0.77 | d +0.2 a +0.9 (solo dirección publicada) | ✅ |
| Muletillas | d = +0.49 | d +0.2 a +0.9 (solo dirección publicada) | ✅ |
| Palabras que no salen | d = +0.29 | d +0.2 a +0.9 (solo dirección publicada) | ✅ |
| Detalles de la imagen | d = -0.90 | d −0.2 a sin tope (solo dirección publicada) | ✅ |
| Eficiencia al describir | d = -0.48 | d −0.2 a sin tope (solo dirección publicada) | ✅ |
| Nombrar cada elemento de la imagen (r promedio) | r = -0.191 | r entre -0.23 y -0.14 | ✅ |

`d` = (promedio con deterioro − promedio control) ÷ desvío conjunto. Positivo: más alto con deterioro.

## Fuentes por medida

- **Palabras por descripción (control):** fraser2016, sección 'Data' (p. 410): 'AD 104.3 (SD 59.0) words per narrative, controls 114.4 (SD 59.5)'. Sirts 2017, Tabla 4, da 104 (58) y 114 (59).
- **Palabras por descripción (deterioro):** fraser2016, sección 'Data' (p. 410): 'AD 104.3 (SD 59.0) words per narrative, controls 114.4 (SD 59.5)'. Sirts 2017, Tabla 4, da 104 (58) y 114 (59).
- **Variedad de palabras:** fraser2016, Tabla 2
- **Palabras con contenido:** fraser2016, Tabla 2
- **Pronombres:** fraser2016, Tabla 2
- **Repeticiones:** fraser2016, Tabla 2. Dirección confirmada por Nicholas 1985 (mueller2018, Tabla 1: 'AD > NC on ... repetitions').
- **Palabras vagas:** mueller2018, Tabla 1: Nicholas 1985 'AD > NC on deictic terms, ... pronouns without antecedents'. Texto de la revisión: más términos indefinidos ('thing', 'stuff') en AD.
- **Muletillas:** mueller2018, Tabla 1: Sajjadi 2012 'AD > SD = NC in ... hesitation markers'.
- **Palabras que no salen:** mueller2018, Tabla 1: Lai 2009 'AD > NC on circumlocutions'; Forbes-McKay 2013 diferencias en 'response to word finding'.
- **Detalles de la imagen:** mueller2018, Tabla 1: menos unidades de información en AD (Giles 1996, Shimada 1998, de Lira 2014, Lai 2009, entre otros). Sin tope: es la suma de 16 elementos, no una señal individual, así que el tope de 'direction_only_band' no aplica. Su tamaño queda acotado por el chequeo 'per_detail'.
- **Eficiencia al describir:** mueller2018, Tabla 1: Shimada 1998 'AD < NC in information units/total words'; Tomoeda 1996 'conciseness (information units/total words)'. Sin tope por la misma razón que 'picture_detail_coverage'.
- **Nombrar cada elemento de la imagen (r promedio):** Derivado de fraser2016, Tabla 2. Las 8 'Info unit' de la tabla tienen r promedio -0.285 (window -0.32, curtain -0.26, cookie -0.24, sink -0.31, girl -0.30, dish -0.24, stool -0.32, woman -0.29). Pero la tabla solo muestra las señales seleccionadas, que son las más asociadas; la más débil de toda la tabla tiene |r| = 0.18. SUPUESTO: la selección fue por correlación con el diagnóstico, así que las unidades que no aparecen tienen |r| < 0.18. Promediando 8 elementos a -0.285 con 8 elementos entre 0 y -0.18 se obtiene un rango de -0.14 a -0.23.

## Límites

- Los objetivos vienen de DementiaBank (inglés, transcripción humana). Que valgan para el español hablado y transcripto por Whisper es un supuesto.
- Varias medidas publicadas no son idénticas a las nuestras (por ejemplo, Honoré vs. MATTR). El archivo de objetivos dice cuál se usó como aproximación.
- Cumplir estos objetivos hace al dataset más creíble, pero no lo vuelve evidencia clínica.
