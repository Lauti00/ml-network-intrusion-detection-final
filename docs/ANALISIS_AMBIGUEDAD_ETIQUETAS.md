# Análisis de ambigüedad e inconsistencias de etiquetas

## 1. Objetivo

Este análisis estudia la relación entre las características predictoras y las etiquetas del dataset UNSW-NB15.

El objetivo es identificar situaciones en las que registros con exactamente las mismas características presentan distintas etiquetas, tanto dentro de una partición como entre entrenamiento y test.

Se analizan dos objetivos:

- **Binario:** distinguir tráfico normal (`label = 0`) de tráfico de ataque (`label = 1`).
- **Multiclase:** identificar la categoría específica del tráfico mediante `attack_cat`.

Este análisis es descriptivo. No modifica los archivos oficiales, las etiquetas ni los conjuntos de entrenamiento y test.

## 2. Metodología

Se utilizaron los conjuntos oficiales de entrenamiento y test, cargados mediante `load_split`, y las funciones de preparación de datos del proyecto.

Para comparar registros se utilizaron todas las características predictoras disponibles, excluyendo:

- `id`, por ser un identificador del registro.
- `label`, por ser el objetivo binario.
- `attack_cat`, por ser el objetivo multiclase.

Dos registros se consideran iguales cuando coinciden exactamente en todas las características predictoras.

Los grupos se construyeron con `groupby(..., dropna=False)`, de modo que los valores ausentes también se consideran al agrupar.

Para comparar entrenamiento y test, se construyó un conjunto de etiquetas observadas para cada combinación de características en entrenamiento. Luego se verificó si la etiqueta de cada registro de test estaba presente en ese conjunto.

## 3. Ambigüedad dentro del entrenamiento

El conjunto de entrenamiento contiene:

- 175.341 registros.
- 101.040 combinaciones distintas de características.

### 3.1. Etiquetas binarias

Al agrupar por todas las características predictoras y observar las etiquetas binarias, se obtuvo:

| Etiquetas presentes en el grupo | Cantidad de grupos |
|---|---:|
| Solo Normal (0) | 51.661 |
| Solo Ataque (1) | 49.150 |
| Normal y Ataque (0 y 1) | 229 |
| **Total** | **101.040** |

Existen 229 combinaciones de características que aparecen asociadas tanto a tráfico normal como a tráfico de ataque. Representan aproximadamente el 0,23 % de los grupos distintos de entrenamiento.

Esto evidencia que la relación entre las características disponibles y la etiqueta binaria no es completamente unívoca.

### 3.2. Etiquetas multiclase

Al realizar el mismo análisis con `attack_cat`, se encontraron:

- 1.772 grupos con más de una categoría multiclase.
- 30.528 registros pertenecientes a esos grupos.

La cantidad de grupos según el número de categorías diferentes fue:

| Categorías distintas por grupo | Grupos |
|---|---:|
| 1 | 99.268 |
| 2 | 508 |
| 3 | 13 |
| 4 | 10 |
| 5 | 291 |
| 6 | 728 |
| 7 | 222 |
| **Total** | **101.040** |

La ambigüedad multiclase es más amplia que la observada para el objetivo binario. Una misma combinación de características puede estar asociada a distintas categorías de ataque.

## 4. Comparación entre entrenamiento y test

El conjunto de test contiene 82.332 registros y 53.946 combinaciones distintas de características.

Al comparar sus características con las observadas en entrenamiento se obtuvo:

| Situación | Registros de test | Porcentaje |
|---|---:|---:|
| Combinación no observada en entrenamiento | 73.791 | 89,63 % |
| Combinación conocida y categoría multiclase coincidente | 4.247 | 5,16 % |
| Combinación conocida y categoría multiclase diferente | 4.294 | 5,22 % |
| **Total** | **82.332** | **100 %** |

Se considera que la categoría multiclase es coincidente cuando la etiqueta de test aparece entre las categorías observadas en entrenamiento para esa misma combinación de características.

Por lo tanto, los 4.294 casos de categoría diferente no representan necesariamente contradicciones binarias: dos categorías de ataque distintas pueden corresponder igualmente a la clase binaria Ataque.

## 5. Análisis de las etiquetas binarias entre particiones

De los 8.541 registros de test cuyas características también aparecen en entrenamiento, se obtuvo:

| Situación | Registros |
|---|---:|
| Coincidente: entrenamiento contiene solamente la misma etiqueta | 8.017 |
| Opuesta: entrenamiento contiene solamente la etiqueta contraria | 296 |
| Mixta: entrenamiento contiene ambas etiquetas | 228 |
| **Total** | **8.541** |

### 5.1. Casos con etiqueta exclusivamente opuesta

Los 296 registros de test cuya combinación de características aparece en entrenamiento únicamente con la etiqueta contraria se distribuyen así:

| Etiqueta en entrenamiento | Etiqueta en test | Categoría en test | Registros |
|---|---|---|---:|
| Normal (0) | Ataque (1) | Fuzzers | 17 |
| Ataque (1) | Normal (0) | Normal | 279 |
| **Total** | | | **296** |

Estos casos representan el 3,47 % de los registros de test con características conocidas.

Se identificaron 181 combinaciones distintas de características en esta situación.

### 5.2. Casos con etiquetas mixtas

Otros 228 registros de test pertenecen a 98 combinaciones de características para las cuales entrenamiento ya contiene las dos etiquetas binarias.

Estos casos no deben confundirse con los 296 anteriores: la ambigüedad ya está presente dentro del propio entrenamiento.

En total, existen 229 combinaciones binarias mixtas en entrenamiento. Por lo tanto, la comparación entre particiones confirma que una parte de ellas también aparece en test.

## 6. Interpretación

Los resultados muestran tres fenómenos diferentes:

1. **Ambigüedad dentro del entrenamiento:** algunas combinaciones idénticas de características tienen más de una etiqueta asociada.
2. **Diferencias entre particiones:** algunas combinaciones presentes en entrenamiento aparecen en test con categorías multiclase no observadas previamente.
3. **Contradicciones binarias:** existen combinaciones para las que entrenamiento y test presentan etiquetas binarias exclusivamente opuestas.

La clasificación multiclase presenta una dificultad adicional: distintas categorías de ataque pueden compartir exactamente las mismas características observables.

En el objetivo binario, la mayor parte de las diferencias multiclase no representa una contradicción, porque distintas categorías de ataque se agrupan bajo la misma etiqueta positiva.

## 7. Limitaciones y decisiones metodológicas

Estos resultados no demuestran por sí solos que las etiquetas originales sean incorrectas. La diferencia puede deberse a información contextual no incluida entre las características, criterios de etiquetado o limitaciones propias de la representación del tráfico.

Tampoco representan un límite absoluto de rendimiento del modelo ni permiten calcular directamente una cota superior de accuracy o F1.

Por estas razones se adoptan las siguientes decisiones:

- Conservar los archivos oficiales del dataset sin alterar registros ni etiquetas.
- No eliminar observaciones únicamente por presentar etiquetas diferentes.
- Mantener la clasificación binaria como objetivo principal del proyecto.
- Considerar la clasificación multiclase como un análisis complementario, explicitando sus limitaciones.
- Interpretar las métricas de evaluación teniendo en cuenta estas características del dataset.

## 8. Conclusión

El análisis permitió identificar ambigüedad en las etiquetas tanto dentro del entrenamiento como entre entrenamiento y test.

El fenómeno es especialmente relevante para la clasificación multiclase, donde una misma combinación de características puede corresponder a diferentes categorías de ataque.

En la clasificación binaria también existen contradicciones, aunque son menos frecuentes. Esta diferencia respalda la decisión de priorizar el objetivo binario y presentar el multiclase como una tarea secundaria, sin ocultar sus limitaciones.

El análisis no busca justificar resultados deficientes ni modificar artificialmente las métricas, sino aportar contexto para interpretar correctamente el comportamiento del sistema.
