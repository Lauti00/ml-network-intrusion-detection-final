 <div align="center">

# Detección de intrusiones en redes con Machine Learning

### Sistema de detección de intrusiones (NIDS) que clasifica flujos de red como tráfico normal o ataque, y predice la categoría del ataque, utilizando el dataset UNSW-NB15.

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Estado](https://img.shields.io/badge/Estado-Proyecto%20acad%C3%A9mico-blue.svg)](https://github.com/Lauti00/ml-network-intrusion-detection-final)

[Ver resultados](#-resultados) · [Reportar un problema](https://github.com/Lauti00/ml-network-intrusion-detection-final/issues) · [Solicitar una mejora](https://github.com/Lauti00/ml-network-intrusion-detection-final/issues)

</div>

---

## 📋 Tabla de contenidos

- [Demo](#-demo)
- [Sobre el proyecto](#-sobre-el-proyecto)
- [Priorización operativa de alertas](#-priorización-operativa-de-alertas)
- [El dataset](#-el-dataset)
- [Metodología](#-metodología)
- [Resultados](#-resultados)
- [Análisis de falsos positivos](#análisis-de-falsos-positivos)
- [Estructura del proyecto](#-estructura-del-proyecto)
- [Instalación](#-instalación)
- [Uso](#-uso)
- [Autores](#-autores)
- [Licencia](#-licencia)
- [Agradecimientos y referencias](#-agradecimientos-y-referencias)

---

## 🎬 Demo

El proyecto incluye una aplicación interactiva desarrollada con Streamlit que permite probar el modelo de detección de intrusiones sin necesidad de ejecutar manualmente los scripts de entrenamiento o inferencia.

La aplicación permite:

- Cargar un archivo CSV con flujos de red.
- Clasificar cada flujo como normal o ataque.
- Consultar la probabilidad estimada de ataque.
- Priorizar automáticamente las alertas generadas por el modelo.
- Identificar cuatro niveles de prioridad: Crítica, Alta, Media y Baja.
- Consultar los motivos de priorización y los indicadores contextuales de actividad.
- Visualizar la distribución de las alertas según su prioridad.
- Filtrar los resultados por clasificación y nivel de prioridad.
- Ordenar las alertas según su puntaje de prioridad.
- Descargar las predicciones y la información de priorización en un archivo CSV.

La siguiente imagen muestra una ejecución real del módulo de inferencia con los 20 flujos de ejemplo del repositorio:

![Salida de inferencia del modelo con 20 flujos de ejemplo](docs/img/demo_inferencia.png)

### Ejecutar con Docker

El proyecto incluye un Dockerfile para construir y ejecutar la aplicación en un entorno aislado:

```bash
docker build -t nids-unsw-nb15 .
docker run --rm -p 8501:8501 nids-unsw-nb15
```

Una vez iniciado el contenedor, la aplicación queda disponible en:

http://localhost:8501

El modelo se descarga automáticamente durante la primera inferencia y se verifica mediante SHA-256 antes de utilizarlo.

---

## 📖 Sobre el proyecto

Un sistema de detección de intrusiones en red (NIDS) analiza el tráfico para identificar posibles actividades maliciosas. Este proyecto utiliza técnicas de Machine Learning para aprender patrones a partir de flujos de red etiquetados y detectar comportamientos asociados a ataques.

El sistema trabaja con dos tareas:

- **Clasificación binaria (principal):** determina si un flujo corresponde a tráfico normal o a un ataque.
- **Clasificación multiclase (secundaria):** intenta identificar la categoría del flujo entre Normal y las nueve categorías de ataque presentes en UNSW-NB15.

Se compararon dos modelos de referencia (una heurística y un clasificador de clase mayoritaria), una regresión logística y XGBoost. La evaluación utiliza validación cruzada agrupada por registros duplicados y reserva el conjunto de test oficial para la evaluación final.

### Resultado principal

En el conjunto de test, XGBoost obtuvo:

- **Recall:** 98,26 %.
- **F1-score:** 0,8984.
- **Tasa de falsos positivos (FPR):** 25,09 %.

El modelo detecta la mayoría de los ataques, pero todavía genera demasiadas falsas alarmas. No alcanza el criterio establecido para la FPR, que era no superar el 16,74 % de la heurística de referencia.

Esta limitación fue estudiada mediante experimentos de eliminación de variables y análisis de falsos positivos con SHAP. Los resultados y sus limitaciones se documentan en la sección de análisis.

### Contexto académico

- **Asignatura:** Inteligencia Artificial (Ingeniería en Informática).
- **Institución:** Universidad de la Defensa Nacional, Centro Regional Universitario Córdoba (CRUC IUA).
- **Año:** 2026.
- **Docente:** Ing. Hernando Alexis González.
- **Modalidad:** grupal.

### Construido con

- [Python 3.13](https://www.python.org/).
- [pandas](https://pandas.pydata.org/) y [NumPy](https://numpy.org/) — manipulación de datos.
- [scikit-learn](https://scikit-learn.org/) — preprocesamiento, regresión logística, validación cruzada y métricas.
- [XGBoost](https://xgboost.readthedocs.io/) — modelo principal.
- [SHAP](https://shap.readthedocs.io/) — interpretación y análisis de errores.
- [Streamlit](https://streamlit.io/) — aplicación interactiva.
- [Plotly](https://plotly.com/python/) y [matplotlib](https://matplotlib.org/) — visualización de resultados.
- [Docker](https://www.docker.com/) — ejecución en contenedor.
- [pytest](https://docs.pytest.org/) — pruebas automatizadas.

La documentación de planificación y desarrollo también está disponible:

- [Project Charter](docs/project/PROJECT_CHARTER_CORREGIDO.md).
- [Plan de implementación](docs/project/PLAN_IMPLEMENTACION.md).
- [Auditoría de viabilidad](docs/project/AUDITORIA_VIABILIDAD.md).
- [Resumen del proyecto](docs/project/RESUMEN_PROYECTO.md).

---

## 🚨 Priorización operativa de alertas

Además de clasificar los flujos de red, el sistema incorpora una capa de priorización operativa que permite organizar las alertas generadas por el modelo binario.

El objetivo es facilitar la revisión de los resultados y ayudar a identificar qué alertas requieren mayor atención.

Cada flujo clasificado como ataque recibe un puntaje de prioridad calculado a partir de la probabilidad estimada por XGBoost:

\[
\text{Puntaje de prioridad} = \text{Probabilidad de ataque} \times 100
\]

A partir de ese puntaje, las alertas se distribuyen en cuatro niveles:

| Nivel | Puntaje |
|---|---:|
| Crítica | 85 o superior |
| Alta | 70 a 84,99 |
| Media | 50 a 69,99 |
| Baja | Inferior a 50 |

Los flujos clasificados como normales reciben la categoría **No aplica**, ya que no constituyen alertas de ataque.

### Información contextual

La aplicación también incorpora motivos de priorización que utilizan indicadores de actividad de los flujos para aportar contexto sobre las alertas.

Se consideran características relacionadas con la frecuencia y actividad de los servicios y las conexiones, como:

- `ct_srv_src`
- `ct_srv_dst`
- `ct_dst_src_ltm`
- `ct_src_dport_ltm`
- `ct_dst_sport_ltm`
- `ct_dst_ltm`
- `ct_src_ltm`

Estos indicadores permiten identificar actividad destacada dentro del conjunto de flujos analizado y complementar la información presentada al usuario.

No modifican el puntaje de prioridad ni el ordenamiento de las predicciones.

### Funcionalidades incorporadas

- Asignación automática de niveles de prioridad.
- Cálculo de un puntaje asociado a la probabilidad de ataque.
- Generación de motivos contextuales para facilitar la interpretación.
- Visualización de la cantidad de alertas por nivel.
- Filtros por prioridad y clasificación.
- Ordenamiento de alertas por puntaje.
- Exportación de resultados con la información de priorización.

### Evaluación de la priorización

Se implementó una evaluación específica para comprobar el comportamiento de la nueva capa sobre 53.888 alertas.

Se comparó el ordenamiento original por probabilidad de ataque con el ordenamiento por puntaje de prioridad. Ambos produjeron los mismos resultados de precisión, recall y falsos positivos para los distintos tamaños de selección evaluados.

Esto es consistente con el diseño de la funcionalidad: el puntaje de prioridad es una transformación monótona de la probabilidad de ataque, por lo que conserva el orden relativo de las alertas.

Los resultados se encuentran en:

`reports/metrics/prioritization_evaluation.json`

### Consideraciones y limitaciones

- El puntaje de prioridad es una transformación de la probabilidad estimada por el modelo, no una nueva probabilidad calibrada de riesgo.
- Los niveles de prioridad son criterios operativos definidos para organizar las alertas.
- Los indicadores contextuales complementan la interpretación, pero no representan una explicación causal del comportamiento.
- La priorización no modifica las predicciones originales ni mejora por sí misma las métricas del clasificador.
- Su finalidad es facilitar la interpretación y la gestión de los resultados desde la aplicación.

La funcionalidad está implementada en `src/prioritization.py`, integrada con el módulo de inferencia y disponible en el dashboard de Streamlit.

---

## 📊 El dataset

El proyecto utiliza [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset), un conjunto de datos desarrollado por el Australian Centre for Cyber Security de UNSW Canberra.

| Campo | Detalle |
|---|---|
| Registros de entrenamiento | 175.341 |
| Registros de test | 82.332 |
| Variables de entrada | 42: 39 numéricas y 3 categóricas |
| Variables categóricas | `proto`, `service`, `state` |
| Columnas adicionales | `id`, `label`, `attack_cat` |
| Tarea binaria | `label`: 0 = normal, 1 = ataque |
| Tarea multiclase | `attack_cat`: Normal y nueve categorías de ataque |

Las categorías de ataque son: Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode y Worms.

### Descarga y preparación

Los archivos originales no están incluidos en el repositorio debido a su tamaño. Para descargarlos y preparar el entorno, seguí las instrucciones de [`data/README.md`](data/README.md).

Ese documento incluye:

- Fuente oficial y alternativa de descarga.
- Nombres esperados de los archivos.
- Checksums MD5 para verificar su integridad.
- Instrucciones para ubicarlos en `data/raw/`.

**Importante:** algunas copias disponibles en otras plataformas tienen intercambiados los nombres de los archivos de entrenamiento y test. Por eso, verificamos su contenido mediante MD5 y no solamente por el nombre.

Se utiliza la división oficial del dataset: el conjunto de entrenamiento se reserva para el desarrollo y la validación cruzada, mientras que el conjunto de test se utiliza para la evaluación final.

---

## 🔬 Metodología

El desarrollo se organizó en distintas etapas para comparar modelos de manera consistente y evitar fugas de información durante la evaluación.

### 1. Preparación de los datos

- Se separaron las variables predictoras de las etiquetas.
- Se excluyeron identificadores y columnas que no deben utilizarse como entrada.
- Las variables categóricas (`proto`, `service` y `state`) se codificaron mediante One-Hot Encoding.
- Se aplicó el preprocesamiento correspondiente a cada modelo mediante pipelines de scikit-learn.

### 2. Modelos comparados

Se implementaron cuatro alternativas:

| Modelo | Descripción |
|---|---|
| Heurística | Regla basada en la cantidad de paquetes enviados (`dpkts`). |
| Majority Class | Predice siempre la clase más frecuente. |
| Logistic Regression | Modelo lineal utilizado como baseline de Machine Learning. |
| XGBoost | Modelo basado en gradient boosting, utilizado como alternativa principal. |

Las tablas de resultados presentan los tres modelos para los que se reportan las métricas comparativas: heurística, regresión logística y XGBoost.

### 3. Validación cruzada

Se utilizó `StratifiedGroupKFold` con cinco particiones para mantener la proporción de clases y evitar que registros duplicados quedaran distribuidos entre entrenamiento y validación.

Los experimentos y la selección de umbrales se realizaron utilizando exclusivamente el conjunto de entrenamiento.

### 4. Selección del umbral

Para la clasificación binaria, el umbral de decisión se seleccionó a partir de predicciones *Out-of-Fold* (OOF).

De esta manera, las predicciones utilizadas para analizar el umbral corresponden a registros que no participaron en el entrenamiento del modelo que los predijo.

### 5. Evaluación final

Una vez definidos los modelos y sus umbrales, se realizó la evaluación sobre el conjunto de test oficial.

Los resultados de test se utilizaron para medir la capacidad de generalización y no para ajustar nuevamente los modelos.

El proyecto incorpora una comprobación operativa que evita repetir accidentalmente una evaluación si ya existe el archivo de métricas correspondiente. No constituye una protección técnica absoluta: eliminar ese archivo permite ejecutar nuevamente la evaluación.

### 6. Análisis de errores

Además de las métricas generales, se analizaron los falsos positivos y las limitaciones de la clasificación multiclase.

Se realizaron experimentos de eliminación de variables relacionadas con TTL y se utilizó SHAP para estudiar qué características influyen en las predicciones del modelo.

### 7. Priorización operativa

Se incorporó una etapa posterior a la clasificación binaria para organizar las alertas según la probabilidad estimada por el modelo.

Esta etapa asigna niveles de prioridad y genera información contextual sobre la actividad de los flujos. Se mantiene separada de la lógica de clasificación para conservar las predicciones originales.

También se desarrolló una evaluación específica para verificar que la priorización conserva el ordenamiento de las alertas y no altera las métricas del detector.

---

## 📊 Resultados

Los modelos se evaluaron en dos tareas: clasificación binaria y clasificación multiclase. Se presentan por separado los resultados de validación cruzada sobre entrenamiento y los obtenidos en el conjunto de test oficial.

### Clasificación binaria

La tarea principal consiste en distinguir entre tráfico normal y tráfico de ataque.

**Resultados sobre el conjunto de test**

| Modelo | Recall | FPR | F1-score |
|---|---:|---:|---:|
| Heurística | 65,77 % | 16,74 % | 0,7331 |
| Regresión logística | 96,44 % | 37,19 % | 0,8504 |
| XGBoost | **98,26 %** | **25,09 %** | **0,8984** |

XGBoost obtuvo el mejor recall y F1-score. Detectó el 98,26 % de los ataques presentes en el test, aunque clasificó incorrectamente como ataques a una proporción importante del tráfico normal.

**Validación cruzada sobre entrenamiento**

Los siguientes valores corresponden al promedio de las cinco particiones:

| Modelo | F1-score | Recall | Precision | FPR |
|---|---:|---:|---:|---:|
| Heurística | 0,7624 | 0,6505 | 0,9210 | 11,89 % |
| Regresión logística | 0,9504 | 0,9517 | 0,9491 | 10,88 % |
| XGBoost | **0,9651** | **0,9547** | **0,9758** | **5,04 %** |

La diferencia entre la FPR de validación y la de test evidencia dificultades de generalización. XGBoost pasó de un promedio de 5,04 % de falsos positivos en validación cruzada a 25,09 % en el conjunto de test.

### Clasificación multiclase

La tarea secundaria busca identificar la categoría de ataque, además de distinguir el tráfico normal.

**Resultados sobre el conjunto de test**

| Modelo | Macro-F1 | Weighted-F1 | Balanced Accuracy |
|---|---:|---:|---:|
| Heurística | 0,0620 | 0,2787 | 0,1000 |
| Regresión logística | 0,3521 | 0,6849 | 0,5484 |
| XGBoost | **0,5242** | **0,7413** | **0,6439** |

**Validación cruzada sobre entrenamiento**

| Modelo | Macro-F1 | Weighted-F1 | Balanced Accuracy |
|---|---:|---:|---:|
| Heurística | 0,0484 | 0,1546 | 0,1000 |
| Regresión logística | 0,4115 | 0,7165 | 0,5854 |
| XGBoost | **0,6198** | **0,8035** | **0,6997** |

XGBoost también obtuvo los mejores resultados generales en esta tarea. Sin embargo, el Macro-F1 de test muestra que el rendimiento no es uniforme entre categorías.

**F1-score por categoría — XGBoost**

| Categoría | F1-score |
|---|---:|
| Analysis | 0,0532 |
| Backdoor | 0,1045 |
| DoS | 0,2604 |
| Exploits | 0,6978 |
| Fuzzers | 0,3747 |
| Generic | 0,9844 |
| Normal | 0,7587 |
| Reconnaissance | 0,8564 |
| Shellcode | 0,3965 |
| Worms | 0,7556 |

Las categorías Analysis, Backdoor y DoS presentan dificultades importantes de clasificación. Esto limita la utilidad del modelo cuando se necesita identificar con precisión todos los tipos de ataque.

### Análisis de falsos positivos

El criterio establecido para la tarea binaria era que la tasa de falsos positivos no superara el 16,74 % obtenido por la heurística.

XGBoost alcanzó un FPR de 25,09 % en el test, por lo que **este criterio no se cumplió**.

Para investigar el problema se realizaron experimentos eliminando individualmente y en conjunto las variables `sttl`, `dttl` y `ct_state_ttl`. Las alternativas probadas no consiguieron una mejora consistente que resolviera el problema.

También se analizaron grupos de falsos positivos mediante SHAP. El análisis permitió identificar patrones asociados a determinados valores de TTL, protocolos, estados y servicios. Estas explicaciones describen la influencia de las variables en las predicciones, pero no demuestran causalidad.

El análisis detallado se encuentra en [`docs/ANALISIS_FALSOS_POSITIVOS.md`](docs/ANALISIS_FALSOS_POSITIVOS.md).

### Interpretación general

Los resultados muestran que XGBoost es el modelo con mejor rendimiento global en ambas tareas. No obstante, también dejan en evidencia dos limitaciones:

- En clasificación binaria, la tasa de falsos positivos aumenta considerablemente al pasar de validación a test.
- En clasificación multiclase, algunas categorías tienen un rendimiento muy inferior al de otras.

La capa de priorización operativa mejora la organización y presentación de las alertas, pero no modifica estas limitaciones predictivas.

Por lo tanto, el modelo constituye una solución funcional y evaluada, pero todavía requiere mejoras antes de considerarse adecuado para un entorno de producción.

---

## 📁 Estructura del proyecto

```text
ml-network-intrusion-detection-final/
│
├── .github/
│   └── workflows/
│       └── tests.yml              # Integración continua
│
├── data/
│   ├── raw/                       # Dataset original (no versionado)
│   └── README.md                  # Descarga y verificación de datos
│
├── docs/
│   ├── project/                   # Documentación de planificación
│   ├── assets/                    # Estilos y recursos de la página
│   ├── img/                       # Imágenes y capturas
│   ├── ANALISIS_AMBIGUEDAD_ETIQUETAS.md
│   ├── ANALISIS_FALSOS_POSITIVOS.md
│   └── index.html                 # Página informativa
│
├── examples/
│   └── flujos_ejemplo.csv         # Flujos para probar la inferencia
│
├── models/                        # Modelos entrenados (no versionados)
│
├── notebooks/                     # Análisis exploratorio
│
├── reports/
│   └── metrics/                   # Métricas y resultados en JSON
│       └── prioritization_evaluation.json
│
├── src/
│   ├── baselines.py
│   ├── config.py
│   ├── data.py
│   ├── evaluate.py
│   ├── evaluate_prioritization.py # Evaluación de la priorización
│   ├── features.py
│   ├── inference.py
│   ├── metrics.py
│   ├── plots.py
│   ├── prioritization.py          # Priorización operativa de alertas
│   ├── train.py
│   └── analyze_*.py               # Scripts de análisis
│
├── tests/
│   ├── ...                        # Pruebas automatizadas
│   └── test_prioritization.py     # Pruebas de priorización
│
├── app.py                         # Aplicación Streamlit
├── Dockerfile
├── .dockerignore
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

Los datos originales y los modelos entrenados no se incluyen en el repositorio. Las métricas y resultados de evaluación sí se conservan en `reports/metrics/`.

---

## ⚙️ Instalación

### Requisitos

- Python 3.12 o superior.
- Git.
- Docker (opcional, para ejecutar la aplicación en un contenedor).

### 1. Clonar el repositorio

```bash
git clone https://github.com/Lauti00/ml-network-intrusion-detection-final.git
cd ml-network-intrusion-detection-final
```

### 2. Crear un entorno virtual

En Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

En Linux o macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Instalar dependencias

Para instalar las dependencias de la aplicación y las herramientas de desarrollo:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev,demo]"
```

### 4. Preparar el dataset (para entrenamiento y evaluación)

Si querés entrenar o evaluar los modelos desde cero, descargá los archivos originales y seguí las instrucciones de [`data/README.md`](data/README.md).

La aplicación Streamlit no necesita que descargues manualmente el dataset: obtiene el modelo binario preentrenado durante la primera inferencia y verifica su integridad mediante SHA-256.

---

## 🚀 Uso

El proyecto ofrece tres formas de utilizar el sistema: una aplicación interactiva, ejecución mediante Docker e inferencia desde la línea de comandos.

### 1. Aplicación interactiva con Streamlit

Con el entorno virtual activado y las dependencias instaladas, ejecutá:

```bash
streamlit run app.py
```

La aplicación estará disponible en `http://localhost:8501`.

Desde la interfaz podés cargar un archivo CSV con flujos de red, obtener las predicciones del modelo binario XGBoost y consultar la información de priorización de las alertas.

El modelo preentrenado se descarga automáticamente durante la primera inferencia. Antes de utilizarlo, la aplicación verifica su integridad mediante SHA-256.

### 2. Ejecutar con Docker

También podés construir y ejecutar la aplicación dentro de un contenedor:

```bash
docker build -t nids-unsw-nb15 .
docker run --rm -p 8501:8501 nids-unsw-nb15
```

Luego ingresá a `http://localhost:8501` desde el navegador.

### 3. Inferencia desde la consola

Para clasificar flujos de red sin utilizar la interfaz gráfica, podés ejecutar el módulo de inferencia:

```bash
python -m src.inference --input examples/flujos_ejemplo.csv --task binary --model xgb --output predicciones_demo.csv
```

Parámetros principales:

- `--input`: archivo CSV de entrada.
- `--task`: tarea de clasificación (`binary` o `multiclass`).
- `--model`: modelo a utilizar (`heuristic`, `lr` o `xgb`).
- `--output`: archivo CSV donde se guardarán las predicciones.

En la tarea binaria, el resultado incluye la etiqueta predicha, la probabilidad estimada de ataque y la información de priorización:

- `prediccion`
- `prob_ataque`
- `etiqueta`
- `prioridad_score`
- `prioridad`
- `motivo_prioridad`

En la tarea multiclase, incluye la categoría predicha y su probabilidad.

El archivo `examples/flujos_ejemplo.csv` contiene 20 flujos de muestra para probar la inferencia.

Para utilizar los modelos desde la consola, deben estar disponibles los artefactos correspondientes en el directorio `models/`.

### 4. Ejecutar las pruebas

Para ejecutar la suite de pruebas automatizadas:

```bash
python -m pytest -v
```

Las pruebas cubren la preparación de datos, la validación de entradas, las métricas, el comportamiento de la validación cruzada, la inferencia y la priorización operativa de alertas.

La funcionalidad de priorización incluye pruebas de los límites entre niveles, el tratamiento de flujos normales, la ausencia de indicadores contextuales y los casos de entrada vacía.

En la última ejecución registrada durante el desarrollo de esta versión, se obtuvieron **28 pruebas aprobadas**.

El repositorio también incluye un workflow de GitHub Actions que ejecuta las pruebas automáticamente ante cambios mediante push o pull request.

### 5. Evaluar la priorización

Para ejecutar la evaluación específica de la priorización:

```bash
python -m src.evaluate_prioritization
```

El proceso compara el ordenamiento por probabilidad de ataque con el ordenamiento por puntaje de prioridad y guarda los resultados en:

`reports/metrics/prioritization_evaluation.json`

---

## 👥 Autores

Proyecto desarrollado en equipo para la asignatura Inteligencia Artificial de Ingeniería en Informática.

- **Lautaro Niccolini**
- **Máximo Agustín Rodeyro**

El desarrollo incluyó el análisis del dataset, la preparación de datos, la implementación y evaluación de modelos, el análisis de errores, las pruebas automatizadas, la aplicación interactiva y la incorporación de una capa de priorización operativa de alertas.

---

## 📄 Licencia

Este proyecto se distribuye bajo la licencia [MIT](LICENSE).

La licencia del código del proyecto no modifica las condiciones de uso del dataset UNSW-NB15. Para conocer su procedencia y condiciones, consultá la [fuente oficial](https://research.unsw.edu.au/projects/unsw-nb15-dataset).

---

## 🙏 Agradecimientos y referencias

- Moustafa, N. y Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set). *Military Communications and Information Systems Conference (MilCIS)*, IEEE. https://doi.org/10.1109/MilCIS.2015.7348942
- Moustafa, N. y Slay, J. (2016). The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 dataset and the comparison with the KDD99 dataset. *Information Security Journal: A Global Perspective*.
- UNSW Canberra. The UNSW-NB15 Dataset. https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Documentación de [scikit-learn](https://scikit-learn.org/stable/) (`Pipeline`, `ColumnTransformer`, `StratifiedGroupKFold`) y de [XGBoost](https://xgboost.readthedocs.io/).
- Al Ing. Hernando Alexis González, por la revisión del proyecto y la recomendación de agrupar las filas repetidas en la validación cruzada.