# Datos: UNSW-NB15

Los archivos de datos no se suben al repositorio. La consigna pide dejar `data/` fuera del control de versiones y, además, el dataset ocupa unos 700 MB. En este documento explicamos de dónde descargarlo, dónde ubicar los archivos y cómo comprobar que sean los mismos que usamos para el proyecto.

## De dónde descargarlo

El dataset utilizado es UNSW-NB15, publicado por el Australian Centre for Cyber Security de UNSW Canberra.

1. Entrar a la [página oficial de UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset).
2. Buscar la sección "The UNSW-NB15 source files".
3. Seguir el enlace "HERE", que lleva a un SharePoint de UNSW.
4. Descargar el ZIP que contiene los archivos del dataset.

La descarga que utilizamos para el proyecto se realizó el 9 de septiembre de 2026.

También existe una copia en [Hugging Face](https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15). Puede servir como alternativa, pero hay que tener cuidado: los archivos de entrenamiento y prueba tienen los nombres intercambiados respecto de la distribución oficial. Por eso, antes de utilizarlos, hay que identificar cuál corresponde a cada partición y comprobar sus hashes MD5. Más abajo dejamos los valores correctos.

## Dónde ubicar los archivos

Dentro del ZIP oficial, los dos archivos que necesitamos están en la carpeta `Training and Testing Sets/`. Hay que copiarlos en `data/raw/` con estos nombres:

```text id="1m8p4z"
data/
├── README.md
└── raw/
    ├── UNSW_NB15_training-set.csv
    ├── UNSW_NB15_testing-set.csv
    └── referencia/        (opcional)
```

La carpeta `referencia/` es opcional. Ahí se pueden guardar otros archivos de la descarga, como el dataset completo sin dividir, la tabla de ataques, el diccionario de variables `NUSW-NB15_features.csv` y el PDF descriptivo. No los usamos directamente, pero pueden servir para consultar información del dataset.

Algunos archivos vienen con el nombre `NUSW` en lugar de `UNSW`. Es así como aparecen en la descarga original, por lo que no hace falta renombrarlos.

Los dos CSV principales deben mantenerse sin modificaciones.

## Cómo comprobar los archivos

Para asegurarnos de que descargamos los mismos archivos que usamos durante el desarrollo, verificamos su hash MD5:

| Archivo | Registros | MD5 |
|---|---:|---|
| `UNSW_NB15_training-set.csv` | 175.341 | `e55caabaa6cd4a8f1c06a227bcfababc` |
| `UNSW_NB15_testing-set.csv` | 82.332 | `e0beea40262e46168cdb81476dbc27b4` |

En Git Bash o Linux se puede calcular con:

```bash id="k8u2p3"
md5sum data/raw/*.csv
```

En PowerShell:

```powershell id="8w7j2c"
Get-FileHash .\data\raw\UNSW_NB15_training-set.csv -Algorithm MD5
Get-FileHash .\data\raw\UNSW_NB15_testing-set.csv -Algorithm MD5
```

También se puede ejecutar:

```bash id="p3f7k1"
python -m src.data
```

El programa comprueba automáticamente los hashes antes de cargar los archivos. Si alguno no coincide, muestra un error y detiene la ejecución.

## Qué contienen los archivos

Los dos CSV tienen 45 columnas:

- `id`: número de fila. No se utiliza como variable predictora.
- 42 variables que describen el flujo de red: 39 numéricas y 3 categóricas (`proto`, `service` y `state`).
- `label`: indica si el tráfico es normal (0) o un ataque (1). Se utiliza para la clasificación binaria.
- `attack_cat`: indica la categoría del tráfico. Puede ser `Normal`, `Generic`, `Exploits`, `Fuzzers`, `DoS`, `Reconnaissance`, `Analysis`, `Backdoor`, `Shellcode` o `Worms`. Se utiliza para la clasificación multiclase.

Para cada tarea se deja afuera la etiqueta que no corresponde. De esta manera, el modelo no recibe como entrada la respuesta que tiene que predecir.

| | Train | Test |
|---|---:|---:|
| Registros | 175.341 | 82.332 |
| Ataques | 119.341 (68 %) | 45.332 (55 %) |
| Normales | 56.000 (32 %) | 37.000 (45 %) |

## Uso de train y test

Usamos los datos de entrenamiento para desarrollar y comparar los modelos. La validación cruzada nos permite medir su rendimiento y elegir los parámetros y umbrales sin recurrir al conjunto de test.

El test se reserva para la evaluación final, una vez terminadas esas decisiones. Así evitamos ir ajustando los modelos en función de los resultados que obtenemos sobre esos datos.
