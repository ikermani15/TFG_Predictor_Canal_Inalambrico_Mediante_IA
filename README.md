# Predicción de Canal Inalámbrico mediante Aprendizaje Profundo

Trabajo Fin de Grado — Grado en Ingeniería Informática de Gestión y Sistemas
de Información, Escuela de Ingeniería de Bilbao (UPV/EHU).

Implementación de un modelo CNN+LSTM para la predicción multistep del canal
inalámbrico, con el objetivo de reducir el overhead de pilotos necesario en
sistemas de comunicaciones móviles. El modelo se evalúa sobre datos
sintéticos (modelo de canal TDL-D) y sobre datos de medidas reales del
dataset NIST.

## Resumen del enfoque

En lugar de estimar el canal constantemente mediante símbolos piloto, el
modelo predice los `N_pred` canales futuros a partir de una ventana de `W`
canales históricos, en un único forward pass (predicción directa
multi-output). El modelo predice el _delta_ respecto al último canal
conocido en lugar del canal absoluto, lo que mejora la estabilidad del
entrenamiento.

Adicionalmente se implementa **Scheduled Training**, una estrategia que
entrena el modelo con estimaciones ruidosas del canal y con sus propias
predicciones (en lugar de canal perfecto), mejorando su robustez ante las
condiciones reales de operación donde el receptor no dispone del canal ideal.

## Estructura del repositorio

```
.
├── m_config.py            # Configuración centralizada (hiperparámetros, rutas)
├── m_configNIST.py         # Configuración específica para el dataset NIST
├── m_dataset.py             # Dataset para datos sintéticos (preprocesado, ventanas)
├── m_datasetNIST.py         # Dataset para datos NIST (filtrado NaN, bloques continuos)
├── scheduledDataset.py      # Dataset para Scheduled Training (pares h_est / h_real)
├── m_model.py                # Arquitectura CNN+LSTM
├── m_train.py                 # Entrenamiento estándar (datos sintéticos)
├── m_trainNIST.py             # Entrenamiento con early stopping (datos NIST)
├── m_scheduledTrain.py        # Entrenamiento con Scheduled Training
├── m_eval.py                   # Evaluación sobre test sintético
├── m_evalNIST.py                # Evaluación sobre test NIST
├── m_eval_scheduled.py          # Evaluación con input h_est
├── m_evalMultistep.py            # Evaluación de la cadena de predicción (overhead)
├── m_complejidad.py               # Cálculo de FLOPs y número de parámetros
├── requirements.txt
├── data/          (no incluido — ver sección "Datos")
├── processed/     (generado automáticamente, no incluido)
├── models/        (modelos entrenados, algunos incluidos como referencia)
└── res/           (figuras generadas por los scripts de evaluación)
```

## Arquitectura del modelo

El modelo combina capas convolucionales 2D y 1D con una red LSTM:

1. **CNN 2D**: extrae correlaciones espaciales entre taps vecinos y
   temporales entre instantes próximos, tratando la ventana de entrada
   como una "imagen" (tiempo × taps).
2. **CNN 1D**: comprime la representación espacial a un vector por
   instante temporal.
3. **LSTM (2 capas)**: modela la dinámica temporal de la secuencia
   comprimida.
4. **Capa densa**: predice los `N_pred` canales futuros (como delta
   respecto al último canal de la ventana).

Ver `m_model.py` para el detalle de la implementación.

## Datos

Este repositorio **no incluye los datasets** (data/) por su tamaño. Sí se incluye processed/ — los tensores ya preprocesados y normalizados — para permitir ejecutar directamente los scripts de evaluación (m_eval.py, m_evalNIST.py) sin necesidad de disponer de los datos originales.

Importante: si quieres reentrenar el modelo o generar processed/ para una configuración distinta a las incluidas, necesitas los datos crudos en data/. Sin ellos, solo podrás ejecutar evaluación sobre las configuraciones para las que ya se incluye processed/ en este repositorio.

- **Datos sintéticos**: generados con el modelo de canal TDL-D (3GPP TR
  38.901), delay spread 85 ns. Ficheros esperados en `data/` con el
  formato `TDL_D_85ns_fd<Doppler>_SNR<SNR>_h_real.npy` (y `_h_est.npy`
  para los experimentos de Scheduled Training).
- **Datos NIST**: fichero `data/NIST_Samples.mat`, variable
  `h_AAplant_2G` (u otro recorrido disponible). Disponible públicamente
  en el repositorio de datos del NIST.

Si solo quieres evaluar los modelos ya entrenados con las configuraciones
incluidas en processed/, no necesitas los datos crudos — ve directamente
a la sección "Uso → 3. Evaluar".

## Instalación

```bash
python -m venv .venv    # python o py
En Windows: .venv\Scripts\activate  # En Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Se recomienda GPU con CUDA para el entrenamiento, aunque el código
funciona también en CPU (más lento).

## Uso

### 1. Configurar

Edita `m_config.py` (o `m_configNIST.py` para el dataset NIST) con el
dataset, tamaño de ventana e hiperparámetros deseados.

### 2. Entrenar

```bash
python m_train.py          # datos sintéticos, canal real
python m_trainNIST.py      # datos NIST, con early stopping
python m_scheduledTrain.py # Scheduled Training (canal estimado + predicciones propias)
```

El preprocesado del dataset se ejecuta automáticamente en la primera
llamada y se cachea en `processed/` (`force_preprocess=True` para forzar
regeneración).

### 3. Evaluar

```bash
python m_eval.py             # métricas + figuras sobre test sintético
python m_evalNIST.py         # métricas + figuras sobre test NIST
python m_eval_scheduled.py   # evaluación con input h_est
python m_evalMultistep.py    # simulación de la cadena real/predicción con overhead
python m_complejidad.py      # FLOPs y nº de parámetros del modelo
```

Las figuras generadas se guardan en `res/`.

## Hiperparámetros principales

| Parámetro            | Sintético | NIST   |
| -------------------- | --------- | ------ |
| `window_size`        | 10–50     | 50     |
| `N_model_pred`       | 5         | 5      |
| `cnn_channels`       | 32        | 16     |
| `hidden_size`        | 128       | 32     |
| `num_layers` (LSTM)  | 2         | 2      |
| `dropout`            | 0.2       | 0.4    |
| `batch_size`         | 128       | 32     |
| `lr`                 | 5e-4      | 1e-4   |
| Parámetros totales   | 781 K     | 259 K  |
| FLOPs / forward pass | 63.4 M    | 17.3 M |

Ver la memoria completa del TFG para la justificación detallada de cada
hiperparámetro y el análisis completo de resultados.

## Resultados principales (resumen)

- El modelo supera al predictor de referencia _Persistence_ en todos los
  escenarios evaluados, con mejoras de hasta ×10.9 en MSE en canales de
  alta movilidad (fd = 20000 Hz).
- En canales lentos (fd = 1000 Hz), reducir la ventana de 50 a 10 permite
  bajar el overhead de pilotos del 90.9% al 66.7% sin pérdida apreciable
  de precisión.
- El Scheduled Training mejora la robustez del modelo en condiciones
  realistas (input con estimaciones ruidosas) en un factor de ×2.46
  frente al modelo estándar.
- Sobre datos reales (NIST), el modelo mantiene ventaja sobre Persistence
  pero el error crece más rápido con el horizonte de predicción, reflejo
  de la mayor no-estacionariedad del canal real.

## Autor

Iker Maniega García — Grado en Ingeniería Informática de Gestión y
Sistemas de Información, UPV/EHU (curso 2025–2026).

Directores: Eneko Iradier Gil, Iñigo Bilbao Barrenechea.
