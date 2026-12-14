# AI Automation Pipeline: Orquestación con Prefect y Observabilidad con MLflow (Preentrega 4)

Pipeline de ingeniería de datos y Machine Learning automatizado que ingesta métricas de mercado de criptoactivos de forma asíncrona desde la API de CoinGecko, procesa y persiste los datos, entrena un modelo predictivo y registra toda la trazabilidad (parámetros, métricas, artefactos, linaje y versionado del modelo) en **MLflow**.

---

## Arquitectura y Trazabilidad (MLOps)

Este proyecto integra **Prefect 3** como motor de orquestación y **MLflow** como capa de observabilidad y registro de experimentos:

* **Experimento:** `AI_Automation_Pipeline`
* **Run Holístico a nivel de `@flow`:** El contexto `mlflow.start_run()` se abre dentro del flujo principal (`crypto_mlops_flow`), evitando *runs* fragmentados o huérfanos por tarea.
* **Vinculación de Linaje (Prefect \(\leftrightarrow\) MLflow):** Se captura dinámicamente el contexto de ejecución de Prefect (`get_run_context()`) y se registra en MLflow mediante los tags `prefect_flow_run_id`, `prefect_flow_name` y `prefect_deployment_id`.
* **Registro de Parámetros:** Mapeo automático de los inputs del flow e hiperparámetros del modelo (`target_coins`, `api_timeout_sec`, `n_estimators`, `max_depth`, `random_state`) mediante `mlflow.log_params()`.
* **Persistencia de Artefactos:**
  * **Dataset generado:** Archivo `.csv` con timestamp guardado en `datasets/` vía `mlflow.log_artifact()`.
  * **Model Registry:** Modelo predictivo (`CryptoPriceLinearModel`) registrado con firma de entrada/salida (`infer_signature`) bajo el nombre formal **`CryptoMarketPricePredictor`** mediante `mlflow.pyfunc.log_model()`.

---

## Estructura del Proyecto

```text
├── pipeline_trazable.py     # Script único ejecutable con el Flow de Prefect instrumentado con MLflow
├── .env.example             # Plantilla de variables de entorno requeridas
├── requirements.txt         # Dependencias del proyecto
├── data/                    # Directorio de salida para datasets CSV procesados
└── src/                     # Módulos base de ingesta y procesamiento (Módulos 2 y 3)
```

---

## Instalación y Configuración

1. **Clonar el repositorio e ingresar al directorio:**
   ```bash
   git clone https://github.com/Alberto166/ai-automation-preentrega-4_Gatti-Alberto
   cd ai-automation-preentrega-4_Gatti-Alberto
   ```

2. **Crear y activar el entorno virtual:**
   * En Windows (PowerShell):
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   * En Linux / macOS:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configurar variables de entorno:**
   Copiá el archivo `.env.example` a `.env` y verificá los valores (evitando *hardcoding* en el código):
   ```env
   API_BASE_URL=https://api.coingecko.com/api/v3 
   REQUEST_TIMEOUT=10.0
   MLFLOW_TRACKING_URI=http://127.0.0.1:5000
   ```

---

## Ejecución Paso a Paso

Para ejecutar el pipeline completo de forma local, abrí **tres terminales** con el entorno virtual `(venv)` activado:

1. **Terminal 1 — Iniciar el servidor de MLflow:**
   ```bash
   python -m mlflow server --host 127.0.0.1 --port 5000
   ```
   *(Interfaz disponible en `http://127.0.0.1:5000`)*

2. **Terminal 2 — Iniciar el servidor de Prefect:**
   ```bash
   python -m prefect server start
   ```
      *(Asegurate de tener configurada la API local con `python -m prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api`)*


3. **Terminal 3 — Ejecutar el pipeline trazable:**
   ```bash
   python pipeline_trazable.py
   ```

---

## Verificación en MLflow

Al finalizar la ejecución, ingresá a `http://127.0.0.1:5000`, seleccioná la vista **Model training** y entrá al experimento **`AI_Automation_Pipeline`** para auditar:
* **Overview / Tags:** El vínculo entre `prefect_flow_run_id` y el `Run ID` de MLflow.
* **Parameters:** Los parámetros de ingesta e hiperparámetros del modelo.
* **Model metrics:** `mae_usd`, `r2_score`, `valid_records_count` y `pipeline_duration_sec`.
* **Artifacts & Model Registry:** El CSV ingerido en `datasets/` y el modelo **`CryptoMarketPricePredictor` (Version 1)**.
