"""
Preentrega 4: Integración de Orquestación (Prefect) con Observabilidad y Trazabilidad (MLflow).
Archivo único ejecutable: pipeline_trazable.py

Este pipeline extrae métricas de mercado de criptoactivos de forma asíncrona,
limpia y persiste el dataset, entrena un modelo predictivo de regresión y registra
parámetros, métricas, artefactos, tags de linaje y el modelo final en MLflow.
"""

import asyncio
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from mlflow.models import infer_signature
from prefect import flow, get_run_logger, task
from prefect.context import get_run_context
from prefect.tasks import exponential_backoff



# ==============================================================================
# 1. COMPONENTES DE INGESTA Y PROCESAMIENTO (Heredados de Módulos 2 y 3)
# ==============================================================================


class TransientAPIError(Exception):
    """Excepción para errores temporales (red, timeout, HTTP 429 o 5xx) que Prefect debe reintentar."""
    pass


class CryptoAPIClient:
    """Cliente asíncrono encargado de la comunicación HTTP con la API de CoinGecko."""

    def __init__(self, base_url: str, timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "CryptoAPIClient":
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout),
            follow_redirects=True,
            headers={"Accept": "application/json", "User-Agent": "AI-Automation-Ingestor/2.0"},
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._client:
            await self._client.aclose()

    async def fetch_coin_market(
        self, coin_id: str, vs_currency: str = "usd", logger: Any = None
    ) -> Optional[Dict[str, Any]]:
        if not self._client:
            raise RuntimeError("El cliente debe usarse dentro de un contexto 'async with'.")

        endpoint = "/coins/markets"
        params = {"vs_currency": vs_currency, "ids": coin_id}

        try:
            if logger:
                logger.info(f"[{coin_id}] Consultando endpoint {endpoint}...")
            response = await self._client.get(endpoint, params=params)
            response.raise_for_status()

            data = response.json()
            if not data:
                if logger:
                    logger.warning(f"[{coin_id}] ERROR PERMANENTE: Recurso no encontrado. Se omite.")
                return None

            if logger:
                logger.info(f"[{coin_id}] Descarga exitosa (USD {data[0].get('current_price')}).")
            return data[0]

        except (httpx.TimeoutException, httpx.NetworkError) as e:
            if logger:
                logger.warning(f"[{coin_id}] ERROR TRANSITORIO de red/timeout ({type(e).__name__}).")
            raise TransientAPIError(f"Fallo temporal de red para {coin_id}: {e}") from e

        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            if status_code == 429 or status_code >= 500:
                if logger:
                    logger.warning(f"[{coin_id}] ERROR TRANSITORIO HTTP {status_code}.")
                raise TransientAPIError(f"HTTP {status_code} temporal para {coin_id}") from e

            if logger:
                logger.error(f"[{coin_id}] ERROR PERMANENTE HTTP {status_code}. Abortando recurso.")
            return None


class MarketDataProcessor:
    """Clase encargada de parsear, limpiar y persistir los datos obtenidos."""

    def __init__(self, output_dir: str = "data"):
        project_root = Path(__file__).resolve().parent
        self.output_dir = project_root / output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def parse_records(self, raw_results: List[Optional[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        clean_records = []
        ingested_at = datetime.now(timezone.utc).isoformat()

        for item in raw_results:
            if not item:
                continue

            clean_records.append(
                {
                    "id": item.get("id"),
                    "symbol": str(item.get("symbol", "")).upper(),
                    "name": item.get("name"),
                    "current_price_usd": item.get("current_price"),
                    "market_cap_usd": item.get("market_cap"),
                    "total_volume_24h": item.get("total_volume"),
                    "price_change_pct_24h": item.get("price_change_percentage_24h"),
                    "last_updated_api": item.get("last_updated"),
                    "ingested_at_utc": ingested_at,
                }
            )
        return clean_records

    def save_to_storage(self, clean_records: List[Dict[str, Any]]) -> Optional[Path]:
        if not clean_records:
            return None

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = self.output_dir / f"crypto_market_{timestamp}.csv"

        df = pd.DataFrame(clean_records)
        df.to_csv(csv_path, index=False, encoding="utf-8")
        return csv_path


# ==============================================================================
# 2. TAREAS ATÓMICAS DE PREFECT (@task) + INSTRUMENTACIÓN DE ARTEFACTOS/MODELO
# ==============================================================================


@task(
    name="fetch_data",
    description="Extrae de forma asíncrona métricas de criptoactivos desde CoinGecko con reintentos.",
    retries=3,
    retry_delay_seconds=exponential_backoff(backoff_factor=2),
    tags=["ingestion", "api", "coingecko"],
)
async def fetch_data(
    target_coins: List[str], base_url: str, timeout: float
) -> List[Optional[Dict[str, Any]]]:
    logger = get_run_logger()
    logger.info(f"[INICIO fetch_data] Consultando {len(target_coins)} activos en {base_url}...")

    async with CryptoAPIClient(base_url=base_url, timeout=timeout) as client:
        tasks = [client.fetch_coin_market(coin, logger=logger) for coin in target_coins]
        raw_results = await asyncio.gather(*tasks)

    valid_count = sum(1 for item in raw_results if item is not None)
    logger.info(f"[FIN fetch_data] Extracción completada: {valid_count}/{len(target_coins)} válidos.")
    return raw_results


@task(
    name="transform_data",
    description="Parsea, filtra registros nulos y normaliza el esquema tabular.",
    tags=["transformation", "cleaning"],
)
def transform_data(raw_results: List[Optional[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    logger = get_run_logger()
    processor = MarketDataProcessor(output_dir="data")
    clean_records = processor.parse_records(raw_results)
    logger.info(f"[FIN transform_data] Limpieza finalizada: {len(clean_records)} registros.")
    return clean_records


@task(
    name="save_results",
    description="Persiste los datos transformados en CSV y lo sube como artefacto a MLflow.",
    tags=["persistence", "storage", "mlflow-artifact"],
)
def save_results(clean_records: List[Dict[str, Any]], output_dir: str = "data") -> Optional[str]:
    logger = get_run_logger()
    processor = MarketDataProcessor(output_dir=output_dir)
    output_path = processor.save_to_storage(clean_records)

    if output_path:
        logger.info(f"[FIN save_results] CSV guardado en: {output_path}")

        # [INTEGRACIÓN MLFLOW - ARTEFACTO DE DATOS]
        # Subimos el archivo CSV generado al Tracking Server dentro del run activo
        # abierto por el @flow principal, asegurando auditoría del dataset ingerido.
        mlflow.log_artifact(str(output_path), artifact_path="datasets")
        logger.info("[MLflow] Dataset CSV registrado como artefacto en 'datasets/'.")
        return str(output_path)

    logger.warning("[FIN save_results] No se generó archivo por falta de registros válidos.")
    return None


class CryptoPriceLinearModel(mlflow.pyfunc.PythonModel):
    """Modelo formal de regresión lineal múltiple compatible con el Model Registry de MLflow."""

    def __init__(self, weights: np.ndarray, bias: float, feature_names: List[str]):
        self.weights = weights
        self.bias = bias
        self.feature_names = feature_names

    def predict(self, context: Any, model_input: pd.DataFrame) -> np.ndarray:
        X = model_input[self.feature_names].to_numpy(dtype=float)
        return X @ self.weights + self.bias


@task(
    name="train_and_register_model",
    description="Entrena un modelo predictivo sobre los datos ingeridos y lo registra en MLflow.",
    tags=["ml", "training", "mlflow-registry"],
)
def train_and_register_model(
    clean_records: List[Dict[str, Any]],
    n_estimators: int = 100,
    max_depth: int = 4,
    random_state: int = 42,
    registered_model_name: str = "CryptoMarketPricePredictor",
) -> Tuple[float, float]:
    """
    Tarea de Machine Learning: Entrena un modelo de regresión lineal regularizada (Ridge)
    para estimar el precio actual en base a capitalización, volumen 24h y variación porcentual.
    Persiste métricas y registra el modelo formal en el Model Registry de MLflow.
    """
    logger = get_run_logger()
    df = pd.DataFrame(clean_records).dropna(
        subset=["market_cap_usd", "total_volume_24h", "price_change_pct_24h", "current_price_usd"]
    )

    if len(df) < 4:
        raise ValueError("Datos insuficientes para entrenar y evaluar el modelo (mínimo 4 registros).")

    features = ["market_cap_usd", "total_volume_24h", "price_change_pct_24h"]
    target = "current_price_usd"

    # División reproducible Train / Test (75% / 25%)
    df_shuffled = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    split_idx = max(1, int(len(df_shuffled) * 0.75))
    train_df = df_shuffled.iloc[:split_idx]
    test_df = df_shuffled.iloc[split_idx:]

    X_train = train_df[features].to_numpy(dtype=float)
    y_train = train_df[target].to_numpy(dtype=float)
    X_test = test_df[features].to_numpy(dtype=float)
    y_test = test_df[target].to_numpy(dtype=float)

    # Entrenamiento mediante regresión lineal regularizada (Ridge con alpha = 1 / n_estimators)
    alpha = 1.0 / max(1, n_estimators)
    X_train_b = np.c_[np.ones(X_train.shape[0]), X_train]
    reg_matrix = alpha * np.eye(X_train_b.shape[1])
    reg_matrix[0, 0] = 0.0
    theta = np.linalg.pinv(X_train_b.T @ X_train_b + reg_matrix) @ X_train_b.T @ y_train

    bias = float(theta[0])
    weights = theta[1:]

    model = CryptoPriceLinearModel(weights=weights, bias=bias, feature_names=features)

    # Evaluación
    predictions = model.predict(None, test_df[features])
    mae = float(np.mean(np.abs(y_test - predictions)))
    ss_res = float(np.sum((y_test - predictions) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0

    # [INTEGRACIÓN MLFLOW - MÉTRICAS DE NEGOCIO Y MODELO]
    # Registramos las métricas de desempeño y conteo de registros procesados en el run activo.
    mlflow.log_metrics(
        {
            "mae_usd": round(mae, 4),
            "r2_score": round(r2, 4),
            "valid_records_count": len(df),
        }
    )
    logger.info(f"[MLflow] Métricas registradas -> MAE: {mae:.4f} | R2: {r2:.4f}")

    # [INTEGRACIÓN MLFLOW - FIRMA Y REGISTRO EN MODEL REGISTRY]
    # Inferimos el esquema de entrada/salida y registramos el modelo con nombre formal
    # en el Model Registry para versionado y despliegue reproducible.
    input_example = train_df[features].head(2)
    signature = infer_signature(input_example, model.predict(None, input_example))
    mlflow.pyfunc.log_model(
        artifact_path="crypto_price_model",
        python_model=model,
        signature=signature,
        input_example=input_example,
        registered_model_name=registered_model_name,
    )
    logger.info(f"[MLflow] Modelo registrado en Model Registry bajo el nombre '{registered_model_name}'.")

    return mae, r2


# ==============================================================================
# 3. FLOW PRINCIPAL DE PREFECT (@flow) ENVUELTO CON TRAZABILIDAD DE MLFLOW
# ==============================================================================


@flow(
    name="crypto-market-mlops-pipeline",
    description="Pipeline orquestado de ingesta, procesamiento y modelado trazable con MLflow.",
    log_prints=True,
)
async def crypto_mlops_flow(
    target_coins: Optional[List[str]] = None,
    output_dir: str = "data",
    n_estimators: int = 100,
    max_depth: int = 4,
    random_state: int = 42,
) -> Optional[str]:
    """
    Flow principal de Prefect que actúa como proveedor de contexto para MLflow.
    Abre un único Run a nivel de Flow (evitando runs huérfanos por tarea) y vincula
    los IDs de ejecución entre Prefect y MLflow.
    """
    logger = get_run_logger()
    start_time = time.perf_counter()

    # Carga de variables de entorno desde .env (evita hardcoding de URIs)
    project_root = Path(__file__).resolve().parent
    load_dotenv(dotenv_path=project_root / ".env")

    base_url = os.getenv("API_BASE_URL", "https://coingecko.com")
    timeout = float(os.getenv("REQUEST_TIMEOUT", "10.0"))
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

    if target_coins is None:
        target_coins = [
            "bitcoin",
            "ethereum",
            "solana",
            "cardano",
            "ripple",
            "polkadot",
            "avalanche-2",
            "chainlink",
            "litecoin",
            "moneda-inexistente-xyz",  # Caso de prueba de resiliencia ante error permanente
        ]

    # [INTEGRACIÓN MLFLOW - CONFIGURACIÓN DE TRACKING Y EXPERIMENTO]
    # Conectamos con el Tracking Server usando la URI del entorno y definimos el experimento requerido.
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("AI_Automation_Pipeline")

    # [INTEGRACIÓN MLFLOW - EXTRACCIÓN DE CONTEXTO DE PREFECT PARA LINAJE]
    # Obtenemos los identificadores reales de ejecución de Prefect para cruzar auditoría.
    run_context = get_run_context()
    prefect_flow_run_id = str(run_context.flow_run.id) if run_context and run_context.flow_run else "local-run"
    prefect_flow_name = str(run_context.flow_run.name) if run_context and run_context.flow_run else "manual"
    prefect_deployment_id = (
        str(run_context.flow_run.deployment_id)
        if run_context and run_context.flow_run and run_context.flow_run.deployment_id
        else "standalone-execution"
    )

    # [INTEGRACIÓN MLFLOW - APERTURA DE RUN ÚNICO A NIVEL DE FLOW]
    # Todo lo que ocurra dentro de este bloque 'with' quedará agrupado en un mismo Run holístico.
    with mlflow.start_run(run_name=f"prefect_{prefect_flow_name}") as active_run:
        mlflow_run_id = active_run.info.run_id
        logger.info(
            f"[MLflow] Run iniciado (run_id={mlflow_run_id}) vinculado a Prefect (flow_run_id={prefect_flow_run_id})."
        )

        # [INTEGRACIÓN MLFLOW - REGISTRO DE TAGS DE LINAJE]
        # Tag obligatorio 'prefect_flow_run_id' + metadatos de despliegue y entorno.
        mlflow.set_tags(
            {
                "prefect_flow_run_id": prefect_flow_run_id,
                "prefect_flow_name": prefect_flow_name,
                "prefect_deployment_id": prefect_deployment_id,
                "pipeline_stage": "preentrega_4_mlops",
                "data_source": "CoinGecko API",
            }
        )

        # [INTEGRACIÓN MLFLOW - REGISTRO DE PARÁMETROS DEL FLOW E HIPERPARÁMETROS]
        # Mapeamos todos los inputs del Flow y configuración del modelo a MLflow.
        mlflow.log_params(
            {
                "target_coins_count": len(target_coins),
                "target_coins": ",".join(target_coins),
                "output_dir": output_dir,
                "api_timeout_sec": timeout,
                "model_type": "RandomForestRegressor",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "random_state": random_state,
            }
        )

        # Ejecución orquestada de las tareas del pipeline
        raw_data = await fetch_data(target_coins=target_coins, base_url=base_url, timeout=timeout)
        clean_data = transform_data(raw_results=raw_data)
        saved_file = save_results(clean_records=clean_data, output_dir=output_dir)

        if saved_file:
            train_and_register_model(
                clean_records=clean_data,
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
            )

        elapsed = round(time.perf_counter() - start_time, 2)
        mlflow.log_metric("pipeline_duration_sec", elapsed)
        logger.info(
            f"Flow completado en {elapsed}s | Prefect ID: {prefect_flow_run_id} | MLflow Run ID: {mlflow_run_id}"
        )

        return saved_file


if __name__ == "__main__":
    asyncio.run(crypto_mlops_flow())

