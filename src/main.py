import asyncio
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from prefect import flow, get_run_logger, task
from prefect.tasks import exponential_backoff

from src.ingestion.client import CryptoAPIClient
from src.ingestion.processor import MarketDataProcessor


@task(
    name="fetch_data",
    description="Extrae de forma asíncrona métricas de criptoactivos desde CoinGecko con reintentos exponenciales.",
    retries=3,
    retry_delay_seconds=exponential_backoff(backoff_factor=2),
    tags=["ingestion", "api", "coingecko"],
)
async def fetch_data(
    target_coins: List[str], base_url: str, timeout: float
) -> List[Optional[Dict[str, Any]]]:
    """
    Tarea 1 (Ingesta): Consulta concurrentemente la API externa.
    Ante errores transitorios (429, 5xx, timeout), Prefect reintenta automáticamente
    con backoff exponencial (2s, 4s, 8s) mostrando el estado 'Retrying' en la UI.
    """
    logger = get_run_logger()
    logger.info(f"[INICIO fetch_data] Consultando {len(target_coins)} activos en {base_url}...")

    async with CryptoAPIClient(base_url=base_url, timeout=timeout) as client:
        tasks = [client.fetch_coin_market(coin, logger=logger) for coin in target_coins]
        raw_results = await asyncio.gather(*tasks)

    valid_count = sum(1 for item in raw_results if item is not None)
    logger.info(
        f"[FIN fetch_data] Extracción completada. Respuestas válidas: {valid_count}/{len(target_coins)}."
    )
    return raw_results


@task(
    name="transform_data",
    description="Parsea, filtra registros nulos y normaliza el esquema tabular.",
    tags=["transformation", "cleaning"],
)
def transform_data(raw_results: List[Optional[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """
    Tarea 2 (Transformación): Desacoplada de la red. Si ocurre un error de esquema,
    Prefect permite reanudar sin volver a consumir cuota de la API.
    """
    logger = get_run_logger()
    logger.info(f"[INICIO transform_data] Procesando {len(raw_results)} registros crudos...")

    processor = MarketDataProcessor(output_dir="data")
    clean_records = processor.parse_records(raw_results)

    logger.info(f"[FIN transform_data] Limpieza finalizada: {len(clean_records)} registros estructurados.")
    return clean_records


@task(
    name="save_results",
    description="Persiste los datos transformados en formato CSV con timestamp de ejecución.",
    tags=["persistence", "storage"],
)
def save_results(clean_records: List[Dict[str, Any]], output_dir: str = "data") -> Optional[str]:
    """
    Tarea 3 (Persistencia): Guarda el dataset resultante en disco usando rutas relativas (pathlib)
    y nomenclatura con fecha/hora de ejecución para trazabilidad histórica.
    """
    logger = get_run_logger()
    logger.info(f"[INICIO save_results] Persistiendo {len(clean_records)} registros en '{output_dir}/'...")

    processor = MarketDataProcessor(output_dir=output_dir)
    output_path = processor.save_to_storage(clean_records)

    if output_path:
        logger.info(f"[FIN save_results] Archivo generado exitosamente: {output_path}")
        return str(output_path)

    logger.warning("[FIN save_results] No se generó archivo por falta de registros válidos.")
    return None


@flow(
    name="crypto-market-ingestion-pipeline",
    description="Pipeline orquestado de ingesta, limpieza y persistencia de datos cripto (Módulo 3).",
    log_prints=True,
)
async def crypto_ingestion_flow(
    target_coins: Optional[List[str]] = None,
    output_dir: str = "data",
) -> Optional[str]:
    """
    Flow principal de Prefect 3.0 que coordina la ejecución, observabilidad y persistencia
    del pipeline de ingesta automatizada.
    """
    logger = get_run_logger()
    start_time = time.perf_counter()

    # Carga dinámica de variables de entorno usando ruta relativa con pathlib
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(dotenv_path=project_root / ".env")

    base_url = os.getenv("API_BASE_URL", "https://coingecko.com")
    timeout = float(os.getenv("REQUEST_TIMEOUT", "10.0"))

    if target_coins is None:
        target_coins = [
            "bitcoin",
            "ethereum",
            "solana",
            "cardano",
            "ripple",
            "moneda-inexistente-xyz",
        ]

    logger.info(f"Iniciando Flow 'crypto-market-ingestion-pipeline' con {len(target_coins)} monedas objetivo.")

    # Orquestación secuencial de las 3 tareas atómicas
    raw_data = await fetch_data(target_coins=target_coins, base_url=base_url, timeout=timeout)
    clean_data = transform_data(raw_results=raw_data)
    saved_file = save_results(clean_records=clean_data, output_dir=output_dir)

    elapsed = time.perf_counter() - start_time
    logger.info(f"Flow completado en {elapsed:.2f}s. Dataset persistido en: {saved_file}")
    return saved_file


if __name__ == "__main__":
    asyncio.run(crypto_ingestion_flow())
