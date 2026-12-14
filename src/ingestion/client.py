import httpx
from typing import Any, Dict, Optional


class TransientAPIError(Exception):
    """Excepción para errores temporales (red, timeout, HTTP 429 o 5xx) que Prefect debe reintentar."""
    pass


class CryptoAPIClient:
    """
    Cliente asíncrono encargado de la comunicación HTTP con la API de CoinGecko.
    Distingue errores permanentes (aborta solo ese recurso) de transitorios (delega reintentos a Prefect).
    """

    def __init__(self, base_url: str, timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "CryptoAPIClient":
        """Inicializa la sesión asíncrona reutilizable."""
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout),
            follow_redirects=True,
            headers={"Accept": "application/json", "User-Agent": "AI-Automation-Ingestor/2.0"},
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Cierra ordenadamente la sesión HTTP al salir."""
        if self._client:
            await self._client.aclose()

    async def fetch_coin_market(
        self, coin_id: str, vs_currency: str = "usd", logger: Any = None
    ) -> Optional[Dict[str, Any]]:
        """
        Obtiene métricas de mercado de una criptomoneda de forma asíncrona.
        - Errores permanentes (400, 404 o moneda inexistente): devuelve None sin interrumpir el lote.
        - Errores transitorios (Timeout, NetworkError, 429, 5xx): lanza TransientAPIError para activar retry en Prefect.
        """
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
                    logger.warning(
                        f"[{coin_id}] ERROR PERMANENTE: Recurso no encontrado (lista vacía). Se omite."
                    )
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
                    logger.warning(f"[{coin_id}] ERROR TRANSITORIO HTTP {status_code} (Rate Limit / Server Error).")
                raise TransientAPIError(f"HTTP {status_code} temporal para {coin_id}") from e

            if logger:
                logger.error(f"[{coin_id}] ERROR PERMANENTE HTTP {status_code}. Abortando recurso.")
            return None
