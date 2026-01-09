import time
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from app.core.logging import get_logger

logger = get_logger("middleware")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware untuk logging setiap HTTP request/response dengan latency"""

    async def dispatch(self, request: Request, call_next):
        start = time.time()

        # Log incoming request
        logger.info(f"→ {request.method} {request.url.path}")

        response = await call_next(request)

        # Log response dengan latency
        latency_ms = (time.time() - start) * 1000
        logger.info(f"← {response.status_code} {request.url.path} in {latency_ms:.0f}ms")

        # Tambahkan header latency ke response
        response.headers["X-Response-Time-Ms"] = f"{latency_ms:.2f}"

        return response
