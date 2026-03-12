# Multi-stage build for FastAPI serving
FROM python:3.11-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
FROM base AS deps
COPY serving/fastapi/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Final image
FROM deps AS final
COPY src/ ./src/
COPY serving/fastapi/app/ ./serving/fastapi/app/
COPY models/exported/ ./models/exported/

# Non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "serving.fastapi.app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info"]
