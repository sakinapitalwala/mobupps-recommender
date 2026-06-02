# ---------------------------------------------------------------------------
# Build the service image.
# The data/ directory is NOT baked in — it is volume-mounted at docker run.
# ---------------------------------------------------------------------------
FROM python:3.11-slim

WORKDIR /app

# libgomp1 is required by the implicit library (OpenMP runtime)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Install dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source only (data/, tests/, scripts/ are excluded via .dockerignore)
COPY src/ ./src/

# Runtime configuration
ENV DATA_DIR=/data
ENV PORT=8000

EXPOSE 8000

# Model trains from the mounted data/ volume on first startup (FastAPI lifespan).
CMD ["uvicorn", "src.service:app", "--host", "0.0.0.0", "--port", "8000"]
