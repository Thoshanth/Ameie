# Phase 5: Containerized Deployment
FROM python:3.10-slim

WORKDIR /app

# Install required system dependencies for mupdf, milvus clients, and compiling
RUN apt-get update && apt-get install -y \
    build-essential \
    libpoppler-cpp-dev \
    pkg-config \
    mupdf \
    mupdf-tools \
    && rm -rf /var/lib/apt/lists/*

# Copy local requirements
COPY requirements.txt .

# Install Python requirements
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code logic
COPY . .

# Run the AMEIE unified API
CMD ["python", "main.py"]
