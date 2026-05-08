FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps for FAISS + sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Build index at image-build time so the container starts ready.
RUN python -m scripts.build_index

EXPOSE 8000 8501

# Default: run the API. Override CMD to run the Streamlit UI.
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
