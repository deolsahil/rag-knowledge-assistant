FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
COPY src/ src/
COPY agent-dashboard.html .

RUN pip install --no-cache-dir -e .

RUN mkdir -p data chunk_store chroma_db

EXPOSE 8000

CMD ["uvicorn", "rag_app.api:app", "--host", "0.0.0.0", "--port", "8000"]
