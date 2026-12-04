FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY data/ ./data/

ENV PYTHONPATH=/app/src
ENV DOCINTEL_MODE=production
EXPOSE 8000

CMD ["uvicorn", "docintel.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
