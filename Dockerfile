FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Copy packaging files first so Docker caches pip installs across UI/API edits
COPY pyproject.toml requirements.txt ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy API, Streamlit frontend, and pre-fitted artifacts
COPY api ./api
COPY app ./app
COPY data ./data

EXPOSE 8000 8501

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]