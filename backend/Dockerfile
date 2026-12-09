FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 appuser
COPY --chown=appuser:appuser pytest.ini ./
COPY --chown=appuser:appuser data ./data
COPY --chown=appuser:appuser rag_search ./rag_search
COPY --chown=appuser:appuser tests ./tests

USER appuser

EXPOSE 8000
ENTRYPOINT ["python", "-m"]
CMD ["uvicorn", "rag_search.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
