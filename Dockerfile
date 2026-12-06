# Production image. Build fails if any invariant test fails.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

COPY pytest.ini .
COPY src ./src
COPY tests ./tests
RUN python -m pytest -q -p no:cacheprovider

# Non-root runtime user
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

ENTRYPOINT ["python", "-m", "bondengine"]
CMD ["demo", "--data", "/app/data", "--out", "/app/out"]
