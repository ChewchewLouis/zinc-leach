FROM python:3.11-slim

WORKDIR /opt/zinc_leach
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/zinc_leach/src \
    ZINC_LEACH_DB=/tmp/electrowin_registry.sqlite3

COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY data ./data
COPY tests ./tests

EXPOSE 8000
CMD ["python3", "-m", "zinc_leach.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
