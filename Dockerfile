FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY src /app/src
COPY configs /app/configs
COPY sample_data /app/sample_data
COPY tests /app/tests

EXPOSE 8000

CMD ["python3", "-m", "user_profile_fallback.api", "--host", "0.0.0.0", "--port", "8000"]
