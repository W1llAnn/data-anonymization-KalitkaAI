FROM python:3.12-slim

# EXTRAS=ml — образ с зависимостями локальной BIO-модели (torch, transformers):
# так собирается сервис с ANONGW_NER_MODEL_PATH. Без него — лёгкий образ
# только на правилах: так собирается заглушка (tests/mock_llm).
ARG EXTRAS=""

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src

# torch ставим отдельно из индекса CPU: колесо из общего индекса приносит
# CUDA-библиотеки на несколько гигабайт, а GPU у сервиса нет
RUN if [ -n "$EXTRAS" ]; then \
        pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
        && pip install --no-cache-dir ".[$EXTRAS]"; \
    else \
        pip install --no-cache-dir .; \
    fi

COPY models ./models
COPY tests ./tests

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "anongw.app:app", "--host", "0.0.0.0", "--port", "8000"]
