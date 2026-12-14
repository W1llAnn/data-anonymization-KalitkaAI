# Две цели сборки:
#   rules — только правила: заглушка модели и сервис без модели (без torch);
#   ml    — сервис с локальной моделью: зависимости модели и чекпойнт.
FROM python:3.12-slim AS base

# EXTRAS=ml — зависимости локальной BIO-модели (torch, transformers)
ARG EXTRAS=""

WORKDIR /app

# Зависимости — слоем до кода: правка src не пересобирает torch (3–7 минут).
# Список читается из pyproject.toml, чтобы не расходиться с пакетом.
COPY pyproject.toml ./
RUN python -c "import sys, tomllib; project = tomllib.load(open('pyproject.toml', 'rb'))['project']; extras = [name.strip() for name in sys.argv[1].split(',') if name.strip()]; print('\n'.join(project['dependencies'] + sum((project.get('optional-dependencies', {}).get(name, []) for name in extras), [])))" "$EXTRAS" > requirements.txt
# torch ставим отдельно из индекса CPU: колесо из общего индекса приносит
# CUDA-библиотеки на несколько гигабайт, а GPU у сервиса нет
RUN if [ -n "$EXTRAS" ]; then \
        pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch; \
    fi \
    && pip install --no-cache-dir -r requirements.txt

COPY src ./src
RUN pip install --no-cache-dir --no-deps .
COPY tests ./tests

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "anongw.app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS rules

FROM base AS ml
# Чекпойнт нужен только сервису с моделью — заглушке он ни к чему
COPY models ./models
