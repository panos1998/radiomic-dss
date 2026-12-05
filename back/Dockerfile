# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

# The Python dependencies install from wheels on the backend platform.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libglib2.0-0 libgomp1 \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
# Keep inference libraries and discard native extension build headers and symbols.
RUN --mount=type=tmpfs,target=/tmp,size=600000000 \
    apt-get update && apt-get install -y --no-install-recommends binutils \
    && pip install --no-cache-dir --no-compile -r /app/requirements.txt \
    && strip --strip-unneeded /usr/local/lib/python3.12/site-packages/tensorflow/libtensorflow_*.so.2 \
    && rm -rf /usr/local/lib/python3.12/site-packages/tensorflow/include \
    && apt-get purge -y --auto-remove binutils \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash appuser
COPY --chown=appuser:appuser . /app

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT} --proxy-headers"]
