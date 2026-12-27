# 用于 Render、Railway 等支持 Docker 的托管平台。
FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt ./
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt

COPY app.py README.md .env.example .gitignore ./
COPY static ./static
COPY sample_docs ./sample_docs
COPY data ./data
COPY scripts ./scripts

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
