FROM python:3.11-slim

WORKDIR /app

# 系统依赖（Qdrant 客户端扩展编译等）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY eval/ ./eval/
COPY cli.py pyproject.toml README.md LICENSE ./
COPY database/schema.sql database/create_readonly_user.sql ./database/

# 输出目录
RUN mkdir -p result database

EXPOSE 8000

# 启动命令（FastAPI 后端）
CMD ["uvicorn", "app.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
