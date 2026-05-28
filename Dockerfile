# syntax=docker/dockerfile:1.7
# ===== 多阶段构建：减小最终镜像体积、隔离编译工具 =====

ARG PYTHON_VERSION=3.11-slim-bookworm

# ---------- builder ----------
FROM python:${PYTHON_VERSION} AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential gcc \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY src ./src

# 先安装依赖、再 build wheel；wheel 文件输出到 /wheels 便于 runtime 拷贝
RUN pip install --upgrade pip build \
    && pip wheel --wheel-dir /wheels .

# ---------- runtime ----------
FROM python:${PYTHON_VERSION} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HQH_HOST=0.0.0.0 \
    HQH_PORT=8082

WORKDIR /app

# 非 root 用户
RUN groupadd --system hqh && useradd --system --gid hqh --home /app hqh

COPY --from=builder /wheels /wheels
RUN pip install --no-index --find-links /wheels hqh-hyt \
    && rm -rf /wheels

# 应用资源（配置 + 知识资产）以只读方式放入镜像；生产建议挂载卷覆盖
COPY api_configs ./api_configs
COPY hqh_kg.json node_to_chunks_v3.json ./
COPY knowledge_base_txt ./knowledge_base_txt

USER hqh

EXPOSE 8082

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request as u, sys; \
sys.exit(0 if u.urlopen('http://127.0.0.1:8082/health', timeout=3).status==200 else 1)"

# 单 worker（VLLM 调用本身是 IO 密集型；多 worker 等 P1 async 改造后再开）
CMD ["gunicorn", "hqh.api.app:app", \
     "-k", "uvicorn.workers.UvicornWorker", \
     "-w", "1", \
     "-b", "0.0.0.0:8082", \
     "--access-logfile", "-", \
     "--error-logfile", "-", \
     "--timeout", "120"]
