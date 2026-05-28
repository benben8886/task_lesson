# HQH HYT v2.0

选煤厂工业智能诊断助手。对外提供 **设备识别 / 状态查询 / 故障诊断 / 工艺问答** 四类能力。
后端基于 FastAPI + Qwen-VL-32B (VLLM) + MySQL + 知识图谱 + 维修手册。

---

## 目录结构

```
hqh_hytv1.2/
├── pyproject.toml              # 项目元数据与依赖声明（pip/conda 共用）
├── environment.yml             # conda 环境定义
├── Dockerfile / .dockerignore  # 多阶段容器镜像
├── .env.example                # 环境变量示例；真实值写入 .env（已被 .gitignore）
├── api_configs/system_config.yaml  # 非敏感默认配置（VLLM/DB host/知识资产路径）
├── hqh_kg.json                 # 工业知识图谱
├── node_to_chunks_v3.json      # 设备节点 → 手册片段映射
├── knowledge_base_txt/*.txt    # 81 份维修手册片段
├── src/hqh/                    # 应用源码（src layout）
│   ├── __main__.py             # `python -m hqh` 入口
│   ├── api/
│   │   ├── app.py              # FastAPI 装配 + lifespan（pool / checkpointer / graph）
│   │   ├── deps.py             # 依赖注入（settings、graph、API-Key 校验）
│   │   └── routers/            # health / text / multimodal 三个路由模块
│   ├── core/
│   │   ├── config.py           # pydantic-settings：env > .env > yaml > 默认值
│   │   ├── security.py         # API-Key 校验
│   │   ├── logging.py          # structlog + correlation-id
│   │   ├── metrics.py          # Prometheus 指标
│   │   ├── ratelimit.py        # slowapi 限流
│   │   └── errors.py           # 统一异常体系（HQHError）
│   ├── domain/
│   │   ├── intent.py           # 意图分类
│   │   ├── time_range.py       # 时间抽取
│   │   ├── prompts.py          # Prompt 模板
│   │   └── graph/              # LangGraph 编排
│   │       ├── state.py        # GraphState 定义
│   │       ├── nodes.py        # 各业务节点（意图、SQL、图谱、手册、生成…）
│   │       ├── routing.py      # 条件边路由策略
│   │       ├── builder.py      # 图编译
│   │       └── checkpoint.py   # SQLite WAL checkpointer + 周期清理
│   ├── services/
│   │   ├── llm_client.py       # VLLM / OpenAI 异步客户端
│   │   ├── llm_resilience.py   # tenacity 重试 + 熔断
│   │   ├── graph_rag.py        # 知识图谱检索
│   │   ├── manual_rag.py       # 维修手册检索
│   │   └── sql_tool.py         # 异步 SQL 工具
│   ├── repository/
│   │   ├── kg_loader.py        # 图谱加载
│   │   ├── manual_loader.py    # 手册加载
│   │   └── mysql_async.py      # aiomysql 连接池
│   └── schemas/messages.py     # Pydantic 请求/响应模型
└── tests/
    ├── conftest.py
    ├── unit/                   # 节点、路由、resilience、prompts、security…
    └── integration/            # 端到端路由测试
```

## 快速开始

### 1. 准备 conda 环境

```bash
conda env create -f environment.yml
conda activate hqh-hyt
pip install -e .[dev]   # environment.yml 已自动执行，显式再跑一次保证开发依赖就位
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 至少填入：
#   HQH_API_KEYS     - 逗号分隔的 API-Key 白名单
```

### 3. 启动服务

```bash
python -m hqh
# 或：uvicorn hqh.api.app:app --host 0.0.0.0 --port 8082 --reload
```

访问 `http://localhost:8082/docs` 查看 OpenAPI 文档。

### 4. 运行测试

```bash
pytest                             # 全量单测
pytest --cov=src/hqh --cov-report=term-missing
```

### 5. 容器化部署

```bash
docker build -t hqh-hyt:2.0.0 .
docker run -d --name hqh \
  -p 8082:8082 \
  -e HQH_API_KEYS=<prod-key> \
  -e HQH_ENV=prod \
  hqh-hyt:2.0.0
```

镜像内已打包知识资产；生产建议通过卷挂载 `api_configs/`、`knowledge_base_txt/` 等目录以便热更新。

## 配置优先级

同一配置项的取值顺序（高优先级覆盖低优先级）：

1. 环境变量（`HQH_` 前缀）
2. `.env` 文件
3. `api_configs/system_config.yaml`（**不再**存放敏感信息）
4. 代码内置默认值

敏感字段 (`HQH_API_KEYS`、`HQH_MYSQL_PASS`、`HQH_VLLM_API_KEY`) 只能通过环境变量或 `.env` 注入，**不得写入** yaml。

## API 接口

端口：`8082`（默认，可通过 `HQH_PORT` 修改）

| 方法 | 路径                    | 说明                                             | 鉴权    |
| ---- | ----------------------- | ------------------------------------------------ | ------- |
| GET  | `/`                   | 健康首页                                         | 无      |
| GET  | `/health`             | 存活探针                                         | 无      |
| POST | `/algo/languagemodel` | 纯文本问答（Form: request_id, text）             | API-KEY |
| POST | `/algo/multmodel`     | 图文问答（Form: request_id, image=base64, text） | API-KEY |

请求时需要在 Header 中带上 `API-KEY: <your-key>`。

## 依赖的外部服务

- **VLLM 推理服务**（Qwen-VL-32B）：默认 `http://localhost:8002/v1`，通过启动脚本 `run_qwen72b_8002_allowtooluse.sh` 启动
- **MySQL**：告警表 `ai_alarm_record`，默认指向 `192.168.1.215:3309`（aiomysql 异步连接池）
- **SQLite (本地)**：LangGraph checkpoint 持久化（WAL 模式），路径由 `HQH_CHECKPOINT_DB_PATH` 控制；后台任务周期性清理 `oneshot:*` 检查点

## 排错

| 现象                              | 可能原因             | 处理                                                    |
| --------------------------------- | -------------------- | ------------------------------------------------------- |
| `401/403`                       | API-KEY 缺失或不匹配 | 校验请求头 `API-KEY` 与 `HQH_API_KEYS` 白名单       |
| `图谱文件解析失败`              | 文件损坏或格式错误   | 重新从发布产物获取知识资产                              |
| `数据库不可用`                  | MySQL 连接失败       | 检查 `HQH_MYSQL_*` 环境变量与网络连通性               |
| 响应中出现 `<think>...</think>` | 清理逻辑未生效       | 更新到最新版本；服务内部会调用 `remove_think_content` |

## 开发者约定

- 代码风格：`ruff check` + `ruff format`（行宽 110）
- 类型检查：`mypy src/`
- 测试：新增业务代码需覆盖单测，目标分支覆盖率 ≥70%

## 已实现能力

- 密钥外置、API-Key 鉴权、依赖锁定、src layout、Dockerfile、统一异常体系
- 异步化（FastAPI async + `aiomysql` 连接池 + 异步 SQL 工具）
- LLM 韧性：`tenacity` 重试 + 超时 + 熔断（`services/llm_resilience.py`）
- 限流：`slowapi`（`core/ratelimit.py`）
- 可观测性：`structlog` 结构化日志 + `asgi-correlation-id` 请求链路 + `prometheus-client` 指标
- LangGraph 编排：状态机化的 Agent 流水线 + SQLite WAL checkpoint + 周期清理
