"""Prometheus 自定义业务指标。

prometheus-fastapi-instrumentator 提供 HTTP 默认指标（QPS、时延直方图、状态码）；
本模块定义业务侧关键指标：LLM 调用、意图分布、知识库命中。
"""
from __future__ import annotations

from prometheus_client import Counter, Histogram

# LLM 调用次数（按用途 + 结果）
llm_calls_total = Counter(
    "hqh_llm_calls_total",
    "LLM 调用次数",
    labelnames=("purpose", "model", "outcome"),  # purpose: intent/time/vision/qa; outcome: ok/error
)

# LLM 调用时延（秒）
llm_latency_seconds = Histogram(
    "hqh_llm_latency_seconds",
    "LLM 调用耗时（秒）",
    labelnames=("purpose", "model"),
    buckets=(0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0),
)

# 意图分布
intent_classified_total = Counter(
    "hqh_intent_classified_total",
    "意图分类结果分布",
    labelnames=("intent",),  # CHITCHAT/IDENTIFY/STATUS/DIAGNOSIS/PROCESS
)

# 知识库命中
kb_hits_total = Counter(
    "hqh_kb_hits_total",
    "知识库检索命中次数",
    labelnames=("source", "hit"),  # source: graph/manual/process_keywords; hit: yes/no
)

# 数据库查询
db_queries_total = Counter(
    "hqh_db_queries_total",
    "MySQL 查询次数",
    labelnames=("outcome",),  # ok/empty/error
)
