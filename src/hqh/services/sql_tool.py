"""告警表异步查询：select-only，对外只暴露格式化字符串。

使用 aiomysql 连接池 + 模块级 asyncio.Semaphore 限制单进程并发 SQL 数，
避免 LangGraph 扇出在同一 super-step 内打爆连接池。
"""
from __future__ import annotations

import asyncio

import aiomysql

from hqh.core.config import get_settings
from hqh.core.errors import DatabaseError
from hqh.core.logging import get_logger
from hqh.core.metrics import db_queries_total
from hqh.repository.mysql_async import acquire

logger = get_logger(__name__)

_DB_SEM: asyncio.Semaphore | None = None


def _get_sem() -> asyncio.Semaphore:
    global _DB_SEM
    if _DB_SEM is None:
        _DB_SEM = asyncio.Semaphore(get_settings().db_concurrency_limit)
    return _DB_SEM


async def get_device_status(
    device_name: str | None,
    device_code: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> str:
    """异步查询设备告警，返回适合直接拼进 Prompt 的字符串。"""
    if not device_code and not device_name:
        return "（未知设备，无法查询数据）"

    if device_code:
        search_key = device_code
        logger.info("[SQL] 编号查询: '%%%s%%'", search_key)
    else:
        if not isinstance(device_name, str):
            logger.warning("[SQL] 设备名称格式错误: %r", device_name)
            return "（设备名称格式错误）"
        search_key = device_name.split("(")[0][:4]
        logger.info("[SQL] 名称查询: '%%%s%%'", search_key)

    sql = (
        "SELECT channel_name, alarm_desc, alarm_type, "
        "DATE_FORMAT(alarm_time, %s) AS alarm_time_str "
        "FROM ai_alarm_record "
        "WHERE (channel_name LIKE %s OR alarm_desc LIKE %s)"
    )
    params: list = ["%Y-%m-%d %H:%i:%s", f"%{search_key}%", f"%{search_key}%"]

    if start_time and end_time:
        sql += " AND alarm_time BETWEEN %s AND %s"
        params.extend([start_time, end_time])
        limit = 100
    elif start_time:
        sql += " AND alarm_time >= %s"
        params.append(start_time)
        limit = 50
    else:
        limit = 3

    sql += f" ORDER BY alarm_time DESC LIMIT {limit}"

    try:
        async with _get_sem(), acquire() as conn:
            async with conn.cursor(aiomysql.DictCursor) as cursor:
                await cursor.execute(sql, tuple(params))
                results = await cursor.fetchall()
    except DatabaseError as exc:
        db_queries_total.labels(outcome="error").inc()
        return f"查询出错: {exc}"
    except Exception as exc:
        db_queries_total.labels(outcome="error").inc()
        logger.error("SQL 执行未预期异常: %s", exc)
        return f"查询出错: {exc}"

    if not results:
        db_queries_total.labels(outcome="empty").inc()
        return "（无数据）"
    db_queries_total.labels(outcome="ok").inc()
    return "\n".join(
        f"[{r['alarm_time_str']}] {r['channel_name']} | {r['alarm_desc']}" for r in results
    )
