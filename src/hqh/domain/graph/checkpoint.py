"""AsyncSqliteSaver 装配：WAL + busy_timeout + 简易 retention。

不在 import 时打开连接，必须 await open_checkpointer(path)。
"""
from __future__ import annotations

from pathlib import Path

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from hqh.core.logging import get_logger

logger = get_logger(__name__)


async def open_checkpointer(db_path: str | Path) -> tuple[AsyncSqliteSaver, aiosqlite.Connection]:
    """打开 SQLite 文件，开 WAL，包成 AsyncSqliteSaver。

    返回 (saver, conn)：调用方持有 conn 以便关闭与执行 cleanup SQL。
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # check_same_thread=False：aiosqlite 在线程池内执行，事件循环不绑定单线程
    conn = await aiosqlite.connect(str(path), check_same_thread=False)
    await conn.execute("PRAGMA journal_mode=WAL;")
    await conn.execute("PRAGMA busy_timeout=5000;")
    await conn.execute("PRAGMA synchronous=NORMAL;")
    await conn.commit()

    saver = AsyncSqliteSaver(conn=conn)
    # 显式建表，避免首请求并发建表
    await saver.setup()
    logger.info("checkpoint saver ready", path=str(path))
    return saver, conn


async def close_checkpointer(conn: aiosqlite.Connection) -> None:
    try:
        await conn.close()
        logger.info("checkpoint saver closed")
    except Exception as exc:
        logger.warning("checkpoint conn close 失败：%s", exc)


async def cleanup_old_checkpoints(conn: aiosqlite.Connection) -> int:
    """简易清理：周期性删除所有 `oneshot:*` thread 的 checkpoint。

    设计取舍：langgraph-checkpoint-sqlite 表中无 created_at 列，无法按精确时间过期；
    本期采用粗粒度策略——`oneshot:*` 一律按 cleanup 间隔清空（默认 6 小时），
    显式 session_id 的 thread 保留（由调用方应用层 TTL 管理）。

    返回删除行数（粗略；多张表合计）。
    """
    total = 0
    for table in ("checkpoints", "writes", "checkpoint_blobs"):
        try:
            cursor = await conn.execute(
                f"DELETE FROM {table} WHERE thread_id LIKE 'oneshot:%'"
            )
            total += cursor.rowcount if cursor.rowcount and cursor.rowcount > 0 else 0
            await cursor.close()
        except aiosqlite.OperationalError:
            # 表名因 langgraph 版本变化而不存在时跳过
            continue
        except Exception as exc:
            logger.warning("cleanup 失败（table=%s, 跳过）：%s", table, exc)
    try:
        await conn.commit()
    except Exception:
        pass
    logger.info("checkpoint cleanup removed_rows=%s", total)
    return total
