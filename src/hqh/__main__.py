"""命令行入口：`python -m hqh` 启动服务。"""
from __future__ import annotations

import uvicorn

from hqh.core.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "hqh.api.app:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        access_log=False,
    )


if __name__ == "__main__":
    main()
