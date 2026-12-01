"""从项目根目录启动在线 API，模型连接池属于此进程。"""

import uvicorn

from bootstrap import create_app, load_settings
from core.config import ApiSettings
from core.errors import AppError


app = create_app()


def main() -> None:
    try:
        settings = load_settings(ApiSettings)
    except AppError as error:
        raise SystemExit(error.code.name) from None
    # 热重载子进程通过导入路径重新创建应用和模型连接池。
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        access_log=False,
    )


if __name__ == "__main__":
    main()
