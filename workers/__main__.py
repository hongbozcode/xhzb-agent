"""在 API 进程之外验证 Worker 配置。"""

from bootstrap import bootstrap_worker
from core.errors import AppError


def main() -> None:
    try:
        bootstrap_worker()
    except AppError as error:
        raise SystemExit(error.code.name) from None
    print("worker: configuration valid, capability unavailable (A15)")


if __name__ == "__main__":
    main()
