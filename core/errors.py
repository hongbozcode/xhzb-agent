"""稳定的错误码和可对外暴露的消息。"""

from enum import Enum


class ErrorCode(Enum):
    INVALID_ARGUMENT = (400, "请求内容或元数据无效", False)
    UNAUTHENTICATED = (401, "机器凭据缺失或无效", False)
    FORBIDDEN = (403, "机器凭据没有执行此操作的权限", False)
    NOT_FOUND = (404, "请求的资源不存在", False)
    METHOD_NOT_ALLOWED = (405, "请求方法不受支持", False)
    REQUEST_ALREADY_ACCEPTED = (409, "请求已受理，请查询原运行", False)
    IDEMPOTENCY_CONFLICT = (409, "请求键已绑定其他输入", False)
    CONFLICT = (409, "资源状态冲突", False)
    RATE_LIMITED = (429, "请求过多，请稍后重试", True)
    CONFIG_INVALID = (500, "进程配置无效", False)
    INTERNAL = (500, "服务处理失败", False)
    UPSTREAM_AUTH_FAILED = (502, "模型服务拒绝了服务端凭据或权限", False)
    UPSTREAM_REQUEST_REJECTED = (502, "模型服务拒绝了请求", False)
    UPSTREAM_INVALID_RESULT = (502, "模型结果缺失或不符合契约", False)
    UPSTREAM_INTERRUPTED = (502, "模型流在结束前中断", True)
    UPSTREAM_UNAVAILABLE = (503, "上游服务暂不可用", True)
    CAPABILITY_UNAVAILABLE = (503, "此进程当前未提供该能力", False)
    TIMEOUT = (504, "调用已超过截止时间", True)

    def __init__(self, status: int, message: str, retryable: bool) -> None:
        self.status = status
        self.message = message
        self.retryable = retryable


class AppError(Exception):
    """跨层传播受控错误，响应与日志只使用固定错误目录。"""

    def __init__(self, code: ErrorCode) -> None:
        super().__init__(code.name)
        self.code = code
