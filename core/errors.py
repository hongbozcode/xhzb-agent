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
    CATALOG_ACCESS_DENIED = (403, "当前账号无权查询该护理目录，或登录已过期", False)
    CATALOG_UNAVAILABLE = (503, "护理目录暂不可用", True)
    KNOWLEDGE_UNAVAILABLE = (503, "知识资料暂不可用", True)
    SOURCE_INVALID = (422, "源文件与任务登记不一致", False)
    PDF_INVALID = (422, "无法提取 PDF 文本", False)
    PDF_ENCRYPTED = (422, "PDF 已加密", False)
    PDF_LIMIT = (422, "PDF 超过解析限制", False)
    PDF_SCANNED = (422, "PDF 为扫描件，未找到可提取的文本", False)
    PDF_EMPTY = (422, "PDF 无可提取的文本", False)
    MINERU_AUTH_FAILED = (502, "MinerU 服务拒绝了凭据或权限", False)
    MINERU_FAILED = (502, "MinerU 未能完成文档解析", False)
    MINERU_INVALID_RESULT = (502, "MinerU 未返回有效的逐页解析结果", False)
    TIMEOUT = (504, "调用已超过截止时间", True)
    ASSESSMENT_ABILITY_TIMEOUT = (504, "能力评级超时", True)
    ASSESSMENT_ABILITY_INVALID_RESULT = (502, "能力评级结果无效", False)
    ASSESSMENT_ABILITY_MODEL_ERROR = (502, "能力评级模型请求失败", False)
    ASSESSMENT_ABILITY_UNAVAILABLE = (503, "能力评级模型暂不可用", True)
    ASSESSMENT_MEDICAL_TIMEOUT = (504, "体检分析超时", True)
    ASSESSMENT_MEDICAL_INVALID_RESULT = (502, "体检分析结果无效", False)
    ASSESSMENT_MEDICAL_MODEL_ERROR = (502, "体检分析模型请求失败", False)
    ASSESSMENT_MEDICAL_UNAVAILABLE = (503, "体检分析模型暂不可用", True)
    ASSESSMENT_MEDICAL_INSUFFICIENT_EVIDENCE = (422, "体检文本缺少有效检查证据", False)

    def __init__(self, status: int, message: str, retryable: bool) -> None:
        self.status = status
        self.message = message
        self.retryable = retryable


class AppError(Exception):
    """跨层传播受控错误，响应与日志只使用固定错误目录。"""

    def __init__(self, code: ErrorCode) -> None:
        super().__init__(code.name)
        self.code = code
