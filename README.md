# xhzb-agent

星海智伴内部 AI 服务。FastAPI 承载客服与健康评估的独立入口。知识任务 Worker 以独立进程启动。

## 本地启动

在项目根目录使用 Python 3.11 和 uv。应用模块直接放在根目录，`uv sync` 只安装依赖。

```powershell
uv sync --locked
uv run --locked python main.py
```

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health/live
uv run --locked python -m workers
uv run --locked python -m unittest discover -s tests -v
```

API 默认监听 `127.0.0.1:8000` 并在 Python 源码修改后热重载。使用 `XHZB_API_RELOAD=false` 关闭热重载。启用客服模型后提供内部 SSE，启用评估模型后提供双阶段健康评估。Worker 仍处于配置校验阶段。

## 配置

可复制 [.env.example](.env.example) 为 `.env`。进程环境变量优先于项目根目录下的 `.env`。根地址使用固定配置，真实凭据由部署环境注入。

| 进程 | 配置 |
| --- | --- |
| API | `XHZB_API_HOST` 和 `XHZB_API_PORT` 控制监听地址。`XHZB_API_CHAT_TOKEN` 与 `XHZB_API_ASSESSMENT_TOKEN` 分别认证两个独立入口，使用两个不同的高熵 Bearer 值。 |
| 客服模型 | 设置 `XHZB_API_CHAT_MODEL__ENABLED=true` 并填写同组的 `BASE_URL`、`NAME`、`API_KEY` 和可选 `TIMEOUT_SECONDS`。 |
| 评估模型 | 设置 `XHZB_API_ASSESSMENT_MODEL__ENABLED=true` 并填写同组字段。上游须支持 Chat Completions 的 JSON 模式，返回结果会经过本地 DTO 校验。 |
| Worker | 设置 `XHZB_WORKER_ENABLED=true` 时必须填写 `XHZB_WORKER_JAVA_BASE_URL` 和 `XHZB_WORKER_JAVA_TOKEN`。 |

`/health/live` 检查 HTTP 进程。至少有一个已启用的模型客户端完成本地初始化后，`/health/ready` 返回 200 并列出已装配的客户端与业务入口状态。模型全部禁用时返回 503。就绪探针只检查本地装配状态，上游凭据和真实请求由独立冒烟命令验证。

配置两个真实模型与对应机器凭据后，运行以下命令。它只发送合成提示，分别做一次流式和结构化调用，结果只输出状态或受控错误码。

```powershell
uv run --locked python -m models.smoke
```

## 客服联调

Java 客服入口、会话持久化与 SSE 代理由 [Java `xhzb-agent` 模块](../xhzb-service/xhzb-agent/src/main/java/com/xhzb/agent) 提供，随 `xhzb-admin` 启动。

1. 在目标 MySQL 执行 [客服增量迁移](../xhzb-service/sql/20261130_ai_chat.sql)。迁移把 `nursing:chat:use` 赋给已拥有智询页面的角色，现有登录会话需刷新权限。
2. 在 Python `.env` 中启用客服模型。Java 进程的 `XHZB_API_CHAT_TOKEN` 使用相同的客服机器凭据。Java 默认访问 `http://127.0.0.1:8000`，通过 `XHZB_AI_CHAT_BASE_URL` 和 `XHZB_AI_CHAT_TIMEOUT_SECONDS` 调整地址和总超时。
3. 启动 Python、Java 和 Vue，以已授权账号进入智询。浏览器发送新对话时由 Java 分配会话 ID，断开后页面以历史接口状态为准。

联调使用同一组 [v1 契约与合成样例](contracts/v1/README.md)。
