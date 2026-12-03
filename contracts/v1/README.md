# Java 与 Python 的 v1 共同契约

Java 和 Python 的契约测试共用本目录的 [聊天](chat.json)、[评估](assessment.json) 和 [Worker](worker.json) 合成样例。

## 标识、凭据与截止时间

- JSON 使用 camelCase。请求体中的 `schemaVersion` 为整数 `1`。跨服务 ID 使用 1 至 128 位 ASCII 字符串，首字符为字母或数字，后续允许字母、数字、下划线与连字符。即使数据库或序号是数字也按字符串发送。样例包含超出 JavaScript 安全整数范围的业务 ID。
- `requestId` 是调用方提供的幂等键。`runId` 标识推理运行，`jobId` 标识持久任务，`attemptId` 标识任务的一次领取。`X-Trace-Id` 仅关联日志，对应 JSON 的 `traceId`。未经鉴别的请求使用 Python 生成的跟踪号。
- 内部请求带 `X-Deadline-At`，使用含时区的 ISO 8601 绝对时间。各跳复用同一个业务截止时间，在自己的超时上限与剩余预算中取较小值。过期的推理请求返回 `504 TIMEOUT`。Worker 的控制调用带对应调用截止时间，获得租约后的执行预算另受 Java 返回的 `leaseExpiresAt` 约束。
- Java 调用 Python 时发送 `Authorization: Bearer <入口机器凭据>`、`X-Trace-Id`、`X-Deadline-At` 和 `X-Actor-User-Id`。两个 Python 入口使用不同的机器凭据。授权通过后，Python 才采用 Java 传来的用户 ID 与跟踪号。
- 客服入口可接收 `X-User-Token`，值为当前用户的原始令牌。知识授权时只向配置的 Java 地址转为用户 Bearer 凭据，同时携带独立的 `X-Retrieval-Token`。评估入口拒绝此头。模型只接收场景显式构造的消息，模型自己的 API key 仅用于配置的模型上游。
- Worker 使用另外的机器凭据，访问以下 Java 内部任务路由。Java 保留用户请求、任务领取、尝试归属和资源权限的最终判定权。

## JSON 与错误

内部 JSON 成功信封为 `{ok:true,data,traceId}`，失败信封为 `{ok:false,error:{code,message,retryable},traceId}`。以下状态适用于内部 HTTP 接口，Java 面向业务页面的普通响应继续沿用现有格式。

| HTTP | 错误码示例 | 行为 |
| --- | --- | --- |
| 400 | `INVALID_ARGUMENT` | 缺字段、未知字段、错误类型或无效请求元数据 |
| 401 / 403 | `UNAUTHENTICATED` / `FORBIDDEN` | 凭据缺失或无效 / 已知凭据无权访问目标入口 |
| 404 / 409 | `NOT_FOUND` / `CONFLICT` | 资源不存在 / 当前资源状态或租约冲突 |
| 429 | `RATE_LIMITED` | 上游限流，可按调用方预算决定是否重新发起 |
| 500 | `INTERNAL` | 受控服务错误 |
| 502 | `UPSTREAM_AUTH_FAILED`、`UPSTREAM_REQUEST_REJECTED`、`UPSTREAM_INVALID_RESULT`、`UPSTREAM_INTERRUPTED` | 上游拒绝凭据或请求、输出无效或生成中断 |
| 503 | `UPSTREAM_UNAVAILABLE`、`CAPABILITY_UNAVAILABLE` | 上游不可用、当前能力未上线 |
| 504 | `TIMEOUT` | 已耗尽总截止时间或阶段超时 |

上游正文、凭据、提示词和原始评估内容一律排除在错误与日志之外。`retryable` 表示错误能否重试，提交结果未知时先按 `requestId` 或 `attemptId` 查询。模型适配器关闭 SDK 自动重试。

## 聊天 SSE

`POST /v1/chat/runs` 接收样例的 `request`，流建立前用 HTTP 错误信封回复。SSE 帧的 `id` 对应 `eventId`，`event` 对应 `type`，`data` 是完整的 UTF-8 JSON 事件。心跳使用 SSE 注释。消费者校验版本、事件类型及当前 `runId`。历史仅含 `user` 与 `assistant`，按时间顺序提交已完成且复核授权的消息。

- Java 持久化会话与运行后面向浏览器发 `accepted`，带 `chatId`、`requestId` 及外层 `runId`。
- Python 生成 `text_delta`、`tool_started`、`tool_finished`、`citation`。工具事件仅携带名称、调用 ID、状态和失败码。引用的 `page` 为从 1 开始的 PDF 物理页。
- 流建立后，Python 遇受控失败先发 `error`，再发 `done`。每条完整的 Python 流有且只有一个终止 `done`。终止前断流由 Java 按运行中断处理。
- Java 在确认持久化状态后向浏览器发自己的 `done`，用独立事件 ID。状态为 `completed`、`failed` 或 `cancelled`。浏览器断开后以 Java 历史接口的状态为准。

Java 按操作者和 `requestId` 去重。同键同参返回 `409 REQUEST_ALREADY_ACCEPTED` 及既有 `chatId`、`runId`，同键异参返回 `409 IDEMPOTENCY_CONFLICT`。Python 只接收 Java 已受理的运行，持久化与结果恢复由 Java 管理。

Java 在请求中可带同一会话最近成功答复的 `previousState`。Python 在成功的内部 `done.data.workflowState` 回传本轮工作流、连续闲聊次数及护理目录候选定位信息。两处状态字段为可选，兼容旧消息和无状态终止帧。浏览器的终止事件保持既有格式。目录工具使用用户令牌及 `X-Run-Id`、`X-Trace-Id` 调用 `GET /ai/chat/catalog/{projects|levels|plans}/list` 和对应的 `/{id}`。列表支持 `name` 或 `planName`、`pageNum`、`pageSize`。

### 浏览器的 Java 接口

| 路由 | 契约 |
| --- | --- |
| `POST /ai/chat` | JSON `{requestId,chatId?,prompt}`。成功通过 `accepted` 返回服务端会话和运行 ID。流前业务失败使用 `AjaxResult`，幂等重放的 `errorCode` 为 `REQUEST_ALREADY_ACCEPTED`，`data` 带原 `chatId` 和 `runId`。 |
| `GET /ai/history?pageNum=1&pageSize=20` | 标准分页结果 `rows` 和 `total`。每个会话包含 `chatId`、`title`、`updatedAt` 和 `runStatus`。 |
| `GET /ai/history/{chatId}?runId=…` | `AjaxResult.data` 包含会话、消息及运行状态。省略 `runId` 时返回最近一次运行。 |
| `DELETE /ai/history/{chatId}` | 隐藏会话并作废活动运行。服务端拒绝迟到结果。 |

启用知识检索时，Python 在文本前发出本轮实际证据的引用。Java 验证内部引用中的 `chunkId` 和 `receipt`，浏览器只接收引用 ID、知识 ID、标题、源版本、构建 ID、物理页和摘录。Java 保存失败时发送 `PERSISTENCE_FAILED` 并结束流，浏览器按历史查回。

### 知识授权接口

以下路由使用 Java 用户令牌、检索专用机器凭据及本轮 `runId`。

| 路由 | 请求与响应 |
| --- | --- |
| `POST /internal/ai/knowledge/retrieval/authorize` | 提交 `{runId,candidates}`。每个候选含 `knowledgeId`、`sourceVersion`、`buildId`、`chunkId`。响应 `data` 返回允许回查正文的原始候选。 |
| `POST /internal/ai/knowledge/retrieval/attest` | 提交 `{runId,evidence}`。每条证据含 `candidate`、`citationId`、`page`、`excerpt`。Java 重查活动构建并签发 Python SSE 引用回执。 |
| `GET /nursing/knowledgeBase/{id}/source?sourceVersion=2&page=1` | 对当前用户重新鉴权后返回完整 PDF。`page` 校验物理页范围，客户端可以用 `#page=1` 定位。 |

## 评估 JSON

`POST /v1/assessments/health` 接收四项能力等级、近 30 天风险计数、疾病及画钟测试结果和脱敏体检文本。模型消息仅使用场景所需的评估字段。成功信封携带两阶段结果、`runId`、`assessmentId`、`inputRevision`。Java 校验同一个运行和输入版本后才保存两阶段完整结果，再按现有规则计算入住建议和护理等级。

Java 按操作者和提交内容处理幂等，提交超时可用 `GET /nursing/healthAssessment/runs/{requestId}` 查回原运行。失败后以新请求键重试。

## Java Worker 内部路由

以下路由统一挂在 `/internal/ai/knowledge/jobs` 下。

| 路由 | 请求 | 成功响应 |
| --- | --- | --- |
| `POST /claim` | `claimRequest` | 200 和 `claimBuild`、`claimCleanup` 或 `claimEmpty` |
| `POST /{jobId}/heartbeat` | `heartbeatRequest` | 200 和更新后的 `heartbeatResult` |
| `GET /{jobId}/source` | 查询参数 `attemptId` | 200 `application/pdf`。Worker 依领取响应核对长度与 SHA-256 |
| `POST /{jobId}/finish` | `finishBuilt`、`finishCleaned` 或 `finishFailed` | 200 和 `finishResponse` |
| `GET /{jobId}` | 查询参数 `attemptId` | 200 和 `statusResponse`，含指定尝试及当前任务的状态 |

Java 原子领取并分配新的尝试和租约。Worker 声明可执行的 `pipelineVersion`，领取回执中的 `deadlineAt` 是该尝试不可续期的总截止时间。续期、取源或首次结果提交要求当前有效的尝试，各写入必须检查任务与尝试关系。构建成功回执带对应的清单，Java 核对当前版本与任务状态后发布。清理任务只处理领取回执指明的 `buildId`。同一次结果提交重放由 Java 按已记录结果应答。回执丢失时 Worker 先查询该尝试，确认 Java 状态后再决定下一步。
