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

API 默认监听 `127.0.0.1:8000` 并在 Python 源码修改后热重载。使用 `XHZB_API_RELOAD=false` 关闭热重载。启用客服模型后提供内部 SSE，启用评估模型后提供双阶段健康评估。

## 配置

可复制 [.env.example](.env.example) 为 `.env`。进程环境变量优先于项目根目录下的 `.env`。根地址使用固定配置，真实凭据由部署环境注入。

| 进程 | 配置 |
| --- | --- |
| API | `XHZB_API_HOST` 和 `XHZB_API_PORT` 控制监听地址。`XHZB_API_CHAT_TOKEN` 与 `XHZB_API_ASSESSMENT_TOKEN` 分别认证两个独立入口，使用两个不同的高熵 Bearer 值。 |
| 客服模型 | 设置 `XHZB_API_CHAT_MODEL__ENABLED=true` 并填写同组的 `BASE_URL`、`NAME`、`API_KEY` 和可选 `TIMEOUT_SECONDS`。 |
| 意图识别 | 启用客服时必须独立配置 `XHZB_API_JEV_MODEL__`。`BASE_URL` 填完整 System One 端点（例如 `https://jevmodel.org/v1/systemone`），`NAME=jev` 对应 `jev-latest`。Jev 选择意图，护理目录分支再用客服生成模型提取查询条件。 |
| 闲聊模型 | 设置 `XHZB_API_CHITCHAT_MODEL__ENABLED=true` 并填写同组模型地址、名称和凭据可使用本地小模型。默认使用客服生成模型，连续前三轮生成回复，后续使用固定引导。 |
| 护理目录 | `XHZB_API_JAVA_BASE_URL` 指向 Java。令牌头 `XHZB_API_JAVA_USER_TOKEN_HEADER` 与 Java 的用户认证头一致，默认 `Authorization`。 |
| 查询改写 | 启用客服知识检索时须配置 `XHZB_API_CHAT_RAG__REWRITE_MODEL__`，使用支持 Chat Completions JSON 模式的小模型。 |
| 评估模型 | 设置 `XHZB_API_ASSESSMENT_MODEL__ENABLED=true` 并填写同组字段。上游须支持 Chat Completions 的 JSON 模式，返回结果会经过本地 DTO 校验。 |
| Worker | 启用 `XHZB_WORKER_ENABLED` 和 `XHZB_WORKER_RAG__ENABLED`，填写 Java 地址、Worker 专用凭据、MinerU 令牌、模型和 Milvus 连接配置。 |

## 知识库构建与客服检索

1. 在 Java 部署数据库按顺序实施私有文件、聊天和 `20261203_ai_knowledge.sql` 增量迁移。配置独立的 AI 私有 OSS Bucket。迁移登记旧知识原文版本并保留备注，旧 OSS 对象的归属盘点与匿名访问撤销按 Java 仓库的私有文件迁移说明实施。
2. 使用 `uv sync --locked --extra rag` 安装知识依赖。API 与 Worker 使用同一个本地 `BAAI/bge-m3` 快照、revision、集合前缀和 Milvus 地址。`bge-m3-hybrid-v2` 与 `bge-m3-hybrid-v1` 共用兼容集合，按 `buildId` 隔离。默认 Worker 同时领取旧版积压构建及清理任务。新构建通过双路校验并由 Java 发布后，才会替换旧活动构建。
3. Java 和 Worker 共享 `XHZB_WORKER_JAVA_TOKEN`。Java 和 API 另用 `XHZB_API_RETRIEVAL_TOKEN`。Java 的 `xhzb.ai.knowledge.pipeline` 与 Worker 的 `XHZB_WORKER_RAG__PIPELINE_VERSION` 默认均为 `bge-m3-hybrid-v2`。升级时同步修改环境中已有的旧值，API 的 `XHZB_API_RAG__PIPELINE_VERSION` 也可同步为新值。替换模型快照或切片规则时需按流水线版本规划重建。自定义版本使用独立 Milvus 集合，旧集合的任务由对应版本的 Worker 处理。
4. 使用 `uv run --locked --extra rag python -m workers` 启动独立 Worker。客服进程也使用 `--extra rag`，启用 `XHZB_API_RAG__ENABLED` 后提供引用。重排默认关闭。设为 `XHZB_API_RAG_RERANKER_ENABLED=true` 时，再用 `XHZB_API_RAG__RERANKER_PATH` 指定本地模型快照目录。运行 `uv run --locked --extra rag python -m unittest discover -s tests` 验证基础契约与回归。

Worker 使用 `XHZB_WORKER_MINERU__TOKEN` 把 PDF 上传到 MinerU 精准解析 API 并启用 OCR。上传、轮询和结果下载共同计入解析超时和任务剩余预算。使用 `XHZB_WORKER_MINERU__BASE_URL`、`TIMEOUT_SECONDS`、`POLL_SECONDS` 配置同组参数。切片参数使用 `XHZB_WORKER_CHUNKING__` 前缀，默认父块上限 1500、子块目标 500、正文重叠 80 个字符。线上验收使用公开或合成的跨页中文 PDF 与扫描 PDF，核对客服引用打开的物理页。

知识管理仍使用 `/nursing/knowledgeBase`。上传得到 `uploadId`，保存只创建知识文件版本。手动解析使用 `POST /{id}/parse` 及唯一 `requestId`，以 `GET /{id}/parse-status` 查回任务。旧对象仍可在授权后通过 Java 预览，开始解析前需要重新上传至私有存储并保存。已被替换的发布原文默认保留 90 天，Java 的 `xhzb.ai.knowledge.retention-days` 可调整期限。

`/health/live` 检查 HTTP 进程。至少有一个已启用的模型客户端完成本地初始化后，`/health/ready` 返回 200 并列出已装配的客户端与业务入口状态。模型全部禁用时返回 503。就绪探针只检查本地装配状态，上游凭据和真实请求由独立冒烟命令验证。

配置两个真实模型与对应机器凭据后，运行以下命令。它只发送合成提示，分别做一次流式和结构化调用，结果只输出状态或受控错误码。

```powershell
uv run --locked python -m models.smoke
```

## 客服联调

Java 客服入口、会话持久化与 SSE 代理由 [Java `xhzb-agent` 模块](../xhzb-service/xhzb-agent/src/main/java/com/xhzb/agent) 提供，随 `xhzb-admin` 启动。

1. 在目标 MySQL 执行 [客服增量迁移](../xhzb-service/sql/20261130_ai_chat.sql)。迁移把 `nursing:chat:use` 赋给已拥有智询页面的角色，现有登录会话需刷新权限。随后执行 [客服工作流状态迁移](../xhzb-service/sql/20261203_ai_chat_workflow.sql)，为已完成消息增加内部工作流状态字段。
2. 在 Python `.env` 中启用客服生成模型与独立的 `jev` 意图识别模型，按需设置本地闲聊、护理目录和知识检索配置。Java 进程的 `XHZB_API_CHAT_TOKEN` 使用相同的客服机器凭据。Java 默认访问 `http://127.0.0.1:8000`，通过 `XHZB_AI_CHAT_BASE_URL` 和 `XHZB_AI_CHAT_TIMEOUT_SECONDS` 调整地址和总超时。
3. 启动 Python、Java 和 Vue，以已授权账号进入智询。浏览器发送新对话时由 Java 分配会话 ID，断开后页面以历史接口状态为准。

客服主图位于 `scenarios/customer_service/main_graph.py`。知识库、护理目录和闲聊子图位于同包的 `workflows/`。跨轮候选及连续闲聊次数由 Java 随最终回复提交，护理目录追问按当前账号权限重新查询。联调使用同一组 [v1 契约与合成样例](contracts/v1/README.md)。
