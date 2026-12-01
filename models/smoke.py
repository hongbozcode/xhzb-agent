"""用合成输入检查两个已配置模型，不输出上游正文或凭据。"""

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict

from bootstrap import api_resources, configure_logging, load_settings
from core.config import ApiSettings
from core.context import Scope
from core.errors import AppError, ErrorCode


class ProbeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    status: Literal["ok"]


async def smoke() -> bool:
    settings = load_settings(ApiSettings)
    all_passed = True
    async with api_resources(settings) as models:
        for scope in Scope:
            try:
                if scope not in models:
                    raise AppError(ErrorCode.CAPABILITY_UNAVAILABLE)
                model = models[scope]
                deadline = datetime.now(timezone.utc) + timedelta(seconds=model.timeout_seconds)
                if scope == Scope.CHAT:
                    async with model.stream_text(
                        [{"role": "user", "content": "连通性检查。仅回复：OK"}], deadline_at=deadline
                    ) as deltas:
                        answer = "".join([delta async for delta in deltas])
                    if answer.strip() != "OK":
                        raise AppError(ErrorCode.UPSTREAM_INVALID_RESULT)
                else:
                    await model.complete_structured(
                        [{"role": "user", "content": '连通性检查。仅返回 JSON：{"status":"ok"}'}],
                        ProbeResult,
                        deadline_at=deadline,
                    )
            except AppError as error:
                print(f"{scope}: {error.code.name}")
                all_passed = False
            else:
                print(f"{scope}: ok")
    return all_passed


def main() -> None:
    configure_logging()
    try:
        if not asyncio.run(smoke()):
            raise SystemExit(1)
    except AppError as error:
        raise SystemExit(error.code.name) from None


if __name__ == "__main__":
    main()
