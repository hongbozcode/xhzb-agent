"""通过 MinerU 精准解析 API 提交文件并读取带物理页位置的 Markdown 块。"""

import asyncio
import json
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

import httpx

from core.config import MinerUSettings, fixed_base_url
from core.errors import AppError, ErrorCode
from rag.pdf import MAX_CHARS
from rag.runtime import BlockingPool

MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_CONTENT_BYTES = 16 * 1024 * 1024
PENDING = {"waiting-file", "uploading", "pending", "running", "converting"}
NUMBERED_HEADING = re.compile(
    r"第\s*[零〇一二三四五六七八九十百千万两0-9]+\s*([章节])\s*"
    r"[^\s，。！？；：,.!?;:\n][^，。！？；：,.!?;:\n]{0,35}"
)
TABLE_CAPTION = re.compile(r"^表\s*[零〇一二三四五六七八九十百0-9]+")


@dataclass(frozen=True, slots=True)
class MarkdownBlock:
    text: str
    heading: bool = False


@dataclass(frozen=True, slots=True)
class MarkdownPage:
    number: int
    blocks: tuple[MarkdownBlock, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks)


class MinerUParser:
    def __init__(self, client: httpx.AsyncClient, settings: MinerUSettings, cpu: BlockingPool) -> None:
        self._client = client
        self._base_url = fixed_base_url(settings.base_url)
        self._headers = {"Authorization": f"Bearer {settings.token.get_secret_value()}"}
        self._timeout = settings.timeout_seconds
        self._poll = settings.poll_seconds
        self._cpu = cpu

    async def parse(self, pdf: bytes, page_count: int) -> list[MarkdownPage]:
        # 外层 Worker 还限制剩余预算。任一截止时间到达都会取消请求，构建走失败回报。
        try:
            async with asyncio.timeout(self._timeout):
                result_url = await self._extract(pdf)
                archive = await self._download(result_url)
                return await self._cpu.run(read_pages, archive, page_count)
        except (TimeoutError, httpx.TimeoutException):
            raise AppError(ErrorCode.TIMEOUT) from None
        except httpx.TransportError:
            raise AppError(ErrorCode.UPSTREAM_UNAVAILABLE) from None

    async def _extract(self, pdf: bytes) -> httpx.URL:
        submitted = await self._api("POST", "file-urls/batch", json={
            "files": [{"name": "source.pdf", "is_ocr": True}],
            "model_version": "pipeline",
            "language": "ch",
        })
        batch, urls = submitted.get("batch_id"), submitted.get("file_urls")
        if (not isinstance(batch, str) or not batch or not batch.isascii()
                or not all(char.isalnum() or char in "_-" for char in batch)
                or not isinstance(urls, list) or len(urls) != 1):
            raise AppError(ErrorCode.MINERU_INVALID_RESULT)
        # MinerU 的预签名地址只接收文件字节。Bearer 仅发送到配置的 API 地址。
        self._check_status(await self._client.put(_signed_url(urls[0]), content=pdf))

        while True:
            status = await self._api("GET", f"extract-results/batch/{batch}")
            results = status.get("extract_result")
            if (not isinstance(results, list) or len(results) > 1
                    or (results and not isinstance(results[0], dict))):
                raise AppError(ErrorCode.MINERU_INVALID_RESULT)
            if results:
                result = results[0]
                state = result.get("state")
                if state == "done":
                    return _signed_url(result.get("full_zip_url"))
                if state == "failed":
                    raise AppError(ErrorCode.MINERU_FAILED)
                if not isinstance(state, str) or state not in PENDING:
                    raise AppError(ErrorCode.MINERU_INVALID_RESULT)
            await asyncio.sleep(self._poll)

    async def _api(self, method: str, route: str, **kwargs) -> dict:
        response = await self._client.request(method, f"{self._base_url}/{route}", headers=self._headers, **kwargs)
        self._check_status(response, api=True)
        try:
            body = response.json()
        except (ValueError, RecursionError):
            raise AppError(ErrorCode.MINERU_INVALID_RESULT) from None
        if not isinstance(body, dict) or type(body.get("code")) is not int:
            raise AppError(ErrorCode.MINERU_INVALID_RESULT)
        if body["code"] != 0:
            raise AppError(ErrorCode.MINERU_FAILED)
        if not isinstance(body.get("data"), dict):
            raise AppError(ErrorCode.MINERU_INVALID_RESULT)
        return body["data"]

    @staticmethod
    def _check_status(response: httpx.Response, *, api: bool = False) -> None:
        if response.is_success:
            return
        if api and response.status_code in (401, 403):
            raise AppError(ErrorCode.MINERU_AUTH_FAILED)
        if response.status_code in (408, 504):
            raise AppError(ErrorCode.TIMEOUT)
        if response.status_code == 429 or response.status_code >= 500:
            raise AppError(ErrorCode.UPSTREAM_UNAVAILABLE)
        raise AppError(ErrorCode.MINERU_FAILED)

    async def _download(self, url: httpx.URL) -> bytes:
        data = bytearray()
        async with self._client.stream("GET", url) as response:
            self._check_status(response)
            async for segment in response.aiter_bytes():
                if len(data) + len(segment) > MAX_ARCHIVE_BYTES:
                    raise AppError(ErrorCode.PDF_LIMIT)
                data.extend(segment)
        return bytes(data)


def _signed_url(value: object) -> httpx.URL:
    if not isinstance(value, str):
        raise AppError(ErrorCode.MINERU_INVALID_RESULT)
    try:
        url = httpx.URL(value)
    except httpx.InvalidURL:
        raise AppError(ErrorCode.MINERU_INVALID_RESULT) from None
    if url.scheme != "https" or not url.host or url.userinfo or url.fragment:
        raise AppError(ErrorCode.MINERU_INVALID_RESULT)
    return url


def read_pages(archive: bytes, page_count: int) -> list[MarkdownPage]:
    try:
        with ZipFile(BytesIO(archive)) as result:
            matches = [item for item in result.infolist() if not item.is_dir() and (
                PurePosixPath(item.filename).name == "content_list.json" or item.filename.endswith("_content_list.json")
            )]
            if len(matches) != 1:
                raise AppError(ErrorCode.MINERU_INVALID_RESULT)
            if matches[0].file_size > MAX_CONTENT_BYTES:
                raise AppError(ErrorCode.PDF_LIMIT)
            content = json.loads(result.read(matches[0]))
    except (BadZipFile, ValueError, OverflowError, RecursionError, RuntimeError, CompressionError):
        raise AppError(ErrorCode.MINERU_INVALID_RESULT) from None
    if not isinstance(content, list):
        raise AppError(ErrorCode.MINERU_INVALID_RESULT)

    pages: dict[int, list[MarkdownBlock]] = {}
    chars = 0
    for position, item in enumerate(content):
        if not isinstance(item, dict) or not isinstance(item.get("type"), str):
            raise AppError(ErrorCode.MINERU_INVALID_RESULT)
        index = item.get("page_idx")
        if type(index) is not int or not 0 <= index < page_count:
            raise AppError(ErrorCode.MINERU_INVALID_RESULT)
        following = content[position + 1] if position + 1 < len(content) else None
        table_follows = (isinstance(following, dict) and following.get("type") == "table"
                         and following.get("page_idx") == index)
        block = _markdown_block(item, table_follows=table_follows)
        if block is not None:
            chars += len(block.text) + 2
            if chars > MAX_CHARS:
                raise AppError(ErrorCode.PDF_LIMIT)
            # MinerU Content List 的 page_idx 从 0 开始，来源预览按 PDF 页树从 1 开始。
            pages.setdefault(index + 1, []).append(block)
    if not pages:
        raise AppError(ErrorCode.PDF_EMPTY)
    return [MarkdownPage(number, tuple(pages[number])) for number in sorted(pages)]


def _text_parts(*values: object) -> list[str]:
    parts = []
    for value in values:
        for part in value if isinstance(value, list) else [value]:
            if isinstance(part, str):
                text = part.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").strip()
                if text:
                    parts.append(text)
    return parts


def _markdown_block(item: dict, *, table_follows: bool) -> MarkdownBlock | None:
    kind = item["type"]
    if kind in {"header", "footer", "page_number"}:
        return None
    text = "\n\n".join(_text_parts(item.get("text")))
    if kind == "text" and text:
        if table_follows and TABLE_CAPTION.match(text):
            return MarkdownBlock(text)
        level = item.get("text_level")
        if type(level) is not int or level <= 0:
            # MinerU 偶尔把单独成块的中文章、节标题标成普通文字。
            numbered = NUMBERED_HEADING.fullmatch(text) if "\n" not in text else None
            if numbered:
                level = 2 if numbered[1] == "章" else 3
        if type(level) is int and level > 0:
            return MarkdownBlock(f"{'#' * min(level, 6)} {' '.join(text.split())}", heading=True)
    if kind in {"table", "image", "chart", "code"}:
        body = item.get(f"{kind}_body") if kind in {"table", "code"} else item.get("content")
        # Markdown 支持内嵌 HTML 表格，保留 MinerU 的单元格内容及合并结构。
        text = "\n\n".join(_text_parts(item.get(f"{kind}_caption"), body, item.get(f"{kind}_footnote")))
    elif kind in {"list", "index"}:
        text = "\n".join(_text_parts(item.get("list_items"), item.get("text")))
    return MarkdownBlock(text) if text else None
