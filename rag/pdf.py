"""提取物理页并在同页内切出可重组的父子块。"""

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO

from core.config import MAX_PARENT_CHARS
from core.errors import AppError, ErrorCode

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 100
MAX_CHARS = 500_000
CHILD_CHARS = 450
OVERLAP = 90


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    parent_id: str
    page: int
    start: int
    end: int
    text: str
    section_path: tuple[str, ...] = ()

    @property
    def index_text(self) -> str:
        if not self.section_path:
            return self.text
        return "\n".join((*self.section_path, "", self.text))


def stable_id(*parts: str | int) -> str:
    return hashlib.sha256("\0".join(map(str, parts)).encode()).hexdigest()


@contextmanager
def _read_pdf(data: bytes):
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    if len(data) > MAX_BYTES:
        raise AppError(ErrorCode.PDF_LIMIT)
    if not data.startswith(b"%PDF-"):
        raise AppError(ErrorCode.PDF_INVALID)
    try:
        pdf = PdfReader(BytesIO(data))
        if pdf.is_encrypted:
            raise AppError(ErrorCode.PDF_ENCRYPTED)
        if len(pdf.pages) > MAX_PAGES:
            raise AppError(ErrorCode.PDF_LIMIT)
        yield pdf
    except (PdfReadError, ValueError, OverflowError, RecursionError, KeyError, TypeError):
        raise AppError(ErrorCode.PDF_INVALID) from None


def validate_pdf(data: bytes) -> int:
    """校验提交前的 PDF，允许没有文字层的扫描页进入 OCR。"""
    with _read_pdf(data) as pdf:
        count = len(pdf.pages)
        if not count:
            raise AppError(ErrorCode.PDF_EMPTY)
        return count


def split_pdf(data: bytes, knowledge_id: str, version: str, pipeline: str) -> list[Chunk]:
    """旧队列任务继续使用登记时的切片规则。"""
    with _read_pdf(data) as pdf:
        return _pages(pdf, (knowledge_id, version, pipeline))


def _pages(pdf, key: tuple[str, str, str]) -> list[Chunk]:
    chunks: list[Chunk] = []
    character_count = 0
    has_images = False
    # 页码直接取 PDF 页树顺序。偏移基于该页规范化文本的 Unicode 字符。
    for page_number, page in enumerate(pdf.pages, 1):
        contents = page.get_contents()
        if contents is not None and len(contents.get_data()) > 8 * MAX_BYTES:
            raise AppError(ErrorCode.PDF_LIMIT)
        text = (page.extract_text() or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
        character_count += len(text)
        if character_count > MAX_CHARS:
            raise AppError(ErrorCode.PDF_LIMIT)
        if not text.strip():
            has_images = has_images or _contains_image(page.get("/Resources"), set()) or (
                contents is not None and any(operator == b"INLINE IMAGE" for _, operator in contents.operations)
            )
            continue
        for parent_start in range(0, len(text), MAX_PARENT_CHARS):
            parent_end = min(parent_start + MAX_PARENT_CHARS, len(text))
            parent_id = stable_id(*key, page_number, parent_start, parent_end)
            for start in range(parent_start, parent_end, CHILD_CHARS - OVERLAP):
                end = min(start + CHILD_CHARS, parent_end)
                value = text[start:end]
                if value.strip():
                    chunks.append(Chunk(stable_id(parent_id, start, end, value), parent_id,
                                        page_number, start, end, value))
                if end == parent_end:
                    break
    if not chunks:
        raise AppError(ErrorCode.PDF_SCANNED if has_images else ErrorCode.PDF_EMPTY)
    return chunks


def _contains_image(resources, visited: set[int], depth: int = 0) -> bool:
    """检查图像资源声明，不解码图片，也不加载 OCR 依赖。"""
    if resources is None or depth >= 16:
        return False
    resources = resources.get_object()
    if id(resources) in visited:
        return False
    visited.add(id(resources))
    xobjects = resources.get("/XObject")
    if xobjects is None:
        return False
    for reference in xobjects.get_object().values():
        obj = reference.get_object()
        if obj.get("/Subtype") == "/Image" or _contains_image(obj.get("/Resources"), visited, depth + 1):
            return True
    return False
