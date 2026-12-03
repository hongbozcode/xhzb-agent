"""按物理页和 Markdown 章节切片，子块保留可用于重组的正文偏移。"""

from collections.abc import Iterator

from core.config import MarkdownChunkSettings
from core.errors import AppError, ErrorCode
from rag.mineru import MarkdownPage
from rag.pdf import Chunk, stable_id

HEADERS = [("#" * level, f"h{level}") for level in range(1, 7)]
SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", "、", ". ", ";", ",", " ", ""]


class MarkdownChunker:
    def __init__(self, settings: MarkdownChunkSettings) -> None:
        from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

        self._headers = MarkdownHeaderTextSplitter(HEADERS, strip_headers=False)
        options = dict(separators=SEPARATORS, keep_separator="end", chunk_overlap=0, strip_whitespace=False)
        self._parents = RecursiveCharacterTextSplitter(chunk_size=settings.parent_chars, **options)
        self._children = RecursiveCharacterTextSplitter(chunk_size=settings.child_chars - settings.child_overlap,
                                                        **options)
        self._child_chars = settings.child_chars
        self._overlap = settings.child_overlap

    def split(self, pages: list[MarkdownPage], knowledge_id: str, version: str, pipeline: str) -> list[Chunk]:
        key = (knowledge_id, version, pipeline)
        chunks: list[Chunk] = []
        headings: dict[str, str] = {}
        for page in pages:
            text = page.text
            start = offset = 0
            for block in page.blocks:
                if block.heading:
                    chunks.extend(self._section(key, page.number, text[start:offset].rstrip(), start, headings))
                    chain = [f"{marker} {headings[name]}" for marker, name in HEADERS if name in headings]
                    headings = self._headers.split_text("\n".join((*chain, block.text)))[-1].metadata
                    start = offset + len(block.text) + 2
                offset += len(block.text) + 2
            if all(block.heading for block in page.blocks):
                start = 0
            chunks.extend(self._section(key, page.number, text[start:], start, headings))
        if not chunks:
            raise AppError(ErrorCode.PDF_EMPTY)
        return chunks

    def _section(self, key: tuple[str, str, str], page: int, body: str, offset: int,
                 headings: dict[str, str]) -> Iterator[Chunk]:
        if not body:
            return
        section = tuple(headings[name] for _, name in HEADERS if name in headings)
        parent_start = offset
        for parent in self._parents.split_text(body):
            parent_end = parent_start + len(parent)
            parent_id = stable_id(*key, page, parent_start, parent_end)
            for start, end in self._child_spans(parent):
                raw = parent[start:end]
                if raw.strip():
                    # 偏移基于该页的 Markdown 原文，章节路径单独用于向量化。
                    absolute_start, absolute_end = parent_start + start, parent_start + end
                    yield Chunk(stable_id(parent_id, absolute_start, absolute_end, *section, raw), parent_id,
                                page, absolute_start, absolute_end, raw, section)
            parent_start = parent_end

    def _child_spans(self, text: str) -> Iterator[tuple[int, int]]:
        if len(text) <= self._child_chars:
            yield 0, len(text)
            return
        # 递归切分保留全部分隔符，先得到无重叠的连续正文，再从原文扩展重叠区。
        # 连续游标能在重复段落里准确定位，避免按子块文本全文查找。
        cursor = 0
        for part in self._children.split_text(text):
            end = cursor + len(part)
            yield max(0, cursor - self._overlap), end
            cursor = end
