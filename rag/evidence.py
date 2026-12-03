"""检索候选、待签发来源和已授权引用。"""

from dataclasses import dataclass
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from core.context import WireId

LOCATORS = ("knowledge_id", "source_version", "build_id", "chunk_id")


@dataclass(frozen=True, slots=True)
class Candidate:
    knowledge_id: str
    source_version: str
    build_id: str
    chunk_id: str

    @property
    def key(self) -> tuple[str, str]:
        return self.build_id, self.chunk_id

    @property
    def row_id(self) -> str:
        return f"{self.build_id}:{self.chunk_id}"

    @classmethod
    def from_row(cls, row: dict) -> "Candidate":
        return cls(*(row[field] for field in LOCATORS))


@dataclass(frozen=True, slots=True)
class CitationRequest:
    candidate: Candidate
    citation_id: str
    page: int
    excerpt: str


class SignedCitation(BaseModel):
    """由 Java 核实构建及切片并签发的运行内引用。"""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", hide_input_in_errors=True)

    citation_id: WireId
    knowledge_id: WireId
    title: Annotated[str, Field(min_length=1, max_length=255)]
    source_version: WireId
    build_id: WireId
    page: Annotated[int, Field(ge=1)]
    excerpt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    chunk_id: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    receipt: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$", repr=False)]
