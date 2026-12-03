"""双路索引共用集合、定位键和一致性设置。"""

import hashlib
import json
import math
from dataclasses import dataclass

from core.config import RagSettings
from rag.embedding import DIMENSION

LOCATORS = ["knowledge_id", "source_version", "build_id", "chunk_id"]
TEXT_FIELDS = ["row_id", *LOCATORS, "parent_id", "page", "start", "end", "text"]
TIMEOUT = 10.0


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

    def wire(self) -> dict[str, str]:
        return dict(zip(("knowledgeId", "sourceVersion", "buildId", "chunkId"),
                        (self.knowledge_id, self.source_version, self.build_id, self.chunk_id), strict=True))


class MilvusChunks:
    def __init__(self, settings: RagSettings) -> None:
        from pymilvus import MilvusClient

        identity = f"{settings.pipeline_version}:{settings.model_revision}:1024:512:cosine:ip"
        suffix = hashlib.sha256(identity.encode()).hexdigest()[:24]
        self._collection = f"{settings.collection_prefix}_{suffix}"
        self._client = MilvusClient(uri=str(settings.milvus_uri), token=(
            settings.milvus_token.get_secret_value() if settings.milvus_token else ""
        ), timeout=TIMEOUT)
        try:
            self._open()
        except Exception:
            self.close()
            raise

    def _open(self) -> None:
        from pymilvus import DataType
        from pymilvus.exceptions import MilvusException

        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("row_id", DataType.VARCHAR, max_length=128, is_primary=True)
        for field, length in (("knowledge_id", 24), ("source_version", 24), ("build_id", 36),
                              ("chunk_id", 64), ("parent_id", 64), ("text", 4096)):
            schema.add_field(field, DataType.VARCHAR, max_length=length)
        for field in ("page", "start", "end"):
            schema.add_field(field, DataType.INT64)
        schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DIMENSION)
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        if not self._client.has_collection(self._collection, timeout=TIMEOUT):
            indexes = self._client.prepare_index_params()
            indexes.add_index(field_name="dense", index_type="HNSW", metric_type="COSINE",
                              index_name="dense")
            indexes.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="IP",
                              index_name="sparse")
            try:
                self._client.create_collection(self._collection, schema=schema, index_params=indexes,
                                               consistency_level="Strong", timeout=30)
            except MilvusException:
                # 两个进程可能同时初始化同一个版本，随后仍核对实际 schema 和索引。
                if not self._client.has_collection(self._collection, timeout=TIMEOUT):
                    raise
        actual = self._client.describe_collection(self._collection, timeout=TIMEOUT)
        fields = {field["name"]: field for field in actual["fields"]}
        for expected in schema.fields:
            field = fields.get(expected.name, {})
            if (field.get("type") != expected.dtype
                    or bool(field.get("is_primary", False)) != expected.is_primary
                    or any(int(field.get("params", {}).get(key, -1)) != int(value)
                           for key, value in expected.params.items())):
                raise ValueError("Milvus 知识集合的字段与版本不符")
        for name, metric, index_type in (("dense", "COSINE", "HNSW"), ("sparse", "IP", "SPARSE_INVERTED_INDEX")):
            index = self._client.describe_index(self._collection, name, timeout=TIMEOUT)
            if (index.get("field_name"), index.get("metric_type"), index.get("index_type")) != (
                name, metric, index_type
            ):
                raise ValueError("Milvus 向量索引与版本不符")
        self._client.load_collection(self._collection, timeout=30)

    def upsert(self, rows: list[dict]) -> None:
        ack = self._client.upsert(self._collection, rows, timeout=TIMEOUT)
        if ack.get("upsert_count") != len(rows):
            raise ValueError("Milvus 双路写入回执条数不符")

    def _query(self, expression: str, fields: list[str]) -> list[dict]:
        return self._client.query(self._collection, filter=expression, output_fields=fields,
                                  consistency_level="Strong", timeout=TIMEOUT)

    @staticmethod
    def _build(build_id: str) -> str:
        return f"build_id == {json.dumps(build_id)}"

    def verify_batch(self, rows: list[dict]) -> list[str]:
        wanted = {row["row_id"]: row for row in rows}
        actual = self._query(f"row_id in {json.dumps(list(wanted))}", [*TEXT_FIELDS, "dense", "sparse"])
        if len(actual) != len(wanted):
            raise ValueError("Milvus 构建切片不全")
        digests = []
        for row in actual:
            expected = wanted.pop(row["row_id"])
            dense = row["dense"]
            sparse = {int(key): float(value) for key, value in row["sparse"].items()}
            if (any(row.get(field) != expected[field] for field in TEXT_FIELDS)
                    or len(dense) != DIMENSION
                    or any(not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8)
                           for a, b in zip(dense, expected["dense"], strict=True))
                    or sparse.keys() != expected["sparse"].keys()
                    or any(not math.isclose(value, expected["sparse"][key], rel_tol=1e-6, abs_tol=1e-8)
                           for key, value in sparse.items())):
                raise ValueError("Milvus 构建双路读回校验失败")
            digests.append(hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                                     separators=(",", ":")).encode()).hexdigest())
        return digests

    def verify_build(self, build_id: str, total: int, probe: dict) -> None:
        counts = self._query(self._build(build_id), ["count(*)"])
        if not counts or counts[0].get("count(*)") != total:
            raise ValueError("Milvus 构建总数与清单不符")
        if any(not self.search(lane, probe[lane], 1, build_id) for lane in ("dense", "sparse")):
            raise ValueError("Milvus 构建尚未在两路检索中可见")

    def search(self, lane: str, vector, limit: int, build_id: str | None = None) -> list[Candidate]:
        result = self._client.search(
            self._collection, data=[vector], anns_field=lane,
            filter=self._build(build_id) if build_id else "", limit=limit,
            output_fields=LOCATORS, search_params={"metric_type": {"dense": "COSINE", "sparse": "IP"}[lane]},
            consistency_level="Strong", timeout=TIMEOUT,
        )
        return [Candidate.from_row(hit["entity"]) for hit in result[0]]

    def get(self, candidates: list[Candidate]) -> list[dict]:
        if not candidates:
            return []
        ids = json.dumps([candidate.row_id for candidate in candidates])
        return self._query(f"row_id in {ids}", TEXT_FIELDS)

    def parents(self, representatives: list[dict]) -> list[dict]:
        expressions = []
        for row in representatives:
            locators = " and ".join(f"{field} == {json.dumps(row[field])}"
                                    for field in ("build_id", "knowledge_id", "source_version", "parent_id"))
            expressions.append(f'(page == {int(row["page"])} and {locators})')
        return self._query(" or ".join(expressions), TEXT_FIELDS)

    def delete(self, build_id: str) -> None:
        self._client.delete(self._collection, filter=self._build(build_id), timeout=TIMEOUT)

    def close(self) -> None:
        self._client.close()
