"""本地模型产生同一 tokenizer 下的稠密向量和词项权重。"""

import math
from dataclasses import dataclass
from pathlib import Path

from core.config import RagSettings

DIMENSION = 1024
MAX_TOKENS = 512


@dataclass(frozen=True, slots=True)
class Embedding:
    dense: list[float]
    sparse: dict[int, float]


class BgeM3:
    def __init__(self, settings: RagSettings) -> None:
        from FlagEmbedding import BGEM3FlagModel

        path = Path(settings.model_path)
        self._model = BGEM3FlagModel(
            str(path.resolve(strict=True)), devices=[settings.device], use_fp16=False,
            normalize_embeddings=True, batch_size=settings.batch_size, trust_remote_code=False,
        )
        self._batch_size = settings.batch_size
        self.encode(["模型向量维度校验"], require_sparse=True)

    def encode(self, texts: list[str], *, require_sparse: bool = False) -> list[Embedding]:
        result = self._model.encode(
            texts, batch_size=self._batch_size, max_length=MAX_TOKENS,
            return_dense=True, return_sparse=True, return_colbert_vecs=False,
        )
        output = []
        for dense, sparse in zip(result["dense_vecs"], result["lexical_weights"], strict=True):
            vector = [float(value) for value in dense]
            weights = {int(token): float(weight) for token, weight in sparse.items()}
            if (len(vector) != DIMENSION or not all(map(math.isfinite, vector))
                    or not math.isclose(sum(value * value for value in vector), 1, abs_tol=0.01)
                    or any(not 0 <= token < 2**32 - 1 or not math.isfinite(weight) or weight <= 0
                           for token, weight in weights.items())
                    or (require_sparse and not weights)):
                raise ValueError("BGE-M3 返回无效向量")
            output.append(Embedding(vector, weights))
        if len(output) != len(texts):
            raise ValueError("BGE-M3 返回的向量条数不符")
        return output


class BgeReranker:
    def __init__(self, settings: RagSettings) -> None:
        from FlagEmbedding import FlagReranker

        self._model = FlagReranker(str(Path(settings.reranker_path).resolve(strict=True)),
                                   devices=[settings.device], use_fp16=False, trust_remote_code=False)
        self.score("向量模型", ["重排序模型校验"])

    def score(self, query: str, texts: list[str]) -> list[float]:
        scores = self._model.compute_score([[query, text] for text in texts], max_length=MAX_TOKENS)
        if isinstance(scores, (float, int)):
            scores = [scores]
        output = list(map(float, scores))
        if len(output) != len(texts) or not all(map(math.isfinite, output)):
            raise ValueError("重排分数无效")
        return output
