# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""LLMEmbedding based on sentence-transformers for local HuggingFace models."""

from typing import TYPE_CHECKING, Any, Unpack

from graphrag_llm.embedding.embedding import LLMEmbedding
from graphrag_llm.types import LLMEmbedding as LLMEmbeddingData
from graphrag_llm.types import LLMEmbeddingResponse, LLMEmbeddingUsage

if TYPE_CHECKING:
    from graphrag_llm.config import ModelConfig
    from graphrag_llm.metrics import MetricsStore
    from graphrag_llm.tokenizer import Tokenizer
    from graphrag_llm.types import (
        LLMEmbeddingArgs,
    )


class SentenceTransformersEmbedding(LLMEmbedding):
    """LLMEmbedding using sentence-transformers for local model inference."""

    _metrics_store: "MetricsStore"
    _tokenizer: "Tokenizer"
    _model: Any
    _model_name: str

    def __init__(
        self,
        *,
        model_id: str,
        model_config: "ModelConfig",
        tokenizer: "Tokenizer",
        metrics_store: "MetricsStore",
        **kwargs: Any,
    ):
        """Initialize SentenceTransformersEmbedding."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            msg = "sentence-transformers is required for the sentence_transformers provider. Install it with: pip install sentence-transformers"
            raise ImportError(msg) from e

        self._tokenizer = tokenizer
        self._metrics_store = metrics_store
        self._model_name = model_config.model

        device = model_config.call_args.get("device")
        trust_remote_code = model_config.call_args.get("trust_remote_code", True)
        self._model = SentenceTransformer(
            self._model_name,
            device=device,
            trust_remote_code=trust_remote_code,
        )

    def _embed(self, texts: list[str], **kwargs: Any) -> LLMEmbeddingResponse:
        """Run embedding inference and return an LLMEmbeddingResponse."""
        dimensions = kwargs.get("dimensions")
        encode_kwargs: dict[str, Any] = {}
        if dimensions is not None:
            encode_kwargs["output_dimensionality"] = dimensions

        vectors = self._model.encode(texts, **encode_kwargs)
        embeddings_list = vectors.tolist()

        data = [
            LLMEmbeddingData(
                object="embedding",
                embedding=emb,
                index=i,
            )
            for i, emb in enumerate(embeddings_list)
        ]

        token_count = sum(len(self._tokenizer.encode(t)) for t in texts)
        return LLMEmbeddingResponse(
            object="list",
            data=data,
            model=self._model_name,
            usage=LLMEmbeddingUsage(
                prompt_tokens=token_count,
                total_tokens=token_count,
            ),
        )

    def embedding(
        self, /, **kwargs: Unpack["LLMEmbeddingArgs"]
    ) -> LLMEmbeddingResponse:
        """Sync embedding method."""
        kwargs.pop("metrics", None)
        texts = kwargs.get("input", [])
        return self._embed(texts, **kwargs)

    async def embedding_async(
        self, /, **kwargs: Unpack["LLMEmbeddingArgs"]
    ) -> LLMEmbeddingResponse:
        """Async embedding method — delegates to sync since model is local."""
        return self.embedding(**kwargs)

    @property
    def metrics_store(self) -> "MetricsStore":
        """Get metrics store."""
        return self._metrics_store

    @property
    def tokenizer(self) -> "Tokenizer":
        """Get tokenizer."""
        return self._tokenizer
