"""OpenAI-compatible remote embedding client used by sealed PropRAG indexes.

This adapter deliberately contains no model-weight loading.  It is suitable for
an already-running local embedding service such as the shared bge-m3 endpoint.
"""
from __future__ import annotations

from typing import List, Optional

import httpx
import numpy as np
from openai import OpenAI

from .base import BaseEmbeddingModel
from ..utils.config_utils import BaseConfig


class OpenAIEmbeddingModel(BaseEmbeddingModel):
    def __init__(self, global_config: Optional[BaseConfig] = None) -> None:
        super().__init__(global_config=global_config)
        self.base_url = getattr(self.global_config, "embedding_base_url", None)
        if not self.base_url:
            raise ValueError("embedding_base_url is required for OpenAIEmbeddingModel")
        self.batch_size = int(self.global_config.embedding_batch_size)
        self.timeout = float(getattr(self.global_config, "embedding_timeout", 6000))
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=getattr(self.global_config, "embedding_api_key", "EMPTY"),
            http_client=httpx.Client(timeout=httpx.Timeout(self.timeout)),
        )
        self.embedding_dim = int(getattr(self.global_config, "embedding_dim", 1024))

    def batch_encode(self, texts: List[str], disable_tqdm: bool = False, **kwargs) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            response = self.client.embeddings.create(
                model=self.embedding_model_name,
                input=texts[start:start + self.batch_size],
            )
            vectors.extend(item.embedding for item in response.data)
        result = np.asarray(vectors, dtype=np.float32)
        if self.global_config.embedding_return_as_normalized:
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            result = result / np.maximum(norms, 1e-12)
        return result
