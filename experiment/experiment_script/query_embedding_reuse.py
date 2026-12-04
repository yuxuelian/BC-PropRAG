"""Request-local reuse of identical query embedding operations."""
from contextlib import contextmanager
from contextvars import ContextVar


class QueryEmbeddingReuse:
    def __init__(self, encode):
        self.encode = encode
        self.scope = ContextVar('query_embedding_reuse', default=None)

    @contextmanager
    def query(self, question, *, enabled):
        token = self.scope.set((question, {}) if enabled else None)
        try:
            yield
        finally:
            self.scope.reset(token)

    def __call__(self, texts, disable_tqdm=False, **kwargs):
        scope = self.scope.get()
        if scope is None or not (isinstance(texts, str) or isinstance(texts, (list, tuple))):
            return self.encode(texts, disable_tqdm=disable_tqdm, **kwargs)
        batch = (texts,) if isinstance(texts, str) else tuple(texts)
        if batch != (scope[0],) or any(type(x) not in (str, bool, int, float, type(None)) for x in kwargs.values()):
            return self.encode(texts, disable_tqdm=disable_tqdm, **kwargs)
        key = tuple(sorted(kwargs.items()))
        cache = scope[1]
        if key not in cache:
            cache[key] = self.encode(texts, disable_tqdm=disable_tqdm, **kwargs).copy()
        return cache[key].copy()
