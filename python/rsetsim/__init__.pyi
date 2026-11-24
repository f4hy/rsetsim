from collections.abc import Hashable, Iterable
from typing import Literal

SimilarityName = Literal["jaccard", "cosine", "containment", "containment_min"]

def all_pairs(
    sets: Iterable[Iterable[Hashable]],
    similarity_func_name: Literal["jaccard", "cosine", "containment_min"] = "jaccard",
    similarity_threshold: float = 0.5,
) -> list[tuple[int, int, float]]: ...

class SearchIndex:
    def __init__(
        self,
        sets: Iterable[Iterable[Hashable]],
        similarity_func_name: SimilarityName = "jaccard",
        similarity_threshold: float = 0.5,
    ) -> None: ...
    def query(self, s: Iterable[Hashable]) -> list[tuple[int, float]]: ...
    def query_batch(
        self, queries: Iterable[Iterable[Hashable]]
    ) -> list[list[tuple[int, float]]]: ...
    @property
    def similarity_func_name(self) -> SimilarityName: ...
    @property
    def similarity_threshold(self) -> float: ...
    def __len__(self) -> int: ...

__version__: str
