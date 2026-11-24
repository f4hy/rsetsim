import math
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rsetsim import SearchIndex, all_pairs

SYMMETRIC = ["jaccard", "cosine", "containment_min"]
ALL = SYMMETRIC + ["containment"]


def score(name, q, s):
    o = len(q & s)
    if name == "jaccard":
        return o / len(q | s)
    if name == "cosine":
        return o / math.sqrt(len(q) * len(s))
    if name == "containment":
        return o / len(q)
    return o / max(len(q), len(s))


def brute_pairs(sets, name, t):
    sets = [set(s) for s in sets]
    out = []
    for x in range(len(sets)):
        for y in range(x):
            if sets[x] & sets[y]:
                s = score(name, sets[x], sets[y])
                if s >= t:
                    out.append((x, y, s))
    return out


def brute_query(sets, name, t, q):
    q = set(q)
    out = []
    for i, s in enumerate(map(set, sets)):
        if q & s:
            v = score(name, q, s)
            if v >= t:
                out.append((i, v))
    return sorted(out, key=lambda r: (-r[1], r[0]))


def approx_pairs(a, b):
    assert [(x, y) for x, y, _ in a] == [(x, y) for x, y, _ in b]
    for (_, _, s1), (_, _, s2) in zip(a, b):
        assert s1 == pytest.approx(s2)


def approx_query(a, b):
    assert sorted(i for i, _ in a) == sorted(i for i, _ in b)
    da = dict(a)
    for i, s in b:
        assert da[i] == pytest.approx(s)


set_lists = st.lists(st.sets(st.integers(0, 25), max_size=10), max_size=40)
thresholds = st.sampled_from([0.0, 0.1, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 0.9, 1.0])


@settings(max_examples=300, deadline=None)
@given(set_lists, st.sampled_from(SYMMETRIC), thresholds)
def test_all_pairs_matches_brute_force(sets, name, t):
    approx_pairs(all_pairs(sets, name, t), brute_pairs(sets, name, t))


@settings(max_examples=300, deadline=None)
@given(set_lists, st.sampled_from(ALL), thresholds, st.sets(st.integers(0, 35), max_size=10))
def test_query_matches_brute_force(sets, name, t, q):
    approx_query(SearchIndex(sets, name, t).query(q), brute_query(sets, name, t, q))


def test_matches_setsimilaritysearch_on_random_data():
    sss = pytest.importorskip("SetSimilaritySearch")
    rng = random.Random(0)
    vocab = [f"w{i}" for i in range(300)]
    weights = [1 / (i + 1) for i in range(300)]
    sets = [list(set(rng.choices(vocab, weights, k=rng.randint(1, 30)))) for _ in range(800)]
    for name in ["jaccard", "cosine"]:
        for t in [0.3, 0.5, 0.8]:
            ref = sorted(sss.all_pairs(sets, name, t))
            approx_pairs(all_pairs(sets, name, t), ref)
    for name in ["jaccard", "cosine", "containment"]:
        ref_idx = sss.SearchIndex(sets, similarity_func_name=name, similarity_threshold=0.5)
        idx = SearchIndex(sets, name, 0.5)
        for q in sets[:100]:
            approx_query(idx.query(q), ref_idx.query(q))


def test_arbitrary_hashable_tokens_and_iterables():
    sets = [("a", 1, (2, 3)), {"a", 1}, frozenset({(2, 3), "a", 1}), iter(["zzz"])]
    pairs = all_pairs(sets, "jaccard", 0.6)
    assert pairs == [(1, 0, pytest.approx(2 / 3)), (2, 0, 1.0), (2, 1, pytest.approx(2 / 3))]


def test_duplicates_within_set_are_ignored():
    assert all_pairs([[1, 1, 2], [1, 2]], "jaccard", 1.0) == [(1, 0, 1.0)]


def test_query_unknown_tokens_count_toward_size():
    idx = SearchIndex([{1, 2}], "jaccard", 0.1)
    assert idx.query({1, 2, "x", "y"}) == [(0, 0.5)]
    assert idx.query({"nope"}) == []
    assert idx.query([]) == []
    idx = SearchIndex([{1, 2}], "containment", 0.1)
    assert idx.query([1, "x", "x"]) == [(0, 0.5)]


def test_query_results_sorted_by_similarity():
    idx = SearchIndex([{1}, {1, 2, 3}, {1, 2}], "jaccard", 0.0)
    assert [i for i, _ in idx.query({1, 2})] == [2, 1, 0]


def test_query_batch_equals_individual_queries():
    rng = random.Random(1)
    sets = [set(rng.sample(range(100), rng.randint(1, 15))) for _ in range(500)]
    idx = SearchIndex(sets, "cosine", 0.4)
    qs = sets[:200] + [{1000, 1}]
    assert idx.query_batch(qs) == [idx.query(q) for q in qs]


def test_empty_inputs():
    assert all_pairs([]) == []
    assert all_pairs([[], []], "jaccard", 0.0) == []
    idx = SearchIndex([])
    assert len(idx) == 0 and idx.query({1}) == []


def test_validation():
    with pytest.raises(ValueError):
        all_pairs([[1]], "containment", 0.5)
    with pytest.raises(ValueError):
        all_pairs([[1]], "bogus", 0.5)
    with pytest.raises(ValueError):
        SearchIndex([[1]], "jaccard", 1.5)
    with pytest.raises(ValueError):
        SearchIndex([[1]], "jaccard", -0.1)
    with pytest.raises(TypeError):
        all_pairs([[[1]]])  # unhashable token
    with pytest.raises(TypeError):
        all_pairs([1, 2])  # sets must be iterables


def test_properties_and_repr():
    idx = SearchIndex([[1], [2]], similarity_func_name="cosine", similarity_threshold=0.3)
    assert len(idx) == 2
    assert idx.similarity_func_name == "cosine"
    assert idx.similarity_threshold == 0.3
    assert "2 sets" in repr(idx)
