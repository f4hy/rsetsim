"""rsetsim vs SetSimilaritySearch on synthetic Zipf-distributed token sets.

Each set has 5-50 tokens drawn from a Zipf(1.1)-like vocabulary of 50k
words; 20% of sets are near-duplicates (one token dropped, one added) of an
earlier set, so there is something to find.

Usage: python benchmarks/bench.py [--skip-reference-above N]
"""

from __future__ import annotations

import os
import random
import sys
import time

from rsetsim import SearchIndex, all_pairs

try:
    import SetSimilaritySearch as sss
except ImportError:
    sss = None

SIZES = [10_000, 100_000, 1_000_000]
REF_MAX = 100_000
THRESHOLD = 0.5
VOCAB = 50_000


def make_sets(n: int, seed: int = 0) -> list[list[str]]:
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(VOCAB)]
    cum, acc = [], 0.0
    for i in range(VOCAB):
        acc += 1 / (i + 1) ** 1.1
        cum.append(acc)
    sets: list[list[str]] = []
    for i in range(n):
        if i and rng.random() < 0.2:
            s = list(sets[rng.randrange(i)])
            if len(s) > 1:
                s.pop(rng.randrange(len(s)))
            s.append(words[rng.randrange(VOCAB)])
            sets.append(list(set(s)))
        else:
            k = rng.randint(5, 50)
            sets.append(list(set(rng.choices(words, cum_weights=cum, k=k))))
    return sets


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return time.perf_counter() - t, out


def main() -> None:
    ref_max = REF_MAX
    if "--skip-reference-above" in sys.argv:
        ref_max = int(sys.argv[sys.argv.index("--skip-reference-above") + 1])
    print(f"threads: {os.environ.get('RAYON_NUM_THREADS', os.cpu_count())}, jaccard >= {THRESHOLD}")
    hdr = f"{'task':>22} {'n':>10} | {'rsetsim':>9} | {'SetSimilaritySearch':>19} | speedup"
    print(hdr)
    print("-" * len(hdr))
    for n in SIZES:
        sets = make_sets(n)
        run_ref = sss is not None and n <= ref_max

        t_r, pairs = timed(lambda: all_pairs(sets, "jaccard", THRESHOLD))
        if run_ref:
            t_s, ref = timed(lambda: list(sss.all_pairs(sets, "jaccard", THRESHOLD)))
            assert len(ref) == len(pairs), (len(ref), len(pairs))
        row(f"all_pairs ({len(pairs):,} pairs)", n, t_r, t_s if run_ref else None)

        queries = sets[:10_000]
        t_r, idx = timed(lambda: SearchIndex(sets, "jaccard", THRESHOLD))
        if run_ref:
            t_s, ridx = timed(lambda: sss.SearchIndex(sets, "jaccard", THRESHOLD))
        row("build SearchIndex", n, t_r, t_s if run_ref else None)

        t_r, _ = timed(lambda: [idx.query(q) for q in queries])
        if run_ref:
            t_s, _ = timed(lambda: [ridx.query(q) for q in queries])
        row("10k query() calls", n, t_r, t_s if run_ref else None)
        t_r, _ = timed(lambda: idx.query_batch(queries))
        row("10k query_batch()", n, t_r, t_s if run_ref else None)


def row(task, n, t_r, t_s):
    ref = f"{t_s:>18.2f}s" if t_s is not None else f"{'(skipped)':>19}"
    sp = f"{t_s / t_r:>6.0f}x" if t_s is not None else ""
    print(f"{task:>22} {n:>10,} | {t_r:>8.3f}s | {ref} | {sp}")


if __name__ == "__main__":
    main()
