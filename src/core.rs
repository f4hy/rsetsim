//! PyO3-free exact set similarity search.
//!
//! Sets are lists of `u32` token ids. Tokens are re-ranked by global
//! frequency (rarest first, Chaudhuri et al. 2006) so that the *prefix
//! filter* (Bayardo et al. 2007, "Scaling Up All Pairs Similarity Search")
//! generates few candidates. On top of that:
//!
//! * a **size filter** skips partners whose size makes the threshold
//!   unreachable,
//! * the **positional filter** (PPJoin, Xiao et al. 2008) drops candidates
//!   in the all-pairs join as soon as the remaining tokens cannot reach the
//!   required overlap,
//! * every candidate is **verified** by an exact sorted-merge intersection,
//!   so results are exact (no false positives, no false negatives).
//!
//! All bounds are computed with a small slack (`EPS`) toward *weaker*
//! filtering, so floating-point rounding can only cost speed, never recall.

use rayon::prelude::*;

const EPS: f64 = 1e-9;
const PRUNED: u32 = u32::MAX;

thread_local! {
    /// Per-thread candidate counters for queries (`counts[set] == 0` between
    /// queries) plus the list of touched sets to reset.
    static SCRATCH: std::cell::RefCell<(Vec<u32>, Vec<u32>)> = const {
        std::cell::RefCell::new((Vec::new(), Vec::new()))
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Similarity {
    /// |A∩B| / |A∪B|
    Jaccard,
    /// |A∩B| / sqrt(|A|·|B|)
    Cosine,
    /// |Q∩S| / |Q| (asymmetric: relative to the query / first set)
    Containment,
    /// min(|A∩B|/|A|, |A∩B|/|B|) = |A∩B| / max(|A|,|B|)
    ContainmentMin,
}

impl Similarity {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "jaccard" => Some(Self::Jaccard),
            "cosine" => Some(Self::Cosine),
            "containment" => Some(Self::Containment),
            "containment_min" => Some(Self::ContainmentMin),
            _ => None,
        }
    }

    pub fn is_symmetric(self) -> bool {
        !matches!(self, Self::Containment)
    }

    /// Exact similarity given the overlap and the two sizes (`a` = query).
    #[inline]
    pub fn score(self, o: usize, a: usize, b: usize) -> f64 {
        let (o, a, b) = (o as f64, a as f64, b as f64);
        match self {
            Self::Jaccard => o / (a + b - o),
            Self::Cosine => o / (a * b).sqrt(),
            Self::Containment => o / a,
            Self::ContainmentMin => o / a.max(b),
        }
    }

    /// Minimum overlap a pair of sizes `(a, b)` needs to reach `t`.
    #[inline]
    fn required(self, a: usize, b: usize, t: f64) -> usize {
        let (af, bf) = (a as f64, b as f64);
        ceil_at_least_1(match self {
            Self::Jaccard => t / (1.0 + t) * (af + bf),
            Self::Cosine => t * (af * bf).sqrt(),
            Self::Containment => t * af,
            Self::ContainmentMin => t * af.max(bf),
        })
    }

    /// Lower bound on the overlap of a query of size `a` with *any* set.
    fn probe_alpha(self, a: usize, t: f64) -> usize {
        let a = a as f64;
        ceil_at_least_1(match self {
            Self::Cosine => t * t * a,
            _ => t * a,
        })
    }

    /// Lower bound on the overlap of an indexed set of size `b` with *any*
    /// query.
    fn index_alpha(self, b: usize, t: f64) -> usize {
        let b = b as f64;
        ceil_at_least_1(match self {
            Self::Jaccard | Self::ContainmentMin => t * b,
            Self::Cosine => t * t * b,
            Self::Containment => 0.0,
        })
    }

    /// Feasible sizes `[lo, hi]` of an indexed set for a query of size `a`.
    fn size_bounds(self, a: usize, t: f64) -> (usize, usize) {
        let a = a as f64;
        let (lo, hi) = match self {
            Self::Jaccard | Self::ContainmentMin => (t * a, a / t),
            Self::Cosine => (t * t * a, a / (t * t)),
            Self::Containment => (t * a, f64::INFINITY),
        };
        (ceil_at_least_1(lo), floor_sat(hi))
    }

    /// All-pairs: index-side bound for set `b` against partners `>= b`.
    fn ap_index_alpha(self, b: usize, t: f64) -> usize {
        let b = b as f64;
        ceil_at_least_1(match self {
            Self::Jaccard => 2.0 * t / (1.0 + t) * b,
            _ => t * b,
        })
    }

    /// All-pairs: smallest feasible partner size for a set of size `a`
    /// (partners are never larger than `a` in the all-pairs probe).
    fn ap_min_size(self, a: usize, t: f64) -> usize {
        let a = a as f64;
        ceil_at_least_1(match self {
            Self::Cosine => t * t * a,
            _ => t * a,
        })
    }
}

#[inline]
fn ceil_at_least_1(x: f64) -> usize {
    let c = (x - EPS).ceil();
    if c < 1.0 {
        1
    } else {
        c as usize
    }
}

#[inline]
fn floor_sat(x: f64) -> usize {
    if !x.is_finite() || x >= usize::MAX as f64 {
        usize::MAX
    } else {
        (x + EPS).floor() as usize
    }
}

/// `|a ∩ b|` for sorted, deduplicated slices.
#[inline]
pub fn overlap(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        n += (x == y) as usize;
        i += (x <= y) as usize;
        j += (y <= x) as usize;
    }
    n
}

/// Sort + dedup every set in place.
pub fn normalize(sets: &mut [Vec<u32>]) {
    sets.par_iter_mut().for_each(|s| {
        s.sort_unstable();
        s.dedup();
    });
}

/// `rank_of[token]`: rarest token gets rank 0. Ties broken by token id.
fn frequency_ranks(sets: &[Vec<u32>], num_tokens: usize) -> Vec<u32> {
    let mut freq = vec![0u32; num_tokens];
    for s in sets {
        for &t in s {
            freq[t as usize] += 1;
        }
    }
    let mut toks: Vec<u32> = (0..num_tokens as u32).collect();
    toks.sort_unstable_by_key(|&t| (freq[t as usize], t));
    let mut rank_of = vec![0u32; num_tokens];
    for (r, &t) in toks.iter().enumerate() {
        rank_of[t as usize] = r as u32;
    }
    rank_of
}

/// Sets re-labelled by rank, stored in (size, original id) order.
struct Ranked {
    /// internal id -> original id
    orig: Vec<u32>,
    offs: Vec<usize>,
    data: Vec<u32>,
}

impl Ranked {
    fn build(sets: &[Vec<u32>], rank_of: &[u32]) -> Self {
        let mut orig: Vec<u32> = (0..sets.len() as u32).collect();
        orig.sort_by_key(|&i| (sets[i as usize].len(), i));
        let ranked: Vec<Vec<u32>> = orig
            .par_iter()
            .map(|&i| {
                let mut r: Vec<u32> = sets[i as usize]
                    .iter()
                    .map(|&t| rank_of[t as usize])
                    .collect();
                r.sort_unstable();
                r
            })
            .collect();
        let mut offs = Vec::with_capacity(sets.len() + 1);
        offs.push(0);
        let mut data = Vec::with_capacity(ranked.iter().map(Vec::len).sum());
        for r in &ranked {
            data.extend_from_slice(r);
            offs.push(data.len());
        }
        Self { orig, offs, data }
    }

    #[inline]
    fn get(&self, i: usize) -> &[u32] {
        &self.data[self.offs[i]..self.offs[i + 1]]
    }

    #[inline]
    fn size(&self, i: usize) -> usize {
        self.offs[i + 1] - self.offs[i]
    }

    fn len(&self) -> usize {
        self.orig.len()
    }
}

/// Inverted index over set prefixes in CSR layout. Postings are in
/// ascending internal id order, i.e. ascending set size.
struct Postings<E> {
    offs: Vec<usize>,
    data: Vec<E>,
}

impl<E: Copy + Default> Postings<E> {
    fn build(
        sets: &Ranked,
        num_tokens: usize,
        prefix_len: impl Fn(usize) -> usize,
        entry: impl Fn(u32, u32) -> E,
    ) -> Self {
        let mut counts = vec![0usize; num_tokens + 1];
        for i in 0..sets.len() {
            let s = sets.get(i);
            for &tok in &s[..prefix_len(s.len())] {
                counts[tok as usize + 1] += 1;
            }
        }
        for k in 1..counts.len() {
            counts[k] += counts[k - 1];
        }
        let offs = counts.clone();
        let mut fill = counts;
        let mut data = vec![E::default(); *offs.last().unwrap()];
        for i in 0..sets.len() {
            let s = sets.get(i);
            for (j, &tok) in s[..prefix_len(s.len())].iter().enumerate() {
                let slot = &mut fill[tok as usize];
                data[*slot] = entry(i as u32, j as u32);
                *slot += 1;
            }
        }
        Self { offs, data }
    }

    #[inline]
    fn list(&self, tok: u32) -> &[E] {
        &self.data[self.offs[tok as usize]..self.offs[tok as usize + 1]]
    }
}

#[inline]
fn prefix_len(size: usize, alpha: usize) -> usize {
    if alpha > size {
        0
    } else {
        size - alpha + 1
    }
}

fn check_threshold(t: f64) -> Result<(), String> {
    if !(0.0..=1.0).contains(&t) {
        return Err("similarity_threshold must be in the range [0, 1]".into());
    }
    Ok(())
}

/// All pairs `(x, y, sim)` with `x > y` (original indices) and
/// `sim >= t`, sorted by `(x, y)`. Pairs must share at least one token.
///
/// `sets` must be normalized (sorted, deduplicated) and use token ids
/// `< num_tokens`.
pub fn all_pairs(
    sets: &[Vec<u32>],
    num_tokens: usize,
    sim: Similarity,
    t: f64,
) -> Result<Vec<(u32, u32, f64)>, String> {
    check_threshold(t)?;
    if !sim.is_symmetric() {
        return Err(
            "all_pairs requires a symmetric similarity (jaccard, cosine, containment_min)".into(),
        );
    }
    let rank_of = frequency_ranks(sets, num_tokens);
    let ranked = Ranked::build(sets, &rank_of);
    let n = ranked.len();
    let index: Postings<(u32, u32)> = Postings::build(
        &ranked,
        num_tokens,
        |l| prefix_len(l, sim.ap_index_alpha(l, t)),
        |id, pos| (id, pos),
    );

    let mut out: Vec<(u32, u32, f64)> = (0..n)
        .into_par_iter()
        .map_init(
            || (vec![0u32; n], Vec::<u32>::new()),
            |(counts, touched), x| {
                let sx = ranked.get(x);
                let lx = sx.len();
                let mut found = Vec::new();
                if lx == 0 {
                    return found;
                }
                let min_size = sim.ap_min_size(lx, t);
                let plen = prefix_len(lx, sim.probe_alpha(lx, t)).min(lx);
                for (i, &tok) in sx[..plen].iter().enumerate() {
                    let list = index.list(tok);
                    let start = list.partition_point(|&(y, _)| ranked.size(y as usize) < min_size);
                    for &(y, j) in &list[start..] {
                        let y = y as usize;
                        if y >= x {
                            break;
                        }
                        let c = counts[y];
                        if c == PRUNED {
                            continue;
                        }
                        if c == 0 {
                            touched.push(y as u32);
                        }
                        let ly = ranked.size(y);
                        let need = sim.required(lx, ly, t);
                        let rest = (lx - i - 1).min(ly - j as usize - 1);
                        counts[y] = if c as usize + 1 + rest < need {
                            PRUNED
                        } else {
                            c + 1
                        };
                    }
                }
                for &y in touched.iter() {
                    let y = y as usize;
                    let c = std::mem::replace(&mut counts[y], 0);
                    if c == PRUNED {
                        continue;
                    }
                    let sy = ranked.get(y);
                    let o = overlap(sx, sy);
                    if o >= sim.required(lx, sy.len(), t) {
                        let s = sim.score(o, lx, sy.len());
                        if s >= t {
                            let (a, b) = (ranked.orig[x], ranked.orig[y]);
                            found.push((a.max(b), a.min(b), s));
                        }
                    }
                }
                touched.clear();
                found
            },
        )
        .flatten()
        .collect();
    out.par_sort_unstable_by_key(|&(a, b, _)| (a, b));
    Ok(out)
}

/// Prefix-filter index for similarity queries against a fixed collection.
pub struct SearchIndex {
    sim: Similarity,
    t: f64,
    rank_of: Vec<u32>,
    sets: Ranked,
    index: Postings<(u32, u32)>,
}

impl SearchIndex {
    /// `sets` must be normalized (sorted, deduplicated), token ids
    /// `< num_tokens`.
    pub fn new(
        sets: &[Vec<u32>],
        num_tokens: usize,
        sim: Similarity,
        t: f64,
    ) -> Result<Self, String> {
        check_threshold(t)?;
        let rank_of = frequency_ranks(sets, num_tokens);
        let ranked = Ranked::build(sets, &rank_of);
        let index = Postings::build(
            &ranked,
            num_tokens,
            |l| prefix_len(l, sim.index_alpha(l, t)),
            |id, pos| (id, pos),
        );
        Ok(Self {
            sim,
            t,
            rank_of,
            sets: ranked,
            index,
        })
    }

    pub fn len(&self) -> usize {
        self.sets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sets.len() == 0
    }

    pub fn similarity(&self) -> Similarity {
        self.sim
    }

    pub fn threshold(&self) -> f64 {
        self.t
    }

    /// Query with the *known* token ids of a set (deduplicated, any order)
    /// plus the number of distinct tokens unknown to the index (they count
    /// toward the query size but cannot match anything).
    ///
    /// Returns `(original index, similarity)` sorted by similarity
    /// descending, then index ascending.
    pub fn query(&self, known: &[u32], unknown: usize) -> Vec<(u32, f64)> {
        let (sim, t) = (self.sim, self.t);
        let lq = known.len() + unknown;
        if lq == 0 {
            return Vec::new();
        }
        let mut q: Vec<u32> = known.iter().map(|&k| self.rank_of[k as usize]).collect();
        q.sort_unstable();
        // Unknown tokens are ordered after all known ones, so the prefix
        // covers the first `plen` known tokens.
        let plen = prefix_len(lq, sim.probe_alpha(lq, t)).min(q.len());
        let (lo, hi) = sim.size_bounds(lq, t);
        let n = self.sets.len();
        let mut out = Vec::new();
        SCRATCH.with_borrow_mut(|(counts, touched)| {
            if counts.len() < n {
                counts.resize(n, 0);
            }
            for (i, &tok) in q[..plen].iter().enumerate() {
                let list = self.index.list(tok);
                let a = list.partition_point(|&(y, _)| self.sets.size(y as usize) < lo);
                for &(y, j) in &list[a..] {
                    let y = y as usize;
                    let ls = self.sets.size(y);
                    if ls > hi {
                        break;
                    }
                    let c = counts[y];
                    if c == PRUNED {
                        continue;
                    }
                    if c == 0 {
                        touched.push(y as u32);
                    }
                    // Positional filter: tokens after position i in the query
                    // (unknown ones included, as an upper bound) and after j
                    // in the set.
                    let rest = (lq - i - 1).min(ls - j as usize - 1);
                    counts[y] = if c as usize + 1 + rest < sim.required(lq, ls, t) {
                        PRUNED
                    } else {
                        c + 1
                    };
                }
            }
            for &y in touched.iter() {
                let y = y as usize;
                if std::mem::replace(&mut counts[y], 0) == PRUNED {
                    continue;
                }
                let s = self.sets.get(y);
                let o = overlap(&q, s);
                if o < sim.required(lq, s.len(), t) {
                    continue;
                }
                let score = sim.score(o, lq, s.len());
                if score >= t {
                    out.push((self.sets.orig[y], score));
                }
            }
            touched.clear();
        });
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    /// Run many queries in parallel.
    pub fn query_batch(&self, queries: &[(Vec<u32>, usize)]) -> Vec<Vec<(u32, f64)>> {
        queries.par_iter().map(|(k, u)| self.query(k, *u)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    /// Skewed random sets with planted near-duplicates.
    fn random_sets(n: usize, vocab: u64, seed: u64) -> Vec<Vec<u32>> {
        let mut r = Lcg(seed);
        let mut sets: Vec<Vec<u32>> = Vec::new();
        for i in 0..n {
            if i > 0 && r.next().is_multiple_of(3) {
                let mut s = sets[(r.next() as usize) % i].clone();
                if !s.is_empty() && r.next().is_multiple_of(2) {
                    s.remove((r.next() as usize) % s.len());
                }
                s.push((r.next() % vocab) as u32);
                sets.push(s);
            } else {
                let len = 1 + (r.next() % 12) as usize;
                // Zipf-ish: square a uniform to skew toward small ids.
                let s = (0..len)
                    .map(|_| {
                        let u = (r.next() % 1000) as f64 / 1000.0;
                        ((u * u) * vocab as f64) as u32
                    })
                    .collect();
                sets.push(s);
            }
        }
        normalize(&mut sets);
        sets
    }

    fn brute_pairs(sets: &[Vec<u32>], sim: Similarity, t: f64) -> Vec<(u32, u32, f64)> {
        let mut out = vec![];
        for x in 0..sets.len() {
            for y in 0..x {
                let o = overlap(&sets[x], &sets[y]);
                if o == 0 {
                    continue;
                }
                let s = sim.score(o, sets[x].len(), sets[y].len());
                if s >= t {
                    out.push((x as u32, y as u32, s));
                }
            }
        }
        out
    }

    #[test]
    fn overlap_counts() {
        assert_eq!(overlap(&[1, 3, 5, 7], &[2, 3, 7, 9]), 2);
        assert_eq!(overlap(&[], &[1]), 0);
    }

    #[test]
    fn all_pairs_matches_brute_force() {
        let sets = random_sets(400, 60, 1);
        for sim in [
            Similarity::Jaccard,
            Similarity::Cosine,
            Similarity::ContainmentMin,
        ] {
            for t in [0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0] {
                let got = all_pairs(&sets, 60, sim, t).unwrap();
                let want = brute_pairs(&sets, sim, t);
                assert_eq!(got, want, "{sim:?} t={t}");
            }
        }
    }

    #[test]
    fn query_matches_brute_force() {
        let sets = random_sets(300, 50, 2);
        let queries = random_sets(60, 70, 3);
        for sim in [
            Similarity::Jaccard,
            Similarity::Cosine,
            Similarity::Containment,
            Similarity::ContainmentMin,
        ] {
            for t in [0.0, 0.2, 0.5, 0.75, 1.0] {
                let idx = SearchIndex::new(&sets, 50, sim, t).unwrap();
                for q in &queries {
                    let known: Vec<u32> = q.iter().copied().filter(|&x| x < 50).collect();
                    let unknown = q.len() - known.len();
                    let got = idx.query(&known, unknown);
                    let mut want: Vec<(u32, f64)> = sets
                        .iter()
                        .enumerate()
                        .filter_map(|(i, s)| {
                            let o = overlap(&known, s);
                            if o == 0 {
                                return None;
                            }
                            let sc = sim.score(o, q.len(), s.len());
                            (sc >= t).then_some((i as u32, sc))
                        })
                        .collect();
                    want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    assert_eq!(got, want, "{sim:?} t={t} q={q:?}");
                }
            }
        }
    }

    #[test]
    fn rejects_bad_threshold_and_asymmetric_all_pairs() {
        assert!(all_pairs(&[], 0, Similarity::Jaccard, 1.5).is_err());
        assert!(all_pairs(&[], 0, Similarity::Containment, 0.5).is_err());
        assert!(SearchIndex::new(&[], 0, Similarity::Jaccard, -0.1).is_err());
    }

    #[test]
    fn empty_inputs() {
        assert!(all_pairs(&[], 0, Similarity::Jaccard, 0.5)
            .unwrap()
            .is_empty());
        let idx = SearchIndex::new(&[vec![], vec![0]], 1, Similarity::Jaccard, 0.5).unwrap();
        assert!(idx.query(&[], 0).is_empty());
        assert_eq!(idx.query(&[0], 0), vec![(1, 1.0)]);
    }
}
