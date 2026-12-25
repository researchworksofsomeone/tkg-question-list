# Witness sufficiency (draft theorem, Dec 14)

## Setting

A query is q = (s, r, ?, t) with history H_t (facts strictly before t, inverses included). For a candidate c, its **witness statistic** is the vector

W_c(q) = ( N_rep(s,r,c), a_rep(s,r,c), N_pair(s,c), a_pair(s,c), N_2hop(s,c), N_rel(r,c), N_any(c), 1[c=s] ),

with:
- N = event counts and a = the age of the most recent event in each channel: the same-relation repeat; the pair under any relation; two-hop paths through the last k neighbours of s; the relation-conditioned popularity window; the global popularity window;
- a = ∞ when the count is 0.

## Model family 𝓜 (witness-mixture processes)

At time t, the object of query q is drawn as

P(o = c | q, H_t) = Σ_j π_j(q) · g_j(W_c^{(j)}(q)) / Z_j(q),

where:
- j ranges over the channels;
- g_j ≥ 0 is any function of channel j's coordinates of W_c;
- π_j(q) ≥ 0 are mixture weights that may depend on q arbitrarily, through anything in H_t (such as s, r or subject activity), but **not on c**;
- Z_j(q) = Σ_c g_j(W_c^{(j)}) normalises each channel.

𝓜 contains, as special cases:
- copy/generation models (the CyGNet copy mode);
- the recurrency baseline and its xy-rule extension, where confidences are functions of recency and frequency (CountTRuCoLa's xy-rules);
- Hawkes-type self-excitation with any kernel, evaluated at t, since the intensity of (s,r,c) is a function of its event times; with the exponential or power kernels used in practice it depends on (N, a) only after summarisation (see the remark below);
- Kneser–Ney / Pitman–Yor witness ladders (our witness process, run log #124).

## Theorem (witness sufficiency of the Bayes ranking)

For every process in 𝓜 and every query q, the Bayes-optimal ranking of candidates (by P(o = c | q, H_t)) is a function of
(i) the candidates' witness statistics {W_c(q)}, and
(ii) a query-level vector θ(q) = (π_j(q)/Z_j(q))_j.

In particular, it depends on no entity identity, no embedding and no other fact of H_t.

**Proof.** P(o = c | q, H_t) = Σ_j θ_j(q) g_j(W_c^{(j)}). For fixed q this is a fixed function of W_c, and the ranking is its order over c. ∎

**Corollary (orbit compatibility).** Candidates with equal W_c are tied under every member of 𝓜. Theorem 3 (the orbit bound) is the special case W_c = W_{c'} for all members of a twin class.

**Corollary (what a ranker must learn).** A learner that sees (W_c, query-level summaries of H_t) can represent the Bayes ranking of every member of 𝓜. Any further gain from embeddings or GNN states must come from structure outside 𝓜; the benchmark evidence for such structure is the **non-witness margin** below.

## Remark (exact vs summarised statistics)

For a Hawkes kernel κ, the intensity depends on all event times of the stream, not only on (N, a). Two cases:
- Exponential κ: the intensity is a function of a running sufficient statistic. It is exact for a fixed decay rate, but that statistic is not (N, a).
- Power-law κ: no finite summary exists.

So 𝓜 with the summary W is exact only for processes that depend on the event history through (N, a). Write 𝓜(W) for that class. Our features include several decayed sums (the noisy-OR rule cell with exponential and power decay), which enlarge W toward the Hawkes case.

## Empirical consequences (falsifiable)

- **(C1) Capacity saturation.** If the benchmarks are close to 𝓜(W), a ranker with very small capacity over W reaches the full ranker. ICEWS14 valid: 100 depth-2 trees reach 47.41 vs 47.76 for 400 × 63 leaves. YAGO valid: 30 trees × 8 leaves reach 87.10 vs 87.09.
- **(C2) Non-witness margin.** The test-MRR gain from adding neural cells (ComplEx + graph forecaster) to witness cells bounds the benchmark-relevant structure outside 𝓜(W) that these model families capture.
  - Measured (stacking control, ICEWS14 test, same candidate set and same stacker): cells only 46.94; cells + ours [pending]; cells + CognTKE [pending].
  - Final-config ablation: closure learner without neural cells [pending].
- **(C3) Universality of g.** If the g_j are shared across worlds and only θ varies, a pooled ranker plus per-world channel weights should match in-domain.
  - True on ICEWS14 (gap 0.54).
  - On YAGO the residual (1.2) sits inside W3, where the world-specific part is the shape of g_rep, not θ, so the universality of g fails there.

## Novelty position (honest)

- Prior empirical work already shows that recurrence/frequency models are competitive:
  - the Recurrency Baseline (Gastinger et al., IJCAI 2024);
  - CountTRuCoLa (Gastinger, Meilicke, Stuckenschmidt, arXiv 2509.09474);
  - smoothed-count baselines on TGB (arXiv 2609.35364).
- The delta here:
  - a stated model class with a sufficiency theorem, which turns "simple baselines are strong" into a statement about which statistics any Bayes ranker in the class can use;
  - a measured non-witness margin per benchmark;
  - the capacity curve.
- This is a theory/evaluation contribution of moderate novelty, not a new forecasting mechanism.

## Additive structure and capacity (Dec 15, run log #137)

**Scalar-channel class.** Write 𝓜(x) for the members of 𝓜 whose channel j depends on the candidate only through one scalar summary x_j(c, q). Examples are a count, an age, or a decayed count such as our noisy-OR rule cell. The Bayes score of candidate c is then

S_q(c) = Σ_j θ_j(q) · h_j(x_j(c, q)),   with θ_j(q) ≥ 0 constant within the query.

**Lemma 1 (depth-2 trees are exactly the bivariate additive models).** Let 𝓣_2 be the finite sums of regression trees of depth at most 2 over input coordinates z = (z_1, …, z_d), and let 𝓖_2 be the finite sums of piecewise-constant functions of at most two coordinates (axis-aligned grid cells). Then 𝓣_2 = 𝓖_2.

*Proof.*
- (⊆) A depth-2 tree splits on z_a at the root and on z_b and z_c in its children. It equals 1[z_a < t]·f(z_b) + 1[z_a ≥ t]·g(z_c), which is a function of (z_a, z_b) plus a function of (z_a, z_c).
- (⊇) Any function in 𝓖_2 is a finite linear combination of rectangle indicators 1[z_a ∈ [t_1, t_2)]·1[z_b ∈ [u_1, u_2)] and of interval indicators. By inclusion–exclusion, a rectangle indicator is a signed sum of four quadrant products 1[z_a ≥ t]·1[z_b ≥ u]. Each quadrant product is a depth-2 tree: the root splits z_a at t, the right child splits z_b at u, and the other leaves are 0. An interval indicator is a sum of two stumps.
- Leaf values scale linearly, so 𝓣_2 is closed under these combinations. ∎

The same argument shows that sums of depth-1 trees (stumps) are exactly the additive models 𝓖_1 = {Σ_k f_k(z_k)}.

**Proposition 2 (what depth the Bayes ranking needs).** Take any member of 𝓜(x), and give the ranker the inputs z = (x_1, …, x_K, θ_1(q), …, θ_K(q)).
- (a) S_q ∈ 𝓖_2, because each term θ_j·h_j(x_j) is a function of two coordinates. So depth-2 boosted trees can represent the Bayes ranking to any accuracy (piecewise-constant approximation of each h_j).
- (b) Suppose the relative channel weights do not vary across queries: θ(q) = λ(q)·θ̄ with λ(q) > 0. Then S_q = λ(q)·Σ_j θ̄_j h_j(x_j), which ranks candidates exactly as an additive model in candidate coordinates alone does. So depth-1 trees suffice, and query inputs are not needed.
- (c) Conversely, suppose two queries have non-proportional θ, and some candidate pairs have x-values whose order under S flips between the two queries. Then no additive model in candidate coordinates alone ranks both queries correctly.

*Proof.*
- (a) follows from Lemma 1.
- (b) Ranking within a query is invariant to multiplying the score by a positive constant.
- (c) An additive model in candidate coordinates gives the two queries the same score function. It therefore induces the same order on any common pair of x-values, while the Bayes orders differ. ∎

*Caveat for our ranker.* Our features do not include θ(q) directly. They expose it only partly: through the relation-conditioned rule confidence inside rule1, through hist_len, and through the window popularity counts. So the depth-2 arm tests (a) with θ only partly observed, and a remaining gap may come from unobserved θ rather than missing capacity.

**Proposition 3 (approximation error → rank error).** Suppose a learned score Ŝ satisfies |Ŝ(c) − S(c)| ≤ ε for every candidate. Then the reciprocal rank of the answer o under Ŝ is at least 1 / (1 + #{c ≠ o : S(c) > S(o) − 2ε}).

*Proof.* Ŝ(c) > Ŝ(o) requires S(c) + ε > S(o) − ε. Ties are counted half, so this bound is the worst case. ∎

So if each h_j is L-Lipschitz with values in a bounded range and θ_j ≤ B, a grid of M cells per channel gives ε ≤ K·B·L·R/M, where R is the range of x_j. The ranking error is then controlled by the mass of near-ties within 2ε. That mass is what the tiny-ranker arms measure empirically.

**Corollary 4 (capacity that does not grow with the number of entities).** A ranker of T depth-2 trees over d = 18 witness coordinates has at most 4T leaf values and 3T split choices among d·(n_bins) thresholds. By the standard counting argument (at most (d·n_bins)^{3T} partitions, each with 4T real leaf values), its pseudo-dimension is O(T·log(d·n_bins) + T), with no dependence on |E|. An embedding model needs |E|·dim parameters by construction. Within 𝓜(x), the sample complexity of learning the Bayes ranking therefore does not depend on how many entities the graph has.

**Falsifiable predictions, fixed before the molab runs (ablation notebooks and transfer notebook):**
- **P1 / KCAP.** 100 depth-2 trees (4 leaves) reach the full 400 × 63 ranker within 0.5 MRR on at least 4 of 6 datasets.
- **P2.** The depth-1 arm (100 × 2) falls below the depth-2 arm. Its gap measures how much the relative channel weights vary across queries, and it should be largest on the ICEWS sets, where relations differ most in how much they repeat.
- **P3.** Removing the neural cells from the tiny ranker costs about as much as removing them from the full ranker, since both measure structure outside 𝓜(x).
- **P4 / KT1c.** A leave-one-graph-out ranker plus about 20 channel weights fitted on the target's training rows comes within 1.0 MRR of in-domain on at least 3 of 5 targets. A failure (YAGO on valid) locates where the shape of h_j itself is world-specific, which is outside the "shared h, world-specific θ" hypothesis.

**Honest novelty position after this addition.** Lemma 1 is a known fact about boosted trees (it is the GA²M view). The new parts are:
- applying it to witness-mixture forecasting;
- the depth-1 vs depth-2 dichotomy, which ties query heterogeneity of channel weights to a measurable capacity gap;
- the entity-free capacity corollary;
- the pre-registered capacity and transfer tests on six graphs.

If P1, P2 and P4 hold, the theory is worth about 8; if P1 fails, the sufficiency claim is wrong for these benchmarks, and we say so.

### Empirical check of Lemma 1 / Prop 2 (Dec 15, run log #140–#141; UF features, valid MRR, scratch screens)

| | full 400×63 | exact GA²M (400 depth-2) | GAM (400 stumps) | main effects + 5 pairs |
|---|---|---|---|---|
| ICEWS14 | 47.76 | 47.87 | 46.92 | 47.47 |
| YAGO | 87.09 | 87.27 | 86.70 | 87.16 |

Prop 2(a) predicts that GA²M is enough: it matches or beats the unrestricted ranker. Prop 2(c) predicts that GAM is not enough when channel weights vary across questions: interactions are worth 0.84 (ICEWS14) and 0.39 (YAGO). The strongest YAGO pairs are age × log history length, a direct picture of a query-dependent weight θ(q). The final-configuration test (with neural columns, 6 graphs × 4 seeds) is in the ablation notebooks (arms ga2m_400xd2, gam_400x2).
