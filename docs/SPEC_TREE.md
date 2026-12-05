# SPEC_TREE: tier 2 (clone phylogeny)

The implementation source for tier 2. Clean room: written from papers
(Wu 2020; Jahn, Kuipers, Beerenwinkel 2016; Zimmermann et al. 2026), the
milk-rs README and docs, and numbat @ `b444f3c` (`~/repos/others/numbat`,
MIT) for the glue around the tree. `N/` prefixes numbat paths. Code cites
sections as `SPEC_TREE 4.2`; `SPEC x.y` means docs/SPEC.md.

numbat calls five scistreer (GPL-3) functions: `score_tree`, `perform_nni`,
`annotate_tree`, `get_mut_graph`, `mut_to_tree`. This spec records them by
call site and by the data passing in and out, as visible in numbat's own
code. Their implementation was not read and must not be. Everything they
do is respecified here from the papers on our own types.

Notation: cells `c = 1..n`, sites (CNV segment states) `s = 1..m`, `ln`
natural log. "Ours" marks a choice or derivation of ours, not a paper's.
"Unmeasured" marks a cost or effect nobody has timed yet.

## 0. Scope and the choice

Tier 2 replaces the tree-free clone posterior (SPEC 9, D8) and the
regrouping of iteration 2 (SPEC 12.10, D13) with numbat's tree path:
per-cell CNV posteriors, a maximum likelihood perfect phylogeny, a
simplified mutation history, clones from that history.

The objective is ScisTree's (Wu 2020, Sec 2.1, Eq. 1-2). The search runs in
mutation-tree space with SCITE moves (Jahn 2016, Methods), greedy, cells
attached to their best node. numbat's tree step (all-pairs distances,
UPGMA/NJ, NNI on a cell tree) is the reported bottleneck and the part we do
not port. Targets: `n` from 1e4 to 1e6, `m` up to about 100.

## 1. Input: the P matrix (N/R/main.R:486-512)

numbat builds P once per iteration, after the per-cell posteriors:

1. Rows of `joint_post` with `cnv_state != 'neu'`, `avg_entropy < max_entropy`
   (0.5) and `LLR > min_LLR` (5) (N/R/main.R:488-490). `avg_entropy` is
   `mean_c H2(p_cnv)` per segment, computed on the joint `p_cnv` **before**
   multi-state expansion (N/R/main.R:464-470), so expanded rows inherit
   their segment's value. `LLR` is the consensus segment's (`segs_consensus`).
2. If no row is left, numbat stops with a message (N/R/main.R:492-495).
3. Multi-state segments were already expanded by `expand_states`
   (N/R/main.R:1740-1780): one site per `(segment, state)`, named
   `<seg>_<state>`, with `p_cnv = p_<state>`. Each expanded state is its own
   site in the tree.
4. Clamp: `p = min(max(p_cnv, 1e-10), 1 - 1e-10)` (N/R/main.R:502-506).
5. Cast to cells x sites; a missing `(cell, site)` is `0.5`
   (N/R/main.R:507). The fill is not clamped (0.5 needs none). Rows are
   cells with at least one filtered row, which is every cell in practice:
   `exp_post` has a row per cell and non-neu segment.

**Ours:** `P` is SPEC 12.9's joint `p_cnv` (tier 1) or SPEC 8's floored
`p_cnv` (tier 0, D7), after SPEC 8.8 expansion, filtered by SPEC 8.7's
confident-CNV rule. Same clamp, same fill. If no site is left, the tree stage
is skipped as in SPEC 10 step 7 and every cell is normal. Site order:
consensus segment order, then state order of SPEC 8.8. Cell order: input
order. Neither order changes the result except through tie-breaks, which
this spec fixes.

Per entry, computed once, stored as `CnvFloat` (`f32` default):

- `a_cs = ln(1 - p_cs)`
- `w_cs = ln p_cs - ln(1 - p_cs)` (log-odds; `|w| <= 23.03` after the clamp)
- `B_c = sum_s a_cs`, kept in `f64`.

Memory: `n x m` values of `w`, 400 MB at 1e6 x 100 in `f32` (arithmetic).
`a` is not stored: only `B_c` and the per-site column sums `C_s = sum_c a_cs`
(f64) are needed.

## 2. Likelihood

### 2.1 ScisTree (Wu 2020, Sec 2.1 and 2.3)

Binary cell tree `T_cell` with the cells as leaves. A genotype matrix
`G in {0,1}^(n x m)` is consistent with `T_cell` if each site's mutant cells
are exactly the leaves under one node of `T_cell` (infinite sites, perfect
phylogeny). Eq. 1: maximise `prod_{c,s} P(G_cs)` over consistent `G`, where
`P(1) = p_cs`, `P(0) = 1 - p_cs`. Eq. 2: the maximum factorises per site,

`ln L_s(T_cell) = max_v [ sum_{c in leaves(v)} ln p_cs + sum_{c notin leaves(v)} ln(1 - p_cs) ]`
`               = C_s + max_v sum_{c in leaves(v)} w_cs`

over all nodes `v` of `T_cell`, root included (all cells mutant). Algorithm 1
computes it in `O(n)` per site with ratios `q_v = q_left q_right` bottom up;
in log space that is a subtree sum of `w`. The tree likelihood is
`sum_s ln L_s`, `O(nm)` per tree (Wu 2020, Sec 2.3). Every site sits on some
node, so every site has at least one mutant cell.

### 2.2 Mutation tree (Jahn 2016, Methods)

A mutation tree `T` is a rooted tree on `m + 1` nodes: node `0` is the root
and carries no site (Jahn 2016: "an empty node is used to indicate the
root"); node `s` (`1..m`) carries site `s`. `anc(v)` is the set of sites on
the path from the root to `v`, `v` included.

A cell attached to `v` has genotype `G_cs = 1` iff `s in anc(v)`. Its log
score:

`S_c(v) = B_c + A_c(v)`, `A_c(0) = 0`, `A_c(v) = A_c(parent(v)) + w_{c,v}`.

Tree score with maximum attachment (Jahn 2016, Eq. 15-17, ML variant):

`F(T) = sum_c max_v S_c(v) = sum_c B_c + sum_c max_v A_c(v)`

Each cell's best node is independent of the others, so the inner max is per
cell. Cost `O(nm)` per tree.

### 2.3 Max, not sum

Jahn 2016 offers both: maximise over attachments (Eq. 15-17) or marginalise
them (Eq. 5, 13, `sum_v exp S_c(v)`), the latter reported to help MCMC
convergence. ScisTree maximises (Eq. 1-2). **We use max**:

1. It is ScisTree's objective, so it is numbat's objective (2.4).
2. The incremental gains of section 4 rest on `max` over contiguous DFS
   ranges. The sum would need range sums of `exp(A)`, with a shift per cell
   to stay in range, which is more work and loses the O(1) prefix/suffix
   trick for the complement of two ranges (ours).
3. Downstream (section 6) needs a hard cell placement, not a mixture.

### 2.4 Equivalence of the two objectives (derivation ours; Zimmermann 2026 states it)

Zimmermann et al. 2026 (SCITE-RNA) state that, for per-entry likelihoods,
cell-tree and mutation-tree spaces have a one-to-one correspondence of
likelihood equivalence classes. Our derivation, for this objective:

- For any genotype `G`, `sum_{c,s} ln P(G_cs) = sum_s C_s + sum_s sum_{c in M_s} w_cs`
  with `M_s` the mutant cells of site `s`. The objective depends on `G` only
  through the family `{M_s}`.
- ScisTree: `max_{T_cell} max_{G consistent}` ranges over all families
  `{M_s}` that are **laminar** (any two sets nested or disjoint) with every
  `M_s` non-empty. Clades of a binary tree are laminar; any laminar family
  of non-empty sets is contained in the clades of some binary tree (resolve
  each set's children arbitrarily).
- Mutation tree: `max_T max_attachment` gives `M_s = cells attached in sub(s)`.
  These are laminar. Conversely, any laminar family is realised: order the
  sites by inclusion (equal sets as a chain in any order), parent of `s` =
  the site with the smallest set strictly containing `M_s` or equal and
  earlier in the chain, root if none; attach each cell to the deepest site
  whose set contains it, root if none. Empty `M_s` are allowed here.
- Hence `max_T F(T) >= max_{T_cell} sum_s ln L_s(T_cell)`, with equality
  unless some site's best set is empty. A site whose best set is empty is
  better called absent everywhere; section 6.1 drops it ("unplaced").

Global optima coincide (up to unplaced sites); local optima of two different
searches do not. Mutation trees are not unique per cell tree, but `F` is a
function of the laminar family only, so equal-family trees tie.

## 3. Search

### 3.1 Moves (Jahn 2016, Methods; nested subtree swap excluded, ours)

On non-root nodes:

1. **Prune and reattach** `(u, q)`: cut `u` from its parent, make `q` its
   parent. `q` is any node outside `sub(u)`, root included, `q != parent(u)`.
2. **Swap labels** `{x, y}`: exchange the sites carried by `x` and `y`,
   topology fixed. Jahn 2016 adds this for linear chains, which prune and
   reattach crosses only through worse trees.
3. **Swap subtrees** `{u, v}`, `sub(u)` and `sub(v)` disjoint,
   `parent(u) != parent(v)`: exchange their parents. Jahn 2016 also swaps
   nested subtrees with a special rule given in its supplement, which was
   not retrieved; we leave nested swaps out.

### 3.2 Acceptance: deterministic greedy, not MCMC (ours)

SCITE runs MCMC: one random proposal per step, `O(nm)` to score it, and
Jahn 2016 estimates `O(m^2 ln m)` steps to converge in our notation (their
`n` is mutations). Every step reads all of `w`. At 1e6 cells that is one
400 MB pass per proposal, most of them rejected.

Greedy best-move-per-anchor amortises one pass over the cells across every
candidate that shares an anchor (section 4): `O(nm)` per anchor buys about
`3m` scored candidates. SCITE-RNA also searches greedily (random-scan
prune and reattach, per our survey of the paper). We do not need a
posterior over trees; numbat uses one ML tree. So:

1. Sweep: draw a permutation of the anchors `1..m` from the seeded RNG.
2. For each anchor `u` in that order, score every candidate move anchored
   at `u` (4.2): all `(u, q)` prune-reattach, all `{u, y}` label swaps and
   all `{u, v}` subtree swaps with `y`, `v` later than `u` in DFS preorder
   (each unordered pair scored once per sweep from its earlier endpoint).
3. Take the candidate with the largest gain `Delta F`. Ties: prune-reattach,
   then label swap, then subtree swap; within a family the smallest partner
   node id.
4. Apply it iff `Delta F > min_gain` (default `1e-6` nats, ours). Rebuild the
   DFS order (`O(m)`).
5. Stop when a sweep applies no move or after `max_sweeps` sweeps (default
   100, ours; numbat's NNI cap `max_nni` is also 100, N/R/main.R:70).

Each applied move raises `F` strictly by more than `min_gain` and the tree
space is finite, so the search terminates.

### 3.3 Initialisation (ours; no `n x n` matrix)

numbat seeds NNI with UPGMA and NJ on Euclidean distances of `rbind(P, 0)`
and keeps the better scoring one (N/R/main.R:518-550). That is `n^2 / 2`
distances: 2 TB in `f32` at 1e6 cells (arithmetic). We drop it.

**Greedy insertion seed:**

1. Order sites by mutant mass `sum_c p_cs`, descending; ties by site index.
2. Start from the root alone. Per cell keep `best_c = max_v A_c(v)` over the
   nodes inserted so far (`0` at the start).
3. Insert each site `s` as a new leaf under the node `q` that maximises
   `sum_c max(0, A_c(q) + w_cs - best_c)`. Ties: smallest `q`. Update `A`
   and `best`.

Cost `O(n m^2)` in total, one `O(n k)` pass at step `k`.

Options: `n_restarts` (default 0) extra climbs from seeded random trees
(uniform random parent among earlier sites in a random site order), and the
star tree (every site a child of the root). The highest final `F` wins; ties
go to the greedy seed. Whether restarts earn their cost is unmeasured
(section 8).

### 3.4 Determinism

- Cells are processed in fixed blocks of `TREE_BLOCK` cells (const, ours,
  e.g. 4096), independent of the thread count. Each block returns its gain
  vector in `f64`; blocks are reduced in block order. Never `.sum()` on a
  parallel iterator.
- One seeded RNG for anchor permutations and restarts. Use the generator
  the crate already uses; if there is none, open question 9.5.
- All ties fixed as stated. Same input and seed give the same tree at any
  thread count.

### 3.5 Final attachment

After the search, attach each cell (not group, see 5) to
`argmax_v S_c(v)`. Ties: smallest DFS preorder index (fewer mutations
first). `O(m)` per cell, one DFS over the tree.

## 4. Complexity and incremental updates

Paper statements: ScisTree `O(mn)` per tree, `O(n)` trees per NNI
neighbourhood, `O(mn^2 N)` for the search with `N` rounds (Wu 2020,
Sec 2.3-2.4). SCITE `O(mn)` per tree and `O(n^2 ln n)` steps in its notation
(Jahn 2016). Everything below is **our derivation and unmeasured**.

### 4.1 Per-cell arrays for one anchor

Write the nodes in DFS preorder `o_0 = 0, o_1, ..., o_m`; `sub(v)` is the
contiguous range `[tin(v), tout(v))`. For a cell `c` and the current tree:

- `A[i] = A_c(o_i)`, one pass in preorder.
- `M[v] = max_{x in sub(v)} A_c(x)`, bottom up.
- `pre[i] = max(A[0..=i])`, `suf[i] = max(A[i..])`.
- `cur = pre[m]`, the cell's current best.

For anchor `u` with range `[l, r)`:

- `in = M[u]`, `out = max(pre[l-1], suf[r])` (`l >= 1` because `u` is not
  the root; `suf[m+1] = -inf`).
- Masked arrays with `sub(u)` set to `-inf`: `pre'`, `suf'` (`O(m)`), for
  the max outside `sub(u)` and another range.
- Inner arrays over `[l, r)` only: `ipre`, `isuf` (`O(|sub(u)|)`), for the
  max inside `sub(u)` but outside a nested range.

All in `f64`, from `w` in `CnvFloat`. `O(m)` per cell per anchor.

### 4.2 Gain of each candidate, per cell, `O(1)`

A move adds a per-cell constant to `A` on one or two DFS ranges and leaves
the rest. New best minus `cur`:

- **Prune-reattach `(u, q)`**, `q` outside `sub(u)`: everything in `sub(u)`
  shifts by `d = A_c(q) - A_c(parent(u))` (both unchanged by the move).
  `gain_c = max(out, in + d) - cur`.
- **Label swap, disjoint `{x, y}`**: `sub(x)` shifts by `w_{c,y} - w_{c,x}`,
  `sub(y)` by the opposite. With `z = max(pre'[tin(y)-1], suf'[tout(y)])`
  (outside both): `gain_c = max(z, M[x] + w_y - w_x, M[y] + w_x - w_y) - cur`.
- **Label swap, nested `y in sub(x)`**: nodes in `sub(y)` keep both sites on
  their path, unchanged. Only `sub(x) \ sub(y)` shifts, by
  `w_{c,y} - w_{c,x}`. With `k = max(ipre[tin(y)-1], isuf[tout(y)])` (inside
  `sub(x)`, outside `sub(y)`; `-inf` if empty):
  `gain_c = max(out, M[y], k + w_y - w_x) - cur`.
- **Subtree swap `{u, v}`**, disjoint: `sub(u)` shifts by
  `e = A_c(parent(v)) - A_c(parent(u))`, `sub(v)` by `-e`. With `z` as above:
  `gain_c = max(z, M[u] + e, M[v] - e) - cur`.

`Delta F = sum_c gain_c`. Validity of a prune-reattach target and of a
disjoint pair is a range test on `tin`/`tout`.

### 4.3 Cost

- Per anchor: `O(m)` setup plus about `3m` candidates at `O(1)`, per cell:
  `O(nm)`. Accumulators: `3(m + 1)` `f64` per block.
- Per sweep: `O(n m^2)`. At `n = 1e6`, `m = 100`: about `3e10` candidate
  evaluations plus `~6e10` setup operations (arithmetic, unmeasured).
- Applying a move: `O(m)` to relink and rebuild the preorder.
- Seed: `O(n m^2)`. Final attachment: `O(nm)`.
- Memory: `w` (`4nm` bytes), `B` (`8n`), per-thread scratch `O(m)`, per-block
  accumulators. No `n x n` anything.

For scale only (not a benchmark): numbat's NNI per Wu 2020 is
`O(m n^2)` per round, about `1e14` at 1e6 x 100 before constants.

Implementation options, each to be measured before it is kept
(`docs/PERFORMANCE.md`): caching `A` for all cells across rejected anchors
(`n(m+1)` `f32`, saves the preorder pass, not the asymptotic cost); SIMD
over candidates in `src/utils/simd.rs`.

## 5. Compression (optional, experiment-gated)

Off by default. Kept only if the experiment of 5.4 passes.

### 5.1 Groups

Features: the rows `w_c` (log-odds, length `m`). One level of milk-rs
(`milk_level`, README: returns the radius, representatives and assignment),
metric `MilkDist::Euclidean`, radius from a low percentile of sampled
pairwise distances (`percentile`, e.g. 0.01 to 1 %). Every member lies
within radius `tau` of its representative after milk's second sweep
(README, steps 3-4). The README notes level 0 costs `n x G` distances for
`G` groups, so a small radius (large `G`) makes milk itself expensive.

Radius 0 special case, exact and free of milk: hash rows of the clamped
`P` and merge identical rows. Confident cells clamped at `1e-10` or
`1 - 1e-10` on every site collapse this way. Run it as the baseline.

### 5.2 Sufficient statistics

Per group `g`: `W_gs = sum_{c in g} w_cs` (`f64`), `B_g = sum_{c in g} B_c`,
size `n_g`. Group score at `v`: `B_g + sum_{s in anc(v)} W_gs`, so
section 3 and 4 run unchanged with `n` replaced by `G` and `w` by `W`
(store `W` in `f64`). `F_grp(T) = sum_g max_v (...)`.

### 5.3 What is exact and what is not (derivation ours)

- `F_grp(T) <= F(T)` for every `T` (max of a sum <= sum of maxima). Equality
  iff each group has a node that is optimal for all its members at once,
  that is, the members share an attachment.
- Bound: with representative `r(c)` and `d_c = ||w_c - w_{r(c)}||_1`,
  `F(T) - F_grp(T) <= 2 sum_c d_c =: 2D` for every `T`. Proof: let `v_r`
  maximise `A_r`; `|A_c(v) - A_r(v)| <= d_c` for all `v`, so
  `max_v A_c(v) - A_c(v_r) <= 2 d_c`; and `F_grp` at its own maximiser is at
  least its value at `v_r`.
- So a tree that is globally optimal for `F_grp` is within `2D` of the true
  optimum of `F`. Hill climbing gives no global guarantee in either case.
- milk-rs offers no L1 metric; `||x||_1 <= sqrt(m) ||x||_2` gives
  `d_c <= sqrt(m) tau`. Report `D` exactly (`O(nm)`), not the loose bound.
- What is approximated: the search objective, hence possibly the tree. Not
  approximated: everything after the search (5.4).

### 5.4 Undoing it

1. Final attachment (3.5) per cell against the tree found on groups:
   `O(nm)`.
2. Optional `polish_sweeps` (default 0) full-cell sweeps from that tree.
3. Section 6 runs on per-cell attachments and per-cell `l_matrix`, so the
   clone stage never sees groups.

### 5.5 The gating experiment

- Data: simulated `P` with planted mutation trees (8.1), `n = 1e5`,
  `m in {10, 30, 100}`, 5 replicate seeds per setting, both noise levels of
  8.1.
- Arms: no compression; radius 0 (exact dedup); milk percentiles
  `{0.01, 0.1, 1}` %.
- Record per arm: `G`, milk time, search time, sweeps, total time,
  `D`, `F` of the final per-cell tree minus `F` of the uncompressed run, and
  the 8.2 metrics.
- Pass (proposed, owner to confirm, 9.3): for some percentile, clone ARI
  within 0.01 and mutation placement accuracy within 0.01 of the
  uncompressed arm on every setting, and end-to-end time at least 2x lower.
  Fail: compression stays out and section 5 is deleted.

## 6. From tree to clones (numbat glue)

numbat after the search (N/R/main.R:557-605):
`get_gtree(treeML, P, n_cut, max_cost)` (N/R/trees.R:101-120) calls
`get_tree_post` (N/R/trees.R:75-89: scistreer `score_tree(..., get_l_matrix = TRUE)`
and `annotate_tree`), scistreer `get_mut_graph`, `simplify_history`,
`label_genotype`, scistreer `mut_to_tree`, `mark_tumor_lineage`. Then
`get_mut_graph(gtree) %>% label_genotype()` again for `G_m`
(N/R/main.R:559), `get_clone_post` (N/R/main.R:1022-1109), and the groups
for the next iteration (N/R/main.R:589-605).

What crosses the scistreer boundary, as numbat uses it:

| scistreer output | how numbat uses it | ours |
|---|---|---|
| `score_tree(...)$l_tree` | seed choice (N/R/main.R:527, 536) | `F(T)` (2.2); no seeds to choose between |
| `score_tree(...)$l_matrix` | node x site matrix, rows = every cell-tree node; only differences within a column are read (`get_move_cost`, N/R/trees.R:295-306) | `Lw` (6.2) on mutation-tree nodes |
| `annotate_tree`, `get_mut_graph` | a graph: vertex 1 is the root with label `''`; vertex attrs `label` (comma-joined sites), `node` (cell-tree node where the sites sit), `id`; edge attrs filled by numbat's `label_edges`/`transfer_links` | `MutGraph` (6.1) |
| `mut_to_tree` | puts `GT`, `clone` on cell-tree nodes, `leaf` flag | per-cell vertex (6.4) |
| `perform_nni` | ML cell tree | section 3 |

### 6.1 Mutation graph from our tree (ours, replaces `annotate_tree` + `get_mut_graph`)

Input: final `T` and per-cell attachment `a(c)` (3.5).
`cells(v) = {c : a(c) in sub(v)}`.

1. **Unplaced sites:** a node `v != 0` with `cells(v)` empty: drop
   `sub(v)` (all of it is empty). Those sites join no genotype.
2. **Equal sets:** a non-root node `u` with no cell attached and exactly one
   child `x` has `cells(u) = cells(x)`; ScisTree would place both sites on one
   cell-tree node. Merge `u` into `x`: the label is the union, `node = x`,
   parent is `parent(u)`. Repeat to a fixed point.
3. Vertices: root (label empty, `node = 0`) plus the remaining nodes, each
   with `label` (a set of sites) and `node` (the original mutation-tree node
   whose `cells` it stands for). Edges: parent to child.

### 6.2 `l_matrix` (ours, replaces `score_tree$l_matrix`)

By Wu 2020 Alg. 1, the per-site, per-node quantity is the log probability of
placing site `s` at a node: `C_s + sum_{c in cells(v)} w_cs`. numbat only
reads `l[ori, s] - l[tar, s]` for one `s` (N/R/trees.R:305), so `C_s`
cancels and we store

`Lw[v, s] = sum_{c in cells(v)} w_cs`, `v` over the `m + 1` original nodes.

Compute `R[v, s] = sum_{c : a(c) = v} w_cs` in one pass (`O(nm)`, per block,
fixed-order reduction), then subtree sums bottom up (`O(m^2)`). Always per
cell, also when 5 ran. `Lw[0, s] = sum_c w_cs` is "all cells mutant".

Our assumption, not checkable without reading scistreer: its `l_matrix` is
this quantity up to a per-site constant. That follows from the paper and
from how numbat uses it, and the constant cancels.

### 6.3 `simplify_history` (N/R/trees.R:258-334; `contract_nodes` 206-250)

Parameters: `max_cost = tau * n_cells` with `tau = 0.3`
(N/R/main.R:71-72; `n_cells` = columns of the count matrix, all cells, never
groups), `n_cut = 0`. If `n_cut > 0`, `max_cost = Inf`.

Repeat at most `|E|` times (the initial edge count):

1. For every edge `p -> x`:
   - `up = sum_{s in label(x)} (Lw[node(x), s] - Lw[node(p), s])`: cost of
     moving `x`'s sites up onto `p`'s cell set.
   - `down = sum_{s in label(p)} (Lw[node(p), s] - Lw[node(x), s])`, but
     `Inf` if `p` has more than one child (N/R/trees.R:327) or `label(p)` is
     empty (the root, N/R/trees.R:297-299).
   - **Deviation DT4:** `up = Inf` when `p` is the root.
2. Take the smallest cost over all edges and both directions. numbat sorts
   all `up` rows then all `down` rows in igraph edge order and takes the
   first minimum. Ours: ties go to `up` before `down`, then to the child
   with the smaller clone id from the current 6.4 numbering (DT5).
3. If `cost < max_cost` and `|E| > n_cut`, contract; otherwise stop.
   - `up`: merge `x` into `p`. Label `label(p) ∪ label(x)`, `node = node(p)`,
     `x`'s children become `p`'s children.
   - `down`: merge `p` into `x`. Label `label(p) ∪ label(x)`,
     `node = node(x)`, parent `parent(p)`, children `x`'s children (`p` had
     only `x`).

A cost can be negative (sites fit better at the other position); it is then
always taken.

Merging keeps the vertex cell sets laminar and consistent with the original
tree: every `node` is an original mutation-tree node, and graph ancestry
matches tree ancestry of the `node`s (ours, follows from the two contraction
rules).

### 6.4 `label_genotype` (N/R/trees.R:150-173) and cell placement (replaces `mut_to_tree`)

- `GT(v)` = union of `label` along the path from the root to `v`. The root's
  `GT` is empty (normal).
- `clone(v)`: preorder rank from the root, root = 1. numbat walks children
  in igraph vertex order; ours walks them by the smallest site index in
  their label (DT5). Labels only, no effect on probabilities.
- A cell's vertex is the deepest vertex whose `node` is an ancestor-or-self
  of `a(c)` in the original tree. This is the clone a cell sits in on the
  tree; `get_clone_post` reassigns cells anyway (6.6).

### 6.5 `mark_tumor_lineage` (N/R/trees.R:21-67)

numbat, on the cell tree: for each node carrying a site, burden = sum over
the leaves at or below it of the number of sites in the leaf's `GT`
(`str_count(GT, ',') + 1`, 0 for `''`). Tumour root = first node with the
largest burden. Nodes at or below it are `tumor`, all others `normal`
(`bfs_rank` from the tumour root; unreachable nodes are `NA`, hence normal).

Ours:
- `burden(v) = sum_{c : vertex(c) in sub(v)} |GT(vertex(c))|` for every
  non-root vertex.
- Tumour root = argmax burden, ties to the smallest clone id (DT6).
- `compartment(v) = tumour` iff `v` is in the subtree of the tumour root.
- No non-root vertex: no tumour; every clone is normal.

Consequences worth knowing (derived): an ancestor's burden is at least its
descendant's, so the tumour root is always a child of the root. A second
child of the root with its own CNVs is `normal` by compartment, and its
cells count towards `p_cnv < 0.5` (6.6). That is numbat's behaviour and we
keep it.

### 6.6 `get_clone_post` (N/R/main.R:1022-1109)

On our graph:

1. Clones: every vertex, with `GT`, `clone`, `compartment`. numbat adds the
   normal genotype `''` as clone 1 if absent (N/R/main.R:1035-1038); with
   DT4 the root is always present, so this never fires.
2. Prior: `0.5` for `GT` empty, `0.5 / (n_GT - 1)` otherwise, `n_GT` = number
   of distinct genotypes (= vertices; non-root labels are non-empty so all
   `GT` differ).
3. Sites in the sum: those in any `GT`. Per cell and clone,
   `l_x(c, k) = sum_s [s in GT_k] Z_cnv_x(c, s) + [s notin GT_k] Z_n_x(c, s)`
   over the expression rows (SPEC 8, floored, after 8.8: for an expanded
   site `Z_cnv = Z_<state>`); `l_y` the same over the allele rows (SPEC 12.9).
   A missing row adds nothing; a missing side is 0.
4. `Z = ln prior + l_x + l_y`, `p = softmax_k Z`; `p_x`, `p_y` from
   `ln prior + l_x` and `ln prior + l_y` alone.
5. `clone_opt = argmax p` (first on ties, in clone order), `GT_opt`, `p_opt`.
6. `p_cnv = sum of p over tumour-compartment clones`; `p_cnv_x`, `p_cnv_y`
   likewise; `compartment_opt = tumour` iff `p_cnv > 0.5`. Normal cells for
   the next iteration: `p_cnv < 0.5` (N/R/main.R:565).

This is SPEC 9 / 12.10 with tree genotypes and tree compartments in place
of leaf-cluster genotypes and "every non-empty genotype is tumour".

### 6.7 Groups for the next iteration (N/R/main.R:589-605)

numbat rebuilds `G_m` from the final cell tree (scistreer `get_mut_graph`,
N/R/main.R:559). We take the simplified graph of 6.3 with 6.4's labels.

- `subtrees`: one group per vertex `v` (in clone order), the cells whose
  `clone_opt` lies in `sub(v)`. The root's group is all cells. Kept if
  `size > min_cells` at the start of the next iteration (N/R/main.R:287).
- `clones`: one group per `clone_opt`. Kept if `size > min_cells`
  (N/R/main.R:377). These are the leaf bulks of SPEC 10 step 8, and the
  groups of numbat's final clone pass (N/R/main.R:623-656).

## 7. What it replaces in SPEC.md

- **SPEC 9 / D8:** with tier 2 on, the genotypes are 6.4's vertex `GT`s and
  tumour clones are 6.5's tumour compartment, not leaf-cluster genotypes.
  The formula is unchanged. D8 stays as the path when the tree stage is off
  (tier 0 and 1).
- **SPEC 12.10 / D13:** iteration 2 regroups by tree clades (6.7), which is
  numbat's behaviour. D13 is retired when tier 2 is on.
- **SPEC 10:** new step 9b between per-cell posteriors and the clone
  posterior: build `P` (1), search (3), graph and simplify (6.1-6.5).

Proposed SPEC 11 entries (temporary ids `DT*`, to be renumbered when merged
into SPEC.md; another session is editing SPEC.md):

| id | what | why |
|---|---|---|
| DT1 | ML tree searched as a mutation tree (prune-reattach, label swap, disjoint subtree swap; greedy best per anchor) instead of NNI on a cell tree; graph positions are mutation-tree nodes, not cell-tree nodes | same objective at the optimum (2.4); `O(n m^2)` per sweep against `O(m n^2)` per NNI round; local optima differ, so clones need not match numbat's |
| DT2 | greedy insertion seed; no UPGMA/NJ seed | the seeds need `n^2/2` distances |
| DT3 | sites with no mutant cell allowed in the search and dropped from the graph (6.1) | ScisTree always puts a site on >= 1 cell; an empty set is the honest answer for a site present nowhere |
| DT4 | `simplify_history` never merges into the root | numbat documents that the normal clone is always kept (N/R/trees.R:94); merging into the root gives the root a non-empty `GT` and breaks the normal prior |
| DT5 | child order by smallest site index; `simplify_history` ties up before down, then clone id | numbat's order comes from igraph vertex and edge ids set inside scistreer; labels and exact ties only |
| DT6 | tumour root ties to the smallest clone id | numbat takes the first in scistreer's node order |
| DT7 | optional cell-axis compression (5) | only if 5.5 passes |

## 8. Validation

No numbat oracle: numbat imports scistreer, so it is never installed
(PROVENANCE.md).

### 8.1 Simulation with planted trees

1. Planted mutation tree on `m` sites: random tree, then contract edges to
   `K in {3, 6, 12}` clones, plus a normal clone; clonal trunk sites
   included (root child with all tumour cells below).
2. Clone fractions from a Dirichlet, normal fraction in `{0.1, 0.5}`.
3. Per entry: true genotype `g`; `logit p ~ N(+mu, sigma)` if `g = 1`,
   `N(-mu, sigma)` if `g = 0`; two noise levels (high and low signal, `mu`
   and `sigma` to be fixed by matching the `p_cnv` histograms of a real run,
   9.4). A fraction of entries at `p = 0.5` (missing). Clamp as in 1.
4. Second stage, once the first passes: counts simulated with planted CNVs
   through SPEC 8 / 12.9, to get realistic correlation in `P`.

### 8.2 Metrics

- `F(found) - F(planted)` (planted tree with best attachment). Negative means
  a search failure; positive is fine (noise).
- Clone ARI: `clone_opt` (6.6) against the planted clone.
- Mutation placement: per site, F1 between the found and planted mutant cell
  sets; and the fraction of site pairs whose relation (ancestor, descendant,
  different lineage) matches.
- Tumour/normal accuracy of `compartment_opt`.
- Sweeps, moves applied per family (do label and subtree swaps ever win?).

### 8.3 Exact checks

- Incremental gains (4.2) equal a full recompute of `F` after the move, for
  random trees and moves (unit test).
- `m <= 5`: enumerate all `(m+1)^(m-1)` labelled trees on `m + 1` nodes rooted at 0
  (Cayley), check the search finds the max on random small instances, and
  count how often it does not.
- Equivalence (2.4): for small `n`, ScisTree's `sum_s ln L_s` on a binary
  resolution of the found tree equals `F` when no site is unplaced.
- Determinism: identical tree and outputs at 1, 4 and all threads.
- Glue oracle: 6.3-6.6 are MIT numbat R. Build an `igraph` mutation graph
  with `label`, `node`, `id` vertex attributes ourselves, an `l_matrix` from
  our `Lw`, and run numbat's `label_edges`, `transfer_links`,
  `simplify_history`, `label_genotype`, `get_clone_post` from
  `reference/` (needs igraph, tidygraph, dplyr in `reference/.rlib`; see 9.6).

### 8.4 Timings to report (docs/PERFORMANCE.md, quiet machine)

`n in {1e4, 1e5, 1e6}` x `m in {10, 30, 100}`: seed time, time per sweep,
sweeps, search total, graph and simplify, clone posterior, peak memory;
1 thread and all threads. Stage split first, then any optimisation.

## 9. Decisions and open questions

Decided by the owner, 2026-12-05:

1. **Up-move into the root (DT4):** forbidden. The normal clone is always
   kept; the tumour/normal call depends on it.
2. **Restarts:** `n_restarts = 0` by default, a parameter. Revisit with
   synthetic and real data.
3. **Gate thresholds** for compression (5.5): clone ARI and mutation
   placement within 0.01 of the uncompressed run, at least 2x faster end to
   end, and peak memory reported.
4. **Simulation noise** (8.1): set by hand for now, calibrated once a real
   allele run exists (tier 1 M3).
5. **RNG:** reuse the seeded generator a sibling crate (bonsai-rs, milk-rs)
   already depends on; no new crate. Check which before implementing.

6. **Oracle for the glue (section 6):** numbat's MIT glue is run in R on
   small hand-built trees to produce fixtures. igraph (GPL-2+) and
   tidygraph are already in the system R library and are run, never read;
   PROVENANCE says so.
7. **Compression features:** raw log-odds by default (the bound of 5.3
   holds). The clip is a parameter, and the gating experiment (5.5) runs
   raw, `+-10` and `+-5`.

## 10. References

- Wu Y. (2020) Accurate and efficient cell lineage tree inference from noisy
  single cell data: the maximum likelihood perfect phylogeny approach.
  *Bioinformatics* 36(3):742-750. https://doi.org/10.1093/bioinformatics/btz676
- Jahn K, Kuipers J, Beerenwinkel N. (2016) Tree inference for single-cell
  data. *Genome Biol* 17:86. https://doi.org/10.1186/s13059-016-0936-x
  (PMC4858868)
- Zimmermann N, Sun X, Hård J, Kuipers J, Beerenwinkel N. (2026) Phylogenetic
  tree inference from single-cell RNA sequencing data with SCITE-RNA.
  *Genome Biol*. https://doi.org/10.1186/s13059-026-04123-w (preprint
  https://doi.org/10.1101/2025.09.04.674140)
- Zhang H, Zhang Y, Gao T, Wu Y. (2025) ScisTree2. *Genome Res*
  35(12):2781-2791. https://doi.org/10.1101/gr.280542.125
- Gao T et al. (2023) Haplotype-aware analysis of somatic copy number
  variations from single-cell transcriptomes. *Nat Biotechnol* 41:417-426.
  https://doi.org/10.1038/s41587-022-01468-y
- Kiyota, Lee, Yao, Yachie (2026) Global tree encoding of atlas-scale
  single-cell genomics (MILK). bioRxiv.
  https://doi.org/10.64898/2026.08.31.747971 ; milk-rs README and
  docs/COMPARISON.md (MIT).
- Gusfield D. (1991) Efficient algorithms for inferring evolutionary trees.
  *Networks* 21:19-28. https://doi.org/10.1002/net.3230210104
