"""Chu-Liu-Edmonds maximum spanning arborescence with a single-root constraint.

UD trees have exactly one word attached to ROOT, but the unconstrained maximum tree may have several. decode()
then retries with each candidate as the only root and keeps the best-scoring tree: every word for sentences of up
to 100 words (exact), only the words the unconstrained tree put under ROOT for longer ones (fast; rarely matters).

scores[d, h] = score of head h for dependent d; node 0 is the artificial ROOT.
Returns heads (np.int64 array, heads[0] = -1).
"""
import numpy as np

NEG = -1e9


def _find_cycle(heads):
    """First cycle in a head array (heads[d] = head of d, 0 = ROOT) as a list of nodes, or None if it is a tree.
    Iterative DFS with three colours, so each node is visited once (O(n))."""
    n = len(heads)
    color = np.zeros(n, dtype=np.int8)  # 0 unvisited, 1 on stack, 2 done
    for start in range(1, n):
        if color[start]:
            continue
        path, v = [], start
        while v > 0 and color[v] == 0:  # follow heads until ROOT, a finished node, or a node on this path
            color[v] = 1
            path.append(v)
            v = heads[v]
        if v > 0 and color[v] == 1:  # came back to the current path: the cycle is from v's first visit on
            return path[path.index(v):]
        for p in path:
            color[p] = 2
    return None


def _cle(S):
    """Maximum spanning arborescence rooted at node 0 (no single-root constraint), recursive Chu-Liu-Edmonds.

    S[d, h] = score of head h for dependent d; row 0 and the diagonal must be NEG. Greedy: every node takes its best
    head; if that has a cycle, the cycle is contracted into one node c, scores into and out of c are recomputed, the
    smaller problem is solved recursively and the result expanded back (the cycle keeps all its arcs but one)."""
    N = S.shape[0]
    heads = S.argmax(1)
    heads[0] = -1
    cycle = _find_cycle(heads)
    if cycle is None:
        return heads
    cyc = np.array(cycle)
    in_cyc = np.zeros(N, dtype=bool)
    in_cyc[cyc] = True
    # contracted graph: the nodes not in the cycle (index i <-> node non[i]) + the cycle node c_node = M - 1
    non = np.where(~in_cyc)[0]  # includes 0
    M = len(non) + 1
    c_node = M - 1
    cyc_head_scores = S[cyc, heads[cyc]]
    cyc_score = cyc_head_scores.sum()
    S2 = np.full((M, M), NEG)
    S2[: M - 1, : M - 1] = S[np.ix_(non, non)]
    # cycle acting as head of non-cycle dependents
    sub = S[np.ix_(non, cyc)]  # (|non|, |cyc|)
    out_arg = cyc[sub.argmax(1)]
    S2[: M - 1, c_node] = sub.max(1)
    # non-cycle head entering the cycle: entering at cycle node v with head h replaces v's cycle arc, so its score
    # is S[v, h] - S[v, heads[v]] + the whole cycle's score
    enter = S[np.ix_(cyc, non)] - cyc_head_scores[:, None]  # (|cyc|, |non|)
    in_arg = cyc[enter.argmax(0)]
    S2[c_node, : M - 1] = enter.max(0) + cyc_score
    S2[0, :] = NEG
    np.fill_diagonal(S2, NEG)
    h2 = _cle(S2)
    # expand: arcs between non-cycle nodes as solved; a dependent of c gets its best cycle node as head; the cycle
    # keeps its arcs except at the node where the chosen entering arc comes in
    res = heads.copy()
    for i, d in enumerate(non):
        if d == 0:
            continue
        res[d] = out_arg[i] if h2[i] == c_node else non[h2[i]]
    j = h2[c_node]
    res[in_arg[j]] = non[j]
    return res


def tree_score(S, heads):
    """Sum of the arc scores of a tree (ROOT excluded)."""
    return float(S[np.arange(1, len(heads)), heads[1:]].sum())


def decode(scores):
    """Best single-root tree for an (N, N) score matrix (N = words + 1; see the module docstring) -> heads, int array
    of length N with heads[0] = -1. The input is not modified."""
    S = np.array(scores, dtype=np.float64)
    N = S.shape[0]
    if N <= 1:
        return np.array([-1])
    np.fill_diagonal(S, NEG)  # no self-loops
    S[0, :] = NEG             # ROOT has no head
    heads = _cle(S.copy())
    roots = np.where(heads[1:] == 0)[0] + 1
    if len(roots) == 1:
        return heads
    cands = range(1, N) if N <= 100 else roots
    best, best_s = None, -np.inf
    for r in cands:  # r is the only word allowed under ROOT
        S_r = S.copy()
        S_r[1:, 0] = NEG
        S_r[r, 0] = S[r, 0]
        h = _cle(S_r)
        s = tree_score(S, h)
        if s > best_s:
            best, best_s = h, s
    return best
