import itertools, numpy as np, sys
sys.path.insert(0, ".")
from udmono.mst import decode, tree_score

def is_tree(h):
    n = len(h)
    for i in range(1, n):
        seen, v = set(), i
        while v != 0:
            if v in seen: return False
            seen.add(v); v = h[v]
    return True

rng = np.random.default_rng(0)
for trial in range(400):
    n = rng.integers(2, 7)
    S = rng.normal(size=(n, n)) * 3
    best, bs = None, -1e18
    for hs in itertools.product(range(n), repeat=n - 1):
        h = (-1,) + hs
        if any(h[i] == i for i in range(1, n)) or not is_tree(h) or sum(x == 0 for x in hs) != 1: continue
        s = sum(S[i, h[i]] for i in range(1, n))
        if s > bs: bs, best = s, h
    got = decode(S)
    gs = tree_score(S, got)
    assert is_tree(list(got)) and sum(got[1:] == 0) == 1, (S, got)
    assert abs(gs - bs) < 1e-6, (trial, gs, bs, got, best)
print("mst ok")
