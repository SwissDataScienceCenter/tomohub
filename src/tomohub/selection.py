"""Selection: which Projections a Recipe uses, as an expression plus the explicit list it resolved to.

An expression is a list of clauses applied in order to the set of all indices:

    [{"op": "drop", "indices": [17]},            # take projection 17 out
     {"op": "keep", "parity": "even"}]           # then keep only the even-numbered ones

`op` is `keep` (restrict the current set to what the selector picks) or `drop` (remove what it picks).
Selectors (exactly one per clause): `indices` [i, ...]; `range` [start, stop] or [start, stop, step] (Python slice,
stop exclusive); `parity` "odd"|"even" of the projection index; `every` n (index % n == 0); `angle_window` [lo, hi]
degrees, lo inclusive, hi exclusive, compared to the Scan's angles modulo 360.
Nothing is ever selected out automatically; a person or the agent writes the expression.
"""
import numpy as np

from .errors import TomoHubError

SELECTORS = ("indices", "range", "parity", "every", "angle_window")


def _pick(clause: dict, n: int, angles, where: str) -> np.ndarray:
    keys = [k for k in clause if k != "op"]
    sel = [k for k in keys if k in SELECTORS]
    unknown = [k for k in keys if k not in SELECTORS]
    if unknown or len(sel) != 1:
        raise TomoHubError("bad_selector", f"clause needs exactly one selector, got {keys}", where,
                           f"use one of {list(SELECTORS)}")
    k = sel[0]
    v = clause[k]
    idx = np.arange(n)
    if k == "indices":
        v = np.asarray(v, dtype=int).ravel()
        bad = v[(v < 0) | (v >= n)]
        if bad.size:
            raise TomoHubError("index_out_of_range", f"indices {bad.tolist()} outside 0..{n - 1}", where,
                               f"projection indices run from 0 to {n - 1}")
        m = np.zeros(n, bool)
        m[v] = True
        return m
    if k == "range":
        if not (isinstance(v, (list, tuple)) and len(v) in (2, 3)):
            raise TomoHubError("bad_range", "range must be [start, stop] or [start, stop, step]", where, "e.g. [0, 100, 2]")
        m = np.zeros(n, bool)
        m[slice(*[int(x) for x in v])] = True
        return m
    if k == "parity":
        if v not in ("odd", "even"):
            raise TomoHubError("bad_parity", f"parity must be 'odd' or 'even', got {v!r}", where, "use 'odd' or 'even'")
        return (idx % 2 == (1 if v == "odd" else 0))
    if k == "every":
        if int(v) < 1:
            raise TomoHubError("bad_every", "every must be >= 1", where, "e.g. 4 keeps indices 0, 4, 8, ...")
        return idx % int(v) == 0
    # angle_window
    if angles is None:
        raise TomoHubError("no_angles", "this Scan has no angles to select by", where, "set the Scan's angles first")
    if not (isinstance(v, (list, tuple)) and len(v) == 2):
        raise TomoHubError("bad_window", "angle_window must be [lo, hi] in degrees", where, "e.g. [0, 90]")
    lo, hi = float(v[0]), float(v[1])
    a = np.mod(np.asarray(angles, float), 360.0)
    lo_m, hi_m = lo % 360.0, hi % 360.0
    return (a >= lo_m) & (a < hi_m) if lo_m < hi_m else (a >= lo_m) | (a < hi_m)


def resolve(expr, n: int, angles=None) -> np.ndarray:
    """Resolve an expression to a sorted int array of selected projection indices."""
    if expr is None or expr == []:
        return np.arange(n)
    if not isinstance(expr, (list, tuple)):
        raise TomoHubError("bad_selection", "a selection is a list of clauses", "selection", 'e.g. [{"op": "drop", "indices": [17]}]')
    cur = np.ones(n, bool)
    for i, clause in enumerate(expr):
        where = f"selection[{i}]"
        op = clause.get("op")
        if op not in ("keep", "drop"):
            raise TomoHubError("bad_op", f"op must be 'keep' or 'drop', got {op!r}", where, "use 'keep' or 'drop'")
        pick = _pick(clause, n, angles, where)
        cur = (cur & pick) if op == "keep" else (cur & ~pick)
    return np.flatnonzero(cur)


def describe(expr, n: int, angles=None) -> dict:
    """What the agent should see: the resolved list in compact form, not 1000 integers."""
    sel = resolve(expr, n, angles)
    dropped = np.setdiff1d(np.arange(n), sel)
    return {"n_total": n, "n_selected": int(sel.size), "dropped": dropped.tolist() if dropped.size <= 200 else {"count": int(dropped.size), "first": dropped[:20].tolist()},
            "expression": expr or []}
