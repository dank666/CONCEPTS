"""Formal concept analysis on bit masks: closed extents, intents and the concepts of a binary context."""


def intent_of(extent, attr_extents):
    """Attributes shared by all objects of the extent (bit mask)."""
    b = 0
    for m, e in enumerate(attr_extents):
        if extent & e == extent:
            b |= 1 << m
    return b


def all_extents(attr_extents, n_objects, cap=None):
    """All closed extents: intersections of the full set with attribute extents; None beyond cap."""
    full = (1 << n_objects) - 1
    closed = {full}
    for e in set(attr_extents):
        new = {x & e for x in closed}
        closed |= new
        if cap is not None and len(closed) > cap:
            return None
    return closed


def concepts(attr_extents, n_objects, cap=None):
    """All concepts {(extent, intent)} as bit masks."""
    exts = all_extents(attr_extents, n_objects, cap)
    if exts is None:
        return None
    return {(a, intent_of(a, attr_extents)) for a in exts}
