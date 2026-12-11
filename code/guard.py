"""Checks that make failures visible: non-finite values, unconverged fits and dropped values are raised or counted."""

import atexit
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


class SilentFailure(RuntimeError):
    pass


class Audit:
    def __init__(self, name):
        self.name, self.total, self.bad, self.notes = name, {}, {}, []

    def add(self, what, total=1, bad=0):
        self.total[what] = self.total.get(what, 0) + int(total)
        self.bad[what] = self.bad.get(what, 0) + int(bad)

    def flag(self, what, note, total=0):
        self.add(what, total, 1)
        self.notes.append(f"{what}: {note}")

    def merge(self, d):
        for k, v in d.get("total", {}).items():
            self.add(k, v, d.get("bad", {}).get(k, 0))
        for n in d.get("notes", []):
            self.notes.append(n)

    def summary(self):
        return {
            "name": self.name,
            "total": dict(self.total),
            "bad": {k: self.bad.get(k, 0) for k in self.total},
            "notes": list(self.notes),
        }

    def report(self):
        s = self.summary()
        print(
            "audit "
            + self.name
            + ": "
            + "; ".join(f"{k} {s['bad'].get(k, 0)}/{v} affected" for k, v in s["total"].items())
            + (f"; {len(s['notes'])} notes" if s["notes"] else "")
        )


def finite(x, what):
    a = np.asarray(x, dtype=float)
    if not np.isfinite(a).all():
        raise SilentFailure(f"{what}: {int((~np.isfinite(a)).sum())}/{a.size} values are not finite")
    return x


DROPPED = {}


def keep_finite(v, what):
    """Drop None and NaN before summarising, counting what was dropped (reported at exit)."""
    v = list(v)
    k = [x for x in v if x is not None and np.isfinite(x)]
    d = DROPPED.setdefault(what, [0, 0])
    d[0] += len(v) - len(k)
    d[1] += len(v)
    return k


def _report_dropped():
    if DROPPED:
        print(
            "audit: None / NaN values dropped when summarising: "
            + "; ".join(f"{k} {a}/{b}" for k, (a, b) in DROPPED.items())
        )


atexit.register(_report_dropped)


def fit_lr(Z, y, C, stats, max_iter=2000):
    """Logistic regression that counts fits and unconverged fits in stats."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = LogisticRegression(C=C, max_iter=max_iter).fit(Z, y)
    stats["fit"] = stats.get("fit", 0) + 1
    stats["unconverged"] = stats.get("unconverged", 0) + int(any(issubclass(x.category, ConvergenceWarning) for x in w))
    return m
