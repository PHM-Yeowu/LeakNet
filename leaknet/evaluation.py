"""Performance measures of the candidate locations and of the detected leaks.

The output for a sample is three candidate locations, as fractions of the
length, with a score each, best first. A leak is located when a location lies
within TOL of it, where every location counts for one leak at most. A location
is a detected leak when its score reaches the threshold of the network, the
lowest score at which the precision on the validation set is PRECISION.
"""

import itertools

import numpy as np

from leaknet.samples import TOL

LARGE_LEAK, PRECISION = 0.3, 0.96


def match(locations, s):
    """Which leaks s (K,) the best 0, 1, 2 and 3 of the locations locate (4, K)."""
    K, right = len(s), np.abs(s[:, None] - locations) <= TOL
    found = np.zeros((4, K), bool)
    for n in range(1, 4):
        for order in itertools.permutations(range(max(K, n)), min(K, n)):
            hit = np.zeros(K, bool)
            for i, j in enumerate(order):
                leak, location = (i, j) if K <= n else (j, i)
                hit[leak] = right[leak, location]
            if hit.sum() > found[n].sum():
                found[n] = hit
    return found


class Counts:
    """Leaks of every sample and those that the best n locations locate."""

    def __init__(self, locations, scores, answers):
        self.scores = scores
        found, found_large, num_large, error = [], [], [], []
        for p in range(len(locations)):
            there = np.isfinite(answers["s"][p])
            s, large = answers["s"][p][there], answers["lam"][p][there] >= LARGE_LEAK
            hit = match(locations[p], s)
            num_large.append(large.sum())
            found.append(hit.sum(1))
            found_large.append(hit[:, large].sum(1))
            error += list(np.abs(s[large, None] - locations[p]).min(1))
        self.num_large = np.array(num_large)
        self.found, self.found_large = np.array(found), np.array(found_large)
        self.error = np.array(error)  # distance to the nearest location

    def find_threshold(self):
        """Lowest score at which the precision is PRECISION, inf for none."""
        gain = np.diff(self.found, axis=1).ravel()
        order = np.argsort(-self.scores, axis=None, kind="stable")
        scores, right = self.scores.ravel()[order], np.cumsum(gain[order])
        last = np.append(scores[1:] < scores[:-1], True)
        ok = right >= PRECISION * np.arange(1, len(scores) + 1)
        idx = np.flatnonzero(ok & last)
        return float(scores[idx[-1]]) if len(idx) else np.inf

    def measures(self, threshold):
        """Recall of the large leaks, precision and mean error over the length."""
        n, p = (self.scores >= threshold).sum(1), np.arange(len(self.scores))
        num_large = self.num_large.sum()
        return {
            "top3_recall": self.found_large[:, 3].sum() / num_large,
            "error": self.error.mean(),
            "recall": self.found_large[p, n].sum() / num_large,
            "precision": self.found[p, n].sum() / max(n.sum(), 1),
        }
