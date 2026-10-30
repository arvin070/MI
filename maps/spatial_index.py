"""Uniform-grid spatial index over road segments.

A grid rather than a tree: the query is always "roads near this fix", the
segments are short and evenly spread along roads, and a grid gives O(1) cell
lookup with array-of-struct storage that saves and memory-maps cleanly.  A
KD-tree would need a dependency and would not beat this for the access pattern.

Cells are addressed in degrees, which makes them narrower in longitude at higher
latitude; the query compensates by converting the search radius to a degree
extent at the query latitude rather than assuming a square cell.
"""

from __future__ import annotations

import numpy as np

__all__ = ["GridIndex"]


class GridIndex:
    """Maps a grid cell to the ids of segments whose bounding box touches it."""

    def __init__(self, cell_deg: float, keys: np.ndarray, offsets: np.ndarray,
                 items: np.ndarray):
        self.cell_deg = float(cell_deg)
        self.keys = keys            # (M, 2) int32, sorted lexicographically
        self.offsets = offsets      # (M + 1,) int64 into `items`
        self.items = items          # (K,) int32 segment ids

    # -- construction -----------------------------------------------------
    @classmethod
    def build(cls, lat1, lon1, lat2, lon2, cell_deg: float = 0.005) -> "GridIndex":
        """Index segments by every cell their bounding box overlaps.

        A segment is entered into all cells it crosses, not just the one holding
        its midpoint: a 200 m motorway segment spans several cells, and indexing
        only the midpoint would make it invisible to a query near its end.
        """
        lat1 = np.asarray(lat1, float); lon1 = np.asarray(lon1, float)
        lat2 = np.asarray(lat2, float); lon2 = np.asarray(lon2, float)
        a0 = np.floor(np.minimum(lat1, lat2) / cell_deg).astype(np.int64)
        a1 = np.floor(np.maximum(lat1, lat2) / cell_deg).astype(np.int64)
        b0 = np.floor(np.minimum(lon1, lon2) / cell_deg).astype(np.int64)
        b1 = np.floor(np.maximum(lon1, lon2) / cell_deg).astype(np.int64)

        counts = (a1 - a0 + 1) * (b1 - b0 + 1)
        total = int(counts.sum())
        seg_ids = np.empty(total, np.int32)
        cell_a = np.empty(total, np.int64)
        cell_b = np.empty(total, np.int64)
        pos = 0
        for i in range(len(lat1)):
            for aa in range(a0[i], a1[i] + 1):
                for bb in range(b0[i], b1[i] + 1):
                    seg_ids[pos] = i
                    cell_a[pos] = aa
                    cell_b[pos] = bb
                    pos += 1
        order = np.lexsort((cell_b, cell_a))
        cell_a, cell_b, seg_ids = cell_a[order], cell_b[order], seg_ids[order]
        new = np.ones(len(order), bool)
        new[1:] = (cell_a[1:] != cell_a[:-1]) | (cell_b[1:] != cell_b[:-1])
        starts = np.flatnonzero(new)
        keys = np.column_stack([cell_a[starts], cell_b[starts]]).astype(np.int32)
        offsets = np.append(starts, len(order)).astype(np.int64)
        return cls(cell_deg, keys, offsets, seg_ids)

    # -- query ------------------------------------------------------------
    def _lookup(self, a: int, b: int) -> np.ndarray:
        lo = np.searchsorted(self.keys[:, 0], a, "left")
        hi = np.searchsorted(self.keys[:, 0], a, "right")
        if lo == hi:
            return np.empty(0, np.int32)
        sub = self.keys[lo:hi, 1]
        j = np.searchsorted(sub, b)
        if j >= len(sub) or sub[j] != b:
            return np.empty(0, np.int32)
        k = lo + j
        return self.items[self.offsets[k]: self.offsets[k + 1]]

    def candidates(self, lat: float, lon: float, radius_m: float = 60.0) -> np.ndarray:
        """Segment ids in every cell the search disc touches."""
        dlat = radius_m / 111_320.0
        dlon = radius_m / (111_320.0 * max(np.cos(np.radians(lat)), 1e-6))
        a0 = int(np.floor((lat - dlat) / self.cell_deg))
        a1 = int(np.floor((lat + dlat) / self.cell_deg))
        b0 = int(np.floor((lon - dlon) / self.cell_deg))
        b1 = int(np.floor((lon + dlon) / self.cell_deg))
        parts = [self._lookup(a, b) for a in range(a0, a1 + 1) for b in range(b0, b1 + 1)]
        parts = [p for p in parts if p.size]
        return np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int32)

    # -- persistence ------------------------------------------------------
    def to_dict(self) -> dict:
        return {"index_cell_deg": np.float64(self.cell_deg), "index_keys": self.keys,
                "index_offsets": self.offsets, "index_items": self.items}

    @classmethod
    def from_dict(cls, d) -> "GridIndex":
        return cls(float(d["index_cell_deg"]), d["index_keys"],
                   d["index_offsets"], d["index_items"])
