"""Path planning on a cost grid: Dijkstra search, then straight lines to drive."""
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from robot.utils.geometry import all_cell_centers
from robot.utils.types import Cell, Point


_MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def grid_graph(cost: np.ndarray):
    """Sparse 8-connected graph of a cost grid: a move costs its length (cells) times the mean cost of its two cells;
    infinite-cost cells are left out."""
    flat = np.isfinite(cost).reshape(-1)
    weights = np.where(np.isfinite(cost), cost, 0.0)
    rows, cols, values = [], [], []
    index = np.arange(cost.size).reshape(cost.shape)
    nx, ny = cost.shape
    for di, dj in _MOVES:
        # cells (i, j) whose neighbor (i + di, j + dj) is inside the grid
        a = index[max(0, -di):nx - max(0, di), max(0, -dj):ny - max(0, dj)].reshape(-1)
        b = index[max(0, di):nx - max(0, -di), max(0, dj):ny - max(0, -dj)].reshape(-1)
        ok = flat[a] & flat[b]
        a, b = a[ok], b[ok]
        rows.append(a)
        cols.append(b)
        values.append(math.hypot(di, dj) * (weights.flat[a] + weights.flat[b]) / 2)
    return coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(cost.size, cost.size)).tocsr()


class PathSearch:
    """Cheapest paths from one start cell to every cell (one Dijkstra search)."""

    def __init__(self, cost: np.ndarray, start: Cell):
        self.shape = cost.shape
        self.start = start
        distance, predecessors = dijkstra(grid_graph(cost), indices=np.ravel_multi_index(start, cost.shape),
                                          return_predecessors=True)
        self.distance = distance.reshape(cost.shape)  # cost of the cheapest way to each cell, inf if none
        self._predecessors = predecessors

    def reachable(self, cell: Cell) -> bool:
        """Whether cell can be reached."""
        return bool(np.isfinite(self.distance[cell]))

    def path_to(self, goal: Cell) -> List[Cell]:
        """Cells from the start to goal, both included; empty if unreachable."""
        if not self.reachable(goal):
            return []
        node = int(np.ravel_multi_index(goal, self.shape))
        start = int(np.ravel_multi_index(self.start, self.shape))
        nodes = [node]
        while node != start:
            node = int(self._predecessors[node])
            nodes.append(node)
        i, j = np.unravel_index(np.array(nodes[::-1]), self.shape)
        return list(zip(i.tolist(), j.tolist()))


def line_cells(ends: List[Cell]) -> List[Cell]:
    """Cells along the straight lines between ends, one step apart."""
    out = [tuple(ends[0])] if ends else []
    for a, b in zip(ends[:-1], ends[1:]):
        i, j = _line(np.array(a), np.array(b))
        out.extend(list(zip(i.tolist(), j.tolist()))[1:])
    return out


def corners(cells: List[Cell], cost: np.ndarray) -> List[Cell]:
    """Straighten a grid path: the ends of straight lines that cross no costlier cells than the path does there."""
    if len(cells) < 3:
        return list(cells)
    path = np.array(cells)
    path_cost = cost[path[:, 0], path[:, 1]]
    kept = [0]
    i = 0
    while i < len(path) - 1:
        j = i + 1
        # (the cell the robot stands on is left out of the limit: it may carry a high escape cost)
        while j + 1 < len(path) and _clear_line(path[i], path[j + 1], cost, path_cost[max(i, 1):j + 2].max()):
            j += 1
        kept.append(j)
        i = j
    return [tuple(path[k]) for k in kept]


def along(points: np.ndarray, step: float = 0.1) -> np.ndarray:
    """Points every step (m) along the straight lines between points (N, 2), ends included."""
    if len(points) < 2:
        return np.asarray(points, dtype=float).reshape(-1, 2)
    out = [points[:1]]
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.vstack(out)


def route(raw: List[Cell], cost: np.ndarray, grid, step: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """Straighten a grid path: the cells it crosses, and world points every step (m) to drive (grid gives the cell
    centers)."""
    ends = corners(raw, cost)
    return np.array(line_cells(ends)), along(grid.centers(ends), step)


def path_length(points: Sequence[Point]) -> float:
    """Length (m) of a polyline of world points."""
    if len(points) < 2:
        return 0.0
    return float(np.sum(np.hypot(*np.diff(np.asarray(points), axis=0).T)))


def path_cost(cells: np.ndarray, cost: np.ndarray) -> float:
    """Cost of driving along cells (N, 2): each step's length (cells) times the cost of the cell it enters."""
    costs = cost[cells[:, 0], cells[:, 1]]
    return float(np.sum(np.hypot(*np.diff(cells, axis=0).T) * costs[1:]))


def still_good(old_points: Sequence[Point], new_cells: np.ndarray, grid, cost: np.ndarray, slack: float) -> bool:
    """Whether the old path (world points) is passable and costs at most slack times the new one (cells)."""
    if len(old_points) < 2 or len(new_cells) < 2:
        return False
    old = grid.cells_of(old_points)
    if not grid.inside(old).all() or not np.all(np.isfinite(cost[old[:, 0], old[:, 1]])):
        return False
    return path_cost(old, cost) <= slack * path_cost(new_cells, cost)


def cheapest_in_window(cost: np.ndarray, cell: Cell, reach: int) -> Cell:
    """The cheapest cell within reach (cells) of cell, in a square window."""
    i, j = cell
    i0, j0 = max(i - reach, 0), max(j - reach, 0)
    window = cost[i0:i + reach + 1, j0:j + reach + 1]
    di, dj = np.unravel_index(int(np.argmin(window)), window.shape)
    return i0 + int(di), j0 + int(dj)


def extend_past(target: Cell, search: PathSearch, clearance: np.ndarray, min_clearance: float,
                max_cells: int) -> Cell:
    """Extend target up to max_cells further from the search's start, over reachable cells with at least
    min_clearance (m), so the robot drives through a goal instead of stopping at it."""
    di, dj = target[0] - search.start[0], target[1] - search.start[1]
    norm = math.hypot(di, dj)
    if norm < 1e-6:
        return target
    best = target
    for k in range(1, max_cells + 1):
        cell = (int(round(target[0] + di / norm * k)), int(round(target[1] + dj / norm * k)))
        inside = 0 <= cell[0] < search.shape[0] and 0 <= cell[1] < search.shape[1]
        if not inside or not search.reachable(cell) or clearance[cell] < min_clearance:
            break
        best = cell
    return best


def best_in_ring(search: PathSearch, grid, point: Point, ring: Tuple[float, float]) -> Optional[Cell]:
    """The cheapest reachable cell between ring[0] and ring[1] (m) from point, or None if there is none."""
    centers = all_cell_centers(search.shape, grid.first, grid.cell_size)
    gap = np.hypot(centers[..., 0] - point[0], centers[..., 1] - point[1])
    ok = np.isfinite(search.distance) & (gap >= ring[0]) & (gap <= ring[1])
    if not ok.any():
        return None
    i, j = np.unravel_index(int(np.argmin(np.where(ok, search.distance, np.inf))), ok.shape)
    return int(i), int(j)


def closest_reachable(search: PathSearch, cell: Cell) -> Optional[Cell]:
    """The reachable cell closest to cell (cheapest to get to among equally close ones), or None."""
    reachable = np.argwhere(np.isfinite(search.distance))
    if len(reachable) == 0:
        return None
    gap = np.hypot(reachable[:, 0] - cell[0], reachable[:, 1] - cell[1])
    k = int(np.argmin(gap * 1e3 + search.distance[reachable[:, 0], reachable[:, 1]]))
    return int(reachable[k, 0]), int(reachable[k, 1])


def _line(a: np.ndarray, b: np.ndarray, per_cell: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Cells along the line from a to b, per_cell samples per cell of length."""
    steps = int(per_cell * max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + per_cell - 1
    t = np.linspace(0.0, 1.0, steps + 1)
    return np.rint(a[0] + (b[0] - a[0]) * t).astype(int), np.rint(a[1] + (b[1] - a[1]) * t).astype(int)


def _clear_line(a: np.ndarray, b: np.ndarray, cost: np.ndarray, limit: float) -> bool:
    """Whether every cell on the line from a to b is passable and costs at most limit."""
    c = cost[_line(a, b, per_cell=2)]
    return bool(np.all(np.isfinite(c)) and np.all(c <= limit + 1e-9))
