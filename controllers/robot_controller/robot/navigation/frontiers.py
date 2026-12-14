"""Frontiers: free cells next to unexplored space, grouped into goals for exploring, and which one to go to."""
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from robot.actions.base import FailedActions
from robot.mapping.grid_map import GridMap
from robot.navigation.planner import PathSearch, cheapest_in_window
from robot.utils.types import Cell, Point, Pose


def unexplored(state: np.ndarray, min_unknown: int = 50) -> np.ndarray:
    """Unknown cells in patches of at least min_unknown cells (smaller ones are gaps between beams)."""
    patches, _ = ndimage.label(state == GridMap.UNKNOWN)
    patch_size = np.bincount(patches.reshape(-1))
    return (patches > 0) & (patch_size[patches] >= min_unknown)


def fill_small_gaps(state: np.ndarray, fill_gaps: int = 2) -> np.ndarray:
    """state with the small unknown gaps inside explored space (up to about 2 * fill_gaps cells wide) free."""
    known = state != GridMap.UNKNOWN
    gaps = ndimage.binary_closing(known, structure=np.ones((3, 3)), iterations=fill_gaps) & ~known
    return np.where(gaps, GridMap.FREE, state).astype(state.dtype)


def find_frontiers(state: np.ndarray, min_size: int = 8, min_unknown: int = 50, piece: int = 20,
                   wall_margin: int = 3, fill_gaps: int = 2) -> List[np.ndarray]:
    """Free cells touching unexplored space, as one (N, 2) array of cells per frontier piece.

    Sizes are in cells. min_size: smallest frontier. min_unknown: smallest unknown patch that counts.
    piece: long frontiers are cut into pieces this wide. wall_margin: unknown cells this close to an obstacle
    don't count (space behind walls). fill_gaps: small unknown gaps inside explored space count as explored.
    """
    if fill_gaps > 0:
        state = fill_small_gaps(state, fill_gaps)
    free = state == GridMap.FREE
    # unknown cells next to an obstacle are just the space behind it
    near_obstacle = state == GridMap.BLOCKED
    if wall_margin > 0:
        near_obstacle = ndimage.binary_dilation(near_obstacle, structure=np.ones((3, 3)), iterations=wall_margin)
    unknown = unexplored(state, min_unknown) & ~near_obstacle
    edge = free & ndimage.binary_dilation(unknown)  # 4-connected: shares a side with unknown
    labels, count = ndimage.label(edge, structure=np.ones((3, 3)))
    if count == 0:
        return []
    sizes = np.bincount(labels.reshape(-1))
    labels[sizes[labels] < min_size] = 0  # whole frontiers too small to bother with
    cells = np.argwhere(labels > 0)
    if len(cells) == 0:
        return []
    tiles = cells // piece
    groups = (labels[cells[:, 0], cells[:, 1]].astype(np.int64) * 1_000_000 + tiles[:, 0] * 1000 + tiles[:, 1])
    order = np.argsort(groups, kind="stable")
    cells, groups = cells[order], groups[order]
    splits = np.flatnonzero(np.diff(groups)) + 1
    return np.split(cells, splits)


def near_trail(grid: GridMap, trail: Sequence[Point], radius: float) -> np.ndarray:
    """Cells within radius (m) of a trail of world points."""
    shape = grid.state.shape
    cells = grid.cells_of(trail) if len(trail) else np.empty((0, 2), dtype=int)
    cells = cells[grid.inside(cells)]
    if len(cells) == 0:
        return np.zeros(shape, dtype=bool)
    away = np.ones(shape, dtype=bool)
    away[cells[:, 0], cells[:, 1]] = False
    return ndimage.distance_transform_edt(away) * grid.cell_size <= radius


@dataclass
class Candidate:
    """One frontier as a possible goal."""
    cell: Cell        # the frontier cell aimed at
    goal: Point       # its world point
    cost: float       # path cost to get near it (m)
    gain: float       # unexplored area around it (m2)
    turn: float       # how far the robot has to turn toward it (rad)
    current: bool     # it is the goal being driven to
    retry: bool       # it was given up on before and is being tried again


class FrontierSelector:
    """Chooses the next frontier, skipping ones that keep failing."""
    # Settings (m unless noted)
    min_frontier_size = 8      # smallest frontier (cells)
    min_goal_distance = 0.8    # frontiers closer than this are ignored
    blind_radius = 1.0         # unknown cells this close to the trail count as explored
    explore_range = 2.5        # floor counts as explored once seen from this close
    goal_reach = 0.5           # a frontier is reached from a roomy cell this close
    max_attempts = 3           # tries per frontier
    gain_radius = 2.0          # gain: unexplored area (m2) within this distance
    min_gain = 0.5             # a frontier needs at least min_gain ...
    gain_per_m = 0.02          # ... + gain_per_m per metre of path (m2) of gain
    turn_penalty = 1.5         # extra cost (m) per rad of turning toward a frontier
    goal_keep_radius = 1.0     # the current goal stays while its frontier is this close

    def __init__(self, failed: Optional[FailedActions] = None):
        self.count = 0                          # frontiers found last time
        self.none_worth_it = False              # some found, none worth the trip
        self.failed = failed if failed is not None else FailedActions()  # shared with the runner

    def rank(self, pose: Pose, grid: GridMap, costmap, search: PathSearch, trail: Sequence[Point],
             goal: Optional[Point], exploring: bool) -> List[Tuple[Point, Cell]]:
        """Frontiers worth the trip, best first, as (goal point, cell to drive to). goal: the current frontier;
        it's kept only while exploring."""
        state, gain = self._exploration_state(grid, costmap, trail)
        # frontier cells are often too close to a wall, so drive to a cell nearby with room to turn around
        reach = int(math.ceil(self.goal_reach / grid.cell_size))
        to_roomy = np.where(costmap.clearance >= costmap.comfort_radius, search.distance, np.inf)
        near_cost = ndimage.minimum_filter(to_roomy, size=2 * reach + 1, mode="constant", cval=np.inf)
        candidates = self._candidates(pose, grid, state, gain, near_cost, goal)
        # worth it if it reveals enough for the trip; the current one always stays
        worth = [c for c in candidates if c.current or c.gain >= self.min_gain + self.gain_per_m * c.cost]
        # the current one first, then the cheapest (path cost plus a turning penalty)
        worth.sort(key=lambda c: (not c.current, c.cost + self.turn_penalty * c.turn))
        goals = [(c.cell, c.goal) for c in worth]
        # keep the current goal while it still has gain: its frontier moves as the map fills in
        committed = self._committed(grid, gain, near_cost, goal) if exploring else None
        if committed is not None:
            goals = [committed] + [g for g in goals if math.dist(g[1], committed[1]) > self.goal_keep_radius]
        ranked = [(point, cheapest_in_window(to_roomy, cell, reach)) for cell, point in goals]
        self.none_worth_it = bool(candidates) and not worth
        return ranked

    def _exploration_state(self, grid: GridMap, costmap, trail: Sequence[Point]) -> Tuple[np.ndarray, np.ndarray]:
        """Cell states for exploring, and each cell's gain (m2)."""
        state = self.exploration_state(grid, costmap.state, trail)
        n = 2 * int(round(self.gain_radius / grid.cell_size)) + 1
        share = ndimage.uniform_filter(unexplored(state).astype(float), size=n, mode="constant")
        gain = share * (n * grid.cell_size) ** 2
        return state, gain

    @classmethod
    def exploration_state(cls, grid: GridMap, state: np.ndarray, trail: Sequence[Point]) -> np.ndarray:
        """Cell states for exploring, from the cost map's: what counts as explored and what doesn't."""
        state = state.copy()
        # ground only seen from far away counts as unexplored, so the robot goes into each room
        if grid.closest.shape == state.shape:
            state[(state == GridMap.FREE) & ~(grid.closest <= cls.explore_range)] = GridMap.UNKNOWN
        # the lidar can't see the ground right around itself: count the trail as explored
        state[(state == GridMap.UNKNOWN) & near_trail(grid, trail, cls.blind_radius)] = GridMap.FREE
        return state

    def _candidates(self, pose: Pose, grid: GridMap, state: np.ndarray, gain: np.ndarray, near_cost: np.ndarray,
                    goal: Optional[Point]) -> List[Candidate]:
        """One candidate per frontier."""
        frontiers = find_frontiers(state, self.min_frontier_size)
        self.count = len(frontiers)
        candidates = []
        for frontier in frontiers:
            cells = frontier
            world = grid.centers(cells)
            cost = near_cost[cells[:, 0], cells[:, 1]] * grid.cell_size
            ok = np.isfinite(cost) & (np.hypot(world[:, 0] - pose.x, world[:, 1] - pose.y) >= self.min_goal_distance)
            # skip given-up goals while fresh ones are left; then retry them until max_attempts
            fresh, retry = ok.copy(), ok.copy()
            for attempt in self.failed.of_kind("DriveToFrontier"):
                (x, y), tries = attempt.action.point, attempt.tries
                near = np.hypot(world[:, 0] - x, world[:, 1] - y) <= self.goal_keep_radius
                fresh &= ~near
                if tries >= self.max_attempts:
                    retry &= ~near
            ok = fresh if fresh.any() else retry
            if not ok.any():
                continue
            # aim at the middle: the near edge moves back as the robot drives up
            middle = world[ok].mean(axis=0)
            k = int(np.argmin(np.where(ok, np.hypot(world[:, 0] - middle[0], world[:, 1] - middle[1]), np.inf)))
            area = float(gain[cells[k, 0], cells[k, 1]])
            if area < self.min_gain:
                continue  # a sliver of unknown: not worth the trip
            turn = abs(math.remainder(math.atan2(world[k, 1] - pose.y, world[k, 0] - pose.x) - pose.theta, math.tau))
            current = (goal is not None and
                       np.min(np.hypot(world[:, 0] - goal[0], world[:, 1] - goal[1])) < self.goal_keep_radius)
            candidates.append(Candidate(tuple(cells[k]), (float(world[k, 0]), float(world[k, 1])), float(cost[k]),
                                        area, turn, current, not fresh.any()))
        if any(not c.retry for c in candidates):
            candidates = [c for c in candidates if not c.retry]
        return candidates

    def _committed(self, grid: GridMap, gain: np.ndarray, near_cost: np.ndarray,
                   goal: Optional[Point]) -> Optional[Tuple[Cell, Point]]:
        """The current goal as (cell, point) if it still has gain, is reachable and isn't given up on."""
        if goal is None:
            return None
        cell = grid.cells_of([goal])
        if not grid.inside(cell)[0]:
            return None
        i, j = int(cell[0, 0]), int(cell[0, 1])
        given_up = any(math.dist(goal, a.action.point) <= self.goal_keep_radius
                       for a in self.failed.of_kind("DriveToFrontier"))
        if given_up or gain[i, j] < self.min_gain or not np.isfinite(near_cost[i, j]):
            return None
        return (i, j), goal
