"""Global cost map: the cost of driving through each cell. Kept between plans and updated in place.

Layers:
- static: the SLAM grid (UNKNOWN / FREE / BLOCKED)
- low: rocks the height map confirmed (lower than tall_height) and bumped spots; kept until the height map
  sees plain ground there
- tall: what the height map sees tall_height or higher right now
- trail: where the robot has driven, and where it stands (always free)
- keep-out: people
- hazard: ground on or close to fire and spills; kept for good

Costs:
- inf within robot_radius of a blocked cell
- extra near obstacles: tight_cost within comfort_radius, fading out to safe_distance
- unknown_cost extra for unknown cells
- tight_trail_cost (not inf) for driven cells near an obstacle
- outside_cost extra outside the preferred area
- inf within keep_out_radius of a person
- near_hazard_cost extra up to hazard_fade past a hazard's margin
- inf on and around hazards, even where the robot has driven; when it stands in one, escape_cost() lets it out

refresh() recomputes only around the cells that changed.
"""
import math
from typing import Iterable, List, Optional, Tuple

import numpy as np
from scipy import ndimage

from robot.mapping.grid_map import GridMap
from robot.navigation.planner import PathSearch
from robot.utils.body import CORNER, HALF_WIDTH
from robot.utils.geometry import all_cell_centers, cell_centers
from robot.utils.types import Cell, Point

Box = Tuple[int, int, int, int]  # (i0, i1, j0, j1) storage cells, end exclusive


class CostMap:
    robot_radius = HALF_WIDTH + 0.05  # closer to an obstacle: blocked
    comfort_radius = round(CORNER, 2)  # closer: tight_cost extra (0.37)
    safe_distance = 0.7        # closer: extra, up to near_wall_cost
    unknown_cost = 0.5         # extra for an unknown cell (free costs 1)
    tight_cost = 15.0
    near_wall_cost = 6.0
    visited_radius = 0.2       # this close to the trail: free
    obstacle_radius = 0.15     # painted around a rock or bumped spot
    tight_trail_cost = 200.0   # a driven cell closer than robot_radius to an obstacle
    outside_cost = 4.0         # extra outside the preferred area ...
    preferred_area = None      # ... (x min, x max, y min, y max), e.g. the building
    keep_out_radius = 0.9      # stay this far from a person (about 0.4 m gap)
    spill_margin = 0.55        # keep the robot's center this far from a spill (its corners reach 0.37, and its
                               # position can be 0.15 off) ...
    unseen_margin = 0.8        # ... more where a spill's edge hasn't been seen: it may go on there ...
    fire_margin = 0.7          # ... and from a fire
    hazard_fade = 0.3          # extra cost this far past the margin, to pass wider where there's room
    near_hazard_cost = 10.0
    hazard_escape_cost = 200.0  # a margin cell on the way out, when the robot stands in one ...
    hazard_touch_cost = 5000.0  # ... and one where its body would be over the hazard itself
    min_way_out = 200          # cells: the way out leads to at least this much free ground
    tall_height = GridMap.step_height  # taller: only while in the height map's window; lower: kept
    clear_weight = 2.0         # ground weight needed before plain ground clears a rock
    mark_lifetime = math.inf   # s a bumped spot lasts
    max_clearance = 1.0        # clearance is kept up to this (m)
    cell_size = GridMap.cell_size

    def __init__(self):
        self.grid = GridMap()            # the last SLAM grid: the layout the planner sees
        # storage: world cell _first is cell (0, 0)
        self._first = np.zeros(2, dtype=np.int64)
        self._static = np.zeros((0, 0), dtype=np.uint8)
        self._low = np.zeros((0, 0), dtype=bool)          # height-map rocks
        self._bumped = np.zeros((0, 0))                    # when a spot was bumped (nan: not bumped)
        self._tall = np.zeros((0, 0), dtype=bool)
        self._trail = np.zeros((0, 0), dtype=bool)
        self._here = np.zeros((0, 0), dtype=bool)          # where the robot stands now
        self._zone = np.zeros((0, 0), dtype=bool)          # keep-out
        self._hazard = np.zeros((0, 0), dtype=bool)        # on or too close to a hazard
        self._near_hazard = np.zeros((0, 0), dtype=bool)   # within hazard_fade of that
        self._hazard_cells = {}                            # painted so far: world cell center -> margin (m)
        self._repaint_hazards = False                      # a margin got smaller
        self.way_out_gap = math.inf                        # m: how close the way opened by escape_cost() gets to one
        self._state = np.zeros((0, 0), dtype=np.uint8)
        self._clearance = np.zeros((0, 0))
        self._cost = np.zeros((0, 0))
        self._dirty: Optional[Box] = None
        self._tall_box: Optional[Box] = None               # where the tall cells were written last
        self._keep_out: List[Point] = []
        self._here_at: Optional[Point] = None

    # ------------------------------------------------------------------ what the planner sees
    @property
    def state(self) -> np.ndarray:
        """Grid state with every layer applied (UNKNOWN / FREE / BLOCKED), on the SLAM grid's layout."""
        return self._view(self._state, GridMap.UNKNOWN)

    @property
    def clearance(self) -> np.ndarray:
        """Distance (m) to the nearest blocked cell (up to max_clearance), on the SLAM grid's layout."""
        return self._view(self._clearance, self.max_clearance)

    @property
    def cost(self) -> np.ndarray:
        """Cost per cell, inf where the robot can't go, on the SLAM grid's layout."""
        return self._view(self._cost, np.inf)

    def escape_cost(self, cell: Cell, radius: float, cost: float = 50.0, home: Optional[Point] = None) -> np.ndarray:
        """cost, with non-obstacle cells near cell costing cost instead of inf, so the robot can drive out of a
        tight spot. Hazards stay closed, but for one way: with cell in a hazard (or too close to one) the shortest way
        out, on the side home is on if it can be reached; with hazards between it and home, a way between them that
        keeps the body off them."""
        out = self.cost.copy()
        state = self.state
        i, j = cell
        r = int(np.ceil(radius / self.cell_size))
        lo_i, hi_i = max(i - r, 0), min(i + r + 1, out.shape[0])
        lo_j, hi_j = max(j - r, 0), min(j + r + 1, out.shape[1])
        window = out[lo_i:hi_i, lo_j:hi_j]
        window[np.isinf(window) & (state[lo_i:hi_i, lo_j:hi_j] != GridMap.BLOCKED)] = cost
        self.way_out_gap = math.inf
        hazard = self._view(self._hazard, False)
        if not hazard.any():
            return out
        opened, out = out, np.where(hazard, np.inf, out)
        regions, _ = ndimage.label(np.isfinite(out), structure=np.ones((3, 3)))
        inside = hazard[i, j]
        if not inside and (home is None or (regions[self._near_cells(home)] == regions[i, j]).any()):
            return out
        away = np.ones(hazard.shape, dtype=bool)
        cells = self.grid.cells_of(self.hazard_points())
        cells = cells[self.grid.inside(cells)]
        away[cells[:, 0], cells[:, 1]] = False
        away = ndimage.distance_transform_edt(away) * self.cell_size  # m to the nearest hazard itself
        # as far from it as there's room for
        leaving = self.hazard_escape_cost * (1.0 + 10.0 * np.clip(self.spill_margin - away, 0.0, None))
        leaving[away < self.robot_radius] = self.hazard_touch_cost if inside else np.inf
        people = self._view(self._zone, False)
        through = np.where(hazard & ~people & (self.clearance >= self.robot_radius), leaving, opened)
        way = self._way_out(cell, through, regions, home, only_home=not inside)
        for x, y in way:
            if np.isinf(out[x, y]):
                out[x, y] = through[x, y]
                self.way_out_gap = min(self.way_out_gap, away[x, y])
        return out

    def _way_out(self, cell: Cell, cost: np.ndarray, regions: np.ndarray, home: Optional[Point],
                 only_home: bool) -> List[Cell]:
        """The cheapest path over cost from cell to free ground (regions: its connected parts), connected to home if
        there is any such (not a pocket behind the hazard), else (unless only_home) big enough to be worth it. Empty if
        none."""
        roomy = np.bincount(regions.reshape(-1)) >= self.min_way_out
        roomy[0] = False
        near = regions[self._near_cells(home)] if home is not None else np.zeros(0, dtype=int)
        near = near[near > 0]
        if len(near) or only_home:
            roomy[:] = False
            roomy[near] = True
        search = PathSearch(cost, cell)
        distance = np.where(roomy[regions], search.distance, np.inf)
        end = np.unravel_index(int(np.argmin(distance)), distance.shape)
        return search.path_to((int(end[0]), int(end[1]))) if np.isfinite(distance[end]) else []

    def _near_cells(self, point: Point, radius: float = 0.5):
        """A slice of the SLAM grid's layout, the cells within radius (m) of point (a square)."""
        i, j = self.grid.cell_of(*point)
        r = int(np.ceil(radius / self.cell_size))
        return slice(max(i - r, 0), max(i + r + 1, 0)), slice(max(j - r, 0), max(j + r + 1, 0))

    def in_hazard(self, x: float, y: float) -> bool:
        """Whether (x, y) is on a hazard or too close to one."""
        i, j = self._cells([(x, y)])[0] - self._first
        return bool(0 <= i < self._hazard.shape[0] and 0 <= j < self._hazard.shape[1] and self._hazard[i, j])

    @property
    def near_hazard(self) -> np.ndarray:
        """Cells on a hazard, too close to one or within hazard_fade of that, on the SLAM grid's layout."""
        return self._view(self._near_hazard, False)

    def hazard_points(self) -> np.ndarray:
        """World (x, y) of the hazards themselves, without the margin."""
        return np.array(list(self._hazard_cells), dtype=float).reshape(-1, 2)

    def obstacle_points(self, rocks: bool = True, bumped: bool = True, tall: bool = True) -> np.ndarray:
        """World (x, y) of the rock, bumped and tall cells asked for."""
        cells = np.zeros(self._low.shape, dtype=bool)
        if rocks:
            cells |= self._low
        if bumped:
            cells |= ~np.isnan(self._bumped)
        if tall:
            cells |= self._tall
        return self._world(np.argwhere(cells))

    # ------------------------------------------------------------------ updates
    def sync_grid(self, grid: GridMap) -> None:
        """Take the freshly built SLAM grid; changed cells are redone."""
        self.grid = grid
        if grid.state.size == 0:
            return
        self._cover(np.asarray(grid.first, dtype=np.int64), grid.state.shape)
        box = self._box_at(grid.first, grid.state.shape)
        old = self._static[box[0]:box[1], box[2]:box[3]]
        changed = np.argwhere(old != grid.state)
        if len(changed):
            self._static[box[0]:box[1], box[2]:box[3]] = grid.state
            self._touch(self._box_of(changed + [box[0], box[2]]))

    def update_from_height_map(self, height_map, time: float = 0.0) -> None:
        """Write the height map's window: rocks are kept (until plain ground is seen), tall cells replace the last
        window's. Old bumped spots fade."""
        if height_map.first is not None:
            n = height_map.n
            self._cover(np.asarray(height_map.first, dtype=np.int64), (n, n))
            win = self._box_at(height_map.first, (n, n))
            sl = (slice(win[0], win[1]), slice(win[2], win[3]))
            obstacle, rise = height_map.obstacle, height_map.rise
            low_new = obstacle & (rise < self.tall_height)
            tall_new = obstacle & (rise >= self.tall_height)
            plain = ~obstacle & (height_map.score == 0) & (height_map.weight >= self.clear_weight)
            low = (self._low[sl] | low_new) & ~plain & ~tall_new
            if np.any(low != self._low[sl]):
                self._low[sl] = low
                self._touch(win)
            if self._tall_box is not None:  # the last window's tall cells go ...
                a, b, c, d = self._tall_box
                if self._tall[a:b, c:d].any():
                    self._tall[a:b, c:d] = False
                    self._touch(self._tall_box)
            if tall_new.any():               # ... this window's come in
                self._tall[sl] = tall_new
                self._touch(win)
            self._tall_box = win
        if math.isfinite(self.mark_lifetime) and self._bumped.size:
            with np.errstate(invalid="ignore"):
                old = time - self._bumped > self.mark_lifetime  # (nan compares False)
            if old.any():
                self._bumped[old] = np.nan
                self._touch(self._box_of(np.argwhere(old)))

    def add_bumped(self, points: Iterable[Point], time: float = 0.0) -> None:
        """Mark world points as bumped spots (obstacles no sensor caught)."""
        cells = self._cover_cells(self._cells(points))
        if len(cells):
            self._bumped[cells[:, 0], cells[:, 1]] = time
            self._touch(self._box_of(cells))

    def add_trail(self, points: Iterable[Point]) -> None:
        """Where the robot has driven: free, within visited_radius."""
        self._paint("_trail", points, self.visited_radius, True)

    def set_robot(self, x: float, y: float) -> None:
        """Where the robot stands: always free, so a stray point can't wall it in."""
        if self._here_at is not None:
            self._paint("_here", [self._here_at], self.visited_radius, False)
        self._paint("_here", [(x, y)], self.visited_radius, True)
        self.add_trail([(x, y)])
        self._here_at = (x, y)

    def set_keep_out(self, points: Iterable[Point]) -> None:
        """The keep-out points (people) now; repainted only when they changed."""
        points = [tuple(round(float(v), 2) for v in p) for p in points]
        if points == self._keep_out:
            return
        if self._keep_out:
            self._paint("_zone", self._keep_out, self.keep_out_radius, False)
        self._paint("_zone", points, self.keep_out_radius, True)
        self._keep_out = points

    def add_hazards(self, points: Iterable[Point], margin: float) -> None:
        """Keep the robot's center margin (m) from these points for good. Added again with a smaller margin, they get
        that one at the next refresh()."""
        points = [tuple(round(float(v), 3) for v in p) for p in points]
        new = [p for p in points if self._hazard_cells.get(p, 0.0) < margin]
        smaller = [p for p in points if self._hazard_cells.get(p, 0.0) > margin]
        self._repaint_hazards |= bool(smaller)
        self._hazard_cells.update((p, margin) for p in smaller)
        if new:
            self._paint("_hazard", new, margin, True)
            self._paint("_near_hazard", new, margin + self.hazard_fade, True)
            self._hazard_cells.update((p, margin) for p in new)

    def _paint_hazards_again(self) -> None:
        """Redo the hazard layers with the margins as they are now."""
        self._repaint_hazards = False
        self._touch(self._box_of(np.argwhere(self._near_hazard)))
        self._hazard[:] = self._near_hazard[:] = False
        for margin in set(self._hazard_cells.values()):
            points = [p for p, m in self._hazard_cells.items() if m == margin]
            self._paint("_hazard", points, margin, True)
            self._paint("_near_hazard", points, margin + self.hazard_fade, True)

    def forget_near(self, x: float, y: float, radius: float) -> None:
        """Drop the low obstacles and bumped spots within radius (m) of (x, y)."""
        if self._low.size == 0:
            return
        centers = all_cell_centers(self._low.shape, self._first, self.cell_size)
        near = np.hypot(centers[..., 0] - x, centers[..., 1] - y) <= radius
        if (near & (self._low | ~np.isnan(self._bumped))).any():
            self._low[near] = False
            self._bumped[near] = np.nan
            self._touch(self._box_of(np.argwhere(near)))

    def refresh(self) -> None:
        """Recompute state, clearance and cost around every cell changed since the last refresh."""
        if self._repaint_hazards:
            self._paint_hazards_again()
        if self._dirty is None:
            return
        box, self._dirty = self._dirty, None
        self._recompute(self._grow(box, self._reach()))

    def build(self, grid: GridMap, visited: Iterable[Point] = (), obstacles: Iterable[Point] = (),
              marks: Iterable[Point] = (), keep_out: Iterable[Point] = ()) -> None:
        """Build a fresh map from these layers (world points). The last visited point is where the robot stands;
        marks are tall cells."""
        preferred = self.preferred_area
        self.__init__()
        self.preferred_area = preferred
        self.sync_grid(grid)
        visited = list(visited)
        self.add_trail(visited)
        if visited:
            self.set_robot(*visited[-1])
        cells = self._cover_cells(self._cells(obstacles))
        if len(cells):
            self._low[cells[:, 0], cells[:, 1]] = True
        cells = self._cover_cells(self._cells(marks))
        if len(cells):
            self._tall[cells[:, 0], cells[:, 1]] = True
        self.set_keep_out(keep_out)
        self._dirty = None
        self._recompute((0, self._state.shape[0], 0, self._state.shape[1]))

    # ------------------------------------------------------------------ recomputing
    def _reach(self) -> int:
        """How far (cells) a changed cell can change state (painting) and then clearance."""
        painting = int(np.ceil(self.obstacle_radius / self.cell_size))
        return painting + int(np.ceil(self.max_clearance / self.cell_size)) + 1

    def _recompute(self, box: Box) -> None:
        """Recompute state, clearance and cost in box, from the layers in box grown by painting and clearance."""
        i0, i1, j0, j1 = self._clip(box)
        if i0 >= i1 or j0 >= j1:
            return
        e0, e1, f0, f1 = self._clip(self._grow((i0, i1, j0, j1), self._reach()))  # everything those cells depend on
        sl = (slice(e0, e1), slice(f0, f1))
        state = self._static[sl].copy()
        trail = self._trail[sl]
        state[trail & (state == GridMap.UNKNOWN)] = GridMap.FREE
        low = self._low[sl] | ~np.isnan(self._bumped[sl])
        if low.any():
            state[ndimage.binary_dilation(low, structure=self._disc(self.obstacle_radius))] = GridMap.BLOCKED
        state[self._tall[sl]] = GridMap.BLOCKED
        state[self._here[sl]] = GridMap.FREE  # last: where the robot stands is free, whatever is marked there

        blocked = state == GridMap.BLOCKED
        if blocked.any():
            clearance = np.minimum(ndimage.distance_transform_edt(~blocked) * self.cell_size, self.max_clearance)
        else:
            clearance = np.full(state.shape, self.max_clearance)
        span = max(self.safe_distance - self.comfort_radius, 1e-6)
        closeness = np.clip((self.safe_distance - clearance) / span, 0.0, 1.0)
        cost = 1.0 + self.unknown_cost * (state == GridMap.UNKNOWN) + self.near_wall_cost * closeness
        cost[clearance < self.comfort_radius] += self.tight_cost
        cost[clearance < self.robot_radius] = np.inf
        cost[trail & np.isinf(cost) & ~blocked] = self.tight_trail_cost  # driven through before: drivable, avoided
        if self.preferred_area is not None:
            x0, x1, y0, y1 = self.preferred_area
            centers = all_cell_centers(cost.shape, self._first + [e0, f0], self.cell_size)
            outside = (centers[..., 0] < x0) | (centers[..., 0] > x1) | (centers[..., 1] < y0) | (centers[..., 1] > y1)
            cost[outside] += self.outside_cost
        cost[self._near_hazard[sl]] += self.near_hazard_cost
        # keep-out and hazards last, so nothing makes it drivable (only escape_cost())
        cost[self._zone[sl] | self._hazard[sl]] = np.inf

        inner = (slice(i0 - e0, i1 - e0), slice(j0 - f0, j1 - f0))
        self._state[i0:i1, j0:j1] = state[inner]
        self._clearance[i0:i1, j0:j1] = clearance[inner]
        self._cost[i0:i1, j0:j1] = cost[inner]

    # ------------------------------------------------------------------ storage
    _LAYERS = (("_static", GridMap.UNKNOWN), ("_low", False), ("_bumped", np.nan), ("_tall", False),
               ("_trail", False), ("_here", False), ("_zone", False), ("_hazard", False), ("_near_hazard", False), ("_state", GridMap.UNKNOWN),
               ("_clearance", None), ("_cost", np.inf))

    def _cover(self, first: np.ndarray, shape) -> None:
        """Grow the storage to cover world cells first .. first + shape."""
        first = np.asarray(first, dtype=np.int64)
        last = first + np.asarray(shape, dtype=np.int64)
        old_shape = self._static.shape
        if self._static.size:
            if np.all(first >= self._first) and np.all(last <= self._first + old_shape):
                return
            new_first = np.minimum(first, self._first)
            new_last = np.maximum(last, self._first + old_shape)
        else:
            new_first, new_last = first, last
        new_shape = tuple(int(v) for v in new_last - new_first)
        off = (int(self._first[0] - new_first[0]), int(self._first[1] - new_first[1])) if self._static.size else (0, 0)
        for name, empty in self._LAYERS:
            old = getattr(self, name)
            new = np.full(new_shape, self.max_clearance if empty is None else empty, dtype=old.dtype)
            if old.size:
                new[off[0]:off[0] + old_shape[0], off[1]:off[1] + old_shape[1]] = old
            setattr(self, name, new)
        for attr in ("_dirty", "_tall_box"):
            box = getattr(self, attr)
            if box is not None:
                setattr(self, attr, (box[0] + off[0], box[1] + off[0], box[2] + off[1], box[3] + off[1]))
        self._first = new_first
        self._touch((0, new_shape[0], 0, new_shape[1]))  # (growing is rare: redo it all)

    def _view(self, array: np.ndarray, empty) -> np.ndarray:
        """array cut to the SLAM grid's layout (empty where the storage doesn't reach)."""
        shape = self.grid.state.shape
        if array.size == 0 or self.grid.state.size == 0:
            return np.full(shape, empty, dtype=array.dtype)
        i0, i1, j0, j1 = self._box_at(self.grid.first, shape)
        return array[i0:i1, j0:j1]

    def _box_at(self, first, shape) -> Box:
        """Storage box of world cells first .. first + shape (already covered)."""
        i, j = (int(v) for v in np.asarray(first, dtype=np.int64) - self._first)
        return (i, i + int(shape[0]), j, j + int(shape[1]))

    def _cells(self, points) -> np.ndarray:
        """World cell indices (N, 2) of world points."""
        points = np.asarray(list(points), dtype=float).reshape(-1, 2)
        return np.floor(points / self.cell_size).astype(np.int64)

    def _world(self, cells: np.ndarray) -> np.ndarray:
        """World (x, y) of storage cells' centers."""
        return cell_centers(np.asarray(cells).reshape(-1, 2), self._first, self.cell_size)

    def _cover_cells(self, world_cells: np.ndarray, margin: int = 0) -> np.ndarray:
        """Grow the storage to cover world cells (and margin cells round them); their storage indices."""
        if len(world_cells) == 0:
            return world_cells
        low, high = world_cells.min(axis=0) - margin, world_cells.max(axis=0) + margin
        self._cover(low, high - low + 1)
        return world_cells - self._first

    def _paint(self, name: str, points, radius: float, value: bool) -> None:
        """Set value in every cell of layer name within radius (m) of the points, and mark them changed."""
        r = int(np.ceil(radius / self.cell_size))
        cells = self._cover_cells(self._cells(points), margin=r)
        if len(cells) == 0:
            return
        hit = (cells[:, None, :] + (np.argwhere(self._disc(radius)) - r)[None, :, :]).reshape(-1, 2)
        getattr(self, name)[hit[:, 0], hit[:, 1]] = value
        self._touch(self._box_of(hit))

    def _disc(self, radius: float) -> np.ndarray:
        """Cells within radius (m) of the middle one, measured between cell centers."""
        r = int(np.ceil(radius / self.cell_size))
        di, dj = np.indices((2 * r + 1, 2 * r + 1)) - r
        return (di * di + dj * dj) * self.cell_size * self.cell_size <= radius * radius

    def _touch(self, box: Box) -> None:
        if self._dirty is None:
            self._dirty = box
        else:
            a, b, c, d = self._dirty
            self._dirty = (min(a, box[0]), max(b, box[1]), min(c, box[2]), max(d, box[3]))

    @staticmethod
    def _box_of(cells: np.ndarray) -> Box:
        return (int(cells[:, 0].min()), int(cells[:, 0].max()) + 1, int(cells[:, 1].min()), int(cells[:, 1].max()) + 1)

    @staticmethod
    def _grow(box: Box, k: int) -> Box:
        return (box[0] - k, box[1] + k, box[2] - k, box[3] + k)

    def _clip(self, box: Box) -> Box:
        n, m = self._state.shape
        return (max(box[0], 0), min(box[1], n), max(box[2], 0), min(box[3], m))
