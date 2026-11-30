"""Navigator: the driving service.

It keeps the maps, plans paths, follows them, and handles trouble while driving.

The pieces:
- FrontierSelector (frontiers.py): which frontier is worth the trip
- the planner (planner.py): paths over the cost map
- PurePursuit (pure_pursuit.py): following the path
- Recovery (recovery.py): tipping, being stuck, backing up
"""
import math
from typing import Callable, List, Optional, Tuple

import numpy as np

from robot.mapping.grid_map import GridMap
from robot.mapping.local_height_map import LocalHeightMap
from robot.navigation.costmap import CostMap
from robot.navigation.frontiers import FrontierSelector
from robot.navigation.planner import PathSearch, route, still_good
from robot.navigation.pure_pursuit import PurePursuit
from robot.navigation.recovery import Recovery, Step
from robot.utils.body import HALF_LENGTH
from robot.utils.geometry import to_robot
from robot.utils.types import Cell, Command, Point, Pose


class Navigator:
    # Settings (m and s)
    min_replan_gap = 0.2       # early plans at most this often
    keep_path_slack = 1.1      # keep the current path unless a new one is this much cheaper
    slow_factor = 0.4          # speed share right next to obstacles ...
    full_speed_clearance = 0.5  # ... full speed with this much room
    min_lookahead = 0.5        # lookahead next to obstacles (more in the open)
    obstacle_look = 1.2        # watch this much path ahead for obstacles ...
    obstacle_width = 0.27      # ... this close to it (half the body width) ...
    obstacle_stop = 0.45       # ... and stop this far before one
    trail_spacing = 0.1        # trail point spacing

    def __init__(self, failed=None):
        """failed: FailedActions, so frontier choice can skip given-up frontiers."""
        self.grid = GridMap()            # from the SLAM map
        self.costmap = CostMap()         # kept between plans
        self.height_map = LocalHeightMap()
        self.pursuit = PurePursuit()
        self.recovery = Recovery(self.costmap, self.height_map)
        self.frontiers = FrontierSelector(failed)
        self.visited: List[Point] = []   # the trail
        self.home: Optional[Point] = None
        self.plan_cost = np.zeros((0, 0))  # the cost the last search used
        self.obstacle_replans = 0
        self._last_plan = -math.inf
        self._speed = 0.0

    @property
    def path(self) -> List[Point]:
        return self.pursuit.path

    # ------------------------------------------------------------------ maps
    def add_sweep(self, time: float, pose: Pose, points: np.ndarray) -> None:
        """Add a lidar sweep (robot frame, leveled) to the height map and cost map."""
        self.height_map.update(pose, points)
        self.costmap.update_from_height_map(self.height_map, time)

    def remember(self, pose: Pose) -> None:
        """Record home (the first time) and the trail."""
        if self.home is None:
            self.home = (pose.x, pose.y)
        if not self.visited or math.dist((pose.x, pose.y), self.visited[-1]) >= self.trail_spacing:
            self.visited.append((pose.x, pose.y))
            self.costmap.add_trail([(pose.x, pose.y)])

    def update_maps(self, time: float, pose: Pose, map_points: Callable[[], np.ndarray],
                    keep_out: List[Point]) -> Tuple[Optional[PathSearch], Optional[Step]]:
        """Update the maps and search from the robot. Returns (search or None, recovery step or None)."""
        self._last_plan = time
        points = map_points()
        if len(points) == 0:
            return None, None
        self.grid.build(points)
        self.costmap.sync_grid(self.grid)
        self.costmap.set_robot(pose.x, pose.y)  # where it stands is always drivable
        self.costmap.set_keep_out(keep_out)     # people
        self.costmap.refresh()
        start = self.grid.cell_of(pose.x, pose.y)
        if not self.grid.inside(np.array([start]))[0]:
            return None, None
        # let the robot drive out of a tight spot (e.g. right after backing up)
        self.plan_cost = self.costmap.escape_cost(start, self.costmap.robot_radius + 0.1)
        search = PathSearch(self.plan_cost, start)
        boxed, step = self.recovery.boxed_in(time, pose, int(np.isfinite(search.distance).sum()))
        return (None if boxed else search), step

    # ------------------------------------------------------------------ paths
    def set_path(self, time: float, raw: List[Cell], keep: bool, new_target: bool,
                 tolerance: Optional[float] = None) -> None:
        """Follow the grid path raw.

        keep: stay on the current path if it's still about as good (avoids weaving).
        new_target: restart recovery.
        tolerance: how close to the end counts as done.
        """
        cells, path = route(raw, self.plan_cost, self.grid)
        if keep and still_good(self.pursuit.remaining(), cells, self.grid, self.plan_cost, self.keep_path_slack):
            return
        if new_target:
            self.recovery.reset(time)
        self.pursuit.set_path(path.tolist(), tolerance=tolerance)

    def stop(self) -> None:
        """Drop the path."""
        self.pursuit.set_path([])

    def wants_plan(self, time: float, pose: Pose) -> bool:
        """Whether to plan early: the path is used up, or something is on it."""
        if time < self._last_plan + self.min_replan_gap:
            return False
        if self.pursuit.done:
            return True
        if self._obstacle_ahead(pose) is not None:
            self.obstacle_replans += 1
            return True
        return False

    def plan_soon(self) -> None:
        """Allow the next plan right away."""
        self._last_plan = -math.inf

    # ------------------------------------------------------------------ driving
    def drive(self, time: float, pose: Pose, roll: float, pitch: float) -> Tuple[Command, Optional[Step]]:
        """This step's command along the path, and recovery's step if it stepped in."""
        step = self.recovery.check(time, pose, roll, pitch, self._speed, self.pursuit.remaining())
        if step is not None:
            self.plan_soon()
            if self.recovery.backing_up:
                self.stop()
                command = self.recovery.move(time, pose)
                if command is not None:
                    return self._remember_speed(command), step
        # slow and aim close near obstacles; fast and aim far in the open
        room = self._room(pose)
        lookahead = self.min_lookahead + room * (self.pursuit.lookahead - self.min_lookahead)
        speed, turn = self.pursuit.command(pose, lookahead)
        return self._remember_speed((speed * max(room, self.slow_factor) * self._obstacle_slowdown(pose), turn)), step

    def hold(self) -> Command:
        """Stand still."""
        return self._remember_speed((0.0, 0.0))

    def _remember_speed(self, command: Command) -> Command:
        self._speed = command[0]
        return command

    def _room(self, pose: Pose) -> float:
        """Room around the robot: 0 (tight) to 1 (open)."""
        if self.costmap.clearance.size == 0:
            return 1.0
        cell = self.grid.cells_of([(pose.x, pose.y)])
        if not self.grid.inside(cell)[0]:
            return 1.0
        tight, open_ = self.costmap.robot_radius, self.full_speed_clearance
        f = (self.costmap.clearance[cell[0, 0], cell[0, 1]] - tight) / max(open_ - tight, 1e-6)
        return float(np.clip(f, 0.0, 1.0))

    def _obstacle_ahead(self, pose: Pose) -> Optional[float]:
        """Distance along the path (m) to the first obstacle in front of the robot, or None."""
        rest = self.pursuit.remaining()
        if len(rest) < 2:
            return None
        obstacles = self.height_map.obstacles()
        if len(obstacles) == 0:
            return None
        obstacles = obstacles[to_robot(pose, obstacles)[:, 0] > HALF_LENGTH - 0.05]  # in front of the body only
        if len(obstacles) == 0:
            return None
        path = np.vstack([[pose.x, pose.y], np.asarray(rest)])
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
        path = path[along <= self.obstacle_look]
        if len(path) < 2:
            return None
        near = np.hypot(obstacles[:, None, 0] - path[None, :, 0], obstacles[:, None, 1] - path[None, :, 1])
        hit = np.flatnonzero((near < self.obstacle_width).any(axis=0))
        return float(along[hit[0]]) if len(hit) else None

    def _obstacle_slowdown(self, pose: Pose) -> float:
        """Speed share with an obstacle ahead: 1 at obstacle_look, 0 at obstacle_stop."""
        ahead = self._obstacle_ahead(pose)
        if ahead is None:
            return 1.0
        return float(np.clip((ahead - self.obstacle_stop) / (self.obstacle_look - self.obstacle_stop), 0.0, 1.0))
