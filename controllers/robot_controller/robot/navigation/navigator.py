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
from robot.perception.hazards import FIRE
from robot.utils.body import HALF_LENGTH, HALF_WIDTH
from robot.utils.geometry import to_robot
from robot.utils.numeric import normalize_angle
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
    hazard_gap = 0.25          # keep the body this far from a hazard while driving (its edge is only known to ~0.1) ...
    hazard_look = 0.8          # ... looking this far ahead (s)
    hazard_speed = 0.25        # m/s at most when steering clear of one ...
    hazard_steering = (0.0, 0.3, 0.6, 0.9, 1.2)  # ... by turning this much more or less (rad/s)
    hazard_turn = 0.5          # none of those keeps clear: turn on the spot, at least this fast (rad/s)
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
        self._turning = 0.0        # which way it turns on the spot to get clear of a hazard (1 left, -1 right, 0 not)

    @property
    def path(self) -> List[Point]:
        return self.pursuit.path

    # ------------------------------------------------------------------ maps
    def add_sweep(self, time: float, pose: Pose, points: np.ndarray) -> None:
        """Add a lidar sweep (robot frame, leveled) to the height map and cost map."""
        self.height_map.update(pose, points)
        self.costmap.update_from_height_map(self.height_map, time)

    def add_hazards(self, hazards) -> None:
        """Keep off these hazards (HazardDetector.hazards) from now on."""
        margins = {}
        for hazard in hazards:
            margin = self.costmap.fire_margin if hazard.kind == FIRE else self.costmap.spill_margin
            for cell, point in zip(sorted(hazard.cells), hazard.points.tolist()):
                wide = max(margin, self.costmap.unseen_margin) if cell in hazard.unseen else margin
                margins[tuple(point)] = max(margins.get(tuple(point), 0.0), wide)  # (a fire can burn on a spill)
        for margin in set(margins.values()):
            self.costmap.add_hazards([p for p, m in margins.items() if m == margin], margin)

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
        self.plan_cost = self.costmap.escape_cost(start, self.costmap.robot_radius + 0.1, home=self.home)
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
        speed *= max(room, self.slow_factor) * self._obstacle_slowdown(pose)
        if self._drives_onto_hazard(pose, speed, turn):
            speed, turn = self._steer_clear(pose, speed, turn, lookahead)  # the path keeps clear, a wide turn onto it may not
        else:
            self._turning = 0.0
        return self._remember_speed((speed, turn)), step

    def hold(self) -> Command:
        """Stand still."""
        return self._remember_speed((0.0, 0.0))

    def _remember_speed(self, command: Command) -> Command:
        self._speed = command[0]
        return command

    def _steer_clear(self, pose: Pose, speed: float, turn: float, lookahead: float) -> Command:
        """The command closest to this one that keeps off the hazards: slowly past them, else a turn on the spot."""
        speed = min(speed, self.hazard_speed)
        for change in self.hazard_steering:
            for other in (turn + change, turn - change):
                if abs(other) <= self.pursuit.max_turn_rate and not self._drives_onto_hazard(pose, speed, other):
                    self._turning = 0.0
                    return speed, other
        if self._turning == 0.0:
            self._turning = self._clear_side(pose, lookahead)  # stick to it, not back and forth
        return 0.0, self._turning * max(abs(turn), self.hazard_turn)

    def _clear_side(self, pose: Pose, lookahead: float) -> float:
        """Which way (1 left, -1 right) to turn to where it can drive off, as near to where the path leads as it can."""
        toward = self.pursuit.angle_to_path(pose, lookahead)
        for off in np.arange(0.0, math.pi, 0.15):
            for angle in sorted((normalize_angle(toward + off), normalize_angle(toward - off)), key=abs):
                if not self._drives_onto_hazard(Pose(pose.x, pose.y, pose.theta + angle), self.hazard_speed, 0.0):
                    return math.copysign(1.0, angle)
        return math.copysign(1.0, toward)

    def _drives_onto_hazard(self, pose: Pose, speed: float, turn: float) -> bool:
        """Whether this command soon brings the body within hazard_gap of a hazard, and closer than it is now."""
        hazards = self.costmap.hazard_points()
        if speed <= 0.0 or len(hazards) == 0:
            return False
        hazards = hazards[np.hypot(hazards[:, 0] - pose.x, hazards[:, 1] - pose.y) < 1.5]
        if len(hazards) == 0:
            return False

        def gap(x, y, theta):
            """From the body to the nearest hazard point (m)."""
            p = np.abs(to_robot(Pose(x, y, theta), hazards)) - (HALF_LENGTH, HALF_WIDTH)
            return float(np.hypot(*np.maximum(p, 0.0).T).min())

        # closer where the only way home squeezes past one
        keep = float(np.clip(self.costmap.way_out_gap - HALF_WIDTH - 0.05, 0.05, self.hazard_gap))
        now = gap(pose.x, pose.y, pose.theta)
        x, y, theta, dt = pose.x, pose.y, pose.theta, 0.1
        for _ in range(int(round(self.hazard_look / dt))):
            theta += turn * dt
            x, y = x + speed * math.cos(theta) * dt, y + speed * math.sin(theta) * dt
            if (ahead := gap(x, y, theta)) < keep and ahead <= now:
                # (already over one, every way looks equally close: go by the path, which leads out)
                return now > 0.0
        return False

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
        """Distance along the path (m) to the first obstacle or hazard in front of the robot, or None."""
        rest = self.pursuit.remaining()
        if len(rest) < 2:
            return None
        obstacles = self.height_map.obstacles()
        if not self.costmap.in_hazard(pose.x, pose.y):  # (standing in one, the path leads out of it)
            obstacles = np.vstack([obstacles, self.costmap.hazard_points()])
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
