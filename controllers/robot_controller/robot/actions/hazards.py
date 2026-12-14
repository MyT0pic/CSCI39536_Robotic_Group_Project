"""Looking at hazards.

- DriveToFire: drive to where a fire can be seen from another side than so far, then LookAtFire
- LookAtFire: turn to the fire and look for a moment

A fire hides most of what it burns on: from one side only a thin rim of a burning oil spill shows.
"""
import math
from typing import Optional

import numpy as np

from robot.actions.base import Action
from robot.actions.navigation import DrivingAction
from robot.mapping.grid_map import GridMap
from robot.navigation.planner import line_cells
from robot.perception.hazards import FIRE
from robot.utils.geometry import all_cell_centers
from robot.utils.numeric import clamp, normalize_angle
from robot.utils.types import Cell, Point


class DriveToFire(DrivingAction):
    """Drive to a second side of the nearest fire that has only been seen from one."""
    priority = 1.5                      # after the victims, before exploring on
    ring = (1.5, 3.0)                   # m: look from this far (from the fire's center)
    other_side = math.radians(60)       # at least this far round from every side it was seen from
    flames = 0.8                        # m: what stands this close to the fire's center doesn't count as in the way
    retry_wait = 30.0
    max_tries = 2

    def __init__(self, fire, spot: Point = None):
        super().__init__((fire.x, fire.y), key=fire.number)
        self.fire = fire
        self.spot = spot                # where to look from, world (x, y) (the grid's cells shift as it grows)

    @classmethod
    def begin(cls, runner, time, pose, search):
        """Go to the cheapest spot with a view of another side. None reachable (yet): leave it, the map may grow."""
        if runner.hazards is None:
            return False
        fires = [h for h in runner.hazards.hazards
                 if h.kind == FIRE and not h.looked and h.seen_from and runner.failed.ready(cls(h), time)]
        for fire in sorted(fires, key=lambda h: math.dist((h.x, h.y), (pose.x, pose.y))):
            cell = None
            if cls(fire).same_as(runner.current):  # on its way: the sides it passes don't make the trip pointless
                cell = runner.nav.grid.cell_of(*runner.current.spot)
                cell = cell if runner.nav.grid.inside(np.array([cell]))[0] and search.reachable(cell) else None
            cell = cell or cls._viewpoint(runner.nav, search, fire)
            if cell is None:
                continue
            action = cls(fire, tuple(runner.nav.grid.centers([cell])[0]))
            keep = action.same_as(runner.current)
            if not keep:
                print(f"[HAZARD] going to see fire {fire.number} from another side, t={time:.1f} s")
            runner.run(action, time, search.path_to(cell), keep=keep, new_target=not keep)
            return True
        return False

    @classmethod
    def _viewpoint(cls, nav, search, fire) -> Optional[Cell]:
        """The cheapest reachable cell that sees the fire from another side, or None."""
        centers = all_cell_centers(search.shape, nav.grid.first, nav.grid.cell_size)
        dx, dy = centers[..., 0] - fire.x, centers[..., 1] - fire.y
        gap, side = np.hypot(dx, dy), np.arctan2(dy, dx)
        ok = (np.isfinite(search.distance) & (gap >= cls.ring[0]) & (gap <= cls.ring[1])
              & (nav.costmap.clearance >= nav.costmap.comfort_radius)  # room to turn toward it
              & ~nav.costmap.near_hazard)  # not beside a spill: its edge may not have been seen yet
        for seen in fire.seen_from:
            ok &= np.abs((side - seen + math.pi) % math.tau - math.pi) >= cls.other_side
        cells = np.argwhere(ok)
        blocked = nav.costmap.state == GridMap.BLOCKED
        blocked &= gap > cls.flames
        middle = tuple(nav.grid.cell_of(fire.x, fire.y))
        for i, j in cells[np.argsort(search.distance[ok])]:
            line = np.array(line_cells([(int(i), int(j)), middle]))
            line = line[nav.grid.inside(line)]
            if not blocked[line[:, 0], line[:, 1]].any():
                return int(i), int(j)
        return None

    def step(self, runner, time, pose):
        """There: turn and look."""
        if runner.nav.pursuit.done:
            runner.switch_to(LookAtFire(self.fire, time))
            return runner.nav.hold()
        return None


class LookAtFire(Action):
    """Turn to a fire and look at it for a moment. Follows DriveToFire; can't be interrupted."""
    interruptible = False
    hold = 1.5           # s of looking, once facing it
    give_up = 8.0        # s: done by then in any case
    facing = 0.15        # rad
    turn_rate = 1.0      # rad/s at most

    def __init__(self, fire, start: float):
        super().__init__((fire.x, fire.y), key=fire.number)
        self.fire = fire
        self.start = start
        self.facing_since: Optional[float] = None

    def step(self, runner, time, pose):
        off = self._off(pose)
        if self.facing_since is None and abs(off) < self.facing:
            self.facing_since = time
        looked = self.facing_since is not None and time - self.facing_since >= self.hold
        if not looked and time - self.start < self.give_up:
            return None
        self.fire.looked = True
        print(f"[HAZARD] looked at fire {self.fire.number} from another side, t={time:.1f} s")
        runner.clear_action()
        runner.resume(time)  # standing here wasn't being stuck
        return None

    def act(self, runner, time, pose, roll, pitch):
        runner.nav.hold()
        return 0.0, clamp(2.0 * self._off(pose), (-self.turn_rate, self.turn_rate))

    def _off(self, pose) -> float:
        """How far the fire is from straight ahead (rad, positive to the left)."""
        return normalize_angle(math.atan2(self.point[1] - pose.y, self.point[0] - pose.x) - pose.theta)
