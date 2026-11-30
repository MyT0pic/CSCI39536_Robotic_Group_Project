"""Driving actions. They drive with the runner's navigator (runner.nav).

- DriveToVictim: drive to the nearest unreported victim, then StopNearVictim
- StopNearVictim: hold still beside the victim, then report them
- DriveToFrontier: drive to the best frontier
- DriveHome: with nothing left to explore, drive home and finish
"""
import math

from robot.actions.base import Action
from robot.mapping.grid_map import GridMap
from robot.navigation.planner import best_in_ring, closest_reachable, extend_past
from robot.utils.types import Cell, Point


class DrivingAction(Action):
    """An action that follows its path with the navigator. Recovery may step in."""

    def act(self, runner, time, pose, roll, pitch):
        command, trouble = runner.nav.drive(time, pose, roll, pitch)
        runner.after_recovery(time, trouble)
        return (0.0, 0.0) if runner.finished else command


class DriveToVictim(DrivingAction):
    """Drive to the nearest unreported victim and stop beside them."""
    priority = 1
    stop = 1.2           # m: stop this close to the victim (about 0.7 m gap) ...
    fallback = 1.35      # ... or this close, if nothing nearer is reachable
    retry_wait = 20.0
    max_tries = 3

    def __init__(self, victim, cell: Cell = None, stop_radius: float = stop):
        super().__init__((victim.x, victim.y), key=victim.number)
        self.victim = victim
        self.cell = cell                  # where to stop
        self.stop_radius = stop_radius

    @classmethod
    def begin(cls, runner, time, pose, search):
        """Drive to the cheapest reachable cell beside the nearest victim. Unreachable: a failed try."""
        if runner.victims is None:
            return False
        victim = runner.victims.nearest_unreported(pose, available=lambda v: runner.failed.ready(cls(v), time))
        if victim is None:
            return False
        nav = runner.nav
        near = nav.costmap.keep_out_radius
        for stop_radius in (cls.stop, cls.fallback):
            cell = best_in_ring(search, nav.grid, (victim.x, victim.y), (near, stop_radius))
            if cell is not None:
                break
        else:
            cls(victim).fail(runner, time, "unreachable")
            return False
        action = cls(victim, cell, stop_radius)
        keep = action.same_as(runner.current)
        if not keep:
            print(f"[VICTIM] approaching victim {victim.number} at ({victim.x:.2f}, {victim.y:.2f}), "
                  f"{math.dist((pose.x, pose.y), action.point):.2f} m away, t={time:.1f} s")
        # follow the path to within a cell of its end: that's the stopping spot
        runner.run(action, time, search.path_to(cell), keep=keep, new_target=not keep, tolerance=nav.grid.cell_size)
        return True

    def step(self, runner, time, pose):
        """Close enough (or at the end of the path): stop and hold."""
        dist = math.dist((pose.x, pose.y), (self.victim.x, self.victim.y))
        if dist <= self.stop_radius or (runner.nav.pursuit.done and dist <= self.stop_radius + GridMap.cell_size):
            runner.switch_to(StopNearVictim(self.victim, until=time + StopNearVictim.hold))
            print(f"[VICTIM] stopped {dist:.2f} m from victim {self.victim.number}, "
                  f"holding {StopNearVictim.hold:.0f} s")
            return runner.nav.hold()
        return None

    def fail(self, runner, time, reason):
        print(f"[VICTIM] can't get to victim {self.key} ({reason}), exploring on, t={time:.1f} s")
        return super().fail(runner, time, reason)


class StopNearVictim(Action):
    """Hold still beside a victim, then report them. Follows DriveToVictim; can't be interrupted."""
    interruptible = False
    hold = 3.0           # s

    def __init__(self, victim, until: float):
        super().__init__((victim.x, victim.y), key=victim.number)
        self.victim = victim
        self.until = until

    def step(self, runner, time, pose):
        if time < self.until:
            return runner.nav.hold()
        v = self.victim
        v.reported = True
        print(f"[VICTIM] REPORTED victim {v.number} at ({v.x:.2f}, {v.y:.2f}), robot "
              f"{math.dist((pose.x, pose.y), (v.x, v.y)):.2f} m away, t={time:.1f} s")
        runner.clear_action()
        runner.resume(time)  # the hold wasn't being stuck
        return None


class DriveToFrontier(DrivingAction):
    """Drive to a frontier (the edge of the mapped area) and on through it."""
    priority = 2
    beyond = 2.0         # m: the path carries on this far past the frontier
    min_travel = 0.3     # m: closer than this and still unexplored: give it up for now

    def __init__(self, point: Point, cell: Cell = None):
        super().__init__(point)
        self.cell = cell                  # the cell to drive through

    @classmethod
    def begin(cls, runner, time, pose, search):
        """Drive to the best frontier worth the trip."""
        nav = runner.nav
        current = runner.current if isinstance(runner.current, DriveToFrontier) else None
        goals = nav.frontiers.rank(pose, nav.grid, nav.costmap, search, nav.visited,
                                   current.point if current else None, not isinstance(runner.current, DriveHome))
        too_close = max(cls.min_travel, nav.pursuit.goal_tolerance + 0.1)
        for point, cell in goals:
            action = cls(point, cell)
            if math.dist(nav.grid.centers([cell])[0], (pose.x, pose.y)) < too_close:
                # as close as it gets, yet unexplored (e.g. behind rubble): try another side later
                action.fail(runner, time, "can't get closer")
                continue
            past = extend_past(cell, search, nav.costmap.clearance, nav.costmap.comfort_radius,
                               int(cls.beyond / nav.grid.cell_size))
            keep = current is not None and math.dist(point, current.point) < nav.frontiers.goal_keep_radius
            runner.run(action, time, search.path_to(past), keep=keep, new_target=not action.same_as(current))
            return True
        return False


class DriveHome(DrivingAction):
    """Drive home (or as close as it can get) and finish."""
    priority = 3
    tolerance = 0.3      # m: home this close
    wait = 3.0           # s idle before heading home

    @classmethod
    def begin(cls, runner, time, pose, search):
        """Head home once nothing is left to explore (or keep heading home)."""
        nav = runner.nav
        heading_home = isinstance(runner.current, DriveHome)
        if not (heading_home or nav.frontiers.none_worth_it or runner.idle_for(time) >= cls.wait):
            return False
        home_cell = nav.grid.cell_of(*nav.home)
        cell = closest_reachable(search, home_cell)  # never None: the robot's own cell is reachable
        target = nav.home if tuple(cell) == tuple(home_cell) else tuple(nav.grid.centers([cell])[0])
        if math.dist((pose.x, pose.y), target) < cls.tolerance:
            runner.finish()
            return True
        runner.run(cls(target), time, search.path_to(cell), new_target=not heading_home)
        return True

    def step(self, runner, time, pose):
        if math.dist((pose.x, pose.y), self.point) < self.tolerance:
            runner.finish()
            return 0.0, 0.0
        return None
