"""Actions: everything the robot can do. The base class, and the record of failed tries.

An action has:
- begin(): if there's something to do now, start it and return True (called at each plan)
- step(): every step; can finish, hand over to another action, or take the wheels. None: carry on
- act(): every step; this step's wheel command
- fail(): give it up for now; it waits retry_wait before trying again, and stops after max_tries
- interruptible: whether a higher-priority action may take over mid-way

To add a job: write an Action (in its own module here, e.g. claw.py), give it a priority, and add it to the
runner's list. New hardware goes on the runner as a service, like runner.nav.
"""
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Hashable, List, Optional

from robot.utils.types import Command, Point, Pose


class Action:
    """One thing the robot does, at a point."""
    priority = None        # lower goes first; None: only started by another action
    interruptible = True
    retry_wait = 0.0       # s to wait before retrying a failed target
    max_tries = math.inf
    same_place = 0.5       # m: targets closer than this are the same (when they have no key)

    def __init__(self, point: Point, key: Optional[Hashable] = None):
        self.point = tuple(point)   # world (x, y)
        self.key = key              # identity, e.g. the victim's number; None: matched by point

    @property
    def name(self) -> str:
        return type(self).__name__

    def same_as(self, other: Optional["Action"]) -> bool:
        """Whether other is the same action with the same target."""
        return other is not None and type(other) is type(self) and (
            other.key == self.key if self.key is not None else math.dist(other.point, self.point) < self.same_place)

    @classmethod
    def begin(cls, runner, time: float, pose: Pose, search) -> bool:
        return False

    def step(self, runner, time: float, pose: Pose) -> Optional[Command]:
        return None

    def act(self, runner, time: float, pose: Pose, roll: float, pitch: float) -> Command:
        return 0.0, 0.0

    def fail(self, runner, time: float, reason: str) -> "Attempt":
        """Give this target up for now: count the try, and stop it if it's running."""
        attempt = runner.failed.add(self, reason, time)
        if self.same_as(runner.current):
            runner.clear_action()
        return attempt


@dataclass
class Attempt:
    """Failed tries at one target."""
    action: Action                  # as it was when it first failed
    tries: int = 0
    retry_after: float = 0.0        # earliest retry time (inf: never)


@dataclass
class FailedActions:
    attempts: List[Attempt] = field(default_factory=list)
    reasons: Counter = field(default_factory=Counter)  # failed tries by reason

    def find(self, action: Action) -> Optional[Attempt]:
        """The record for action's target, if any."""
        for a in self.attempts:
            if action.same_as(a.action):
                return a
        return None

    def add(self, action: Action, reason: str, time: float = 0.0) -> Attempt:
        """Count a failed try at action's target. It may be retried after retry_wait, until max_tries."""
        self.reasons[reason] += 1
        attempt = self.find(action)
        if attempt is None:
            attempt = Attempt(action)
            self.attempts.append(attempt)
        attempt.tries += 1
        retry = math.inf if attempt.tries >= action.max_tries else time + action.retry_wait
        attempt.retry_after = max(attempt.retry_after, retry)
        return attempt

    def ready(self, action: Action, time: float) -> bool:
        """Whether action's target may be tried now."""
        attempt = self.find(action)
        return attempt is None or time >= attempt.retry_after

    def of_kind(self, name: str) -> List[Attempt]:
        """The records of one kind of action, by class name (e.g. "DriveToFrontier")."""
        return [a for a in self.attempts if a.action.name == name]
