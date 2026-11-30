"""Manual override: arrow keys or WASD take control; no keys for a while hands it back to autonomy."""
from typing import Optional

from controller import Keyboard

from robot.utils.types import Command


class ManualOverride:
    timeout = 2.0   # s without a key before autonomy takes back over
    speed = 0.5     # m/s
    turn = 1.0      # rad/s

    def __init__(self, keyboard):
        self.keyboard = keyboard
        self.active = False
        self.switched = False     # the mode changed in the last update
        self._last_key = -1e9

    def read(self) -> Optional[Command]:
        """(speed m/s, turn rad/s) from arrow keys or WASD, or None if no drive key is held."""
        speed = turn = 0.0
        pressed = False
        key = self.keyboard.getKey()
        while key != -1:                       # several keys can be held at once
            k = key & Keyboard.KEY             # strip shift/ctrl/alt bits
            if k in (Keyboard.UP, ord("W")):
                speed += self.speed; pressed = True
            elif k in (Keyboard.DOWN, ord("S")):
                speed -= self.speed; pressed = True
            elif k in (Keyboard.LEFT, ord("A")):
                turn += self.turn; pressed = True      # positive = left
            elif k in (Keyboard.RIGHT, ord("D")):
                turn -= self.turn; pressed = True
            key = self.keyboard.getKey()
        return (speed, turn) if pressed else None

    def update(self, now: float) -> Optional[Command]:
        """The manual command while manual control is active, else None.

        Any drive key takes control; no keys for timeout hands it back. Keys held -> drive; keys just released ->
        hold still until the timeout expires.
        """
        manual = self.read()
        self.switched = False
        if manual is not None:
            if not self.active:
                self.active = True
                self.switched = True
                print("[MODE] MANUAL")
            self._last_key = now
        elif self.active and now - self._last_key > self.timeout:
            self.active = False
            self.switched = True
            print("[MODE] AUTONOMOUS")
        if not self.active:
            return None
        return manual if manual is not None else (0.0, 0.0)
