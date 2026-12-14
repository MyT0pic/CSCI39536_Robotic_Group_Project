import base64
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2
import numpy as np

from robot.mapping.grid_map import GridMap
from robot.navigation.frontiers import FrontierSelector, fill_small_gaps, find_frontiers, near_trail
from robot.perception.hazards import FIRE
from robot.perception.victims import VICTIM_MODEL
from robot.utils.geometry import to_world

FOLDER = os.path.dirname(os.path.abspath(__file__))
FILES = {"/": "text/html", "/style.css": "text/css", "/script.js": "text/javascript"}
FILES.update({f"/assets/{name}": "image/svg+xml" for name in os.listdir(os.path.join(FOLDER, "assets"))})

WALL_HEIGHT = 0.9     # m: blocked cells at least this tall are drawn as walls (the site's barrier is about 1.1)
MARKER_RADIUS = 0.5   # m: obstacles this close to a victim or a fire are the victim or the flames, so not drawn
UNSEEN_GROUND = 0.2   # m above the robot's center: ground not mapped yet may be up to this high
UNEXPLORED, FLOOR, RUBBLE, WALL = range(4)
COLORS = np.array([(180, 174, 169), (255, 255, 255), (78, 124, 166), (43, 43, 43)], np.uint8)  # BGR, as in style.css
PIXELS = 4            # per cell


class LiveView:
    """The page asks for the newest data over and over. It gets the last reply prepared, and update() then
    prepares the next one, so nothing is done while no page is open."""
    port = 8765

    def __init__(self, enabled: bool = True, open_browser: bool = True):
        self.url = None
        self.sweep = None           # the newest lidar sweep: (pose, points in the robot's frame, leveled)
        self.replies = {"/live": b"null", "/camera": b"null", "/map": b"null"}
        self.wanted = set()         # the replies to prepare
        self.page_open = False      # a page has asked for something
        self._manual_grid = GridMap()
        if enabled:
            self._start_server()
            if open_browser:
                threading.Timer(2.5, self._open_browser).start()

    def update(self, time: float, pose, runner, slam, detector, hazards, camera, manual: bool = False) -> None:
        """Prepare what the page asked for."""
        if "/live" in self.wanted:
            lidar = lidar_hits(*self.sweep, runner.nav.grid) if self.sweep else []
            self._reply("/live", live_data(time, pose, runner, detector, lidar, manual))
        if "/camera" in self.wanted and camera:
            self._reply("/camera", camera_data(camera))
        if "/map" in self.wanted:
            grid, state = runner.nav.grid, runner.nav.costmap.state
            if manual:  # the robot isn't planning, so its own map stands still
                self._manual_grid.build(slam.nav_points())
                grid, state = self._manual_grid, self._manual_grid.state
            if state.size:
                self._reply("/map", map_data(grid, state, runner.nav, detector, hazards))

    def _reply(self, path: str, data) -> None:
        self.wanted.discard(path)
        self.replies[path] = json.dumps(data, separators=(",", ":")).encode()

    def _start_server(self) -> None:
        try:
            server = Server(("127.0.0.1", self.port), Handler)  # this computer only
        except OSError:  # another run has that port: take any free one
            server = Server(("127.0.0.1", 0), Handler)
        server.view = self
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{server.server_port}"
        print(f"[VIEW] live view at {self.url}")

    def _open_browser(self) -> None:
        if not self.page_open:  # (one may be left open from the last run)
            webbrowser.open(self.url)


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"  # (on Windows that would share another run's port)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"     # keeps the connection open between requests
    disable_nagle_algorithm = True    # sends small replies at once

    def do_GET(self):
        view = self.server.view
        if self.path in view.replies:
            view.wanted.add(self.path)
            view.page_open = True
            self._send("application/json", view.replies[self.path])
        elif self.path in FILES:
            name = self.path.strip("/") or "index.html"
            with open(os.path.join(FOLDER, name), "rb") as file:
                self._send(FILES[self.path], file.read())
        else:
            self.send_error(404)

    def _send(self, kind: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


# ---------------------------------------------------------------------- what the page gets
def live_data(time: float, pose, runner, detector, lidar: list, manual: bool = False) -> dict:
    """Where the robot is, what it's doing and what its lidar hits."""
    status, goal, path = runner.status, runner.goal, runner.nav.pursuit.remaining()
    if manual:
        status, goal, path = "Manual", None, []
    return {
        "time": time,
        "pose": [pose.x, pose.y, pose.theta],
        "status": status,
        "goal": rounded(goal) if goal else None,
        "path": rounded(path),
        "lidar": lidar,
        "victims": [{"number": v.number, "at": rounded([v.x, v.y])} for v in detector.victims],
    }


def map_data(grid: GridMap, state: np.ndarray, nav, detector, hazards) -> dict:
    """The robot's map as a picture, with the frontiers, the trail and the hazards. state: the cost map's."""
    state = FrontierSelector.exploration_state(grid, state, nav.visited)
    frontiers = find_frontiers(state, FrontierSelector.min_frontier_size)
    state = fill_small_gaps(state)
    marked = [(v.x, v.y) for v in detector.victims]
    for hazard in hazards.hazards:
        if hazard.kind == FIRE:
            marked.extend(hazard.points)
    state[(state == GridMap.BLOCKED) & near_trail(grid, marked, MARKER_RADIUS)] = GridMap.FREE
    explored = grid.centers(np.argwhere(state == GridMap.FREE))
    return {
        "picture": map_picture(state, grid.top),
        "corner": rounded(grid.first * grid.cell_size),
        "size": rounded(np.array(state.shape) * grid.cell_size),
        "bounds": rounded([explored.min(axis=0), explored.max(axis=0)]) if len(explored) else None,
        "explored": int((state != GridMap.UNKNOWN).sum() * grid.cell_size ** 2),
        "frontiers": rounded(grid.centers(np.vstack(frontiers))) if frontiers else [],
        "trail": rounded(nav.visited),
        "home": nav.home,
        "hazards": [{"kind": h.kind, "at": rounded([h.x, h.y]), "cells": rounded(h.points)} for h in hazards.hazards],
    }


def map_picture(state: np.ndarray, top: np.ndarray) -> str:
    """The map's cells in their colors, as a PNG with north up."""
    blocked = state == GridMap.BLOCKED
    with np.errstate(invalid="ignore"):
        wall = (blocked & (top >= WALL_HEIGHT)).astype(np.uint8)
    # the lidar sees only the faces of a wall: fill in between them
    wall = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), borderValue=0)
    wall |= cv2.dilate(wall, np.ones((3, 3), np.uint8)) & blocked  # its ragged edges
    cells = np.select([wall > 0, blocked, state == GridMap.FREE], [WALL, RUBBLE, FLOOR], UNEXPLORED)
    cells = np.flipud(cells.T).astype(np.uint8)
    picture = cv2.resize(cells, None, fx=PIXELS, fy=PIXELS, interpolation=cv2.INTER_NEAREST)
    picture = cv2.medianBlur(picture, 5)  # rounds the corners off
    return encoded(".png", COLORS.take(picture, axis=0))


def lidar_hits(pose, points: np.ndarray, grid: GridMap) -> list:
    """A sweep's hits on things standing up (not the ground, which is bumpy), one per 5 cm."""
    hits = to_world(pose, points[:, :2])
    ground = np.full(len(points), pose.z + UNSEEN_GROUND)
    cells = grid.cells_of(hits)
    on_map = grid.inside(cells)
    mapped = grid.ground[cells[on_map, 0], cells[on_map, 1]]
    ground[on_map] = np.where(np.isnan(mapped), ground[on_map], mapped)
    hits = hits[pose.z + points[:, 2] - ground > GridMap.step_height]
    _, one_each = np.unique(np.floor(hits * 20).astype(int), axis=0, return_index=True)
    return rounded(hits[one_each])


def camera_data(camera) -> Optional[str]:
    """The camera's image as a JPEG, with boxes around the victims in it."""
    data = camera.getImage()
    if not data:
        return None
    width, height = camera.getWidth(), camera.getHeight()
    image = np.frombuffer(data, np.uint8).reshape(height, width, 4)[..., :3].copy()
    if camera.hasRecognition():
        for person in camera.getRecognitionObjects():
            if person.getModel() == VICTIM_MODEL:
                x, y = list(person.getPositionOnImage())[:2]
                w, h = list(person.getSizeOnImage())[:2]
                cv2.rectangle(image, (x - w // 2, y - h // 2), (x + w // 2, y + h // 2), (139, 77, 226), 2)
    return encoded(".jpg", image)


def encoded(kind: str, image: np.ndarray) -> str:
    return base64.b64encode(cv2.imencode(kind, image)[1]).decode()


def rounded(points) -> list:
    """To whole cm."""
    return np.round(np.asarray(points, dtype=float), 2).tolist()
