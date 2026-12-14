"""Hazards: finding fire and spills (water, oil, chemical, acid) with the camera and the lidars.

The camera tells what something is: classify() labels each pixel by color. The lidars tell where it is: each lidar
point is projected into the image and takes the label of the pixel it lands on. Its height tells the real thing
from something of the same color: a spill lies flat on the ground (a wall, a drum or a victim's clothes don't) and a
fire stands up from it. The sky has no lidar points, so it can't pass for water.

Labeled points vote for the world cell they're in. A cell with enough votes is confirmed, and confirmed cells side by
side form a patch, which counts once it covers enough ground. One spill often shows up as several patches (seen from
different doors, or with a drum in the way), so patches of the same kind near each other are one Hazard.
"""
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from robot.utils.body import CAMERA_FORWARD, CAMERA_HEIGHT
from robot.utils.geometry import cell_centers, rotation_matrix, to_world
from robot.utils.numeric import normalize_angle
from robot.utils.types import Cell, Pose

WATER, OIL, CHEMICAL, ACID, FIRE = "water", "oil", "chemical", "acid", "fire"
SPILLS = (WATER, OIL, CHEMICAL, ACID)
KINDS = SPILLS + (FIRE,)   # a pixel's label is its kind's index here + 1 (0: nothing)

# Color range of each kind, (low, high) in OpenCV's HSV (hue 0-180), measured on the robot's camera in
# building_site.wbt. Where they overlap the later kind wins.
COLORS = {
    WATER: ((102, 50, 110), (109, 130, 200)),      # blue-gray, reflecting the sky
    OIL: ((111, 25, 70), (145, 75, 140)),          # dark with a bluish sheen (dark concrete is darker and grayer)
    CHEMICAL: ((38, 80, 150), (75, 255, 255)),     # green
    ACID: ((20, 80, 150), (34, 255, 255)),         # yellow
    FIRE: ((5, 85, 230), (34, 255, 255)),          # orange to yellow and glowing; shares yellow with acid
}
OIL_TEXTURE = 4.0  # oil is smooth: its brightness (0-255) varies less than this around a pixel; dark ground is speckled


@dataclass
class Hazard:
    number: int
    kind: str                                      # one of KINDS
    cells: Set[Cell] = field(default_factory=set)  # world cells it covers (HazardDetector.cell_size wide)
    unseen: Set[Cell] = field(default_factory=set)  # the ones it may go on beside: the ground there hasn't been seen
    seen_from: List[float] = field(default_factory=list)  # a fire's sides it was seen from up close (directions, rad)
    looked: bool = False                           # a fire the robot went to see from another side (actions/hazards.py)

    @property
    def points(self) -> np.ndarray:
        """World (x, y) of its cells' centers."""
        return cell_centers(np.array(sorted(self.cells)).reshape(-1, 2), (0, 0), HazardDetector.cell_size)

    @property
    def x(self) -> float:
        return float(self.points[:, 0].mean())

    @property
    def y(self) -> float:
        return float(self.points[:, 1].mean())

    @property
    def area(self) -> float:
        """Ground seen covered so far (m^2)."""
        return len(self.cells) * HazardDetector.cell_size ** 2


def classify(image: np.ndarray) -> np.ndarray:
    """Label each pixel of a BGR(A) image by color: 0 for nothing, else the kind's index in KINDS + 1. Acid and fire
    can look the same: a glowing yellow pixel is labeled fire, and its height decides (see HazardDetector)."""
    # the blur takes out the ground's speckle, which has bluish dots in it
    hsv = cv2.cvtColor(cv2.medianBlur(np.ascontiguousarray(image[..., :3]), 5), cv2.COLOR_BGR2HSV)
    labels = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for k, kind in enumerate(KINDS):
        low, high = COLORS[kind]
        match = cv2.inRange(hsv, low, high) > 0
        if kind == OIL:
            match &= _texture(image, match) < OIL_TEXTURE
        labels[match] = k + 1
    return labels


def _texture(image: np.ndarray, match: np.ndarray) -> np.ndarray:
    """How much the brightness of the matching pixels varies around each pixel (standard deviation over 7 x 7 pixels).
    The others are left out, so a bright flame beside it doesn't make oil look rough."""
    gray = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_BGR2GRAY).astype(np.float32)
    weight = match.astype(np.float32)
    share = np.maximum(cv2.blur(weight, (7, 7)), 1e-6)
    mean = cv2.blur(gray * weight, (7, 7)) / share
    return np.sqrt(np.maximum(cv2.blur(gray * gray * weight, (7, 7)) / share - mean * mean, 0.0))


class HazardDetector:
    cell_size = 0.1        # m
    max_range = 5.0        # m: hazards farther than this wait until the robot is closer
    ground_window = 3      # the ground at a cell is the lowest point within this many cells
    flat_height = 0.10     # m: a spill's points are this close to the ground ...
    fire_height = 0.15     # ... and a fire's at least this far above it
    block = 5              # pixels: a point is hidden by upright points in its block of the image or the ones beside it ...
    hidden_behind = 0.2    # ... this much (m) closer to the camera
    fire_depth = 1.0       # m: points farther than this behind the front of a flame are something behind it
    flame_foot = 0.3       # m: yellow ground this close to a fire isn't acid, it's the flames
    side_range = 3.5       # m: a fire seen from closer than this counts as seen from that side ...
    side_step = math.radians(15)  # ... a new side when this far round from the others
    burning_pool = 1.0     # m: what looks like water this close to a fire is oil
    edge_look = 0.3        # m: a spill may go on where ground this close to it hasn't been seen ...
    min_seen = 2           # ... (in this many sweeps) ...
    edge_every = 5         # ... (checked every this many sweeps)
    unseen_cells = 6       # ... in at least this many cells
    min_votes = 3          # sweeps that must agree on a cell
    link = 0.35            # m: confirmed cells this close are the same patch
    min_area = 0.1         # m^2: smaller patches don't count (yet) ...
    min_oil_patch = 3      # cells: ... but for oil, which burns: the fire hides its middle and breaks up its rim, so
                           # its patches from this size count together
    same_hazard = 2.5      # m: patches of one kind with a gap smaller than this are the same hazard

    def __init__(self, fov: float):
        """fov: the camera's horizontal field of view (rad)."""
        self.fov = fov
        self.hazards: List[Hazard] = []
        self.in_view: Counter = Counter()           # labeled lidar points by kind in the last sweep
        self._votes: Dict[Cell, Counter] = {}
        self._patches: Dict[str, List[Set[Cell]]] = {kind: [] for kind in KINDS}
        self._confirmed: Dict[str, Set[Cell]] = {kind: set() for kind in KINDS}
        self._seen: Counter = Counter()             # sweeps that saw each cell's ground (or what stands on it) in the image
        self._count = 0
        self._sweeps = 0

    def update(self, image: np.ndarray, points: np.ndarray, pose: Pose, roll: float, pitch: float) -> List[Hazard]:
        """Take a camera image (BGR or BGRA) and a lidar sweep from the same moment ((N, 3) points, robot frame, not
        leveled), at the robot's pose. Returns the hazards found for the first time."""
        xy, kinds, looked_at = self.locate(classify(image), points, roll, pitch)
        self._seen.update({(int(i), int(j)) for i, j in np.floor(to_world(pose, looked_at) / self.cell_size)})
        self.in_view = Counter(KINDS[k] for k in kinds)
        cells = np.floor(to_world(pose, xy) / self.cell_size).astype(int)
        kinds = self._burning_water_is_oil(cells, kinds)
        changed, fire_cells = set(), set()
        for i, j, k in {(int(i), int(j), int(k)) for (i, j), k in zip(cells, kinds)}:  # one vote a cell each sweep
            cell, kind = (i, j), KINDS[k]
            if kind == FIRE:
                fire_cells.add(cell)
            self._votes.setdefault(cell, Counter())[kind] += 1
            if cell not in self._confirmed[kind] and self._sure(cell, kind):
                self._confirmed[kind].add(cell)
                self._add_to_patch(cell, kind)
                changed.add(kind)
        new = [hazard for kind in KINDS if kind in changed for hazard in self._group(kind)]
        self._note_sides(fire_cells, pose)
        self._sweeps += 1
        if self._sweeps % self.edge_every == 0:
            for hazard in self.hazards:
                hazard.unseen = self._unseen_edge(hazard)
        return new

    def _burning_water_is_oil(self, cells: np.ndarray, kinds: np.ndarray) -> np.ndarray:
        """kinds, with water right at a fire taken for oil: oil mirrors the sky when seen at a low angle and looks like
        water then, but water doesn't burn."""
        water, oil = KINDS.index(WATER), KINDS.index(OIL)
        burning = [cell for h in self.hazards if h.kind == FIRE for cell in h.cells]
        if not burning or not (kinds == water).any():
            return kinds
        gap = cKDTree(np.array(burning)).query(cells)[0] * self.cell_size
        return np.where((kinds == water) & (gap < self.burning_pool), oil, kinds)

    def _note_sides(self, fire_cells: Set[Cell], pose: Pose) -> None:
        """Remember which side each fire is seen from now, if it's close enough to see what it burns on."""
        for fire in self.hazards:
            if fire.kind != FIRE or len(fire.cells & fire_cells) < 3:
                continue
            x, y = fire.x, fire.y
            side = math.atan2(pose.y - y, pose.x - x)
            if math.hypot(pose.x - x, pose.y - y) <= self.side_range and all(
                    abs(normalize_angle(side - s)) > self.side_step for s in fire.seen_from):
                fire.seen_from.append(side)

    def _unseen_edge(self, hazard: Hazard) -> Set[Cell]:
        """The cells of a hazard that may not be its edge: ground beside them hasn't been seen yet."""
        r = int(round(self.edge_look / self.cell_size))
        around = [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1) if 0 < i * i + j * j <= r * r]
        known = {c for kind in KINDS for c in self._confirmed[kind]}
        unsure = Counter()
        for x, y in {(x + i, y + j) for x, y in hazard.cells for i, j in around} - known:
            if self._seen[x, y] < self.min_seen:
                unsure.update((x + i, y + j) for i, j in around if (x + i, y + j) in hazard.cells)
        return {cell for cell, count in unsure.items() if count >= self.unseen_cells}

    def locate(self, labels: np.ndarray, points: np.ndarray, roll: float, pitch: float):
        """The lidar points that are on a hazard: their (x, y) in the robot's frame, leveled, and the index of their
        kind in KINDS. And the (x, y) of all the points the camera sees."""
        points = points[np.hypot(points[:, 0], points[:, 1]) < self.max_range]
        level = points @ rotation_matrix(roll, pitch, 0.0).T
        seen, u, v = self._project(labels.shape, points)
        glowing = np.zeros(len(points), dtype=bool)
        glowing[seen] = labels[v, u] == KINDS.index(FIRE) + 1
        height = self._height_above_ground(level)
        label, visible = self._labels_at(labels, points, height >= self.flat_height)
        # flames beside a spill don't look like one (but for acid), so they don't rule it out like a wall or a drum would
        beside_solid = self._height_above_ground(level, ignore=glowing)
        spill = np.where(label == KINDS.index(ACID) + 1, height, beside_solid) < self.flat_height
        fire = (label == KINDS.index(FIRE) + 1) & (height >= self.fire_height)
        if fire.any():  # the foot of a flame isn't acid
            near_fire, _ = cKDTree(level[fire, :2]).query(level[:, :2], distance_upper_bound=self.flame_foot)
            label[(label == KINDS.index(ACID) + 1) & np.isfinite(near_fire)] = 0
        keep = (label > 0) & np.where(label == KINDS.index(FIRE) + 1, fire, spill)
        return level[keep, :2], label[keep].astype(int) - 1, level[visible, :2]

    def _project(self, shape, points: np.ndarray):
        """The indices of the points (robot frame) inside the image, and the pixel (column, row) of each."""
        rows, columns = shape
        focal = columns / 2 / math.tan(self.fov / 2)  # pixels
        depth, y, z = points[:, 0] - CAMERA_FORWARD, points[:, 1], points[:, 2] - CAMERA_HEIGHT
        front = np.flatnonzero(depth > 0.05)
        u = np.floor(columns / 2 - focal * y[front] / depth[front]).astype(int)
        v = np.floor(rows / 2 - focal * z[front] / depth[front]).astype(int)
        inside = (u >= 0) & (u < columns) & (v >= 0) & (v < rows)
        return front[inside], u[inside], v[inside]

    def _labels_at(self, labels: np.ndarray, points: np.ndarray, upright: np.ndarray):
        """The label of the pixel each point (robot frame) lands on, and whether the camera sees the point. Label 0 outside the image, and behind an upright point
        (the lidar is mounted higher: it sees ground behind a drum where the camera sees the drum)."""
        rows, columns = labels.shape
        depth = points[:, 0] - CAMERA_FORWARD
        out = np.zeros(len(points), dtype=np.uint8)
        seen, u, v = self._project(labels.shape, points)
        # the nearest upright point around each block of pixels
        block_u, block_v, stands = u // self.block, v // self.block, upright[seen]
        nearest = np.full((rows // self.block + 1, columns // self.block + 1), np.inf)
        np.minimum.at(nearest, (block_v[stands], block_u[stands]), depth[seen[stands]])
        nearest = ndimage.minimum_filter(nearest, size=3, mode="nearest")
        visible = depth[seen] <= nearest[block_v, block_u] + self.hidden_behind
        out[seen[visible]] = labels[v[visible], u[visible]]
        in_sight = np.zeros(len(points), dtype=bool)
        in_sight[seen[visible]] = True
        # beams slip between the flames and hit the wall behind: keep only the front of each flame in the image
        flames, count = ndimage.label(labels == KINDS.index(FIRE) + 1)
        flame = flames[v, u]
        front = np.full(count + 1, np.inf)
        np.minimum.at(front, flame, depth[seen])
        out[seen[(flame > 0) & (depth[seen] > front[flame] + self.fire_depth)]] = 0
        # flat and glowing: acid in bright light, unless something stands in that flame (then it's ground behind it)
        standing = np.zeros(count + 1, dtype=bool)
        standing[flame[stands]] = True
        flat = ~stands & (flame > 0) & (out[seen] > 0)
        out[seen[flat]] = np.where(standing[flame[flat]], 0, KINDS.index(ACID) + 1)
        return out, in_sight

    def _height_above_ground(self, level: np.ndarray, ignore: Optional[np.ndarray] = None) -> np.ndarray:
        """How far each leveled point is above the lowest point around it. Points in or next to a cell with something
        standing in it (a wall's foot) get that thing's height: the wall's color bleeds onto them. ignore: points that
        don't count as standing beside others."""
        n = 2 * int(math.ceil(self.max_range / self.cell_size)) + 1
        cells = np.floor(level[:, :2] / self.cell_size).astype(int) + n // 2
        flat = np.clip(cells[:, 0], 0, n - 1) * n + np.clip(cells[:, 1], 0, n - 1)
        low, high = np.full(n * n, np.inf), np.full(n * n, -np.inf)
        np.minimum.at(low, flat, level[:, 2])
        solid = np.ones(len(level), dtype=bool) if ignore is None else ~ignore
        np.maximum.at(high, flat[solid], level[solid, 2])
        ground = ndimage.minimum_filter(low.reshape(n, n), size=2 * self.ground_window + 1, mode="nearest").reshape(-1)
        high = ndimage.maximum_filter(high.reshape(n, n), size=3, mode="nearest").reshape(-1)
        return np.maximum(high[flat], level[:, 2]) - ground[flat]

    def _sure(self, cell: Cell, kind: str) -> bool:
        votes = self._votes[cell]
        # a fire can burn on top of a spill, but acid is the same color as the flames, so there fire counts against it
        rivals = (FIRE,) if kind == FIRE else KINDS if kind == ACID else SPILLS
        # (the most votes, not a share of them: where spills meet, seen from afar, a cell gets a few votes for each)
        return votes[kind] >= self.min_votes and all(votes[kind] > votes[k] for k in rivals if k != kind)

    def _add_to_patch(self, cell: Cell, kind: str) -> None:
        """Add a confirmed cell to the patch it's close to, joining patches it connects."""
        reach = (self.link / self.cell_size) ** 2
        patch, apart = {cell}, []
        for other in self._patches[kind]:
            if any((i - cell[0]) ** 2 + (j - cell[1]) ** 2 <= reach for i, j in other):
                patch |= other
            else:
                apart.append(other)
        self._patches[kind] = apart + [patch]

    def _group(self, kind: str) -> List[Hazard]:
        """Sort the patches of a kind into hazards. Hazards that turn out to be one keep the oldest number. Returns the
        new ones."""
        groups: List[Set[Cell]] = []
        for patch in self._patches[kind]:
            if len(patch) < (self.min_oil_patch if kind == OIL else self.min_area / self.cell_size ** 2 - 1e-6):
                continue
            tree = cKDTree(np.array(list(patch)))
            group, apart = set(patch), []
            for other in groups:
                gap = tree.query(np.array(list(other)))[0].min() * self.cell_size
                if gap < self.same_hazard:
                    group |= other
                else:
                    apart.append(other)
            groups = apart + [group]
        groups = [g for g in groups if len(g) * self.cell_size ** 2 >= self.min_area - 1e-9]
        known = [h for h in self.hazards if h.kind == kind]
        self.hazards = [h for h in self.hazards if h.kind != kind]
        new = []
        for group in groups:
            hazard = next((h for h in known if h.cells & group), None)  # (known is in order of number)
            if hazard is None:
                self._count += 1
                hazard = Hazard(self._count, kind)
                new.append(hazard)
            hazard.cells = group
            self.hazards.append(hazard)
        self.hazards.sort(key=lambda h: h.number)
        return new
