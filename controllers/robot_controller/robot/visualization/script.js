// colors and icons
const COLORS = {
  unknown: "#a9aeb4",
  trail: "#56657a",
  lidar: "#257de0",
  frontier: "#00a888",
  path: "#d9531e",
  water: "#257de0",
  oil: "#111111",
  chemical: "#008a17",
  acid: "#f2a600",
  fire: "#dc3c3d",
};

const ICONS = {};
for (const name of ["victim", "home", "fire", "water", "oil", "chemical", "acid", "robot"]) {
  ICONS[name] = new Image();
  ICONS[name].src = `assets/${name}.svg`;
}

const STATUS_TEXT = {
  DriveToVictim: "driving to a victim",
  StopNearVictim: "stopped beside a victim",
  DriveToFire: "going around a fire",
  LookAtFire: "looking at a fire",
  DriveToFrontier: "exploring",
  DriveHome: "driving home",
  Idle: "waiting",
  Manual: "driven by hand",
  Finished: "finished",
};

// state
const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");
const recenter = document.getElementById("recenter");

let map = null;           // the newest data from /map
let live = null;          // the newest data from /live
const picture = new Image();  // the map itself
let robot = null;         // the robot's pose as drawn {x, y, angle}: it glides to the newest one
let view = null;          // the world point (m) in the middle of the canvas, and pixels per m {x, y, scale}
let movedByHand = false;  // the view stays where it was put
let width = 0;            // of the canvas, in CSS pixels
let height = 0;
let needsDrawing = true;
let listed = "";          // what the side panel lists now

const shown = {};         // which layers are switched on
for (const checkbox of document.querySelectorAll("#layers input")) {
  checkbox.onchange = () => {
    shown[checkbox.name] = checkbox.checked;
    needsDrawing = true;
  };
  checkbox.onchange();
}

// data from the robot
function onLive(data) {
  if (live && data.time < live.time) {
    map = null;
    robot = null;
    followMap();
  }
  live = data;
  setText("status", statusText(live.status));
  setText("numbers", clockText(live.time) + (map ? ` · ${map.explored} m² explored` : ""));
  listFound();
  needsDrawing = true;
}

async function onMap(data) {
  picture.src = "data:image/png;base64," + data.picture;
  await picture.decode();
  map = data;
  listFound();
  needsDrawing = true;
}

function onCamera(data) {
  const image = document.getElementById("camera");
  image.src = "data:image/jpeg;base64," + data;
  image.hidden = false;
}

function wait(milliseconds) {
  return new Promise(resolve => setTimeout(resolve, milliseconds));
}

async function keepAsking(path, every, handler) {
  while (true) {
    try {
      const reply = await fetch(path);
      const data = await reply.json();
      if (data) await handler(data);
      await wait(every);
    } catch {
      setText("status", "Waiting for the robot");
      await wait(1000);
    }
  }
}

// side panel
function setText(id, text) {
  const element = document.getElementById(id);
  if (element.textContent !== text) element.textContent = text;
}

function statusText(status) {
  const backingUp = /^BackUp \((.*)\)/.exec(status);
  if (backingUp) return `Backing up: ${backingUp[1]}`;
  return STATUS_TEXT[status] || status;
}

function clockText(time) {
  const minutes = Math.floor(time / 60);
  const seconds = Math.floor(time % 60);
  return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

function placeText([x, y]) {
  return `(${x.toFixed(1)}, ${y.toFixed(1)})`;
}

function hazardName(hazard) {
  return hazard.kind[0].toUpperCase() + hazard.kind.slice(1);
}

function listFound() {
  const victims = live ? live.victims : [];
  const hazards = map ? map.hazards : [];
  const content = JSON.stringify([victims, hazards.map(hazard => [hazard.kind, hazard.at])]);
  if (content === listed) return;
  listed = content;

  const victimRows = victims.map(victim =>
    foundRow("victim", `Victim ${victim.number}`, victim.at));
  const hazardRows = hazards.map((hazard, index) =>
    foundRow(hazard.kind, `${index + 1}. ${hazardName(hazard)}`, hazard.at));
  document.getElementById("found").replaceChildren(
    heading("Victims"), list(victimRows),
    heading("Hazards"), list(hazardRows));
}

function heading(text) {
  const element = document.createElement("h2");
  element.textContent = text;
  return element;
}

function list(rows) {
  const element = document.createElement("ul");
  if (rows.length) {
    element.append(...rows);
  } else {
    const row = document.createElement("li");
    row.textContent = "None found yet";
    element.append(row);
  }
  return element;
}

function foundRow(kind, name, at) {
  const place = document.createElement("small");
  place.textContent = placeText(at);
  const row = document.createElement("li");
  const icon = ICONS[kind].cloneNode();
  icon.className = "swatch";
  row.append(icon, textSpan(name), place);
  return row;
}

function textSpan(text) {
  const element = document.createElement("span");
  element.textContent = text;
  return element;
}

// the view
function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}

function toScreen([x, y]) {
  return [width / 2 + (x - view.x) * view.scale, height / 2 - (y - view.y) * view.scale];
}

function wholeMapView() {
  let [left, right, bottom, top] = [-6, 6, -6, 6];
  if (map && map.bounds) {
    [[left, bottom], [right, top]] = map.bounds;
  }
  const margin = 80;
  const scaleAcross = (width - margin) / Math.max(right - left, 8);
  const scaleUp = (height - margin) / Math.max(top - bottom, 8);
  return { x: (left + right) / 2, y: (bottom + top) / 2, scale: Math.min(scaleAcross, scaleUp) };
}

function viewMovedByHand() {
  movedByHand = true;
  recenter.hidden = false;
  needsDrawing = true;
}

function followMap() {
  movedByHand = false;
  recenter.hidden = true;
  needsDrawing = true;
}

function onDrag(event) {
  if (!view || !canvas.hasPointerCapture(event.pointerId)) return;
  view.x -= event.movementX / view.scale;
  view.y += event.movementY / view.scale;
  viewMovedByHand();
}

function onWheel(event) {
  event.preventDefault();
  if (!view) return;
  const fromMiddleX = event.offsetX - width / 2;
  const fromMiddleY = height / 2 - event.offsetY;
  const scale = clamp(view.scale * Math.exp(-event.deltaY * 0.0015), 5, 600);
  // keep what's under the mouse there
  view.x += fromMiddleX / view.scale - fromMiddleX / scale;
  view.y += fromMiddleY / view.scale - fromMiddleY / scale;
  view.scale = scale;
  viewMovedByHand();
}

function onResize() {
  width = canvas.clientWidth;
  height = canvas.clientHeight;
  canvas.width = Math.round(width * devicePixelRatio);
  canvas.height = Math.round(height * devicePixelRatio);
  needsDrawing = true;
}

function startDragging(event) {
  canvas.setPointerCapture(event.pointerId);
  canvas.classList.add("dragging");
}

function stopDragging() {
  canvas.classList.remove("dragging");
}

canvas.addEventListener("pointerdown", startDragging);
canvas.addEventListener("pointermove", onDrag);
canvas.addEventListener("pointerup", stopDragging);
canvas.addEventListener("pointercancel", stopDragging);
canvas.addEventListener("wheel", onWheel, { passive: false });
recenter.addEventListener("click", followMap);
new ResizeObserver(onResize).observe(canvas);

function ease(from, to, seconds, time) {
  return from + (to - from) * (1 - Math.exp(-seconds / time));
}

function moveRobot(seconds) {  // true while it's still moving
  if (!live) return false;
  const [x, y, angle] = live.pose;
  if (!robot || Math.hypot(x - robot.x, y - robot.y) > 2) robot = { x, y, angle };

  const distance = Math.hypot(x - robot.x, y - robot.y);
  const difference = angle - robot.angle;
  const turn = Math.atan2(Math.sin(difference), Math.cos(difference));
  robot = {
    x: ease(robot.x, x, seconds, 0.1),
    y: ease(robot.y, y, seconds, 0.1),
    angle: ease(robot.angle, robot.angle + turn, seconds, 0.1),
  };
  return distance > 0.002 || Math.abs(turn) > 0.002;
}

function moveView(seconds) {
  if (view && movedByHand) return false;
  const target = wholeMapView();
  if (!view) {
    view = target;
    return false;
  }
  const distance = Math.hypot(target.x - view.x, target.y - view.y) * view.scale;
  const zoom = Math.abs(target.scale / view.scale - 1);
  view = {
    x: ease(view.x, target.x, seconds, 0.25),
    y: ease(view.y, target.y, seconds, 0.25),
    scale: ease(view.scale, target.scale, seconds, 0.25),
  };
  return distance > 0.3 || zoom > 0.0005;
}

let lastFrame = 0;

function onFrame(now) {
  requestAnimationFrame(onFrame);
  const seconds = Math.min((now - lastFrame) / 1000, 0.1);
  lastFrame = now;
  if (!width || !height) return;

  const robotMoving = moveRobot(seconds);
  const viewMoving = moveView(seconds);
  if (robotMoving || viewMoving || needsDrawing) {
    needsDrawing = false;
    draw();
  }
}

// drawing the map
function draw() {
  ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  ctx.fillStyle = COLORS.unknown;
  ctx.fillRect(0, 0, width, height);
  if (map) {
    drawArea();
    if (shown.trail) drawTrail();
    if (shown.frontiers) drawDots(map.frontiers, COLORS.frontier, clamp(0.13 * view.scale, 4, 8));
  }
  if (shown.lidar && live) drawDots(live.lidar, COLORS.lidar, clamp(0.05 * view.scale, 2.5, 4));
  if (shown.plan) drawRoute();
  drawMarkers();
  if (robot) drawRobot();
}

function drawArea() {
  const [left, bottom] = map.corner;
  const [across, up] = map.size;
  const [x, y] = toScreen([left, bottom + up]);
  ctx.drawImage(picture, x, y, across * view.scale, up * view.scale);
  for (const hazard of map.hazards) {
    ctx.globalAlpha = hazard.kind === "oil" ? 0.75 : 0.4;  // (paler, black would look like unexplored ground)
    drawDots(hazard.cells, COLORS[hazard.kind], 0.25 * view.scale);
    ctx.globalAlpha = 1;
  }
}

function drawTrail() {
  const end = robot ? [[robot.x, robot.y]] : [];
  drawLine([...map.trail, ...end], COLORS.trail, 2);
}

function drawRoute() {
  if (!live || !live.path.length) return;
  const points = [[robot.x, robot.y], ...live.path];
  drawLine(points, "#fff", 7);
  drawLine(points, COLORS.path, 3.5);
}

function drawLine(points, color, thickness) {
  ctx.beginPath();
  for (const point of points) ctx.lineTo(...toScreen(point));
  ctx.strokeStyle = color;
  ctx.lineWidth = thickness;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.stroke();
}

function drawDots(points, color, size) {
  ctx.beginPath();
  for (const point of points) {
    const [x, y] = toScreen(point);
    ctx.moveTo(x, y);
    ctx.lineTo(x, y);
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = size;
  ctx.lineCap = "round";
  ctx.stroke();
}

// markers and their names
function findMarkers() {
  const markers = [];
  if (map && map.home) {
    markers.push({ kind: "home", name: "Start", at: map.home });
  }
  for (const hazard of map ? map.hazards : []) {
    markers.push({ kind: hazard.kind, name: hazardName(hazard), at: hazard.at });
  }
  for (const victim of live ? live.victims : []) {
    markers.push({ kind: "victim", name: `Victim ${victim.number}`, at: victim.at });
  }
  return markers;
}

function drawMarkers() {
  const markers = findMarkers();
  const goal = shown.plan && live && live.goal;

  for (const marker of markers) drawIcon(ICONS[marker.kind], toScreen(marker.at), 28);
  if (goal) drawRing(toScreen(goal), 18);

  const taken = markers.map(marker => squareAround(toScreen(marker.at), 14));
  if (robot) taken.push(squareAround(toScreen([robot.x, robot.y]), Math.max(0.35 * view.scale, 14)));
  for (const marker of markers) drawName(marker.name, toScreen(marker.at), 18, taken);
  if (goal) drawName("Goal", toScreen(goal), 24, taken);
}

function squareAround([x, y], radius) {
  return { left: x - radius, top: y - radius, right: x + radius, bottom: y + radius };
}

function overlap(a, b) {
  return a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
}

function drawName(name, [x, y], gap, taken) {
  ctx.font = "600 13px system-ui, sans-serif";
  const boxWidth = ctx.measureText(name).width + 10;
  const boxHeight = 20;
  const corners = [
    [x + gap, y - boxHeight / 2],
    [x - gap - boxWidth, y - boxHeight / 2],
    [x - boxWidth / 2, y - gap - boxHeight],
    [x - boxWidth / 2, y + gap],
  ];
  const boxes = corners.map(([left, top]) => ({ left, top, right: left + boxWidth, bottom: top + boxHeight }));
  const isFree = box => !taken.some(other => overlap(box, other));
  const box = boxes.find(isFree) || boxes[0];
  taken.push(box);

  ctx.beginPath();
  ctx.roundRect(box.left, box.top, boxWidth, boxHeight, 4);
  ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
  ctx.fill();
  ctx.fillStyle = "#191919";
  ctx.textBaseline = "middle";
  ctx.fillText(name, box.left + 5, box.top + boxHeight / 2 + 0.5);
}

function drawIcon(icon, [x, y], size) {
  ctx.drawImage(icon, x - size / 2, y - size / 2, size, size);
}

function drawRing([x, y], radius) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.lineWidth = 6;
  ctx.strokeStyle = "#fff";
  ctx.stroke();
  ctx.lineWidth = 3;
  ctx.strokeStyle = COLORS.path;
  ctx.stroke();
}

function drawRobot() {
  const size = Math.max(view.scale, 30);
  ctx.save();
  ctx.translate(...toScreen([robot.x, robot.y]));
  ctx.rotate(-robot.angle);
  drawIcon(ICONS.robot, [0, 0], size);
  ctx.restore();
}

// start
listFound();
keepAsking("/live", 30, onLive);
keepAsking("/camera", 150, onCamera);
keepAsking("/map", 1000, onMap);
requestAnimationFrame(onFrame);
