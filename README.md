# First Responder Robot

A simulated robot that explores a disaster-style arena on its own. Our goal is a robot that can **search for a person in need and bring them supplies**, helping first responders in places that are unsafe to enter.

*CSCI 39536: Introduction to Robotics, group project.* 
**Team:** 
Shernice Chetty
Sheea Mcfarlane
Brian Mai 
Stanley Zheng
Sam Lin
Oscar Pan

## Where we are

| | Feature | Status |
|---|---|---|
| ✅ | Explore the arena on its own | Working |
| ✅ | Detect and avoid walls and objects | Working |
| ✅ | Manual controls  | Working |
| ✅ | Camera  | Working |
| ✅ | Find victims, stop beside them and report them | Working |
| ✅ | Detect hazards (fire, water, oil, chemical and acid spills) | Working |
| ✅ | Get unstuck (back up, forget its own marks, give up and try elsewhere) | Working |
| ✅ | Live view of what the robot sees and planner and map | Working |
| 🔜 | Deliver supplies | Planned |
| 🔜 | Pick up rubble and debris | Planned |

## How to run

Ensure that the required Python libraries are installed from `requirements.txt`.

Windows:
```
cd path\to\CSCI39536_Robotic_Group_Project-main
python -m pip install -r requirements.txt
```
Mac/ Linux:
```
cd path/to/CSCI39536_Robotic_Group_Project-main
python3 -m pip install -r requirements.txt
```
Webots uses its own Python setting (Webots → Preferences → Python command). Install the requirements with that same Python, or the controller will fail with `ModuleNotFoundError` (for example `ultralytics`).


You need [Webots](https://cyberbotics.com) (version R2025a or newer) and Python 3.8+.

1. Open Webots.
2. Choose **File → Open World…** and pick `worlds/building_site.wbt`.
3. Choose **File → Open Text File…** and pick `controllers/robot_controller/robot_controller.py`.
4. Press **Play**.

The robot starts outside the building's main entrance, maps and explores the site, reports the victims it finds, and drives back to where it started. The first run needs an internet connection, because Webots downloads the robot, arena models and YOLO model (it can take a minute or two).

> **Tip:** If Webots asks to save the world when you close or reload it, choose **Don't Save**.

## How it works

The robot is a Pioneer 3-AT with a 3D lidar, two near-field lidars tilted at the ground, an IMU, wheel encoders and a front camera. Everything it does is an action, and its state machine (the action runner) runs one at a time; at each plan (about once a second) it starts the first of these, by priority, that has something to do:

```mermaid
flowchart LR
    plan([each plan]) --> V{victim found,<br/>not reported?}
    V -- yes --> DV[DriveToVictim] --> SV[StopNearVictim:<br/>hold, report]
    V -- no --> H{fire seen from<br/>one side only?}
    H -- yes --> DFi[DriveToFire] --> L[LookAtFire]
    H -- no --> F{frontier worth<br/>the trip?}
    F -- yes --> DF[DriveToFrontier]
    F -- no --> DH[DriveHome] --> fin([finished])
```

While a driving action runs, recovery can step in: backing up when the robot tips or is stuck. Actions that aren't about driving (a claw picking up a rock, say) plug into the same state machine: a new action with its own priority, using its own hardware the way the driving actions use the navigator.

- **Localization:** wheel odometry and the IMU give a first guess; lidar SLAM matches each sweep to the map and corrects it.
- **Exploring:** the robot drives to frontiers (the edge between mapped and unmapped ground), picking the one that reveals the most for the shortest trip, and plans paths around obstacles on a cost map.
- **Obstacles:** the local height map finds rocks and rubble every lidar sweep; it writes them straight into the global cost map, which is kept between plans and updated in place (low ones the SLAM grid misses stay after the robot drives on, as do the spots where it got stuck), and when one shows up on the path ahead the robot slows down, stops short of it if it has to, and replans around it.
- **Recovery:** if it starts to tip it backs off at once. If it gets stuck (not moving, or driving forward without moving), it climbs a recovery ladder: back up and mark the spot (twice), then forget its own marks around it, then give the action up. If it keeps moving but doesn't get closer to where it is going for 12 s, it gives that action up straight away. It never reverses into something tall right behind it.
- **Victims:** the camera's recognition finds victims; the robot drives to a safe distance, holds, and reports each one. YOLO runs alongside as a cross-check and boxes people on the display.
- **Hazards:** the camera detects fire and the four kinds of spill apart by color.
- **Manual or autonomous control:** the robot runs on its own, or a supervisor can drive it with the arrow keys or W, A, S, D. After 2 s without a key, autonomy takes over again.

### Watching the robot

A web page opens in your browser when the simulation starts `http://localhost:8765`

The arena is in [worlds/building_site.wbt](worlds/building_site.wbt).

### Code layout

[controllers/robot_controller/robot_controller.py](controllers/robot_controller/robot_controller.py) sets up the devices and runs the main loop. The rest is in `controllers/robot_controller/robot/`:

| Folder | What's there |
|---|---|
| `actions/` | Everything the robot can set out to do, and the state machine that runs it (`runner.py`, the `ActionRunner`): the `Action` base class and failed tries (`base.py`), the driving actions (`navigation.py`: DriveToVictim, StopNearVictim, DriveToFrontier, DriveHome), looking at fires (`hazards.py`: DriveToFire, LookAtFire). Each has a priority; a new job is a new action here, added to the runner's list |
| `control/` | PID controller, wheel drive (`drive.py`), manual keyboard override (`manual.py`) |
| `sensors/` | Lidar and IMU wrappers |
| `localization/` | Wheel odometry, scan matching, lidar SLAM |
| `mapping/` | Global grid map, local height map, voxel point cloud |
| `navigation/` | The `Navigator`, the driving service the driving actions use (`navigator.py`), cost map (kept between plans and updated in place), path planner, frontier choice, pure pursuit, recovery (`recovery.py`: tipping, being stuck, backing up) |
| `perception/` | Victim detection, YOLO person check, hazard detection (`hazards.py`) |
| `visualization/` | The live view: the page (`index.html`, `style.css`, `script.js`, icons in `assets/`) and the server that gives it the robot's data (`visualize.py`) |
| `utils/` | Shared types (`Pose`, `Point`, ...), robot dimensions, geometry, run log, debug ground truth |

## The building site

The arena models a partly collapsed building on a 26 m × 18 m lot. The building is 20 m × 12 m, with 3.5 m outer walls and 3 m inner walls, and has one area for each scenario we want to demonstrate.

| Area | What's there |
|---|---|
| Collapsed zone (north-west) | The upper floor fell in: tilted floor slabs, a rubble heap, a snapped column with rebar, a hanging piece of floor. The outer walls here are broken and rubble spills outside. |
| Utility room | Flooded floor, a fallen air duct. **Victim 1** stands on dry floor, clear of the water. |
| Office (north-east) | A desk on fire (flames along its top, with smoke), burnt furniture. |
| Corridor | Runs the length of the building. A ceiling slab hangs off its wall and falls into it. |
| Lobby and entrance | Overturned reception desk, fallen lintel and rubble in the doorway. |
| Office (south-west) | Ceiling slab leaning across the corner, desks. **Victim 2** stands on open floor, clear of the slab. |
| Chemical lab | Leaking drums, green toxic spill, yellow acid spill, a pool of spilled chemicals on fire, gas cylinders. |

- **Uneven ground:** rolling bumps everywhere (up to about 60 cm outside, 40 cm inside), plus rubble heaps up to about 1 m.
- **Falling debris:** two pieces are still attached to walls: a ceiling slab hanging off the corridor wall, and a cracked chunk of brick wall over the doorway to the collapsed zone. When the robot comes within 4 m, the piece shakes for about a second, then breaks loose and falls into the robot's path. Everything else is static, which keeps the physics light.
- **Spills, water and fire:** the robot identifies these hazards and avoids them.
- **Victims** are human models standing upright.

## Known limitations
- It can't deliver supplies or pick up debris yet.
- The SLAM map doesn't clear things that moved away. The cost map does for the rocks and rubble the local height map finds, once the robot looks at the spot again.


## What we learned from testing

Our first runs showed us three problems, and each one changed the design:

- **The robot drove off the arena.** The default walls are only 10 cm high, so the robot rolled right over them. We raised the walls to 50 cm.
- **The robot spun in circles.** It treated the far wall as an obstacle right in front of it. We changed the distance threshold so it only reacts to walls that are actually close.
- **The robot got stuck against walls.** When a wall is very close, the sensor stops reporting it, so the path looked clear and the robot kept pushing. Now the robot remembers a recent close reading, backs up, and then turns.

## Troubleshooting

<details>
<summary>Common setup problems</summary>

- **"Python was not found":** In Webots, go to **Settings → General → Python command**. Type the full path to Python by hand.
- **"Missing declaration" errors:** Pull the latest version of the world file.
- **The folders don't load:** Keep `worlds/` and `controllers/` side by side.

</details>

## How we used AI
We used Claude Code to help set up Webots, debug errors and assist in coding and testing systems.
