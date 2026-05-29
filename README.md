# Quadrotor Drone Autopilot

Full dynamic model and nested PD autopilot for a quadrotor drone. The simulation integrates the 12-state drone dynamics in real time and drives the vehicle to a target 3D position using two cascaded control loops, visualized in an interactive 3D Matplotlib plot.

## What it does

### Dynamic model (`drone.py`)

The `Drone` class models all relevant physics of a quadrotor:

- **State vector** (12 components): position `(x, y, z)`, Euler angles `(φ, θ, ψ)`, linear velocity `(vx, vy, vz)`, angular velocity `(wx, wy, wz)` in the body frame.
- **Rotation matrices**: `Rx`, `Ry`, `Rz` and their composition `R = Rz(ψ)·Ry(θ)·Rx(φ)`.
- **W matrix**: converts Euler angle derivatives to body angular velocity and back (`invW`).
- **`flow(x, W)`**: computes the full state derivative given rotor speeds — thrust forces, reaction torques, gyroscopic coupling (`ŵ × I·w`), and the resulting linear and angular accelerations.

### Autopilot (nested PD loops)

**Outer loop** (`outer_loop`): position controller.
- Takes a 3D position reference and a yaw reference.
- Outputs: desired altitude `refZ` and attitude references `[refRoll, refPitch, refYaw]`.
- Gains automatically computed for critical damping: `Kd = sqrt(4·Kp / g)`.

**Inner loop** (`inner_loop`): attitude + altitude controller.
- Takes attitude and altitude references.
- Outputs: rotor speeds `[w1, w2, w3, w4]`.
- All Kd gains computed for critical damping: e.g. `Kdz = sqrt(Kpz·(M+4m) / Kw)`.
- Control mixing combines thrust (t), yaw (y), pitch (p), roll (r) into individual rotor commands.

### Simulation (`simulateDrone.py`)

- Euler integration with `dt = 0.01 s` for 15 seconds.
- Logs the full state at every step to `simulation.dat`.
- Renders the drone in 3D every 10 steps (configurable via `stepsPlot`).

## Project structure

```
drone-autopilot-pd/
├── drone.py           # Drone class: dynamics, rotation matrices, autopilot loops
├── simulateDrone.py   # Simulation loop, initial conditions, reference targets
└── requirements.txt
```

## Quick start

```bash
uv venv
uv pip install -r requirements.txt

python simulateDrone.py
```

A 3D plot will open animating the drone moving from the origin to `refP = [1.2, -2.5, 3.5]` with `yaw = π/4`. The console prints initial and final states.

## Changing the target

Edit `simulateDrone.py`:

```python
refP = np.array([x, y, z], np.float32)  # 3D position target
refY = np.pi / 4                          # Yaw target (radians)
tf   = 15                                 # Simulation duration (seconds)
```

## Drone physical parameters

| Parameter | Value | Description |
|---|---|---|
| `m` | 0.05 kg | Rotor mass |
| `M` | 0.07 kg | Body mass |
| `l` | 0.25 m | Arm length |
| `Kw` | 10 | Thrust coefficient |
| `Ktau` | 0.02 | Torque coefficient |

## Dependencies

| Package | Role |
|---|---|
| `numpy` | Matrix algebra, state vectors |
| `matplotlib` | 3D drone visualization |
