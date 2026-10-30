# Despliegue en el Go2 EDU (unitree_sdk2, bajo nivel)

El mismo código controla el robot real y `unitree_mujoco`: ambos hablan DDS (`rt/lowstate`, `rt/lowcmd`).

- `go2_deploy/config.py`: orden de motores SDK ↔ política, postura por defecto, ganancias, límites.
- `go2_deploy/locomotion.py`: observación (47), inferencia ONNX, recorte de comandos al conjunto entrenado.
- `go2_deploy/controller.py`: máquina de estados PASSIVE → STAND (rampa) → POLICY → DAMP (paro latcheado).
  DAMP si inclinación > 50°, si `LowState` tarda > 100 ms o si la acción no es finita.
- `run_loco.py`: lazo a 50 Hz; comandos por guion (`--script`) o control remoto de Unitree (`--remote`).
- `sim/mujoco_sim.py`: simulador MuJoCo sin ventana, en tiempo real, con el modelo de Unitree; el PD se
  evalúa en cada paso de física (200 Hz) como en los drivers. `sim/analyze_loco.py`: seguimiento por tramo.

## Entorno (sin sudo)

```bash
cd ~/unitree && uv venv -p 3.10 .venv
uv pip install -p .venv/bin/python --only-binary cyclonedds "cyclonedds==0.10.2" numpy mujoco onnxruntime imageio imageio-ffmpeg
uv pip install -p .venv/bin/python --no-deps -e unitree_sdk2_python   # git clone unitreerobotics/unitree_sdk2_python
```

## Sim2sim

```bash
cd deploy
MUJOCO_GL=egl ~/unitree/.venv/bin/python sim/mujoco_sim.py --duration 58 --foot_friction 0.8 --video loco.mp4 --log truth.npy &
~/unitree/.venv/bin/python run_loco.py --sim --script demo --log ctrl.npz
~/unitree/.venv/bin/python sim/analyze_loco.py ctrl.npz truth.npy
```

## Robot (primera vez: colgado, cable Ethernet, IP de la PC 192.168.123.x)

```bash
~/unitree/.venv/bin/python run_loco.py --iface <enp...> --remote --log real.npz
```
Libera el sport mode (el robot se echa), START = levantarse, A = política, B = amortiguado (paro).
