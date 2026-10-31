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

Empuje completo (política de empuje 3e a 10 Hz -> locomoción 1i a 50 Hz). Las poses del robot y de
la caja llegan por UDP como las mandaría un puente de OptiTrack/Vicon (`go2_deploy/mocap.py`: 15
doubles, t + pose del robot + pose de la caja); el simulador las envía con `--mocap_port`.

```bash
sim/push_suite.sh <out_dir> --video          # 8 cajas/metas; resultado, inclinación de la caja, comandos
uv run --extra video python sim/compose_push_video.py <out_dir> video.mp4   # desde la raíz del repo
```
Resultado (2 corridas x 8 casos, cajas 15-35 x 15-40 x 10-30 cm, 0.3-3 kg, mu 0.3-0.8):
16/16 éxitos (10 cm, 8 grados), 4.7-11 s (una corrida de 45 s con la caja de 3 kg), caja inclinada <= 10 grados.

## Robot (primera vez: colgado, cable Ethernet, IP de la PC 192.168.123.x)

```bash
~/unitree/.venv/bin/python run_loco.py --iface <enp...> --remote --log real.npz
```
Libera el sport mode (el robot se echa), START = levantarse, A = política, B = amortiguado (paro).

Empuje en el robot (requiere el puente de mocap con el cuerpo del robot y el de la caja, meta en el
marco del mocap; el origen del cuerpo del robot en el mocap debe coincidir con el de la base):
```bash
~/unitree/.venv/bin/python run_push.py --iface <enp...> --remote --box 0.25 0.25 0.2 --goal 2.5 0.5 0.3 --log push.npz
```
START = levantarse, A = empezar a empujar, B = paro. Se detiene (postura nominal) al llegar a la meta,
a los 50 s o si el mocap deja de llegar 0.2 s.
