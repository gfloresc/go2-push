# Despliegue de la política de locomoción en el Go2 EDU

Especificación para correr la política `Go2Push-Loco-Flat-Real-v0` en el robot real con
`unitree_sdk2` (modo bajo nivel, `LowCmd`). Valores tomados de la configuración guardada con el
entrenamiento (`logs/rsl_rl/go2_loco_flat_real/<run>/params/env.yaml`).

Política vigente: `policies/locomotion/` (sin placa: el robot empuja con la cabeza; el run de
origen está en `policies/locomotion/README.md`). Formatos: `policy.pt` (TorchScript) y
`policy.onnx`. Red: MLP 256-256-128 (ELU), salida determinista (media de la gaussiana), sin
normalización de observaciones.

Versión vigente: **1i**. Además de lo de la 1g, se entrenó con fricción seca articular 0–0.3 N·m,
armadura 0.005–0.02 kg·m², fricción de piso 0.2–1.25, sin fuerza en la cabeza al caminar hacia
atrás y 25 % de comandos lentos. Con eso camina hacia atrás y gira en MuJoCo (modelo de Unitree);
la 1g queda en `policies/locomotion_1g/`. Código de despliegue: `deploy/` (ver `deploy/README.md`).

## Empuje con la cabeza

Sin herramientas en el robot: el objeto se empuja con la cabeza (cámara y barbilla con el LiDAR).
En el modelo la cabeza es un cilindro vertical (radio 0.05 m en x = 0.285, z −0.035 a 0.055 m) y
una esfera en la barbilla (radio 0.047 m en x = 0.293, z = −0.06), marco del cuerpo. La política
se entrenó con una fuerza de resistencia de 0–20 N aplicada al frente de la cabeza
(x = 0.34 m, z de −0.10 a 0.04 m) con componente lateral de hasta 40 %.

## Lazo de control

| Elemento | Valor |
|---|---|
| Frecuencia de la política | **50 Hz** (20 ms) |
| Control articular | PD en cada motor, **Kp = 25 N·m/rad, Kd = 0.5 N·m·s/rad**, `tau_ff = 0`, `dq_des = 0` |
| Objetivo articular | `q_des = q_default + 0.25 * a` (sin recorte de la acción) |
| Retardo tolerado | 0–20 ms entre la observación y la aplicación del objetivo, uniforme en pasos de 5 ms (entrenado así) |
| Límites de torque (modelo) | cadera y muslo 23.7 N·m, rodilla 45.43 N·m |

En el robot real el PD lo ejecuta el driver del motor: en cada `LowCmd` se envían `q = q_des`,
`kp = 25`, `kd = 0.5`, `dq = 0`, `tau = 0`.

## Orden de articulaciones de la política

La política usa un orden fijo por pierna (`GO2_JOINT_ORDER` en `flat_env_cfg.py`). Es explícito
porque cada motor de física ordena distinto (Newton por pierna, PhysX por tipo de articulación);
con el orden equivocado la política falla por completo (en PhysX: 45 % de caídas antes de fijarlo,
0.3 % después).

| Índice | Articulación | Postura por defecto `q_default` [rad] |
|---|---|---|
| 0 | FL_hip | +0.1 |
| 1 | FL_thigh | 0.8 |
| 2 | FL_calf | −1.5 |
| 3 | FR_hip | −0.1 |
| 4 | FR_thigh | 0.8 |
| 5 | FR_calf | −1.5 |
| 6 | RL_hip | +0.1 |
| 7 | RL_thigh | 1.0 |
| 8 | RL_calf | −1.5 |
| 9 | RR_hip | −0.1 |
| 10 | RR_thigh | 1.0 |
| 11 | RR_calf | −1.5 |

**El SDK de Unitree usa otro orden** (FR, FL, RR, RL: `0 FR_hip, 1 FR_thigh, 2 FR_calf, 3 FL_hip,
… , 9 RL_hip, 10 RL_thigh, 11 RL_calf`). Hay que reordenar al leer `LowState` y al escribir
`LowCmd`. Verificar este orden y los signos de cada articulación contra la documentación del SDK
antes de la primera prueba (moviendo una articulación a la vez con el robot colgado).

## Observación (47 valores, en este orden)

| Rango | Término | Dim | Fuente en el robot |
|---|---|---|---|
| 0–2 | velocidad angular del cuerpo | 3 | giroscopio de la IMU, marco del cuerpo [rad/s] |
| 3–5 | gravedad proyectada | 3 | `R(q_imu)^T · [0, 0, −1]` con el cuaternión de la IMU |
| 6–10 | comando `(vx, vy, wz, h, pitch)` | 5 | módulo superior (política de empuje o joystick) |
| 11–22 | `q − q_default` | 12 | encoders, orden de la política [rad] |
| 23–34 | `dq` | 12 | encoders, orden de la política [rad/s] |
| 35–46 | última acción `a` | 12 | salida previa de la política (sin escalar) |

Sin escalas ni recortes adicionales. En entrenamiento se agregó ruido uniforme (±0.2 rad/s
giroscopio, ±0.05 gravedad, ±0.01 rad posiciones, ±1.5 rad/s velocidades); en el robot no se
agrega nada.

## Convenciones del comando

- `vx, vy` [m/s] y `wz` [rad/s] en el marco del cuerpo. Rango entrenado: vx −0.5…1.0, vy ±0.5,
  wz ±1.0; cerca de los límites de postura la velocidad útil es menor.
- `h` [m]: altura del origen del cuerpo sobre el piso. Postura nominal 0.27 m.
- `pitch` [rad]: **positivo = nariz abajo** (`pitch = asin(g_b,x)` con la gravedad proyectada).
- Región alcanzable (márgenes incluidos): h 0.136–0.379 m con el cuerpo nivelado; nariz arriba
  hasta ~38° y **nariz abajo hasta ~32°** a media altura (la barbilla queda a ≥ 2 cm
  del piso); 0° en los extremos de h. Comandos fuera de esa región no se entrenaron:
  el módulo superior debe recortarlos con `posture_slack` (`src/go2_push/tasks/locomotion/mdp/commands.py`).

## Arranque seguro (sugerido)

1. Robot colgado: verificar orden y signos de articulaciones con movimientos pequeños.
2. Interpolar de la postura actual a `q_default` en ~2 s con el mismo PD antes de activar la política.
3. Activar la política con comando `(0, 0, 0, 0.27, 0)` y el robot en el piso.
4. Paro de emergencia (implementado en `deploy/go2_deploy/controller.py`, modo amortiguado
   `kp = 0`, `kd = 3`, se queda enganchado): inclinación > 50°, `LowState` con más de 100 ms,
   acción no finita, o, con postura nominal comandada, una articulación a más de 1.0 rad de
   `q_default` durante 1.5 s (pata atorada).
