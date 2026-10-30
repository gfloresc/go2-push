# Locomoción 1i (vigente; la 1g está en `policies/locomotion_1g/`, con ella se entrenó el empuje 3d)

- Run: `2026-10-30_03-20-37_1i_friction/model_7496.pt` (1h: 1500 it desde 1g; 1i: 1500 it desde 1h, 4096 entornos, ~22 min c/u).
- 1h: sin fuerza en la cabeza mientras retrocede; seguimiento de velocidad más estricto (std 0.35, giro peso 1.0).
- 1i: fricción seca articular 0–0.3 N·m y armadura 0.005–0.02 (como el modelo de Unitree), piso con
  fricción desde 0.2, 25 % de comandos lentos.

Isaac Lab (Newton, rejilla de posturas): caídas 1/2040; |e_vx| 0.06 m/s avanzando 0.5 y retrocediendo
0.4; |e_wz| 0.11 rad/s girando; |e_h| 0.5 cm; |e_pitch| 0.7°.

MuJoCo (modelo de Unitree sin cambios, `deploy/sim/sim2sim_suite.sh`, 3 corridas):

| Comando | 1g | 1i (fricción 0.4 / 0.8) |
|---|---|---|
| vx 0.5 / 1.0 | 0.49 / 0.96 | 0.49 / 0.99 |
| vx −0.4 | 0.00 | −0.38 / −0.32 |
| vy 0.4 | 0.18–0.25 | 0.34 / 0.30 |
| wz 1.0 | 0.25–0.69 | 0.79 / 0.74 |
| empuje h 0.20, 10°, vx 0.3 | 0.22–0.26 | 0.30 / 0.28 |
| vx −0.2 | 0.00 | 0.00 (sigue sin pasos cortos hacia atrás) |

Postura: error medio 0.2 cm y 0.2°. Sin caídas ni paros.
