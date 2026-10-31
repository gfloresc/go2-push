# Rutas de percepción para el experimento real

Las tres rutas usan la misma locomoción (`policies/locomotion`, 1i) y el mismo código de despliegue
(`deploy/`); cambia de dónde sale la pose de la caja y qué política de empuje se usa.

| Ruta | Pose de la caja | Política de empuje | Estado |
|---|---|---|---|
| 1. Mocap / cámara cenital (celular + AprilTags) | Cámara fija arriba, marco del mundo | `policies/push_3e` (vista completa) | Sim2sim MuJoCo 16/16 (`deploy/run_push.py`, `deploy/sim/push_suite.sh`). Falta el puente cámara -> UDP (`go2_deploy/mocap.py`) |
| 2. Cámara en el lomo | Cámara a bordo más alta, ve la caja por encima de la cabeza | `policies/push_3e`; si hace falta, reentrenar con su campo de visión | Falta modelo de visibilidad de esa cámara y el detector a bordo |
| 3. Solo cámara frontal | Cámara de la cabeza; ciega cuando la caja la tapa | Experimento 3f-B (`policies/push_3f_experiment`) | Isaac: 90.6% (vs 98.3% con vista completa). Falta medir la cámara real y seguir el experimento |

Etiquetas de git para volver a cada punto: `ruta-mocap-3e` (3e + despliegue + sim2sim MuJoCo) y
`experimento-3f` (cámara frontal ciega, variantes A y B). Videos: `videos/sim2sim_mujoco_empuje_3e.mp4`,
`videos/etapa3e_demo_cajas.mp4`, `videos/etapa3f_B_camara_ciega.mp4`.

Las rutas 1 y 2 necesitan la odometría solo si la meta no se ve en el mismo marco que la caja; la
ruta 3 siempre la necesita (meta relativa a la pose inicial, odometría del LiDAR).
