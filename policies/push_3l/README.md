# Empuje 3l (éxito solo con la caja a la vista, más peso al ángulo final; sobre la 3k)

- Tarea `Go2Push-PushSeeDone-Flat-v0`, run `2026-11-14_15-31-39_3l_seedone`, `model_21988.pt` (2000 it desde la 3k, 2048 entornos).
- Cambios: el episodio solo tiene éxito si la cámara leyó la caja en los últimos 0.2 s (`box_at_goal(seen_within=0.2)`);
  `yaw_near_goal` con peso 3 (antes 1) desde 0.35 m (antes 0.2).

Isaac Lab con la cámara real y éxito solo con la caja a la vista (960 episodios, 10 cm / 8°, 25 % alineados):

| | 3k | 3l |
|---|---|---|
| Éxito | 88.5 % | 90.2 % |
| Caja 52×31×21 | 70 % | 90 % |
| Caja 23×23×9 | 100 % | 100 % |
| Tiempo | 21.0 s | 20.5 s |
| Giro total de la caja | 184° | 185° |

MuJoCo con AprilTags (sala en diagonal, `logs/3l/mujoco2`, con el éxito juzgado sobre la lectura fresca del tag):

- Con ángulo (8°): la 3k y la 3l agotan el tiempo con la caja a 4-21 cm y 17-64°, salvo un éxito de la 3l con la caja grande
  a 14 cm reales (odometría: el tag GOAL se lee poco).
- Solo posición (`run_push.py --max_looks 2 --yaw_tol 180 --pos_tol 0.10`): 3 de 3, caja chica 1.6 y 7.3 cm, caja grande
  5.7 cm. Es el modo propuesto para la primera prueba real.

Pendiente: enderezar la caja con la cámara real (la caja tapada gira bajo la cabeza, hasta 40° en MuJoCo).
