# Empuje 3n (castigo a retroceder; sobre la 3m)

- Tarea `Go2Push-PushNoBack-Flat-v0`, run `2026-11-14_20-12-37_3n_noback`, `model_25986.pt` (2000 it desde la 3m, ~100 min en la RTX 4060).
- Cambio: recompensa `backward_speed` con peso −2, que castiga la velocidad hacia atrás por encima de 0.05 m/s, para que la
  política deje de alejarse a buscar los tags.

Isaac Lab (960 episodios, cámara real con tags en las esquinas, 10 cm / 8°):

| | 3m | 3n |
|---|---|---|
| Éxito | 95.4 % | 93.4 % |
| Tiempo | 17.5 s | 18.3 s |
| Contacto con el tronco | 22.1 % | 15.7 % |
| Caja volcada | 2.1 % | 2.2 % |
| Caja 52×31 / 23×23 | 100 / 100 % | 100 / 90 % |

MuJoCo con tags en las esquinas, sala en diagonal, `run_push.py --lid corners --max_looks 2` (`logs/3n/mujoco`,
video `videos/sim2sim_3n_varias_cajas.mp4`). La 3n gana 6 de 6 y la 3m gana 5 de 6:

| Caja | Error real 3n | Tiempo | Retrocesos 3m → 3n | Miradas |
|---|---|---|---|---|
| 23×23×9 | 6.9 cm, 0.4° | 19.4 s | 2 → 7 | 2 |
| 23×23×9, girada 30° | 1.6 cm, 8.9° | 21.2 s | 29 (tiempo agotado) → 8 | 2 |
| 30×20×12, girada 20° | 6.4 cm, 5.6° | 48.8 s | 19 → 22 | 2 |
| 40×30×15, girada −25° | 11.0 cm, 8.2° | 26.5 s | 6 → 8 | 1 |
| 52×31×21 | 14.1 cm, 8.7° | 23.1 s | 4 → 2 | 1 |
| 52×31×21, girada 20° | 9.0 cm, 3.8° | 12.6 s | 1 → 1 | 1 |

Los errores reales por encima de 10 cm vienen de la odometría hacia la meta, porque el tag GOAL casi no se lee (0-43
lecturas). La política no es la causa. Para la primera prueba real se propone la 3n en modo solo posición:
`--lid corners --max_looks 2 --yaw_tol 180 --pos_tol 0.10`.
