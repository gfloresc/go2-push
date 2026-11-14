# Empuje 3j (sin giros innecesarios de la caja, sobre la locomoción 1j)

- Tarea `Go2Push-PushNoSpin-Flat-v0`, run `2026-11-11_00-29-46_3j_nospin`, `model_17990.pt` (2000 it desde la 3i, 2048 entornos).
- Motivo: la 3h y la 3i giraban toda caja media vuelta en el sentido del reloj, también una ya alineada (MuJoCo: 146-204°
  con la caja de 52×31 cualquiera que fuera el lado de la meta, la fricción o la masa); el éxito llegaba cuando posición y
  ángulo coincidían, siempre a +7 u +8°.
- Cambios: castigo `box_yaw_regress` (−3) cada paso en que crece el error de ángulo de la caja; 25 % de los episodios con la
  caja a menos de 10° del ángulo de la meta (`aligned_frac`).

Isaac Lab (960 episodios, 25 % alineados; `scripts/eval_push.py --aligned_frac 0.25`):

| | 3i | 3j |
|---|---|---|
| Éxito | 98.0 % | 96.9 % |
| Giro total de la caja (necesario ~35°) | 206° | 188° |
| Cajas que empiezan alineadas (necesario 6°) | 212° | 183° |

El giro total suma también las oscilaciones pequeñas, así que puede exagerar; falta comprobarlo.

MuJoCo, caja 52×31×21 a 1 m y meta a 1 m (`logs/3j/mujoco`): meta recta −4° en 3.2 s (3i: −175° en 18 s); caja girada +30°,
−33° (3i: −204°); girada −30°, +21° (3i: −146°); meta 0.3 m a la derecha, todavía −185° en 21.6 s. Caja 23×23×9: llega en 4.6 s.

Pendiente: no corrige el caso de la meta a un lado; con la cámara real (simulación con AprilTags) la tapa sale de la imagen al
empujar, lo que corrige la 3k.
