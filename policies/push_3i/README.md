# Empuje 3i (postura según la caja, sobre la locomoción 1j)

- Tarea `Go2Push-PushPosture-Flat-v0`, run `2026-11-08_18-54-19_3i_posture`, `model_15991.pt` (2000 it desde la 3h, ~96 min).
- Debajo va `policies/locomotion_1j/`. Para desplegar:
  `run_push.py --policy policies/locomotion_1j/policy.onnx --push_policy policies/push_3i/policy.onnx`.
- Cambio: en lugar de la postura baja fija, `posture_for_box` pide postura de caminar (27 cm, pitch 0) lejos de la caja y, a
  menos de 20 cm, la cabeza a 0.45 de la altura de la caja (entre 9 y 24 cm).

Isaac Lab (960 episodios, 96 tamaños):

| | 3h sobre 1j | 3i |
|---|---|---|
| Éxito | 96.2 % | 97.6 % |
| Tiempo | 16.1 s | 16.0 s |
| Cajas volcadas | 2.5 % | 1.4 % |
| Contacto con el cuerpo | 31.9 % | 24.0 % |
| Caídas | 0.1 % | 0.0 % |

MuJoCo (una corrida por caja, pose verdadera): 52×31×21 llega en 22.2 s (8.5 cm, 2.0°), 23×23×9 en 13.2 s (4.8 cm, 7.0°),
30×30×35 en 11.7 s (6.9 cm, 5.8°).

Altura del centro de la cabeza al contacto: 16.2 cm en la caja de 35 (objetivo 15.8), 11.2 en la de 21 (objetivo 9.4), 11.4 en
la de 9 (objetivo 9.0).

Pendiente: lejos de la caja va a ~23 cm y +4 a +5°, no a 27 cm y 0° (solo 7 a 9 muestras por corrida). En cajas bajas la
cabeza no baja de ~11 cm. Sin probar en el robot real.
