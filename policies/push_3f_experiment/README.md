# Experimento 3f: cámara frontal ciega cuando la caja la tapa (no es política vigente)

Modelo: la cámara está en la cara de la cabeza; a menos de 0.12-0.30 m (lente a la huella de la caja,
fijo por entorno) la caja no se mide y su pose estimada viaja pegada a la cabeza hasta volver a verla.
Ajuste fino desde la 3e, 1500 iteraciones, 2048 entornos, ~65 min cada uno. Evaluación Newton, 540 cajas, 10 cm / 8 grados.

| | Éxito | Tiempo | Volcadas | Contacto con cuerpo | Cámara tapada |
|---|---|---|---|---|---|
| 3e con cámara completa | 98.3% | 12.1 s | 1.7% | 5.7% | - |
| 3e con cámara ciega, sin reentrenar | 6.7% | 29.2 s | 26.1% | 30.9% | 65% |
| A: reentrenada, mismas observaciones | 87.4% | 19.5 s | 11.3% | 28.5% | 59% |
| B: A + bandera de cámara tapada + historial 0.5 s | 90.6% | 18.5 s | 9.4% | 34.3% | 61% |

B por ancho de caja: 15 cm 92.8%, 25 cm 92.2%, 40 cm 86.7%. Las recompensas seguían subiendo al final.
Tareas: `Go2Push-PushBlind-Flat-v0` (A), `Go2Push-PushBlindHist-Flat-v0` (B);
runs `logs/rsl_rl/go2_push_blind_flat/2026-10-31_01-56-23_3f_A` y `2026-10-31_03-02-24_3f_B`.

## 3g: tapa visible + castigo por inclinar a ciegas

Modelo de visibilidad menos pesimista: si la tapa de la caja queda al menos 4 cm por debajo de la cámara
(cámara en base (0.33, 0, 0.02) m, estimada; falta medirla en el robot), la caja se sigue midiendo
viéndola desde arriba, con 1.5x de ruido. Se agrega un castigo por inclinar la caja mientras va ciego (peso -50).
Ajuste fino desde B, 2000 iteraciones, ~90 min. Tarea `Go2Push-PushBlindTop-Flat-v0`,
run `logs/rsl_rl/go2_push_blind_flat/2026-10-31_10-55-49_3g_top/model_11993.pt`.

| | Éxito | Tiempo | Volcadas | Contacto con cuerpo | Cámara tapada |
|---|---|---|---|---|---|
| B evaluada con tapa visible, sin reentrenar | 89.8% | 19.0 s | 8.5% | 31.3% | 54% |
| 3g | 91.5% | 16.6 s | 8.3% | 31.3% | 52% |

3g por altura de caja: 10 cm 91.1%, 20 cm 92.2%, 30 cm 91.1%; por ancho: 15 cm 92.2%, 25 cm 91.7%, 40 cm 90.6%.
No aprendió a erguirse para ver por encima (altura comandada 0.203 m, igual que B): la cámara queda a ~16 cm
y solo las cajas de 10 cm siguen visibles. El castigo por inclinar casi no redujo las volcadas.
Video: `videos/etapa3g_camara_frontal.mp4` (6/6).
