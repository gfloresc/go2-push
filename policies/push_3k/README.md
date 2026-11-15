# Empuje 3k (la caja solo se ve como la vería la RealSense, sobre la 3j)

- Tarea `Go2Push-PushRealCam-Flat-v0`, run `2026-11-14_12-06-33_3k_realcam`, `model_19989.pt` (2000 it desde la 3j, 2048 entornos).
- Motivo: en MuJoCo con AprilTags la etiqueta de la tapa sale por abajo de la imagen al empujar y la cabeza la tapa; la 3i
  veía la caja 10-21 % del tiempo. La cámara del entrenamiento no tenía campo de visión vertical.
- Cambio: la caja se ve solo si las 4 esquinas de la etiqueta de 12 cm caen dentro de la imagen (69×42°, inclinación 32.2°
  ±3° por entorno), ninguna bajo la cabeza, la tapa mira a la cámara y está a menos de 1.7 m. Una caja junto a la cabeza que
  no se ve viaja con ella (tapada).

Isaac Lab con la cámara real (960 episodios, 10 cm / 8°, 25 % alineados):

| | 3j sin reentrenar | 3k |
|---|---|---|
| Éxito | 27.5 % | 89.2 % |
| Tiempo | 16.7 s | 20.7 s |
| Caja 52×31×21 | 20 % | 100 % |
| Caja 23×23×9 | 80 % | 90 % |
| Giro total de la caja (necesario ~35°) | 121° | 183° |

MuJoCo con AprilTags (sala en diagonal, `logs/3k/mujoco`): llega con la posición, pero da "éxitos" falsos con la caja girada
30-47°, porque el error se acumula a ciegas en el último segundo. Con empujar y mirar (`run_push.py --max_looks 2`) la
estimación al mirar es buena, pero la política no endereza la caja: errores reales finales 4.5-6.4 cm y +15 a +33°.
Lo corrige la 3l (éxito solo con la caja a la vista).
