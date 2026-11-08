# Medición de cámaras del Go2 EDU frente a cajas (2026-11-03)

Robot parado en modo de fábrica (cuerpo a ~0.32 m), sin desplazarse. Caja centrada frente a la cabeza;
distancia medida a ojo desde el LiDAR de la barbilla a la cara de la caja (±2-3 cm). Fotos en
`videos/fotos/oclusion/` (no versionadas); script de captura: VideoClient (frontal) + V4L2 en la Jetson
(RealSense, `/dev/video4`).

## Hardware encontrado
- Jetson Orin NX 16 GB (JetPack 5.1.1, Ubuntu 20.04, ROS foxy y noetic) en 192.168.123.18.
- Intel RealSense D435i por USB 3 en soporte inclinable sobre la cabeza.
- Livox Mid-360 en el lomo, 192.168.123.20, manda la nube a la Jetson (UDP 56301).
- Cámara frontal de fábrica, 1920x1080 gran angular.

## Resultados

| Caja | Distancia | Frontal | RealSense algo hacia arriba | RealSense al máximo hacia abajo |
|---|---|---|---|---|
| 52x31x21 (cara de 31 al robot) | 100 cm | completa | parte de arriba, cortada | - |
| | 40 cm | tapa y borde frontal | orilla lejana de la tapa | cara frontal completa |
| | 20 cm | tapa | nada | tapa y borde frontal |
| | 5 cm | tapa completa | nada | tapa y orillas laterales |
| 23x23x9 | 30 cm | una tira en el borde inferior | nada | caja completa |
| | 10 cm | nada | nada | mitad lejana de la tapa |
| | 5 cm | nada | nada | orilla lejana y esquinas |

## Conclusiones
1. Cámara frontal: ~0.30 m del piso con el robot parado, eje casi horizontal, ve hasta ~25 grados bajo la
   horizontal (estimado de las fotos, lente con distorsión). Las cajas altas no la tapan en esta postura;
   las bajas desaparecen por debajo del campo de visión desde ~30 cm.
2. El modelo de visibilidad de la simulación (3f/3g) solo limita el FOV horizontal: falta el límite
   vertical, y el caso de caja baja está al revés (la 3g supone que se ve la tapa).
3. RealSense inclinada al máximo hacia abajo (~43 grados, ver abajo): no ve la cabeza del robot
   y ve la caja durante el contacto, incluso la baja (orilla lejana). Complementa a la frontal, que ve lejos.
4. Postura de empuje y soporte final: ver las secciones de abajo (2026-11-05 a 2026-11-08).

## Geometría medida (robot parado en modo de fábrica, 2026-11-05)
- RealSense: centro a 0.39 m del piso, cara 2 cm adelante del borde de la cabeza (LiDAR de la barbilla),
  inclinada ~45 grados hacia abajo según la app de nivel (su tope). Con la foto de la caja baja a 30 cm
  (640x480, focal ~615 px, FOV vertical ~42 grados) tres orillas dan 40.6-41.0 grados; con el ruido de
  ±2-3 cm en la distancia se toma 43 ± 3 grados.
- Con eso ve el piso de 0.19 m a 0.98 m adelante de la cámara.
- Cámara frontal: centro de la lente a 0.37 m del piso.

## Soporte final de la RealSense sobre la jaula del Mid-360 (2026-11-08)
Pieza impresa sobre la jaula del LiDAR del lomo; la cámara (carcasa) queda centrada en el cuerpo. Robot
parado en modo de fábrica (IMU: nariz abajo +3.5 grados). Fotos `videos/fotos/oclusion/{soporte,tilt,grande,baja,chica}_*`.

- Lente a 0.51 m del piso y 12.7 cm (5 in) detrás de la nariz.
- **Inclinación final (apretada y marcada): 34.5 grados bajo la horizontal con el robot a +2.3 grados de pitch,
  es decir 32.2 ± 1 grados respecto al cuerpo; roll 0.6 grados; lente a 0.51 m del piso.** Al apretarla se movió
  y se reajustó midiendo en vivo. Las fotos de cajas de la tabla son de antes del reajuste (36.8 grados con el
  robot a +3.5, 33.3 respecto al cuerpo: 1 grado de diferencia). Medida
  ajustando el plano del piso en la profundidad (RANSAC, residuo 2 mm; `deploy/jetson/grab_depth.py` lee Z16 por
  V4L2 sin librealsense; fx 380-390 px supuesto, ±0.4 grados). Confirmada con una cinta métrica en el piso en
  la imagen RGB (35-36 grados con la altura medida). La app de nivel del celular daba ~46 grados: no usarla.
- El lente RGB está en el extremo izquierdo de la D435i: queda ~3 cm a la izquierda del eje del robot
  (la cinta dio ~4 cm). Por eso la nariz aparece abajo a la derecha de la imagen; se compensa en la calibración.
- Ve el piso de ~0.2 m a ~1.6 m delante de la nariz. Empujando (cuerpo más bajo, nariz +10 grados) la cámara
  queda a ~47 grados y ve más de cerca.
- Sombra en el Mid-360: 12 % de los puntos (sector frontal de -55 a +50 grados de azimut, arriba de ~25 grados
  de elevación). La franja baja (-7 a +24 grados) queda libre. Con la cámara pegada con cinta 2 cm más
  adelante era 9 %.

| Caja a 2 cm de la nariz | RealSense (robot parado) |
|---|---|
| 52x31x21 | tapa completa con orilla lejana y laterales |
| 23x23x9 | orilla lejana completa y esquina izquierda; la cabeza tapa la esquina derecha. Alcanza para la pose 2D con tamaño conocido |
| 19x10x8 | casi nada (fuera del rango de entrenamiento de todos modos) |

Decisión: ~33 grados respecto al cuerpo (~35 grados del piso con el robot parado de fábrica). Inclinarla más mueve la cabeza en la imagen junto con la caja (no destapa la
esquina derecha) y quita alcance al caminar.
