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
4. Falta: medir en la postura de empuje (h 0.20 m, nariz +11 grados) y revisar que la RealSense inclinada
   no choque con cajas altas.

## Geometría medida (robot parado en modo de fábrica, 2026-11-05)
- RealSense: centro a 0.39 m del piso, cara 2 cm adelante del borde de la cabeza (LiDAR de la barbilla),
  inclinada ~45 grados hacia abajo según la app de nivel (su tope). Con la foto de la caja baja a 30 cm
  (640x480, focal ~615 px, FOV vertical ~42 grados) tres orillas dan 40.6-41.0 grados; con el ruido de
  ±2-3 cm en la distancia se toma 43 ± 3 grados.
- Con eso ve el piso de 0.19 m a 0.98 m adelante de la cámara.
- Cámara frontal: centro de la lente a 0.37 m del piso.
