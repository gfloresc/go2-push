# Plan de experimentos en el Go2 EDU real (sin reentrenar)

Criterio: de menos a más, y primero algo que funcione completo (E1). Sin cámaras externas: todo con los
sensores del robot (RealSense, cámara frontal, IMU y patas; Mid-360 si hace falta SLAM).

## Lo que ya está
- Locomoción con postura (1i) probada en el real: se para, sigue (vx, vy, wz, h, pitch), pitch +10 grados medido.
- Política de empuje 3f/3g entrenada en simulación (meta con posición y orientación, caja fuera de vista,
  memoria de oclusión). Se elige una evaluándolas en simulación con la pose real de la cámara.
- RealSense montada y calibrada (ver `medicion_camaras_go2_edu.md`): ve la caja durante el contacto.

## Experimentos

### E1. Una caja, una meta, regreso a casa
1. El robot arranca en *home*, definido respecto a un AprilTag en el piso.
2. Una caja a 1-2 m, a la vista.
3. La empuja hasta un AprilTag en el piso que marca la meta (posición y orientación).
4. Retrocede ~40 cm y vuelve a *home* con un controlador simple (no RL).

Métricas: éxito, error final de posición y orientación, tiempo, error al regresar a *home*.

Variantes:
- E1-a: caja fuera de vista al inicio (tiene que girar a buscarla).
- E1-b: orientación libre (se le da como meta la orientación actual de la caja).
- E1-c: distintas cajas y masas dentro del rango entrenado.
- E1-d: otro piso (madera, alfombra).

### E2. Varias cajas, cada una a su tag
2-4 cajas separadas y 2-4 tags. Regresa a *home* entre cajas. Un planificador simple elige la siguiente
caja (la que tenga camino libre a su tag).

### E3. "Recoger el cuarto"
4 cajas repartidas, todas a una zona abierta (un tag) con 4 lugares a ~40-50 cm entre sí, orientación libre.
Se llenan primero los lugares del fondo para que las cajas ya puestas no estorben.

## Condiciones para no reentrenar
1. Cajas dentro del rango entrenado: 15-35 cm de fondo, 15-40 cm de ancho, **10-30 cm de alto**.
   La 52x31x21 y la 19x10x8 quedan fuera; la 23x23x9 casi entra (1 cm más baja). Conseguir 3-4 cajas de
   cartón tipo 25x25x20 o 30x20x15.
2. Cajas separadas, camino libre y sin paredes cerca (no hay obstáculos en el entrenamiento: etapa 4).
3. Sesiones de 4-5 min de trabajo continuo y luego descanso: el muslo delantero derecho se calienta
   ~5 grados C/min agachado y quieto (DAMP automático a 70 grados C).

## Ingeniería pendiente (en orden)
1. Percepción en la Jetson: pose 2D de la caja con la RealSense (color + profundidad, `grab_depth.py`) y
   detección de AprilTags (RealSense y frontal).
2. Odometría propia patas + IMU (la del modo de fábrica no está en bajo nivel); FAST-LIO con el Mid-360
   solo si la odometría no alcanza.
3. `run_push.py` con percepción propia en lugar de mocap; primero desde la PC por cable, luego en la Jetson.
4. Evaluar 3f/3g en simulación con la cámara real (FOV vertical, pose medida) y elegir.
5. Máquina de estados: buscar caja, empujar, retroceder, volver a *home*, siguiente caja (E2/E3 agregan el
   planificador).
