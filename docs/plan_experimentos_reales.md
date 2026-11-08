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
1. Cajas dentro del rango entrenado (etapa 3h): 15-60 cm de fondo y ancho, 8-35 cm de alto, 0.3-5 kg.
   Primera prueba con la 52x31x21 y ~1 kg: en MuJoCo la 23x23x9 no alcanza la orientación (ver `policies/push_3h`).
2. Cajas separadas, camino libre y sin paredes cerca (no hay obstáculos en el entrenamiento: etapa 4).
3. Sesiones de 4-5 min de trabajo continuo y luego descanso: el muslo delantero derecho se calienta
   ~5 grados C/min agachado y quieto (DAMP automático a 70 grados C).

## Ingeniería pendiente (en orden)
Hecho en simulación (2026-11-08): política 3h en `run_push.py`, final con retirada, odometría patas + IMU
(`go2_deploy/odometry.py`). Falta validar la odometría en el robot: con el modo bajo nivel, las unidades de
`foot_force` y la deriva real.

1. Percepción en la Jetson: pose 2D de la caja con la RealSense (AprilTag en la tapa, color + profundidad) y
   tags de piso junto a la meta, nunca debajo (la caja terminaría tapándolos). Corrigen la deriva de la odometría:
   en MuJoCo, sin corrección, la caja queda a 27 cm de la meta creyendo haber llegado; con tag, a 13 cm.
2. `run_push.py` con percepción propia en lugar de mocap; primero desde la PC por cable, luego en la Jetson.
3. Si la deriva sigue siendo excesiva, FAST-LIO con el Mid-360.
4. Máquina de estados: buscar caja, empujar, retroceder, volver a *home*, siguiente caja (E2/E3 agregan el
   planificador).
