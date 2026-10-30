# Política de empuje vigente, etapa 3d (cabeza sin placa, 10 cm / 8 grados, menos vuelcos)

- Tarea `Go2Push-PushRobust-Flat-v0`, run `2026-10-29_19-41-29_3d_robust`, checkpoint `model_7496.pt`
  (2000 iteraciones desde la 3c, 2048 entornos, 78 min). Locomoción congelada: 1g (sin placa).
- Cambios respecto a la 3c: costo por inclinación de la caja (> 5 grados), contacto tronco/patas x5,
  recompensa de orientación fina cerca de la meta, episodios de 50 s.
- Evaluación (540 cajas, metas 0.8-3 m, orientación de meta en +-180 grados, tolerancia 10 cm y 8 grados):
  Newton 96.1% éxito, 14.8 s, 0.4% caídas, 1.7% volcadas; PhysX 97.8%, 12.7 s, 0% caídas, 1.9% volcadas.
- Contactos con el cuerpo: casi solo la pata delantera derecha, breves (PhysX: 1000 pasos de robot en 540 episodios,
  3c: 1900).
- Postura al empujar: h 0.20 m, pitch +10.9 grados, vx 0.35 m/s.
