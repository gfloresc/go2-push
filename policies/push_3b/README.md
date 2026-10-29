# Política de empuje, etapa 3b (posición + orientación en el plano, postura menos agachada)

- Tarea `Go2Push-PushPose-Flat-v0`, run `2026-10-29_01-34-15_3b_pose`, checkpoint `model_3498.pt`
  (2000 iteraciones desde la 3a, 2048 entornos, 79 min). El checkpoint queda en `logs/` (fuera de git).
- Cambios respecto a la 3a: costo suave por agacharse bajo h = 0.22 m, avance en orientación de la caja,
  currículo de orientación (tolerancia 45 -> 15 grados, giro de meta 20 -> 180 grados).
- Evaluación (540 cajas, metas 0.8-3 m, orientación de meta en +-180 grados, tolerancia 15 cm y 15 grados):
  Newton 94.3% éxito, 14.0 s, 0% caídas, 0.7% volcadas; PhysX 96.7%, 11.8 s, 0.2% caídas, 0% volcadas.
- Comandos mientras empuja: h 0.21 m (3a: 0.174), pitch +6 grados, vx 0.24 m/s.
