# Política de empuje, etapa 3a (posición + mínimo tiempo)

- Tarea `Go2Push-Push-Flat-v0`, run `2026-10-29_00-23-10_3a_position`, checkpoint `model_1499.pt` (1500 iteraciones, 2048 entornos, 58 min).
  El checkpoint queda en `logs/` (fuera de git); aquí van la configuración y la evaluación.
- Evaluación (540 cajas, metas 0.8-3 m, 20% caja fuera de vista): Newton 99.1% éxito, 5.8 s; PhysX 100%, 4.7 s.
- Comandos mientras empuja: vx 0.58 m/s, h 0.174 m (agachado), pitch +1.4 grados.
