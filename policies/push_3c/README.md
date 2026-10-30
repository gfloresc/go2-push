# Política de empuje, etapa 3c (cabeza sin placa, tolerancias 10 cm / 8 grados)

- Tarea `Go2Push-PushPrecise-Flat-v0`, run `2026-10-29_17-41-03_3c_head_fix`, checkpoint `model_5497.pt`
  (2000 iteraciones desde la 3b, 2048 entornos, ~77 min). Locomoción congelada: 1g (sin placa).
- Evaluación (540 cajas, metas 0.8-3 m, orientación de meta en +-180 grados): Newton 94.4% éxito, 15.1 s,
  0.7% caídas, 3.1% volcadas; PhysX 94.4%, 12.6 s, 0% caídas, 4.1% volcadas.
- Cuerpo o patas tocan la caja en algún momento en ~45% de los episodios.
- Postura al empujar: h 0.20 m, pitch +10.6 grados, vx 0.35 m/s.
