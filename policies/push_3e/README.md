# Política de empuje vigente, etapa 3e (ajuste de la 3d sobre la locomoción 1i)

- Tarea `Go2Push-PushRobust-Flat-v0`, run `2026-10-30_05-40-46_3e_loco1i`, checkpoint `model_8495.pt`
  (1000 iteraciones desde la 3d, 2048 entornos, 43 min). Locomoción congelada: 1i (fricción articular,
  `policies/locomotion`). Mismas recompensas que la 3d; el entorno hereda fricción articular y de piso de la 1i.
- `policy.onnx` / `policy.pt`: exportadas para el despliegue (10 Hz, salida = comando de locomoción).
- Evaluación (540 cajas, metas 0.8-3 m, orientación de meta en +-180 grados, tolerancia 10 cm y 8 grados):

| | Newton | PhysX* |
|---|---|---|
| 3d sobre 1i, sin reentrenar | 98.1% éxito, 13.5 s, 1.3% volcadas | - |
| 3e | 98.3% éxito, 12.1 s, 0% caídas, 1.7% volcadas | 96.5% éxito, 11.5 s, 0.4% caídas, 0.4% volcadas, 2.8% tiempo agotado |

  *PhysX sin el término de fricción articular (PhysX lo lee como coeficiente, no N·m).
- Contactos con el cuerpo (PhysX): 65 pasos de robot en 540 episodios (3d: 1000), casi todos de la pata delantera derecha.
- Postura al empujar: h 0.20 m, pitch +11.0 grados, vx 0.40 m/s.
