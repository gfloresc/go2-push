# Política de locomoción vigente

- Tarea: `Go2Push-Loco-Flat-Real-v0` (placa frente a la barbilla, comandos vx, vy, wz, h, pitch).
- Run de origen: `2026-10-28_23-32-07_1f_chinplate`, checkpoint `model_2999.pt` (3000 iteraciones, 4096 entornos, 41 min).
- Exportada: `policy.pt` (TorchScript) y `policy.onnx` (+ `policy.onnx.data`); configuración en `env.yaml` y `agent.yaml`.
- Evaluación en la rejilla de posturas, sin perturbaciones (caídas / |e_vx| al caminar / |e_wz| al girar):
  Newton 6 de 1872, 0.09 m/s, 0.28 rad/s; PhysX 0 de 1872, 0.10 m/s, 0.25 rad/s.
- Especificación de despliegue: `docs/despliegue_locomocion_go2_edu.md`.
