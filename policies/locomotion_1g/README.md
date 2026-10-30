# Política de locomoción vigente

- Tarea: `Go2Push-Loco-Flat-Real-v0` (sin placa: empuja con la cabeza; comandos vx, vy, wz, h, pitch).
- Run de origen: `2026-10-29_14-54-24_1g_barehead`, checkpoint `model_4498.pt` (1500 iteraciones desde la 1f
  `2026-10-28_23-32-07_1f_chinplate/model_2999.pt`, 4096 entornos, 20 min).
- Exportada: `policy.pt` (TorchScript) y `policy.onnx` (+ `policy.onnx.data`); configuración en `env.yaml` y `agent.yaml`.
- Evaluación en la rejilla de posturas, sin perturbaciones (caídas / |e_vx| al caminar / |e_wz| al girar):
  Newton 10 de 2040 (todas en los primeros 2 s), 0.07 m/s, 0.22 rad/s; PhysX 0 de 2040, 0.07 m/s, 0.20 rad/s.
  Nariz abajo alcanzable hasta ~32 grados.
- Especificación de despliegue: `docs/despliegue_locomocion_go2_edu.md`.
