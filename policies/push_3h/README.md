# Política de empuje vigente, etapa 3h (muchos tamaños y hasta 5 kg, cámara en la pose real)

- Tarea `Go2Push-PushWide-Flat-v0`, run `2026-11-08_01-28-22_3h_wide`, checkpoint `model_13992.pt` (2000 iteraciones
  desde la 3g, 2048 entornos). Locomoción congelada: 1i (`policies/locomotion`).
- `policy.onnx` / `policy.pt`: 83 entradas (27 de la 3e + cámara tapada + 0.5 s de historia), 10 Hz, salida = acción
  cruda. Exportada con `scripts/export_push_policy.py`; el ONNX coincide con PyTorch (error máx. 1e-5).
- Evaluación Isaac Lab/Newton (960 episodios, mismos 96 tamaños del entrenamiento, 0.3-5 kg, metas 0.8-3 m, 10 cm y 8°):

| | 3g sin reentrenar | 3h |
|---|---|---|
| Éxito | 81.4% | 98.2% |
| Tiempo | 20.6 s | 16.4 s |
| Toca la caja con el cuerpo | 39.4% | 14.8% |
| Vuelca la caja | 2.6% | 1.3% |

- Final (`scripts/eval_push_finish.py`, 3 s de retroceso a 0.3 m/s): frenar, retroceder agachado y levantarse deja la caja a
  1.7 cm (media) de donde llegó; 89.8% sigue en 10 cm/8° y 96.5% en 12 cm/10°; 0% caídas. A -0.2 m/s casi no retrocede.

## MuJoCo (sim2sim con `deploy/run_push.py`, 2026-11-08)

| Caja | Fuente de la pose | Resultado |
|---|---|---|
| 52×31×21, 1.4 kg | verdad | llega en 20.2 s; error real 8 cm, la caja se mueve 1.7 cm al retirarse |
| 52×31×21, 1.4 kg | odometría | cree llegar en 21.3 s; error real 27 cm |
| 52×31×21, 1.4 kg | odometría + tag simulado | 25.1 s; error real 13 cm |
| 23×23×9, 1.4 y 4 kg | verdad | no llega: posición bien (6-7 cm), orientación mal (25°). Sin explicar |

Una corrida por caso. Odometría de patas + IMU: error de velocidad 0.05-0.06 m/s rms (ruido entrenado 0.058), deriva de
posición 19-31 cm en 20-35 s. Hace falta corregir con referencias absolutas.
