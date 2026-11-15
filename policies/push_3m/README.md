# Empuje 3m (cuatro tags de 8 cm en las esquinas de la tapa; sobre la 3l)

- Tarea `Go2Push-PushCornerTags-Flat-v0`, run `2026-11-14_18-17-57_3m_corners`, `model_23987.pt` (2000 it desde la 3l).
- Cambio: la caja cuenta como vista si la cámara lee cualquiera de los cuatro tags de 8 cm de las esquinas (centros a
  5.2 cm de los bordes, alcance 1.5 m), no solo el tag de 12 cm del centro, que la cabeza tapa al empujar.
- Tags reales: `deploy/go2_deploy/tags.py` (`lid_tags`, IDs 10-13 caja 23×23, 20-23 caja 52×31 + ID 0 en el centro),
  imágenes en `docs/apriltags`, todos con el texto lejos del robot.

Isaac Lab (960 episodios, cámara real, éxito con la caja a la vista, 10 cm / 8°):

| | 3l (tag central) | 3l (esquinas, sin reentrenar) | 3m |
|---|---|---|---|
| Éxito | 90.2 % | 90.7 % | 94.8 % |
| Tiempo | 20.5 s | | 17.5 s |
| Contacto con el tronco | 8.8 % | | 20.5 % |

En los estados de MuJoCo con la caja tapada, los tags de las esquinas se ven el 73-77 % del tiempo, frente al 9-19 % del tag central.

MuJoCo con esquinas y 8° (`logs/3m/mujoco`): 3m gana 5 de 6 (3.3-10.4 cm, 2-6°) y la 3l gana 2 de 6. La 3m todavía
retrocede mucho (hasta 29 veces con la caja chica girada 30°, cuando se agota el tiempo).
