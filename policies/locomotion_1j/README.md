# Locomoción 1j (postura corregida; el empuje 3h sigue entrenado sobre la 1i de `policies/locomotion/`)

- Tarea `Go2Push-Loco-Flat-Stance-v0`, run `2026-11-08_17-28-02_1j_band`, `model_8995.pt` (1500 it desde la 1i, 4096 entornos, ~23 min).
- Motivo: dos caídas de lado de la 1i en el robot real, con los pies delanteros cruzados y los traseros abiertos.
- Cambios: choques entre patas, separación de pies en la banda 30-38 cm (adelante y atrás), centro de apoyo cerca del
  nominal en postura normal, 25 % de episodios invirtiendo el lado cada 1-2 s.
- Isaac Lab (2040 robots): error de altura 0.5 cm, velocidad 0.061 m/s avanzando y 0.069 retrocediendo; caídas 0 avanzando, 3 retrocediendo.

Robot real (parado): pies delanteros 31.2 cm y traseros 34.0 cm (fábrica 30.2 y 32.7; 1i 29 y 36), centro de apoyo −7.1 cm
(fábrica 0, 1i −10.7), 68 % del peso adelante (fábrica 54 %, 1i 75 %). Moviéndolo 54 s con 5.9 s de lateral: inclinación
máxima 5.5°, sin caídas, separación mínima adelante 20.3 cm (1i: −6.5 cm).
Pendiente: centro de apoyo aún atrás del de fábrica; prueba de inversiones laterales repetidas.
