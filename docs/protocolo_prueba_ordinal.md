# Protocolo de la prueba ordinal con declaratorias (decidido el 2 dic 2026)

Estado: decidido; se aplica en la validación con el catálogo histórico (F2, C4) y al comparar opciones de ITCHI.
La prueba con solo los 7 casos se descartó (poca potencia y v1.0 aún sin cerrar). Regla del +1 provisional: a.

## Decisiones

| Pieza | Decisión |
|---|---|
| 1. Qué es declaratoria | Archivo crudo del CENAPRED (`declaratorias27052025.csv`), no el filtrado por mención del ciclón. Tipos: Lluvias, Inundación, Ciclón Tropical (con sus combinaciones; incluye daño por viento, que ITCHI también mide), y Deslave/Deslizamiento (geológicos). Fuera: Contingencia Climatológica, viento solo, frío, sequía, sismo, volcán. |
| Categorías | Ordinal: 0 ninguna, 1 emergencia, 2 desastre (si tiene las dos, 2). |
| 2. Fechas | `Fecha Inicio` entre la primera posición − 1 día y la última posición + 1 día (fecha local, UTC − 6 h). |
| 3. Universo | Municipios dentro de la región de atribución (ROCLOUD con piso W06) en alguna posición. Sensibilidades: W06; sin Manuel (Ingrid). |
| 4. Pares | Dentro de caso × estado (principal); dentro del caso (sensibilidad). |
| 5. Valor por municipio | Máximo en el tiempo (con memoria y extensión: máx(ITCHI, ITCHI_mem, ITCHI_ext)) del máximo de las celdas del municipio. Sensibilidad: promedio de las celdas. |
| 6. Estadístico | C = (concordantes + ½ empates) / pares con declaratoria distinta (D de Somers reescalada). Se prefiere a la gamma porque penaliza la saturación. Además, sin decisión: con/sin declaratoria y desastre/resto. |
| 7. Incertidumbre | Bootstrap pareado de estados completos dentro de cada caso, 2000 réplicas, intervalo 5–95 %, semilla fija. |
| 8. Reglas de decisión | Pendiente: se fijan antes de correr la validación. |

## Lo que mostraron los datos (sin ver ITCHI)

- El archivo filtrado por ciclón (`declaratorias_ct_eventos.csv`) no tiene las declaratorias de Earl en Puebla (29 desastres, 3 emergencias) ni Veracruz (86, 87): dicen «Lluvias» sin nombrar al ciclón. Las 2 que asigna a Earl son de Baja California Sur (Javier).
- Las declaratorias de Earl empiezan el 5 ago (dentro de la vida del ciclón): `Fecha Inicio` marca el inicio de la lluvia, no del daño (el deslave de Huauchinango fue el 7).
- En los 7 casos, solo Manuel tiene deslaves geológicos en la ventana (22 desastres en Oaxaca el día de la última posición; 2 en Chiapas un día antes). En la prueba nacional revisar si hay deslaves declarados días después de la lluvia.
- La región de atribución abarca casi todo el país (1729–2465 municipios por caso). Un radio fijo corta daño real lejano: con 300 km Manuel pierde 333 municipios con declaratoria (Oaxaca 112, Guerrero 44) y Alex 27 de Coahuila; con 500 km, 196 y 8. W06 queda casi del tamaño de la región de atribución.
- Consecuencia: el valor absoluto de C no significa mucho; importan las diferencias entre variantes.

## Pendiente para la validación

- Fijar la pieza 8 antes de correr.
- Revisar Manuel–Ingrid (ciclones simultáneos) aparte; es raro.
- Fuentes externas verificadas el 2 dic: DesInventar México llega a 2013; HazMiner (Valkenborg et al., 2026, https://doi.org/10.5194/nhess-26-5507-2026) cubre 2017–2024 con ubicación por punto (mediana 30 km frente al GLC); la exportación del GLC de data.nasa.gov llega a mar 2016 (COOLR en línea tiene más).
