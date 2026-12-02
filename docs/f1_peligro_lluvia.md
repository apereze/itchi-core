# Especificación de F1: peligro por lluvia con periodos de retorno (ITCHI v1.0)

Estado: borrador para la rama `dev/v1.0`. Base: `decisiones_F1_periodos_retorno_2026-11-30.md`,
`docs/periodos_retorno.md` y `data/processed/mswep_v3_return_periods_may_nov.nc`. Los puntos marcados **[abierto]**
se deciden con datos (prueba ordinal, prueba de ξ) antes de etiquetar `1.0.0rc1`.

Revisión del 1 dic 2026 contra el código (marcada con **[rev. 1 dic]**): H_P continua (rampa en dos dimensiones,
saturación en T 25), nodo P95 en λ = 3, estimador empírico en niveles fijos, ξ por región de influencia (300 km) con L-momentos regionales, nuevo criterio de ajuste en u, picos por temporada
para el bootstrap. Implementación: `itchi.rainfall`, `itchi.return_periods` (sección v1.0),
`scripts/periodos_retorno.py` (variables nuevas) y `scripts/curvas_lluvia.py`.

Revisión del 2 dic 2026 (marcada con **[2 dic]**): regla a provisional (sección 6), validación con el catálogo
(sección 11), extensión con peso que decae (sección 12), región de atribución y norte árido sin cambios (sección 13)
y memoria de atribución de 24 h (sección 14).

## 1. Alcance

F1 sustituye la rampa de percentiles de v0.3 (P75/P90/P95 de P6, P95 de R24, P75 de A72) por una medida de rareza
local basada en la frecuencia de excedencia de MSWEP V3, temporadas mayo–noviembre 2000–2025 (26 temporadas). La
salida de F1 es H_P ∈ [0, 1] por celda (0.1°) y por paso de 6 h. La combinación con el viento no cambia
(`components.compute_direct_component` con α = β = 1): ITCHI = 1 − (1 − H_P)(1 − H_W).

«Año» significa temporada mayo–noviembre en todo el documento.

## 2. Ventanas de lluvia en el paso t

| Símbolo | Ventana | Duración de la curva |
|---|---|---|
| P6(t) | (t − 6 h, t] | 6 h |
| R24(t) | (t − 24 h, t] | 24 h |
| A72(t) | (t − 78 h, t − 6 h] | 72 h |

En modo pronosticado, cada ventana mezcla MSWEP hasta t0 y el modelo después de t0 (como en el notebook 16).
A72 faltante (primeras 78 h de la temporada o de la lectura) da z = 0 en el eje 2.

**[abierto, pendiente 1]** R24 y A72 comparten (t − 24 h, t − 6 h]. Si con el catálogo de F2 la fracción de +1 con lluvia
baja antes de t − 24 h es grande, A72 pasa a (t − 96 h, t − 24 h]. `rainfall_hazard` recibe A72 ya calculada,
así que cambiar la ventana no toca el módulo.

## 3. Escala interna única: tasa de excedencia λ

Internamente todo se expresa como λ(x) = número esperado de eventos independientes por temporada con lluvia ≥ x en
la celda y duración dadas. Relaciones (Poisson para los picos):

- R = 1 / λ
- T = 1 / (1 − exp(−λ)), es decir λ = −ln(1 − 1/T)

Esta relación es la de Langbein (1949), que da la probabilidad de que un evento de la serie de picos sea máximo anual
(doi:10.1029/TR030i006p00879); justifica convertir los cortes en T a cortes en λ sin mezclar estimadores.

Consecuencia: el corte «T = 2 años» equivale a R = 1.44 años y el de «T = 10 años» a R = 9.49 años.

Nota numérica: T − 1 ≈ exp(−λ), así que T no sirve como variable para λ ≳ 5 (pierde λ / ln 10 dígitos en float64).
Todo el código trabaja en λ.

### 3.1 Estimador de λ por rango **[rev. 1 dic]**

| Rango de x | Estimador |
|---|---|
| x < 1 mm (umbral húmedo) | λ = ∞, clase 0 sin evaluar |
| 1 mm ≤ x < u | empírico: log λ lineal en x entre los niveles fijos `level_rate`; el último nodo es (u, λ_u) |
| x ≥ u | λ(x) = λ_u · [1 + ξ (x − u) / σ]^(−1/ξ), con ξ por región de influencia (sección 5) |

λ_u = K / n_temporadas = 3 eventos por temporada (u es el pico K + 1 con K = 3 × 26). La GEV se calcula solo como
diagnóstico. El conteo empírico usa los mismos picos independientes que la GPD (48 h para 6 y 24 h; 96 h para 72 h).

Por qué niveles fijos: el NetCDF actual solo guarda los 79 picos mayores (resuelven λ ≤ 3.04; por debajo de u no hay curva)
y `events_above_pct` da 4 nodos por celda (P75–P99). Contar eventos ≥ cada nivel fijo (1–2000 mm, 56 niveles a
~15 %) cuesta lo mismo que contar sobre los percentiles y da la curva completa entre 1 mm y u. Si el NetCDF no tiene
`level_rate`, `curvas_lluvia.py` usa los nodos de percentil como respaldo; en celdas secas donde λ(P75) < 10, la
lluvia por debajo de P75 cae en clase 0 aunque sea de clase 1 (sesgo pequeño y hacia menos peligro).

**Continuidad y ajuste en u.** Con el nodo (u, λ_u), λ es continua en u por construcción (prueba unitaria). La
prueba con contenido es el ajuste de la GPD justo arriba de u: |log λ_emp − log λ_GPD| en el primer nivel fijo ≥ u.
El criterio original (< 0.05 en ≥ 95 % de las celdas) falla con datos GPD perfectos: en el sintético (26 temporadas,
12 eventos por temporada, ξ = 0.1) la mediana es 0.023, el P95 0.073 y solo el 78 % queda bajo 0.05. Criterio
propuesto, el doble del Monte Carlo como en R4: mediana ≤ 0.05 y P95 ≤ 0.15 en las celdas de México con
`gpd_full_threshold = 1`. Confianza en los números del Monte Carlo: 0.7 (una sola configuración; repetir con ξ = 0
y 0.2 y 6 eventos por temporada antes de fijarlo).

### 3.2 Lo que guardan los NetCDF **[rev. 1 dic]**

`mswep_v3_return_periods_may_nov.nc` (`periodos_retorno.py`, variables nuevas, lo ya corrido no cambia):

- `level_rate` (duration, level, lat, lon): eventos por temporada con pico ≥ nivel.
- `season_peaks` (duration, season, prank, lat_box, lon_box): los m = 15 picos mayores de cada temporada en la caja
  de México (13.5–33.5° N, 119–85° W), para el bootstrap. ~100 MB por duración en memoria; `--picos-temporada 0`
  lo omite.

`mswep_v3_rainfall_curves_may_nov.nc` (`curvas_lluvia.py`): u, λ_u, σ con ξ fijo, ξ local por celda y duración
(`gpd_xi`) y nacional (`gpd_xi_national`), `level_rate` (o
nodos de percentil), y con `--bootstrap N` los cortes con su intervalo.

**Por verificar:** `ncdump -h data/processed/mswep_v3_return_periods_may_nov.nc`. Si no tiene `peaks`, hay que
correr `periodos_retorno.py` de nuevo (de todos modos hace falta para `level_rate` y `season_peaks`).

## 4. Cortes de rareza **[rev. 1 dic]**

Los cortes de la decisión, en λ (eventos por temporada). En H_P son nodos de la rampa (sección 6); como clases
discretas solo se usan en diagnósticos y tablas del catálogo (`rarity_class`):

| Clase | Definición original | Corte en λ | Corte en R (años) |
|---|---|---|---|
| 0 | R < 0.1 | λ > 10 | R < 0.1 |
| 1 | 0.1 ≤ R < 1/3 | 3 < λ ≤ 10 | 0.1–0.33 |
| 2 | R ≥ 1/3 y T < 2 | ln 2 < λ ≤ 3 | 0.33–1.44 |
| 3 | 2 ≤ T < 10 | 0.105 < λ ≤ ln 2 | 1.44–9.49 |
| 4 | T ≥ 10 | λ ≤ 0.105 | ≥ 9.49 |

El corte 1 → 2 es λ = 3 (R = 1/3, «tres eventos por temporada»), no 3.03 (1/0.33 por redondeo). Con λ = 3 el corte
coincide con u, así que la lluvia del corte es u y sale de la GPD; con 3.03 quedaría 1 % por debajo de u, en la zona
empírica, y el bootstrap de la GPD no lo daría.

Comprobación cruzada con los percentiles de v0.3 (medianas en México, 6 h): λ = 10 ≈ P75 y λ = 3 ≈ P95.
`curvas_lluvia.py` imprime la mediana de λ en P75 y P95 y de la lluvia de los cortes 0 → 1 y 1 → 2; si la del corte
1 → 2 se aleja del P95 de 6 h en más de ±20 %, revisar la separación de eventos antes de seguir.

## 5. Forma de la cola ξ **[rev. 1 dic]**

- Estimador: L-momentos regionales (Hosking y Wallis, 1997): promedio del L-CV t = l2/l1 de los excesos, ponderado
  por el número de excesos; ξ = 2 − 1/t. σ por celda con ξ fijo: σ = (1 − ξ) · media de los excesos.
- Se descarta la máxima verosimilitud conjunta (u y σ por celda, ξ compartido): con un σ libre por celda y 78
  excesos por celda es el problema de parámetros incidentales y ξ sale sesgado hacia abajo en ≈ 0.015 (Monte Carlo
  con 400–500 celdas: −0.013 a −0.015, unas 3 desviaciones de muestreo), sesgo que no baja con más celdas. Los
  L-momentos regionales dan −0.006 a 0.000 en el mismo Monte Carlo. Queda como opción (`--xi ml`).
- ξ por celda sin agrupar no tiene señal (GEV 1.1 y GPD 1.4 veces la desviación de muestreo).

**Prueba de respaldo (corrida el 1 dic 2026, `curvas_lluvia.py --bootstrap 1000 --prueba-xi`):** ξ regional de la
península de Yucatán (04, 23, 31) frente a la de Baja California (02, 03), solo tierra, sin celdas con
`gpd_full_threshold = 0`, intervalo 5–95 % por bootstrap de 1000 réplicas de temporadas (las mismas en las dos
regiones).

| Duración | ξ nacional | Yucatán | Baja California | ¿Se traslapan? |
|---|---|---|---|---|
| 6 h | 0.071 | 0.089 [0.030, 0.109] | 0.325 [0.246, 0.371] | no |
| 24 h | 0.162 | 0.232 [0.087, 0.295] | 0.432 [0.350, 0.479] | no |
| 72 h | 0.117 | 0.265 [0.067, 0.363] | 0.401 [0.313, 0.457] | sí |

Por el criterio fijado (no se traslapan en alguna duración), **ξ regional**. Además, el ξ nacional queda por debajo
de las dos penínsulas: no representa las costas expuestas a ciclones. Con ξ común, en Baja California (6 h) una
lluvia de T 13 años parecería de T 25 y saturaría H_P; una de T 25 parecería de T 86. En las dos regiones el valor
central queda cerca del límite superior del intervalo (bootstrap de ξ sesgado hacia abajo); no cambia la conclusión.

**Decisión (1 dic 2026): ξ por región de influencia dentro de v1.0** (Burn, 1990), en lugar de dejarlo fuera del
alcance. En cada celda, el estimador regional anterior con las celdas fuente a ≤ R km (tierra de México con
`gpd_full_threshold = 1`; mínimo 100 celdas). Con radio infinito se recupera el ξ nacional (prueba unitaria).
Fuera de la caja de México (13.5–33.5° N, 119–85° W) se usa el ξ nacional.

**Radio: 300 km.** Se corrió primero con 500 km (escala usual de atribución de lluvia a ciclones) y 300 km como
sensibilidad. Criterio: el ξ local debe reproducir el ξ regional de las dos regiones donde la prueba encontró
diferencias. Con 500 km las ventanas de Baja California incluyen Sonora y Sinaloa y su ξ baja ≈ 0.1; con 300 km
sale el valor regional. La decisión se tomó con estos diagnósticos de ξ, antes de ver resultados de ITCHI.

| | Prueba regional | Local 500 km | Local 300 km |
|---|---|---|---|
| Baja California, 6 h | 0.325 | 0.23 | 0.335 |
| Baja California, 24 h | 0.432 | 0.339 | 0.426 |
| Baja California, 72 h | 0.401 | 0.277 | 0.392 |
| Yucatán, 6 h | 0.089 | 0.069 | 0.085 |
| Yucatán, 24 h | 0.232 | 0.198 | 0.225 |
| Yucatán, 72 h | 0.265 | 0.209 | 0.258 |

Medianas en las celdas de cada península. Fuera de ellas, |ξ 300 km − ξ 500 km| tiene mediana 0.014 (6 h), 0.025
(24 h) y 0.028 (72 h), y P90 de 0.05–0.07. El ξ local típico de México (mediana a 500 km: 0.043, 0.135 y 0.078) queda
por debajo del nacional: el interior tiene colas casi exponenciales. Con 500 km, en Baja California una lluvia de
T 19–21 años ya saturaría H_P (con el ξ nacional, T 13); con 300 km se evita ese sesgo. El ajuste en u no cambia
(P95 0.095–0.102).

Incertidumbre: el bootstrap de los nodos (sección 8) usa el ξ local fijo; la incertidumbre de ξ no se propaga.

## 6. Combinación de los ejes: rampa continua **[rev. 1 dic]**

ITCHI se conserva como valor continuo en [0, 1]; el número de niveles (3, 4 o 5) se decide después cortando ITCHI,
no en la lluvia. Por eso la matriz de niveles de la decisión se convierte en una rampa en dos dimensiones: los cortes
de rareza son nodos, no clases.

**Rareza por eje, z ∈ [0, 4]**, lineal en log λ entre los nodos:

| λ (eventos por temporada) | 10 (~P75) | 3 (~P95) | ln 2 (T 2) | 0.105 (T 10) | 0.041 (T 25) |
|---|---|---|---|---|---|
| z | 0 | 1 | 2 | 3 | 4 |

Lluvia más común que P75, faltante o < 1 mm: z = 0. Más rara que T 25: z = 4 (saturación, coherente con lo visto en
R2–R4; T 25 ya es extrapolación con la GPD, sección 5).

- Eje 1 (lluvia reciente): z1 = máx(z(λ_6(P6)), z(λ_24(R24))).
- Eje 2 (lluvia antecedente): z2 = z(λ_72(A72)).

**Puntuación combinada:** S = mín(4, máx(z1, z2) + clip(mín(z1, z2) − s0, 0, 1)).

- **Opción a (por omisión), s0 = 0:** el +1 entra de forma continua mientras el eje más débil pasa de P75 a P95.
- **Opción b, s0 = 1:** entra mientras el eje más débil pasa de P95 a T 2.

En los nodos, S = nivel − 1 de la matriz de la decisión (el nivel 1, P75–P95, es ahora la subida 0 → 1); donde la
matriz se saturaba en el nivel 4 (T 10), S ≥ 3 y sigue hasta T 25. Entre nodos, S es continua y no decreciente en las
dos lluvias (pruebas 6 y 7). Parámetro `rule="a" | "b"`. **[2 dic]** v1.0 usa la opción a de forma provisional; a
frente a b se decide en la validación con el catálogo de F2 (sección 11).

## 7. De la puntuación a H_P **[rev. 1 dic]**

Por omisión, H_P = S / 4. Con la opción a, en los nodos:

| Reciente ↓ / A72 → | ≤ P75 | P95 | T 2 | T 10 | T 25 |
|---|---|---|---|---|---|
| ≤ P75 | 0 | 0.25 | 0.50 | 0.75 | 1 |
| P95 | 0.25 | 0.50 | 0.75 | 1 | 1 |
| T 2 | 0.50 | 0.75 | 0.75 | 1 | 1 |
| T 10 | 0.75 | 1 | 1 | 1 | 1 |
| T 25 | 1 | 1 | 1 | 1 | 1 |

La lluvia sola puede llevar H_P a 1, sea cual sea el viento: con la unión ITCHI = 1 − (1 − H_P)(1 − H_W), una
depresión o tormenta tropical con lluvia de T 25 tiene ITCHI = 1. Es deliberado: el índice no es una extensión de
Saffir-Simpson y debe dar peso a sistemas débiles muy lluviosos.

`hp_nodes` permite una relación no lineal (nodos (S, H_P)) si la prueba ordinal o la comparación con el viento lo
piden; los nodos se fijan antes de ver la prueba, no por caso. **[abierto, pendiente 4]**

Se retiran los modos de escalones y de rampa por nivel de la versión anterior de esta sección: daban saltos (el +1
aparecía de golpe) y ataban H_P a clases que ya no se usan.

## 8. Incertidumbre **[rev. 1 dic]**

Bootstrap de temporadas completas (con reemplazo, 1000 réplicas, mismas temporadas para todas las celdas), sobre
`season_peaks`. En cada réplica se recalculan u, λ_u y σ con ξ fijo (la incertidumbre de ξ nacional no se propaga).
Se guarda el intervalo 5–95 % de la lluvia de los nodos λ = 3, ln 2, 0.105 y 0.041 (T 25) por celda y duración como diagnóstico;
H_P operativo usa el ajuste central. Se reporta la fracción de celdas cuyo límite inferior del nodo T 10 alcanza
el valor central del nodo T 2 (nodos no distinguibles) y la fracción de celdas «saturadas» (alguna temporada con
sus m picos todos ≥ u; subir m).

Cobertura medida en el sintético (150 celdas, GPD conocida, 300 réplicas): 0.83, 0.83 y 0.88 para λ = 3, ln 2 y
0.105 con nominal 0.90. El bootstrap de percentiles con 26 temporadas da intervalos algo estrechos; reportarlo así.

## 9. Interfaz

```python
from itchi.rainfall import rainfall_hazard, exceedance_rate, rarity_score, combine_scores, hp_from_score

curves = xr.open_dataset("data/processed/mswep_v3_rainfall_curves_may_nov.nc")   # misma malla que la lluvia
lam = exceedance_rate(x, 6, curves)                    # λ por celda; x en mm
z   = rarity_score(lam)                                # nodos (10, 3, ln 2, −ln 0.9, −ln 0.96)
S   = combine_scores(z1, z2, rule="a")
hp  = hp_from_score(S)                                 # S / 4, o hp_nodes
out = rainfall_hazard(p6, r24, a72, curves, rule="a")  # lam6, lam24, lam72, z_recent, z_antecedent, score, hp
```

`rarity_class` (cortes 10, 3, ln 2, −ln 0.9) se conserva solo para diagnósticos y tablas del catálogo.

## 10. Pruebas unitarias (`tests/test_rainfall_rp.py`)

1. Conversión λ ↔ T: λ(T = 2) = ln 2, λ(T = 10) = −ln 0.9 (1e-12); ida y vuelta exacta (1e-10) para λ ≤ 5 y 1e-4
   hasta 30 (ver nota de la sección 3).
2. GPD → exponencial: ξ = 1e-8 (rama exponencial, 1e-6) y ξ = 2e-6 (rama general, 1e-4).
3. λ monótona no creciente en x, incluido el empalme en u.
4. Continuidad en u exacta; ajuste en u sobre datos sintéticos GPD (P95 < 0.15).
5. Clases (diagnóstico): valores justo por encima y por debajo de cada corte; lluvia < 1 mm → clase 0. Rareza z:
   z = k en el nodo k, lineal en log λ, saturada en 0 y 4.
6. Matriz: en los bordes de clase, S = nivel − 1 en las 25 combinaciones (opciones a y b); S ≥ 3 donde la matriz se
   saturaba.
7. H_P en [0, 1], continua y no decreciente en las dos lluvias (a y b); la lluvia sola llega a 1 en T 25.
8. Regresión: ITCHI = 1 − (1 − H_P)(1 − H_W) con error < 1e-6 (requiere xarray).
9. Sintético de extremo a extremo: cobertura del intervalo bootstrap del 90 % sobre los cortes verdaderos entre 0.75
   y 0.98 en 150 celdas.

Además: σ por máxima verosimilitud con ξ fijo frente a SciPy, sesgo de ξ por ML frente a L-momentos, conteo en
niveles fijos frente al conteo directo, y `periodos_retorno.compute` con `level_rate` y `season_peaks` frente a la
fuerza bruta.

## 11. Validación (fijada antes de correr)

- 7 casos recalculados con v1.0 contra v0.3.0 (`scripts/casos_v10.py`; experimento `configs/experiments/v10_rp.yaml`,
  `precipitation.method: return_period`): distribución de ITCHI municipal y mapas de diferencia. Solo cambia H_P;
  viento, radios y pesos son los de `configs/default.yaml`.
- Prueba ordinal con declaratorias (opciones a/b) **[2 dic]**: la prueba con solo los 7 casos se descartó (poca
  potencia); se aplica al catálogo de F2 con el protocolo de `docs/protocolo_prueba_ordinal.md`:
  - Declaratoria: archivo crudo del CENAPRED, tipos Lluvias, Inundación, Ciclón Tropical (con sus combinaciones) y
    Deslave/Deslizamiento; sin Contingencia Climatológica. Categorías 0 ninguna, 1 emergencia, 2 desastre.
  - Fechas: `Fecha Inicio` entre la primera posición − 1 día y la última + 1 día (fecha local).
  - Universo: municipios en la región de atribución en alguna posición; sensibilidades W06 y sin Manuel.
  - Pares dentro de caso × estado; valor municipal = máximo en el tiempo del máximo de las celdas.
  - Estadístico C = (concordantes + ½ empates) / pares; bootstrap pareado de estados, 2000 réplicas, 5–95 %.
  - Pendiente: las reglas de decisión (se fijan antes de correr).
  - No se usa `declaratorias_ct_eventos.csv` (filtrado por mención del ciclón): no tiene las declaratorias de Earl
    en Puebla (29 desastres, 3 emergencias) ni en Veracruz (86, 87), que dicen «Lluvias».
- Diagnóstico: fracción de municipios con H_P alto (por ejemplo ≥ 0.5, un eje en T 2) por temporada en la
  climatología 2000–2024, también por región (norte árido, sección 13); un índice que pone a la mitad del país en
  ese rango cada temporada no discrimina.

## 12. Extensión después de la última posición (1 dic 2026)

Motivación: en Earl (Huauchinango) la serie de ITCHI termina unas 20 h antes del deslizamiento, cuando ya no hay
posición del ciclón, aunque H_P v1.0 sigue en 0.88; ITCHI caía a 0 en el momento más peligroso.

Regla (`cases.post_track_extension`, `CaseConfig.ext_*`):

- Solo si el último registro de la trayectoria completa está sobre tierra de México o a ≤ 200 km (el ciclón se
  disipa ahí; si se aleja, como Cristóbal, la lluvia posterior no es suya).
- Huella: unión de las regiones de atribución (M_direct | M_indirect) de las posiciones de las últimas 24 h.
- Durante 72 h después de la última posición (la memoria del eje A72): ITCHI_ext = w(t) · H_P(t) dentro de la huella,
  con H_W = 0. `ITCHI_ext` usa w = 1 − Δt / 72 h (la atribución al ciclón es cada vez menos segura);
  `ITCHI_ext_flat` usa w = 1. Se reportan aparte, sin mezclarse con ITCHI.

Riesgo: atribuir al ciclón lluvia de otro sistema (p. ej. Ingrid durante Manuel). El peso que decae lo limita; la
comparación de las dos variantes en `deslizamientos.png` y el conteo `mun_ext_nuevos_ge_0.5` de `casos_v10.py`
(municipios que solo con la extensión llegan a ≥ 0.5) dicen cuánto cambia.

**Decisión [2 dic]:** v1.0 usa `ITCHI_ext` (peso que decae); `ITCHI_ext_flat` queda como sensibilidad. A diferencia
de la región indirecta (sección 13), aquí el peso se justifica: después de la última posición no hay ROCLOUD que
respalde la atribución. En el catálogo se guarda aparte de ITCHI.

## 13. Región de atribución y norte árido (2 dic 2026)

**Región de atribución: sin cambios.** ROCLOUD con piso R_W06, sin peso en la región indirecta. ROCLOUD se midió
como el área de nubosidad y lluvia asociada al ciclón; un radio fijo corta daño real lejano (con 300 km, Manuel deja
fuera 333 municipios con declaratoria, 112 de Oaxaca y 44 de Guerrero; Alex, 27 de Coahuila). La región abarca casi
todo el país en cada caso (1729–2465 municipios).

Caso revisado: Alex 2010 en Atoyac de Álvarez (12011). ITCHI 0.34–0.60 desde el 29 jun 12 UTC, solo por lluvia
(R24 37–95 mm, A72 63–145 mm), en el borde de la región (distancia al centro 860–1000 km, radio 930–1200 km).
Interpretación: nubosidad de Alex dispersa por la orografía (efecto indirecto). Pendiente: viento a 850 hPa (ERA5)
para confirmar el flujo hacia Guerrero, y revisar las franjas de MSWEP en la costa (~101° O). Un peso para la región
indirecta se considera solo al acoplar ITCHI a un SIAT.

Ciclones simultáneos (Manuel–Ingrid): se dejan para después.

**Norte árido: sin piso absoluto para A72.** En Coahuila, Chihuahua y Durango, celdas-paso con ITCHI ≥ 0.5 dentro
de la región:

| Caso | Eje dominante | Celdas-paso | Lluvia típica | A72 < 20 mm |
|---|---|---|---|---|
| Emily | A72 | 170 | A72 mediana 96 mm | 0 % |
| Emily | reciente | 319 | R24 mediana 46 mm | — |
| Odile | A72 | 260 | A72 mediana 27 mm | 26 % |
| Odile | reciente | 349 | R24 mediana 23 mm | — |

Con ITCHI ≥ 0.25, solo el 1 % (Odile) y el 0 % (Emily) del grupo A72 tiene A72 < 10 mm: un piso de 10 mm no cambia
nada, y un umbral absoluto iría contra la escala climatológica del índice. En el norte árido ITCHI 0.5 corresponde a
~25 mm. Revisar con el diagnóstico por región de la sección 11; si el norte sale con 0.5 cada temporada, probar la
regla b antes que un piso.

## 14. Memoria de atribución de 24 h (2 dic 2026)

Motivación: en Manuel, Atoyac pasa de ITCHI 1.0 a 0 y regresa, aunque sigue lloviendo. ROCLOUD oscila (17 sep: el
radio máximo pasa de 827 a 637 y a 1168 km en 12 h; a las 00 UTC Atoyac, a 754 km, queda fuera con R24 = 353 mm) y
desde el 17 sep 12 UTC falta (se usa el piso R_W06, que no alcanza Atoyac).

Regla (`cases.attribution_memory`, `CaseConfig.mem_hours = 24`): en cada posición t_i, las celdas que no están en la
región actual pero estuvieron en la región de alguna posición con t_i − 24 h ≤ t < t_i reciben
ITCHI_mem = H_P(t_i), sin viento ni peso. Se congela la atribución, no el peligro: si deja de llover, ITCHI_mem baja.
`mem_hours = 0` la apaga. Se calcula al cargar el caché (no hace falta recalcular los casos).

Efecto en los 7 casos: el parpadeo (dentro → fuera → dentro) es 0.6–3.5 % de las celdas-paso de tierra dentro de la
región; la memoria agrega 4–35 % de área, casi toda con lluvia común (H_P ≥ 0.5 en 1–9 % de lo agregado), salvo
Manuel (28 %). Atoyac con Manuel queda en 1.0 del 16 sep 00 UTC al 18 sep 06 UTC y baja a 0 a las 12 UTC del 18.

Valor del evento por municipio: máx(ITCHI, ITCHI_mem, ITCHI_ext), cada uno guardado aparte.

Prueba: `tests/test_cases_v10.py::test_attribution_memory`.

## Orden de ejecución

```bat
conda activate itchi
cd scripts
python periodos_retorno.py                  :: ~30 min + conteo en niveles y picos por temporada
python curvas_lluvia.py --bootstrap 1000 --prueba-xi   :: ξ local (300 km; sensibilidad 500) y nacional, σ, sección 5 y 8
python casos_v10.py                         :: 7 casos, v1.0 frente a v0.3 (secciones 11 y 12)
python figuras_casos_v10.py                 :: mapas, mosaicos y series de los deslizamientos
```

## Referencias

- Langbein, W. B. (1949). Annual floods and the partial-duration flood series. Transactions, American Geophysical
  Union, 30(6), 879–881. https://doi.org/10.1029/TR030i006p00879 — relación entre intervalos de recurrencia de la serie
  de picos y periodos de retorno de máximos anuales, usada en la sección 3.
- Burn, D. H. (1990). Evaluation of regional flood frequency analysis with a region of influence approach. Water
  Resources Research, 26(10), 2257–2265. https://doi.org/10.1029/WR026i010p02257 — región de influencia: cada sitio
  agrupa su propio conjunto de sitios cercanos; base del ξ local de la sección 5. (Un índice lista también el DOI
  10.1029/90WR01192; verificar cuál resuelve.)
- Hosking, J. R. M. y Wallis, J. R. (1997). Regional Frequency Analysis: An Approach Based on L-Moments. Cambridge
  University Press. https://doi.org/10.1017/CBO9780511529443 — L-momentos regionales (promedio ponderado del L-CV),
  usados para el ξ regional y local de la sección 5.
