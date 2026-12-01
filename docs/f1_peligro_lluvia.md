# Especificación de F1: peligro por lluvia con periodos de retorno (ITCHI v1.0)

Estado: borrador para la rama `dev/v1.0`. Base: `decisiones_F1_periodos_retorno_2026-11-30.md`,
`docs/periodos_retorno.md` y `data/processed/mswep_v3_return_periods_may_nov.nc`. Los puntos marcados **[abierto]**
se deciden con datos (prueba ordinal, prueba de ξ) antes de etiquetar `1.0.0rc1`.

Revisión del 1 dic 2026 contra el código (marcada con **[rev. 1 dic]**): corte 1 → 2 en λ = 3, estimador
empírico en niveles fijos, ξ común por L-momentos regionales, nuevo criterio de ajuste en u, picos por temporada
para el bootstrap. Implementación: `itchi.rainfall`, `itchi.return_periods` (sección v1.0),
`scripts/periodos_retorno.py` (variables nuevas) y `scripts/curvas_lluvia.py`.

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
A72 faltante (primeras 78 h de la temporada o de la lectura) da clase 0 en el eje 2.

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
| x ≥ u | λ(x) = λ_u · [1 + ξ (x − u) / σ]^(−1/ξ), con ξ común por duración (sección 5) |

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

`mswep_v3_rainfall_curves_may_nov.nc` (`curvas_lluvia.py`): u, λ_u, σ con ξ fijo, ξ por duración, `level_rate` (o
nodos de percentil), y con `--bootstrap N` los cortes con su intervalo.

**Por verificar:** `ncdump -h data/processed/mswep_v3_return_periods_may_nov.nc`. Si no tiene `peaks`, hay que
correr `periodos_retorno.py` de nuevo (de todos modos hace falta para `level_rate` y `season_peaks`).

## 4. Clases por eje **[rev. 1 dic]**

Mismos cortes en los dos ejes, en λ (eventos por temporada):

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

- Eje 1 (lluvia reciente) = clase de min(λ_6(P6), λ_24(R24)).
- Eje 2 (lluvia antecedente) = clase de λ_72(A72).
- Lluvia por debajo del umbral húmedo (1 mm por ventana), λ faltante o parámetros faltantes: clase 0.

Comprobación cruzada con los percentiles de v0.3 (medianas en México, 6 h): λ = 10 ≈ P75 y λ = 3 ≈ P95.
`curvas_lluvia.py` imprime la mediana de λ en P75 y P95 y de la lluvia de los cortes 0 → 1 y 1 → 2; si la del corte
1 → 2 se aleja del P95 de 6 h en más de ±20 %, revisar la separación de eventos antes de seguir.

## 5. Forma de la cola ξ **[rev. 1 dic]**

- Un ξ por duración para todo México (ξ por celda sin señal: GEV 1.1 y GPD 1.4 veces la desviación de muestreo).
- Estimador: L-momentos regionales (Hosking y Wallis, 1997): promedio del L-CV t = l2/l1 de los excesos, ponderado
  por el número de excesos; ξ = 2 − 1/t. σ por celda con ξ fijo: σ = (1 − ξ) · media de los excesos.
- Se descarta la máxima verosimilitud conjunta (u y σ por celda, ξ compartido): con un σ libre por celda y 78
  excesos por celda es el problema de parámetros incidentales y ξ sale sesgado hacia abajo en ≈ 0.015 (Monte Carlo
  con 400–500 celdas: −0.013 a −0.015, unas 3 desviaciones de muestreo), sesgo que no baja con más celdas. Los
  L-momentos regionales dan −0.006 a 0.000 en el mismo Monte Carlo. Queda como opción (`--xi ml`).

**Prueba de respaldo [abierto]** (antes de fijar el ξ común; `curvas_lluvia.py --prueba-xi`):
1. Regiones: península de Yucatán (Campeche, Yucatán, Quintana Roo; claves 04, 31, 23) y península de Baja
   California (02, 03), por máscara de estados (`mun23gw`), solo tierra.
2. Excluir celdas con `gpd_full_threshold = 0`.
3. ξ regional por L-momentos regionales, por duración.
4. Intervalo 5–95 % por bootstrap de temporadas completas (1000 réplicas, mismas temporadas en las dos regiones;
   requiere `season_peaks`). En cada réplica se recalculan u, los excesos y ξ.
5. Criterio fijado: si los intervalos no se traslapan en alguna duración, ξ regional y hay que regionalizar todo
   México (fuera del alcance de v1.0; se documenta y v1.0 sale con ξ común y la advertencia); si se traslapan, ξ común.

## 6. Combinación de los ejes

Nivel L ∈ {0, …, 4}:

- **Opción a (por omisión):** L = min(4, max(e1, e2) + [e1 ≥ 2 y e2 ≥ 2]).
- **Opción b:** L = min(4, max(e1, e2) + [e1 ≥ 3 y e2 ≥ 3]).

Parámetro `rule="a" | "b"`; la prueba ordinal con declaratorias decide **[abierto, pendiente 2]**.

## 7. Del nivel a H_P **[abierto, pendiente 4]**

Dos variantes, las dos implementadas y elegibles por parámetro (`mode`):

- **(i) Escalones:** H_P = h[L] con h = (0, 0.2, 0.4, 0.7, 1.0).
- **(ii) Rampa en log λ:** cada eje tiene una puntuación continua s = clase + posición de log λ dentro de la clase
  (0 en el borde común, 1 en el raro). Sin +1, H_P = h[L] + (h[L + 1] − h[L]) · (max(s1, s2) − L). Si L se alcanzó por
  el +1, H_P = h[L] (sin rampa), para no premiar dos veces la misma lluvia. L = 4 → 1. H_P es monótona no
  decreciente en las dos lluvias con las dos reglas (prueba unitaria).

**[rev. 1 dic, abierto]** La clase 0 no tiene borde común: el código usa λ = 30 (`lam_floor`), así que en modo
rampa la lluvia por debajo de ~P75 da H_P entre 0 y 0.2. Si «nivel 0 = lluvia común» debe ser H_P = 0, la clase 0
se deja plana en `hp_from_level` (cambio menor). Decidir antes de la prueba
ordinal.

Criterio de elección, fijado antes de correr: se prefiere (ii) salvo que, en los 7 casos, cambie la clase SIAT de más
del 10 % de los municipios con clase ≥ 3 respecto a (i) sin mejorar la prueba ordinal; en ese caso, (i) por
simplicidad. Los valores de h se fijan con la prueba ordinal, no se ajustan después por caso.

## 8. Incertidumbre **[rev. 1 dic]**

Bootstrap de temporadas completas (con reemplazo, 1000 réplicas, mismas temporadas para todas las celdas), sobre
`season_peaks`. En cada réplica se recalculan u, λ_u y σ con ξ fijo (la incertidumbre de ξ nacional no se propaga).
Se guarda el intervalo 5–95 % de la lluvia de los cortes λ = 3, ln 2 y 0.105 por celda y duración como diagnóstico;
H_P operativo usa el ajuste central. Se reporta la fracción de celdas cuyo límite inferior del corte 3 → 4 alcanza
el valor central del corte 2 → 3 (clases no distinguibles) y la fracción de celdas «saturadas» (alguna temporada con
sus m picos todos ≥ u; subir m).

Cobertura medida en el sintético (150 celdas, GPD conocida, 300 réplicas): 0.83, 0.83 y 0.88 para λ = 3, ln 2 y
0.105 con nominal 0.90. El bootstrap de percentiles con 26 temporadas da intervalos algo estrechos; reportarlo así.

## 9. Interfaz

```python
from itchi.rainfall import rainfall_hazard, exceedance_rate, rarity_class, combine_axes, hp_from_level

curves = xr.open_dataset("data/processed/mswep_v3_rainfall_curves_may_nov.nc")   # misma malla que la lluvia
lam = exceedance_rate(x, 6, curves)                    # λ por celda; x en mm
cls = rarity_class(lam)                                # cortes (10, 3, ln 2, −ln 0.9)
lvl = combine_axes(e1, e2, rule="a")
hp  = hp_from_level(lvl, score, mode="ramp")           # score = max(s1, s2)
out = rainfall_hazard(p6, r24, a72, curves, rule="a", mode="step")   # lam6, lam24, lam72, e1, e2, level, hp
```

## 10. Pruebas unitarias (`tests/test_rainfall_rp.py`)

1. Conversión λ ↔ T: λ(T = 2) = ln 2, λ(T = 10) = −ln 0.9 (1e-12); ida y vuelta exacta (1e-10) para λ ≤ 5 y 1e-4
   hasta 30 (ver nota de la sección 3).
2. GPD → exponencial: ξ = 1e-8 (rama exponencial, 1e-6) y ξ = 2e-6 (rama general, 1e-4).
3. λ monótona no creciente en x, incluido el empalme en u.
4. Continuidad en u exacta; ajuste en u sobre datos sintéticos GPD (P95 < 0.15).
5. Clases: valores justo por encima y por debajo de cada corte; lluvia < 1 mm → clase 0.
6. Matriz: las 25 combinaciones para la opción a; la regla para b.
7. H_P en [0, 1], monótona en L y en las dos lluvias (a/b × escalones/rampa); rampa continua dentro de cada nivel.
8. Regresión: ITCHI = 1 − (1 − H_P)(1 − H_W) con error < 1e-6 (requiere xarray).
9. Sintético de extremo a extremo: cobertura del intervalo bootstrap del 90 % sobre los cortes verdaderos entre 0.75
   y 0.98 en 150 celdas.

Además: σ por máxima verosimilitud con ξ fijo frente a SciPy, sesgo de ξ por ML frente a L-momentos, conteo en
niveles fijos frente al conteo directo, y `periodos_retorno.compute` con `level_rate` y `season_peaks` frente a la
fuerza bruta.

## 11. Validación (fijada antes de correr)

- 7 casos recalculados con v1.0 contra v0.3.0: número de municipios por clase SIAT y mapas de diferencia.
- Prueba ordinal con declaratorias (opciones a/b × escalones/rampa): asociación ordinal entre clase municipal máxima
  y declaratoria (ninguna / emergencia / desastre). La métrica concreta se fija en el plan del viernes 4, antes de
  ver resultados.
- Diagnóstico: fracción de municipios en nivel ≥ 3 por temporada en la climatología 2000–2024; un índice que pone a
  la mitad del país en nivel ≥ 3 cada temporada no discrimina.

## Orden de ejecución

```bat
conda activate itchi
cd scripts
python periodos_retorno.py                  :: ~30 min + conteo en niveles y picos por temporada
python curvas_lluvia.py                     :: ξ común, σ, diagnósticos de 3.1 y 4
python curvas_lluvia.py --bootstrap 1000 --prueba-xi   :: sección 5 y 8 (minutos por duración)
```

## Referencias

- Langbein, W. B. (1949). Annual floods and the partial-duration flood series. Transactions, American Geophysical
  Union, 30(6), 879–881. https://doi.org/10.1029/TR030i006p00879 — relación entre intervalos de recurrencia de la serie
  de picos y periodos de retorno de máximos anuales, usada en la sección 3.
- Hosking, J. R. M. y Wallis, J. R. (1997). Regional Frequency Analysis: An Approach Based on L-Moments. Cambridge
  University Press. https://doi.org/10.1017/CBO9780511529443 — L-momentos regionales (promedio ponderado del L-CV),
  usados para el ξ común de la sección 5.
