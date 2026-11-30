# Predicción de combates
**Trabajo Final (Hito 4) – Mejora del modelo y solución final** · 1ACC0057 Machine Learning · Grupo 03 (NRC 4773)

Proyecto de Machine Learning que predice **qué equipo de 6 Pokémon ganaría un combate** y con qué probabilidad, siguiendo la metodología CRISP-DM (fases 1 a 5). La entrega final incluye el notebook con todo el trabajo y un **simulador web de duelos** que usa los modelos entrenados.

## Alineación con los ODS
- **ODS 4 – Educación de calidad:** caso didáctico reproducible de ML con datos abiertos.
- **ODS 9 – Industria, innovación e infraestructura:** metodología transferible para predecir resultados entre equipos a partir de atributos agregados.

## Problema de ML
- **Target:** `winner` → 0 si gana el primer equipo, 1 si gana el segundo.
- **Variables (27 en el modelo final):** diferencias *first − second* de HP, Attack, Defense, Sp. Atk, Sp. Def, Speed y n.º de legendarios, ventaja de velocidad, ventaja de tipos, variables de movimientos (los 4 más usados de cada Pokémon), roles, estilo del equipo y **3 variables de duelo** calculadas con los 36 cruces posibles entre los Pokémon de ambos equipos:
  - `diff_cruces_veloz`: proporción de cruces en que un Pokémon del equipo A es más rápido que el del equipo B.
  - `diff_duelos`: proporción de duelos 1 contra 1 ganados con un simulador sencillo (prioridad, velocidad, daño esperado con STAB y efectividad de tipos).
  - `diff_ko_ratio`: razón de turnos necesarios para derrotar al rival frente a los que necesita el rival.

## Datos
| Fuente | Contenido |
|---|---|
| [Kaggle: pokemon-dataset-with-team-combat](https://www.kaggle.com/datasets/tuannguyenvananh/pokemon-dataset-with-team-combat) (con `kagglehub`) | `pokemon.csv` (800 Pokémon), `combats.csv` (50 000 duelos 1v1), `pokemon_id_each_team.csv` (100 equipos de 6) y `team_combat.csv` (10 000 combates de equipos) |
| [PokeAPI](https://pokeapi.co) | Efectividad de tipos y movimientos de cada Pokémon (700 movimientos únicos) |
| [Pokémon Showdown](https://github.com/smogon/pokemon-showdown) (sets de combate de generación 6) | Los  movimientos más usados por especie (467 de 800 Pokémon, 58.4 %) |

## Evolución del trabajo
| Hito | Aporte principal |
|---|---|
| Hito 1–2 | Comprensión del negocio y de los datos, partición agrupada 70/15/15 y modelo base (Regresión Logística, 9 variables). |
| Hito 3 | Integración con PokeAPI (tipos y movimientos), roles y estilos de equipo con KMeans, modelos de ensamble y `GridSearchCV` con `GroupKFold`. |
| **Hito 4** | Movimientos más usados (Showdown), **variables de duelo**, CatBoost, intervalos de confianza, calibración, análisis de errores, combinación de modelos y simulador web. |

## Resultados (conjunto de prueba, 1 486 combates)
| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline Hito 2 (Reg. Logística, 9 variables) | 0.8513 | 0.9067 | 0.8440 | 0.8742 | 0.9314 |
| CatBoost, 24 variables (sin variables de duelo) | 0.8715 | 0.8981 | 0.8912 | 0.8946 | 0.9465 |
| **CatBoost, 27 variables (modelo final)** | **0.9253** | **0.9464** | **0.9308** | **0.9385** | **0.9789** |

- El modelo final mejora **+7.4 puntos de accuracy** y **+0.0475 de ROC-AUC** frente al baseline del Hito 2.
- Intervalos de confianza del 95 % (*bootstrap*, 1 000 remuestreos): accuracy **[91.3 %, 93.9 %]** y ROC-AUC **[0.9723, 0.9846]**.
- **Calibración:** el *Brier score* mejora de 0.1052 (baseline) a **0.0532**, por lo que las probabilidades que muestra el simulador son confiables.
- Los cuatro modelos con 27 variables (Reg. Logística, Random Forest, Gradient Boosting y CatBoost) obtienen entre 91.6 % y 92.9 % de accuracy y entre 0.9748 y 0.9789 de ROC-AUC.

## Hallazgos principales
- **Las variables de duelo son el mayor aporte del Hito 4.** Comparar Pokémon contra Pokémon (en vez de sumar velocidades del equipo) subió el ROC-AUC de CatBoost de 0.9465 a **0.9789** y la accuracy de 87.15 % a **92.53 %**.
- **Combates parejos** (diferencia de velocidad ≤ 50, el 46 % del test): la accuracy pasó de 77.9 % a **87.8 %**. Con diferencia de velocidad de 0 a 25 el modelo acierta 87.7 %, frente a 60.7 % de la regla "gana el más rápido"; con diferencia de 26 a 50 acierta 87.9 %, frente a 74.2 %.
- **Equipos nunca vistos** (20 equipos apartados, 10 repeticiones, comparación emparejada): la accuracy sube de 82.2 % a **89.3 %** con las variables de duelo, y los cuatro modelos mejoran en las 10 de 10 repeticiones. La diferencia con los equipos ya conocidos (92.5 %) es de solo unos 3 puntos, lo que muestra que el modelo generaliza y no memoriza equipos.
- **Importancia por permutación:** `diff_cruces_veloz` (0.3895) es la variable más influyente, seguida de `diff_mv_n_priority`, `diff_rol_1`, `diff_ko_ratio` y `diff_n_legendary`. La velocidad sigue siendo clave, ahora representada por la comparación Pokémon contra Pokémon.
- **Recomendaciones del profesor:**
  - *Movimientos más usados:* incorporados desde los sets de Pokémon Showdown (generación 6).
  - *Combinación de modelos:* se probó el promedio de probabilidades y el *stacking*. El promedio de CatBoost + Gradient Boosting (27 variables) llega a 93.20 % de accuracy y 0.9793 de ROC-AUC en test y está disponible en el simulador como **Modelo mejorado**.
  - *Más datos (+30 % a 40 %):* se construyó un simulador de combate y se validó contra los combates reales (61.2 %, 64.8 % y 66.0 % de concordancia según la variante). Con ese resultado se decidió, por rigor metodológico, no usar etiquetas simuladas y mantener el entrenamiento solo con datos reales.

## Simulador de duelos (HTML)
`simulador_duelos_pokemon_grupo03.html`: se abre con doble clic en cualquier navegador. Los modelos entrenados (árboles de CatBoost y Gradient Boosting, coeficientes de la regresión, catálogo de Pokémon, tabla de tipos y los 4 ataques de cada Pokémon) van incluidos dentro de la página.

Permite:
- Armar dos equipos de 6 Pokémon (o generar equipos aleatorios) y ver la **probabilidad de victoria**.
- Elegir el modelo: **Automático** (el mejor individual según la AUC en validación, CatBoost de 27 variables), **modelos ya entrenados** (CatBoost 27 y 24 variables, Gradient Boosting, Regresión Logística base) o **Modelo mejorado** (combinación CatBoost + Gradient Boosting).
- **Comparar todos los modelos** con el mismo duelo.
- Ver la comparación de estadísticas, la ventaja de tipos y las variables de duelo (cruces en que A es más rápido, duelos 1v1 ganados, razón de KO, prioridad y velocidad total).
- Ver la **Arena** con el combate.

La predicción se calcula en ambos órdenes, (A,B) y (B,A), y se promedia, para quitar el sesgo de posición del dataset.

El notebook incluye el **motor de predicción en Python** (clase `Motor`, sección H4-16) con una **autocomprobación** que verifica que las variables y probabilidades coinciden exactamente con las de los modelos entrenados, y una celda (H4-17) que actualiza los modelos dentro de la página cada vez que se vuelve a entrenar.

## Cómo ejecutarlo
1. Instalar las dependencias (la primera celda del notebook instala `kagglehub` y `catboost`):
   ```
   pip install pandas numpy scikit-learn imbalanced-learn catboost matplotlib seaborn scipy statsmodels requests tqdm joblib kagglehub
   ```
2. Abrir `nb_1ACC0057_4773_GRUPO_03.ipynb` y ejecutarlo completo, en orden (requiere conexión a internet para descargar los datos de Kaggle, PokeAPI y Showdown).
3. Abrir `simulador_duelos_pokemon_grupo03.html` con doble clic. Debe estar en la misma carpeta que el notebook para que la celda H4-17 pueda actualizarlo.

## Estructura de carpetas
```
simulador_duelos_pokemon_grupo03/
├── nb_1ACC0057_4773_GRUPO_03.ipynb            # notebook completo (Hitos 1 a 4, motor de predicción y actualización del simulador)
├── simulador_duelos_pokemon_grupo03.html      # simulador web (un solo archivo)
├── artefactos/                                # lo genera el notebook
│   ├── catalogo.csv                           # catálogo de los 800 Pokémon
│   ├── tabla_tipos.csv                        # efectividad entre los 18 tipos
│   ├── top4_poder.json                        # ataques por Pokémon (para las variables de duelo)
│   ├── estilos.joblib                         # KMeans y escalador de estilos de equipo
│   ├── modelo_lr.joblib                       # Regresión Logística base (9 variables)
│   ├── modelo_gb.joblib / modelo_cb.joblib    # Gradient Boosting y CatBoost (24 variables)
│   ├── modelo_cb_duelo.joblib                 # CatBoost final (27 variables)
│   ├── modelo_gb_duelo_arboles.json           # Gradient Boosting (27 variables) en JSON
│   └── meta.json                              # métricas de cada modelo
├── modelo_df_enriquecido.csv                  # tabla de modelado del Hito 3
├── modelo_df_enriquecido_hito4.csv            # tabla de modelado final (con variables de duelo)
├── features_movimientos_por_pokemon.csv       # movimientos por Pokémon (Hito 3)
├── features_movimientos_por_pokemon_hito4.csv # movimientos más usados por Pokémon (Hito 4)
├── movimientos_pokeapi.csv                    # movimientos obtenidos de PokeAPI
├── dashboard_data.json                        # datos de apoyo del Hito 3
└── dashboard_data_hito4.json                  # datos de apoyo del Hito 4
```

## Alcance y uso responsable
- El modelo se entrenó con 100 equipos y 800 Pokémon; está pensado para este formato de combate.
- Los movimientos se representan con los 4 más usados según Pokémon Showdown (disponibles para 467 de las 800 especies); en el resto se usa la mediana.
- Los datos son públicos y no contienen información personal. El modelo es una herramienta de **apoyo a la decisión**, no una decisión automática, por eso siempre se muestra la probabilidad y no solo el ganador.

## Autores
Cesar Avalos · Peter Pacherres