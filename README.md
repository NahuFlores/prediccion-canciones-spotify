# Predicción de preferencias musicales con Machine Learning

Proyecto de clasificación supervisada donde predigo si una canción le gusta o no a un usuario a partir de sus características de audio (bailabilidad, energía, volumen, instrumentalidad, etc.). Recorrí el proceso completo de un problema de Machine Learning, desde el análisis de cada variable hasta la evaluación del modelo final sobre datos de prueba.

## Dataset

El archivo `Canciones_Spotify.csv` tiene 2017 canciones y 16 columnas.

- **13 características de audio** como `acousticness`, `danceability`, `duration_ms`, `energy`, `instrumentalness`, `key`, `liveness`, `loudness`, `mode`, `speechiness`, `tempo`, `time_signature` y `valence`.
- **`target`**, que vale 1 si la canción le gustó al usuario y 0 si no.
- **`song_title` y `artist`**, que descarté por ser identificadores de texto y no características musicales.

No hay valores nulos y las clases están casi balanceadas (50,6% le gustó y 49,4% no).

## Qué hice

### 1. Análisis de variables de entrada

- Calculé la **curva ROC y el AUC de cada característica**. Cuando una variable tenía relación inversa con el target (`loudness`, `acousticness`, `mode` y `energy`), invertí su signo para que la curva tuviera sentido.
- Obtuve **VP, VN, FP, FN, sensibilidad, especificidad y balanced accuracy** de cada variable, usando el criterio de Youden para elegir el umbral.
- Apliqué un **test t de Student** para ver si las medias de las canciones que gustaron y las que no eran distintas. Resultaron significativas 8 de las 13 variables.
- Armé una tabla resumen con balanced accuracy, AUC y p-value, y grafiqué **boxplots e histogramas** para ver cómo separa cada variable a las dos clases.
- Analicé la **correlación entre variables** para detectar información repetida, por ejemplo entre `energy` y `loudness` (0,76).

### 2. Separación en entrenamiento y prueba

- División 80% / 20% con `train_test_split`, estratificada y con `random_state` fijo (1613 canciones para entrenar y 404 para probar).
- Verifiqué que el balance de clases se conservara y comparé las medias de cada variable entre ambos conjuntos con un test t.

### 3. Entrenamiento de modelos

- Elegí tres modelos de enfoques distintos (**Regresión Logística, KNN y Random Forest**) y expliqué cómo funciona cada uno.
- Trabajé con **Random Forest**. Primero varié la cantidad de árboles con validación cruzada estratificada de 5 folds y grafiqué el accuracy. Después usé **GridSearchCV** sobre `n_estimators`, `max_depth`, `min_samples_split` y `min_samples_leaf` (108 combinaciones).
- Calculé las métricas de validación con `cross_val_predict` y armé la matriz de confusión y la curva ROC.

### 4. Evaluación en el set de prueba

Evalué el mejor modelo con canciones que nunca vio durante el entrenamiento ni la selección de hiperparámetros.

### 5. Selección de características

Apliqué `SelectKBest` con el test F de ANOVA dentro de un `Pipeline`, para que la selección se repita en cada fold usando solo los datos de entrenamiento y no contamine la validación.

## Resultados

El mejor modelo es un Random Forest con 100 árboles, sin límite de profundidad, `min_samples_split = 2` y `min_samples_leaf = 1`.

| Métrica | Validación cruzada | Test |
|---|---|---|
| Accuracy | 0,788 | 0,748 |
| Balanced accuracy | 0,788 | 0,748 |
| Sensibilidad | 0,773 | 0,735 |
| Especificidad | 0,803 | 0,760 |
| AUC | 0,861 | 0,827 |

### Conclusiones

- **Ninguna característica sirve por sí sola.** La mejor, `instrumentalness`, tiene un AUC de 0,655, mientras que el modelo que las combina llega a 0,827 en test. El gusto musical depende de varios atributos a la vez.
- **Las canciones que le gustaron** tienden a ser más bailables, más instrumentales, más largas, con más habla y menos acústicas.
- **El AUC no es un buen criterio para elegir variables antes de entrenar**, porque se calcula con todo el dataset e incluiría al conjunto de prueba en la decisión.
- **El modelo sobreajusta.** El accuracy de entrenamiento es de 0,999 contra 0,788 en validación, y la caída a 0,748 en test es esperable. Las mejores configuraciones de la grilla rinden prácticamente igual, así que el límite parece estar en la información de las variables y no en los hiperparámetros.
- **Seleccionar características no mejoró el rendimiento.** Con las 13 variables el accuracy de validación es de 0,788, y con 8 baja apenas a 0,772, una diferencia menor al desvío entre folds. Las 5 variables descartadas (`tempo`, `key`, `liveness`, `time_signature` y `energy`) son las que no resultaron significativas en el test t.

## Tecnologías

- Python
- Pandas y NumPy
- Matplotlib y Seaborn
- SciPy
- scikit-learn
- Jupyter Notebook

## Cómo ejecutarlo

1. Cloná el repositorio.
2. Instalá las dependencias con `pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter`.
3. Dejá el archivo `Canciones_Spotify.csv` en la misma carpeta que el notebook.
4. Abrí `prediccion_canciones_spotify.ipynb` y ejecutá las celdas en orden.

## Estructura del proyecto

```
.
├── prediccion_canciones_spotify.ipynb
├── Canciones_Spotify.csv
└── README.md
```
