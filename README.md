# Predicción de Conversión a Free Trial — SaaS B2B

Trabajo práctico de la materia **Analítica de Datos** (Universidad de San Andrés).

## Descripción del problema

Una empresa SaaS B2B de gestión de proyectos quiere predecir la probabilidad de que un visitante del sitio web se suscriba al **free trial de 14 días**, para priorizar el gasto en remarketing. El dataset contiene 10.000 visitantes únicos con variables de comportamiento, demográficas y firmográficas.

**Variable objetivo:** `convertido` (1 = se suscribió al trial, 0 = no).  
**Tasa de conversión global:** 8% — clase desbalanceada.

## Estructura del repositorio

```
├── prediccion_conversion_saas.ipynb   # Notebook principal
├── saas_trial_conversion.csv          # Dataset (10.000 registros, 16 variables)
└── diccionario_variables.md           # Descripción de cada variable
```

## Metodología

1. **EDA** — distribución del target, relación de features con la conversión y análisis de valores faltantes.
2. **Preprocesamiento** — transformación log1p de variables asimétricas, codificación ordinal y one-hot, imputación con mediana del train, estandarización sin data leakage.
3. **Modelado** — comparación de 5 algoritmos mediante validación cruzada estratificada (5-fold), seguida de búsqueda de hiperparámetros (GridSearch / RandomSearch).
4. **Evaluación** — AUC-ROC, Precision-Recall AUC, precisión, recall y F1 sobre el test set. Ajuste de umbral de decisión sobre probabilidades out-of-fold.
5. **Interpretación** — permutation importance para identificar las variables más relevantes del modelo ganador.

## Resultados

| Modelo (tuneado)      | AUC-ROC | PR-AUC |
|-----------------------|---------|--------|
| **Gradient Boosting** | **0.881** | **0.517** |
| Random Forest         | 0.870   | 0.498  |
| Regresión Logística   | 0.862   | 0.456  |
| KNN                   | 0.812   | 0.385  |
| Naive Bayes           | 0.799   | 0.340  |

El **Gradient Boosting** (`HistGradientBoostingClassifier`) resultó el modelo ganador. Con el umbral ajustado en train (~0.30), alcanza en test una precisión de ~0.54 y recall de ~0.44, partiendo de una base de conversión del 8%.

## Variables más importantes

Las señales con mayor impacto en el modelo son:

- **`visito_pricing`** — mayor predictor individual (~0.10 de caída de AUC al permutar)
- **`vio_demo_video`** y **`email_corporativo`** — fuertes señales de intención
- **`tiempo_en_sitio_log`** — engagement general en el sitio
- Canal **referral** y **email** — mayor calidad que organic/paid/social
- **Industria tech** y empresas medianas/grandes — mayor propensión a convertir

## Conclusión de negocio

Conviene concentrar el esfuerzo de remarketing en visitantes que visitaron la página de precios, vieron el demo, usaron email corporativo y pasaron más tiempo en el sitio — especialmente si pertenecen a empresas medianas/grandes del sector tech. Los canales referral y email tienen las tasas de conversión más altas y merecen mayor inversión. Se recomienda contactar a los visitantes con score ≥ 0.30: aproximadamente 1 de cada 2 termina convirtiendo, frente al 8% del promedio general.

## Stack

`Python` · `pandas` · `scikit-learn` · `matplotlib` · `numpy`
