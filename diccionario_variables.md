# Diccionario de variables — Dataset SaaS Trial Conversion

## Contexto

Empresa SaaS B2B que ofrece una herramienta de gestión de proyectos. Quiere predecir, a partir del comportamiento de cada visitante en su sitio web, la probabilidad de que se suscriba al **free trial de 14 días**.

El objetivo es priorizar el gasto en remarketing y campañas de retención: identificar a los visitantes con mayor propensión a convertir para invertir en ellos, y entender qué características distinguen a quienes se suscriben de quienes no.

El dataset tiene **10.000 registros** (un registro por visitante único) y **16 columnas**: un identificador, 14 features predictivas y la variable objetivo `convertido`.

## Variables

### Identificador

| Columna | Tipo | Descripción |
|---|---|---|
| `visitor_id` | string | Identificador único del visitante. No usar como feature. |

### Demográficas y firmográficas

| Columna | Tipo | Descripción | Valores |
|---|---|---|---|
| `edad` | numérica | Edad declarada del visitante. Tiene ~7% de valores faltantes. | 18 a 70 |
| `pais` | categórica | País del visitante. | AR, MX, BR, CO, CL, ES, DE, FR, IT, PT |
| `industria` | categórica | Industria de la empresa donde trabaja el visitante. ~9% faltantes. | tech, finance, retail, healthcare, education, manufacturing, otros |
| `tamano_empresa` | ordinal | Cantidad de empleados de la empresa. ~10% faltantes. | 1-10, 11-50, 51-200, 201-1000, 1000+ |

### Adquisición y comportamiento en el sitio

| Columna | Tipo | Descripción | Valores |
|---|---|---|---|
| `canal_adquisicion` | categórica | Canal por el que llegó al sitio en la sesión analizada. | organic, paid_search, social, email, referral, direct |
| `dispositivo` | categórica | Dispositivo desde el que visitó. | desktop, mobile, tablet |
| `tiempo_en_sitio_seg` | numérica | Tiempo total que estuvo en el sitio, en segundos. | 5 a 3600 |
| `paginas_vistas` | numérica | Cantidad de páginas distintas que visitó. | 1 a 100 |
| `dias_desde_primera_visita` | numérica | Días transcurridos desde su primera visita al sitio (basado en cookie). ~5% faltantes. | 0 a ~40 |
| `descargas_recursos` | numérica | Cantidad de recursos descargados (ebooks, whitepapers). | 0 a ~5 |

### Indicadores de intención

| Columna | Tipo | Descripción | Valores |
|---|---|---|---|
| `email_corporativo` | binaria | 1 si registró un email corporativo (no gmail, hotmail, yahoo). | 0, 1 |
| `visito_pricing` | binaria | 1 si llegó a la página de pricing al menos una vez. | 0, 1 |
| `vio_demo_video` | binaria | 1 si reprodujo el video demo del producto. | 0, 1 |
| `suscripto_blog` | binaria | 1 si está suscripto al blog de la empresa. | 0, 1 |

### Variable objetivo

| Columna | Tipo | Descripción |
|---|---|---|
| `convertido` | binaria | **Target.** 1 si se suscribió al free trial en los 7 días posteriores a la visita analizada, 0 si no. |

## Estadísticas clave

- **Tasa de conversión global**: ~8% (clase positiva)
- **Desbalanceo**: moderado, no requiere oversampling pero sí prestar atención a métricas más allá de la accuracy (AUC, precision, recall, F1)

### Tasa de conversión por canal de adquisición

| Canal | Tasa |
|---|---|
| referral | 19% |
| email | 15% |
| organic | 7% |
| direct | 6% |
| paid_search | 5% |
| social | 4% |

### Tasa de conversión según indicadores de intención

| Variable | Tasa con valor 1 | Tasa con valor 0 |
|---|---|---|
| `visito_pricing` | 15% | 4% |
| `email_corporativo` | 11% | 4% |

## Notas para el trabajo

1. **Valores faltantes**: hay missings reales en `edad`, `industria`, `tamano_empresa` y `dias_desde_primera_visita`. Hay que decidir cómo tratarlos: imputar (mediana / moda / un valor especial), descartar filas, o usar un modelo que los maneje (HistGradientBoosting acepta NaN nativamente).

2. **Variables categóricas**: hay 5 categóricas que requieren encoding para regresión logística y para Naive Bayes Gaussiano (one-hot, target encoding, etc.). Los modelos basados en árboles también necesitan encoding numérico en sklearn.

3. **Variables binarias**: las cuatro están como 0/1 y se pueden usar directamente.

4. **No usar `visitor_id`** como feature.

5. **División train/test**: se recomienda 75/25 estratificado por `convertido` para mantener la proporción de clases en ambos sets.

6. **Métricas sugeridas**: AUC-ROC principal, complementada con precision-recall (más informativa con clases desbalanceadas) y matriz de confusión a un umbral de decisión razonable.
