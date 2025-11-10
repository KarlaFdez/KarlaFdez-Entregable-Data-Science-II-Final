# KarlaFdez-Entregable-Data-Science-II-Final

Qué incluye y cómo correrlo:

**Carga robusta**
  Intenta: https://data.wa.gov/resource/f6w7-q2d2.csv?$limit=500000
  Si falla, en Colab te pedirá subir Electric_Vehicle_Population_Data.csv.
  Estandariza: NaN/inf → 0 y limpia encabezados.
  
**EDA** (histogramas de columnas numéricas y Top 10 Makes si existe).

**Feature Engineering**
  vehicle_age, is_tesla, caf_eligible, coerción numérica segura.
  
**Prep**
  ColumnTransformer con StandardScaler(with_mean=False) + OneHotEncoder(handle_unknown="ignore").
  Targets: BEV vs PHEV (fallback TESLA/no-TESLA) y Electric Range.
  
**Modelos + CV + Optimización**
  Clasificación: RandomForestClassifier y HistGradientBoostingClassifier, StratifiedKFold(5), HalvingGridSearchCV, selección por Recall.
  Regresión: RandomForestRegressor y HistGradientBoostingRegressor, KFold(5), HalvingGridSearchCV, selección por RMSE.
  
**Exportación de KPIs**
  Genera ev_models_metrics.csv con Accuracy, Precision, Recall, F1, MAE, RMSE y R².
