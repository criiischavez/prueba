# IMPORTAR BIBLIOTECAS
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
##hERRAMIENTAS QUE VOY A NECESITAR
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score, confusion_matrix
)
from matplotlib.lines import Line2D

# ---------- Config STREAMLIT----------
st.set_page_config(page_title="Predicción TIC", layout="centered")
st.title("Predicción de tiempo de resolución (Regresión lineal)")

# ==== SIDEBAR PARA DEBIFINIR EL RANGO DE LOS OUTLIERS ====
umbral = st.sidebar.slider("Umbral de outliers (horas) – mantener ≤", 8, 120, 40, step=2)

# ==== Carga y preparación de datos ====
df = pd.read_excel("SOLMTTFILOP.xlsx", sheet_name="Sheet1").copy()

### limpieza de datos
df = df[df["Tiempo_Resolución_hrs"] <= umbral].reset_index(drop=True)
features = ["Categoría", "Subcategoría", "Prioridad", "SLA_hrs"]
target = "Tiempo_Resolución_hrs"
df = df.dropna(subset=features + [target])
## Variables
X = df[features].copy()
y = df[target].copy()
categorias = X["Categoría"].astype(str)

# Split (con fallback si alguna categoría es escasa)
try:
    X_train_raw, X_test_raw, y_train, y_test, cat_train, cat_test = train_test_split(
        X, y, categorias, test_size=0.2, random_state=42, stratify=categorias
    )
except ValueError:
    X_train_raw, X_test_raw, y_train, y_test, cat_train, cat_test = train_test_split(
        X, y, categorias, test_size=0.2, random_state=42, stratify=None
    )

# ==== Pipeline + Modelo ====
cat_features = ["Categoría", "Subcategoría", "Prioridad"]
num_features = ["SLA_hrs"]
##One Hot Encoder para variables categoricas y standard scaler para numericas
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ("num", StandardScaler(), num_features),
    ]
)

##Entrenamiento de modelo en regresion linea con las preprocesamiento realizado"""
model = Pipeline(steps=[("prep", preprocessor), ("reg", LinearRegression())])
##Entrenamiento del modelo 

model.fit(X_train_raw, y_train)

# ==== Predicción ====
y_pred = model.predict(X_test_raw)

# ==== Gráfica: Predicho vs Real
# Color = Categoría, Forma = Cumplimiento SLA (círculo cumple / cuadrado no cumple)
fig, ax = plt.subplots(figsize=(8, 6))
unique_cats = sorted(pd.unique(cat_test))
cmap = plt.cm.get_cmap("Set1", max(len(unique_cats), 1))

# Cumplimiento real respecto al SLA del TEST
sla_test = X_test_raw["SLA_hrs"].values
cumple = (y_test.values <= sla_test)  # True si cumple SLA, False si no

for i, cat in enumerate(unique_cats):
    cat_mask = (cat_test == cat)
    # dentro de la categoría, separar cumple vs no cumple
    ok_mask  = cat_mask & cumple
    bad_mask = cat_mask & (~cumple)

    # Cumple → círculo 'o'
    ax.scatter(y_test[ok_mask],  y_pred[ok_mask],
               label=str(cat), alpha=0.9, s=60, color=cmap(i), marker='o', edgecolors='none')
    # No cumple → cuadrado 's' (mismo color de categoría)
    ax.scatter(y_test[bad_mask], y_pred[bad_mask],
               alpha=0.9, s=60, color=cmap(i), marker='s', edgecolors='none')

# Línea ideal y=x
if len(y_test) > 0:
    min_val = float(min(y_test.min(), y_pred.min()))
    max_val = float(max(y_test.max(), y_pred.max()))
    ax.plot([min_val, max_val], [min_val, max_val], "k--", lw=1.8, label="Ideal (y = x)")

ax.set_xlabel("Tiempo real de resolución (h)")
ax.set_ylabel("Tiempo predicho (h)")
ax.set_title(f"Predicción vs Real • Outliers ≤ {umbral} h")

# Leyenda de categorías (colores)
if len(unique_cats) > 0:
    leg1 = ax.legend(title="Categoría (color)", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.add_artist(leg1)

# Leyenda de formas (cumplimiento)
shape_handles = [
    Line2D([0], [0], marker='o', color='w', label='Cumple SLA (círculo)',
           markerfacecolor='gray', markersize=8),
    Line2D([0], [0], marker='s', color='w', label='No cumple SLA (cuadrado)',
           markerfacecolor='gray', markersize=8),
]
ax.legend(handles=shape_handles, title="Forma", bbox_to_anchor=(1.02, 0.78), loc="upper left")

st.pyplot(fig)

# ==== Métricas bajo la gráfica (MAE, MSE, R²) ====
if len(y_test) > 0:
    mae = mean_absolute_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)
else:
    mae = r2 = np.nan

st.subheader("Métricas del modelo")
mcol1, mcol2, mcol3 = st.columns(3)
mcol1.metric("MAE (h)", f"{mae:.2f}" if pd.notna(mae) else "—")
mcol3.metric("R²", f"{r2:.2f}" if pd.notna(r2) else "—")

# ==== Accountability / Confiabilidad del modelo ====
st.subheader("Accountability / Confiabilidad del modelo")

# 1) Validación cruzada (5-fold) sobre TODO el dataset limpio (X, y)
if len(df) >= 10:
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_neg_mse = cross_val_score(model, X, y, scoring="neg_mean_squared_error", cv=kf)
    cv_rmse = np.sqrt(-cv_neg_mse)
    cv_r2   = cross_val_score(model, X, y, scoring="r2", cv=kf)

    cvr1, cvr2 = st.columns(2)
    cvr1.metric("CV RMSE (5-fold)", f"{cv_rmse.mean():.2f} ± {cv_rmse.std():.2f} h")
    cvr2.metric("CV R² (5-fold)", f"{cv_r2.mean():.2f} ± {cv_r2.std():.2f}")
else:
    st.write("Validación cruzada: — (muy pocos datos)")

# 2) Intervalos conformales 95% (Conformal Split) y cobertura en TEST
if len(X_train_raw) > 10 and len(y_test) > 0:
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_train_raw, y_train, test_size=0.2, random_state=42)
    model_cal = Pipeline(steps=[("prep", preprocessor), ("reg", LinearRegression())])
    model_cal.fit(X_fit, y_fit)
    y_cal_pred = model_cal.predict(X_cal)
    abs_res = np.abs(y_cal - y_cal_pred)
    q = np.quantile(abs_res, 0.95)  # cuantil 95% de |residual|

    lower = y_pred - q
    upper = y_pred + q
    coverage = np.mean((y_test.values >= lower) & (y_test.values <= upper))
    st.write(f"**Cobertura de intervalos 95% (conformal):** {coverage:.2%}")
else:
    st.write("Cobertura de intervalos 95% (conformal): —")

st.divider()

# ====================== Formulario con monotonía por Prioridad ======================
st.subheader("Ingresar nuevo ticket y predecir (monotonía por Prioridad)")

# Mapas: Categoría y SLA por Subcategoría (constantes por histórico)
sla_map = df.groupby("Subcategoría")["SLA_hrs"].median().to_dict()
cat_map = df.groupby("Subcategoría")["Categoría"].agg(lambda s: s.mode().iat[0] if not s.mode().empty else np.nan).to_dict()
subcats_opts = sorted(df["Subcategoría"].dropna().astype(str).unique().tolist())
prio_order = ["Alta", "Media", "Baja"]  # Alta < Media < Baja

with st.form("form_prediccion"):
    subcat_in = st.selectbox("Subcategoría", subcats_opts)
    cat_in = cat_map.get(subcat_in, "—")
    sla_in = sla_map.get(subcat_in, np.nan)

    info1, info2 = st.columns(2)
    info1.metric("Categoría", str(cat_in))
    info2.metric("SLA fijo (h)", f"{sla_in:.0f}" if pd.notna(sla_in) else "—")

    prio_in = st.selectbox("Prioridad", prio_order, index=1)  # Media por defecto
    submitted = st.form_submit_button("Predecir")

def predict_with_monotonic_priority(model, base_row, prio_order, min_delta_hours=0.25, rel_delta=0.05):
    """
    Garantiza Alta < Media < Baja con separación mínima (para evitar empates).
    """
    rows = []
    for p in prio_order:
        r = base_row.copy()
        r["Prioridad"] = p
        rows.append(r)
    batch = pd.DataFrame(rows)
    raw = model.predict(batch).astype(float)  # [Alta, Media, Baja]

    # Monotonía no-decreciente
    adj = raw.copy()
    for i in range(1, len(adj)):
        adj[i] = max(adj[i], adj[i-1])

    # Monotonía estricta con delta
    for i in range(1, len(adj)):
        delta = max(min_delta_hours, rel_delta * max(1.0, adj[i-1]))
        if adj[i] <= adj[i-1] or (adj[i] - adj[i-1]) < delta:
            adj[i] = adj[i-1] + delta

    return dict(zip(prio_order, adj))

if submitted:
    base = {
        "Categoría":   cat_in if pd.notna(cat_in) else "Soporte Técnico",
        "Subcategoría": subcat_in,
        "Prioridad":   prio_in,  # se reemplaza internamente por las 3
        "SLA_hrs":     sla_in if pd.notna(sla_in) else 8.0
    }
    adj_map = predict_with_monotonic_priority(model, base, prio_order,
                                              min_delta_hours=0.25,  # 15 min
                                              rel_delta=0.05)        # +5% entre niveles
    pred = adj_map[prio_in]

    st.success(f"Tiempo estimado de resolución: **{pred:.2f} horas**")
    with st.expander("Ver consistencia por Prioridad (misma Subcategoría y SLA)"):
        st.write({k: f"{v:.2f} h" for k, v in adj_map.items()})
