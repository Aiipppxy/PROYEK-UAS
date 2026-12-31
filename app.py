import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from data import ke_km, muat_data, normalisasi

st.set_page_config(page_title="Zona Last Mile Pontianak", layout="wide")
st.title("Penentuan Zona Pengantaran Last Mile di Kota Pontianak")
st.caption("Berdasarkan titik jaringan jalan, bukan data transaksi pengiriman. Semua jarak adalah garis lurus.")

df = muat_data()
info = dict(df.attrs)
X = ke_km(df)
Z, skala = normalisasi(X)

def skor(label):
    m = label >= 0  # noise DBSCAN (-1) tidak ikut dinilai
    n = len(set(label[m]))
    if n < 2:
        return n, np.nan, np.nan, int((~m).sum())
    return n, silhouette_score(Z[m], label[m]), davies_bouldin_score(Z[m], label[m]), int((~m).sum())

@st.cache_data
def evaluasi():
    km, db = [], []
    for k in range(2, 13):
        m = KMeans(k, n_init=10, random_state=42).fit(Z)
        _, s, d, _ = skor(m.labels_)
        km.append((k, m.inertia_, s, d))
    for eps in [0.15, 0.2, 0.3, 0.4, 0.5]:
        db.append((eps, *skor(DBSCAN(eps=eps / skala, min_samples=8).fit_predict(Z))))
    return (pd.DataFrame(km, columns=["k", "Inertia (Elbow)", "Silhouette", "Davies-Bouldin"]).set_index("k"),
            pd.DataFrame(db, columns=["eps_km", "zona", "Silhouette", "Davies-Bouldin", "noise"]).set_index("eps_km"))

model = st.sidebar.radio("Model", ["K-Means", "DBSCAN"])
if model == "K-Means":
    k = st.sidebar.slider("Jumlah zona", 2, 12, 7)
    label = (joblib.load("model_kmeans.joblib").labels_ if k == 7
             else KMeans(k, n_init=10, random_state=42).fit_predict(Z))
else:
    eps = st.sidebar.slider("eps (km)", 0.10, 0.60, 0.20, 0.05)
    mins = st.sidebar.slider("min_samples", 3, 20, 8)
    label = (joblib.load("model_dbscan.joblib").labels_ if (round(eps, 2), mins) == (0.2, 8)
             else DBSCAN(eps=eps / skala, min_samples=mins).fit_predict(Z))
semua = sorted(df.kecamatan.unique())
pilih = st.sidebar.multiselect("Kecamatan", semua, semua)

# Zona, hub (titik tengah), dan jarak tiap titik ke hub
df["zona"] = ["Noise" if i < 0 else f"Zona {i+1:02d}" for i in label]
df["x_km"], df["y_km"] = X[:, 0], X[:, 1]
pusat = df[df.zona != "Noise"].groupby("zona")[["x_km", "y_km", "lat", "lon"]].mean()
df["jarak_hub_km"] = np.hypot(df.x_km - df.zona.map(pusat.x_km), df.y_km - df.zona.map(pusat.y_km))
tampil = df[df.kecamatan.isin(pilih)]

tab_data, tab_zona, tab_eval = st.tabs(["Eksplorasi Data", "Peta Zona", "Evaluasi Model"])

with tab_data:
    st.subheader("Cleansing")
    for kolom, (nama, nilai) in zip(st.columns(3), info.items()):
        kolom.metric(nama.replace("_", " ").title(), nilai)
    st.write("Transformasi: lat/lon diubah ke km. Normalisasi: dikurangi rata-rata dan dibagi satu faktor skala. "
             "Data tidak dibagi latih/uji karena clustering tidak memakai label.")
    st.dataframe(tampil[["kecamatan", "tingkat_jalan", "jalan", "lat", "lon"]])
    for kolom, judul in [("kecamatan", "Jumlah titik per kecamatan"), ("tingkat_jalan", "Jumlah titik per tingkat jalan")]:
        st.subheader(judul)
        st.bar_chart(tampil[kolom].value_counts().sort_index())

with tab_zona:
    n, sil, dbi, noise = skor(label)
    for kolom, nama, nilai in zip(st.columns(4), ["Jumlah zona", "Silhouette", "Davies-Bouldin", "Titik noise"],
                                  [n, f"{sil:.3f}", f"{dbi:.3f}", noise]):
        kolom.metric(nama, nilai)
        fig = px.scatter_map(tampil, lat="lat", lon="lon", color="zona", height=600,
                         hover_data=["kecamatan", "jalan", "jarak_hub_km"],
                         category_orders={"zona": sorted(df.zona.unique())})
    fig.update_layout(map_center={"lat": -0.032, "lon": 109.33}, map_zoom=11)
    st.plotly_chart(fig)
with tab_eval:
    km, db = evaluasi()
    st.subheader("Grafik Elbow (K-Means)")
    st.line_chart(km[["Inertia (Elbow)"]])
    st.subheader("Silhouette dan Davies-Bouldin (K-Means)")
    st.line_chart(km[["Silhouette", "Davies-Bouldin"]])
    st.dataframe(km)
    st.subheader("Percobaan DBSCAN (min_samples = 8)")
    st.dataframe(db)
    st.subheader("Perbandingan model (pengaturan awal)")
    st.dataframe(pd.DataFrame([km.loc[7, ["Silhouette", "Davies-Bouldin"]], db.loc[0.2, ["Silhouette", "Davies-Bouldin"]]],
                              index=["K-Means (7 zona)", "DBSCAN (eps 0,2 km)"]))
