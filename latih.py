"""Latih model dengan parameter terpilih lalu simpan. Jalankan: python latih.py"""
import joblib
from sklearn.cluster import DBSCAN, KMeans
from data import ke_km, muat_data, normalisasi

Z, skala = normalisasi(ke_km(muat_data()))
joblib.dump(KMeans(7, n_init=10, random_state=42).fit(Z), "model_kmeans.joblib")
joblib.dump(DBSCAN(eps=0.2 / skala, min_samples=8).fit(Z), "model_dbscan.joblib")
print("Model tersimpan. Faktor skala (km):", round(skala, 4))
