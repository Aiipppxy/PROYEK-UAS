"""Preprocessing: ubah CSV melebar (9 tingkat jalan) menjadi satu titik per baris."""
import csv, re
import numpy as np
import pandas as pd

def muat_data(path="Last_Mile_Delivery.csv"):
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        baris = list(csv.reader(f, delimiter=";"))[1:]
    hasil, kec, jalan = [], None, {}
    for r in baris:
        if r[0].strip():
            kec, jalan = " ".join(r[0].split()), {}
        for s in range(9):
            nama, _, _, koordinat = [x.strip() for x in r[1 + 4*s : 5 + 4*s]]
            if nama:
                jalan[s] = " ".join(nama.split())
            angka = re.findall(r"-?\d+\.\d+", koordinat)
            if len(angka) == 2:
                hasil.append((kec, s + 1, jalan.get(s), float(angka[0]), float(angka[1])))
    df = pd.DataFrame(hasil, columns=["kecamatan", "tingkat_jalan", "jalan", "lat", "lon"])
    bersih = df.drop_duplicates(["lat", "lon"]).reset_index(drop=True)
    bersih.attrs = {"titik_mentah": len(df), "koordinat_ganda": len(df) - len(bersih), "titik_bersih": len(bersih)}
    return bersih

def ke_km(df):
    """Konversi lat/lon ke bidang datar (km) agar jarak antartitik bermakna."""
    return np.c_[(df.lon - df.lon.mean()) * 111.32, (df.lat - df.lat.mean()) * 110.57]

def normalisasi(X):
    """Satu faktor skala untuk kedua sumbu, supaya bentuk geografis tidak berubah."""
    skala = X.std()
    return (X - X.mean(axis=0)) / skala, skala
