"""Fungsi pendukung dashboard: membangun fitur dari riwayat data dan membuat prediksi.

Logikanya SAMA dengan Bagian 4 dan Bagian 11 notebook, supaya fitur saat prediksi
identik dengan fitur saat pelatihan.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

PANGAN = ["Beras", "Cabai", "Daging", "Telur", "Gula", "Minyak Goreng"]
NAMA_BLN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def label(t):
    """Nomor bulan t (Januari 2021 = 1) -> 'Mar 2025'."""
    t = int(t)
    return f"{NAMA_BLN[(t - 1) % 12]} {2021 + (t - 1) // 12}"


def muat_data_bersih(path):
    df = pd.read_csv(path)
    return df.sort_values(["daerah", "t"]).reset_index(drop=True)


# ----------------------------------------------------------------------
# Kalender kebijakan dan hari raya (dipakai model varian; sama dengan Bagian 12b notebook)
# 2026: Idul Fitri 21 Mar (sidang isbat Kemenag), awal Ramadan 19 Feb. 2027: Idul Fitri 10 Mar (SKB 3 Menteri), awal Ramadan perkiraan 8 Feb.
# ----------------------------------------------------------------------
RAMADAN = {2021: ("2021-04-13", "2021-05-12"), 2022: ("2022-04-02", "2022-05-01"), 2023: ("2023-03-23", "2023-04-21"),
           2024: ("2024-03-12", "2024-04-09"), 2025: ("2025-03-01", "2025-03-30"), 2026: ("2026-02-19", "2026-03-20"),
           2027: ("2027-02-08", "2027-03-09")}
IDUL_FITRI = {2021: "2021-05-13", 2022: "2022-05-02", 2023: "2023-04-22", 2024: "2024-04-10", 2025: "2025-03-31",
              2026: "2026-03-21", 2027: "2027-03-10"}
BBM_NAIK = {16, 21}          # Apr 2022 dan Sep 2022; bulan ke depan dianggap tanpa kenaikan BBM


def _tb(t):
    return 2021 + (int(t) - 1) // 12, (int(t) - 1) % 12 + 1


def porsi_ramadan(t):
    y, m = _tb(t)
    if y not in RAMADAN:
        return 0.0
    a, b = (pd.Timestamp(x) for x in RAMADAN[y])
    awal = pd.Timestamp(y, m, 1)
    akhir = awal + pd.offsets.MonthEnd(0)
    return max((min(b, akhir) - max(a, awal)).days + 1, 0) / akhir.day


def bulan_lebaran(t):
    y, m = _tb(t)
    if y not in IDUL_FITRI:
        return 0
    x = pd.Timestamp(IDUL_FITRI[y])
    return int(x.year == y and x.month == m)


FITUR_KALENDER = {"bbm_naik": lambda t: int(t in BBM_NAIK), "ramadan_porsi": porsi_ramadan,
                  "lebaran": bulan_lebaran, "lebaran_bln_depan": lambda t: bulan_lebaran(int(t) + 1)}


def bangun_fitur(df, harga_bulan_berjalan=True):
    """Tabel fitur untuk pelatihan (sama dengan Bagian 4 notebook)."""
    df = df.sort_values(["daerah", "t"]).reset_index(drop=True).copy()
    g = df.groupby("daerah")
    for k in (1, 2, 3):
        df[f"inflasi_lag{k}"] = g["inflasi_bulanan"].shift(k)
    df["inflasi_change1"] = df["inflasi_lag1"] - df["inflasi_lag2"]
    df["inflasi_rolling3"] = g["inflasi_bulanan"].transform(lambda s: s.shift(1).rolling(3, min_periods=3).mean())
    kol_chg = []
    for kol in PANGAN + ["kurs"]:
        nama = f"{kol}_chg"
        df[nama] = (df[kol] / g[kol].shift(1) - 1) * 100
        kol_chg.append(nama)
    if not harga_bulan_berjalan:
        for nama in kol_chg:
            df[nama] = df.groupby("daerah")[nama].shift(1)
    df["bulan_sin"] = np.sin(2 * np.pi * df["bulan_num"] / 12)
    df["bulan_cos"] = np.cos(2 * np.pi * df["bulan_num"] / 12)
    for nama, fn in FITUR_KALENDER.items():
        df[nama] = df["t"].map(fn)
    d = df.dropna(subset=["inflasi_lag3"] + kol_chg).copy()
    d = pd.concat([d, pd.get_dummies(d["daerah"], prefix="daerah", dtype=int)], axis=1)
    d["rata2_kota"] = d["daerah"].map(d.groupby("daerah")["inflasi_bulanan"].mean())     # rata-rata historis kota
    return d.sort_values(["t", "daerah"]).reset_index(drop=True)


def latih_model(d, fitur, param, n_estimators=300, random_state=42):
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1, **param)
    return model.fit(d[fitur], d["inflasi_bulanan"])


def fitur_dari_riwayat(riwayat, daerah, tahun, bulan_num, harga_baru=None, harga_bulan_berjalan=True):
    """Fitur untuk satu daerah-bulan. harga_baru: dict {'Beras':..., ..., 'kurs':...} jika bulan target belum ada di riwayat."""
    t = (tahun - 2021) * 12 + bulan_num
    h = riwayat[riwayat["daerah"] == daerah].set_index("t")
    if h.empty:
        raise ValueError(f"Daerah tidak dikenal: {daerah}")
    kolom_harga = PANGAN + ["kurs"]

    def vektor(tt):
        if tt == t and harga_baru is not None:
            return pd.Series({k: float(harga_baru[k]) for k in kolom_harga})
        if tt in h.index:
            return h.loc[tt, kolom_harga].astype(float)
        raise ValueError(f"Data harga/kurs untuk {label(tt)} tidak ada. Isi lewat harga_baru.")

    baris = {}
    for k in (1, 2, 3):
        if (t - k) not in h.index:
            raise ValueError(f"Inflasi {label(t - k)} tidak ada di riwayat (dibutuhkan untuk lag{k}).")
        baris[f"inflasi_lag{k}"] = float(h.loc[t - k, "inflasi_bulanan"])
    geser = 0 if harga_bulan_berjalan else 1
    for kol in kolom_harga:
        baris[f"{kol}_chg"] = (vektor(t - geser)[kol] / vektor(t - geser - 1)[kol] - 1) * 100
    baris["bulan_sin"] = np.sin(2 * np.pi * bulan_num / 12)
    baris["bulan_cos"] = np.cos(2 * np.pi * bulan_num / 12)
    return baris


def bulan_berikutnya(riwayat):
    """(t, tahun, bulan_num) untuk satu bulan setelah data terakhir."""
    t = int(riwayat["t"].max()) + 1
    return t, 2021 + (t - 1) // 12, (t - 1) % 12 + 1


def prediksi_bulan_berikutnya(model, fitur, riwayat, daerah, harga_baru=None, harga_bulan_berjalan=True):
    """Prediksi inflasi bulanan (%) untuk bulan sesudah data terakhir, beserta fitur yang dipakai."""
    t, tahun, bulan = bulan_berikutnya(riwayat)
    f = fitur_dari_riwayat(riwayat, daerah, tahun, bulan, harga_baru, harga_bulan_berjalan)
    x = pd.DataFrame([f])[fitur]
    return float(model.predict(x)[0]), f


# ----------------------------------------------------------------------
# Forecasting rekursif (skenario) dan kelas warna untuk peta
# ----------------------------------------------------------------------
KOLOM_HARGA = PANGAN + ["kurs"]
BULAN_PENUH = ["Januari", "Februari", "Maret", "April", "Mei", "Juni",
               "Juli", "Agustus", "September", "Oktober", "November", "Desember"]


def rata2_kota_riwayat(riwayat):
    """Rata-rata inflasi tiap kota seperti saat pelatihan: baris model saja (3 bulan pertama tiap kota dibuang karena belum punya lag)."""
    awal = riwayat.groupby("daerah")["t"].transform("min") + 3
    return riwayat[riwayat["t"] >= awal].groupby("daerah")["inflasi_bulanan"].mean()


def forecast_semua(model, fitur, riwayat, horizon, asumsi=None, harga_bulan_berjalan=True, harga_awal=None, rata2_kota=None):
    """Forecast rekursif untuk semua daerah di `riwayat` selama `horizon` bulan setelah data terakhir.

    asumsi     : dict {komoditas/'kurs': perubahan persen per bulan}; yang tidak disebut dianggap 0.
    harga_awal : DataFrame (index = daerah, kolom = PANGAN + ['kurs']) untuk harga bulan pertama (opsional).
    Prediksi tiap bulan dipakai sebagai lag inflasi untuk bulan berikutnya, sehingga ketidakpastian menumpuk.
    """
    asumsi = asumsi or {}
    ext = riwayat[["daerah", "t", "inflasi_bulanan"] + KOLOM_HARGA].copy()
    rk = rata2_kota if rata2_kota is not None else rata2_kota_riwayat(riwayat)
    t0 = int(ext["t"].max())
    chg = pd.Series({c: float(asumsi.get(c, 0.0)) for c in KOLOM_HARGA}) / 100.0
    hasil = []
    for k in range(1, horizon + 1):
        t = t0 + k
        prev = ext[ext["t"] == t - 1].set_index("daerah")[KOLOM_HARGA]
        harga = prev * (1 + chg)
        if k == 1 and harga_awal is not None:
            harga = harga_awal.reindex(prev.index)[KOLOM_HARGA].astype(float)
        piv = ext.pivot(index="daerah", columns="t", values="inflasi_bulanan")
        X = pd.DataFrame(index=prev.index)
        for j in (1, 2, 3):
            X[f"inflasi_lag{j}"] = piv[t - j].reindex(prev.index)
        geser = 0 if harga_bulan_berjalan else 1

        def harga_di(tt):
            if tt == t:
                return harga
            return ext[ext["t"] == tt].set_index("daerah")[KOLOM_HARGA].reindex(prev.index)

        cur, prv = harga_di(t - geser), harga_di(t - geser - 1)
        for c in KOLOM_HARGA:
            X[f"{c}_chg"] = (cur[c] / prv[c] - 1) * 100
        bulan = (t - 1) % 12 + 1
        X["bulan_sin"] = np.sin(2 * np.pi * bulan / 12)
        X["bulan_cos"] = np.cos(2 * np.pi * bulan / 12)
        X["bulan_num"] = bulan
        for nama, fn in FITUR_KALENDER.items():
            X[nama] = fn(t)
        X["inflasi_change1"] = X["inflasi_lag1"] - X["inflasi_lag2"]
        X["inflasi_rolling3"] = (X["inflasi_lag1"] + X["inflasi_lag2"] + X["inflasi_lag3"]) / 3
        for c in KOLOM_HARGA:
            X[c] = cur[c]                                   # level harga/kurs (bulan berjalan jika nowcasting)
        for nama in fitur:
            if nama.startswith("daerah_") and nama not in X.columns:
                X[nama] = (X.index == nama[len("daerah_"):]).astype(int)
        if "rata2_kota" in fitur:
            X["rata2_kota"] = rk.reindex(X.index).values
        y = model.predict(X[fitur])
        hasil.append(pd.DataFrame({"daerah": X.index, "t": t, "periode": label(t), "prediksi": y}))
        baru = harga.copy()
        baru["inflasi_bulanan"] = y
        baru["t"] = t
        ext = pd.concat([ext, baru.reset_index()[ext.columns]], ignore_index=True)
    return pd.concat(hasil, ignore_index=True)


# Kelas warna untuk peta (ambang tampilan, BUKAN sasaran resmi)
KELAS_INFLASI = [(-1e9, 0.0, "Deflasi (< 0%)", (59, 130, 246)),
                 (0.0, 0.25, "0 – 0,25%", (34, 197, 94)),
                 (0.25, 0.5, "0,25 – 0,5%", (234, 179, 8)),
                 (0.5, 1.0, "0,5 – 1%", (249, 115, 22)),
                 (1.0, 1e9, "≥ 1%", (220, 38, 38))]
KELAS_GALAT = [(0.0, 0.25, "|galat| < 0,25", (34, 197, 94)),
               (0.25, 0.5, "|galat| 0,25 – 0,5", (234, 179, 8)),
               (0.5, 1.0, "|galat| 0,5 – 1", (249, 115, 22)),
               (1.0, 1e9, "|galat| ≥ 1", (220, 38, 38))]
EMOJI_WARNA = {(59, 130, 246): "🟦", (34, 197, 94): "🟩", (234, 179, 8): "🟨", (249, 115, 22): "🟧", (220, 38, 38): "🟥"}


def kelas_warna(v, galat=False):
    """(label, (r,g,b)) untuk nilai v."""
    tabel = KELAS_GALAT if galat else KELAS_INFLASI
    x = abs(v) if galat else v
    for lo, hi, lab, rgb in tabel:
        if lo <= x < hi:
            return lab, rgb
    return tabel[-1][2], tabel[-1][3]


def teks_legenda(galat=False):
    tabel = KELAS_GALAT if galat else KELAS_INFLASI
    return "  ".join(f"{EMOJI_WARNA[rgb]} {lab}" for _, _, lab, rgb in tabel)


# ----------------------------------------------------------------------
# Model yang bisa dipilih di dashboard (sama dengan Bagian 12b notebook)
# ----------------------------------------------------------------------
class _Baseline:
    """Tebakan sederhana dengan antarmuka fit/predict seperti model scikit-learn."""
    def __init__(self, jenis):
        self.jenis = jenis

    def fit(self, X, y):
        y = pd.Series(np.asarray(y, float), index=X.index)
        self.rata_ = float(y.mean())
        if self.jenis == "kalender":
            self.per_bulan_ = y.groupby(X["bulan_num"].values).mean()
        return self

    def predict(self, X):
        if self.jenis == "global":
            return np.full(len(X), self.rata_)
        if self.jenis == "kalender":
            return X["bulan_num"].map(self.per_bulan_).fillna(self.rata_).values
        return X["inflasi_lag1"].values                      # bulan lalu


MODEL_PILIHAN = {
    "v6 (model utama)": "Utama",
    "v6 + BBM + hari raya (varian)": "Varian",
    "Baseline: rata-rata global": "Baseline",
    "Baseline: rata-rata per bulan kalender": "Baseline",
    "Baseline: bulan lalu (naif)": "Baseline",
    "Demonstrasi: RF pohon bebas (hafalan)": "Demonstrasi",
}
FITUR_C = ["inflasi_lag1", "inflasi_lag2", "inflasi_lag3", "bulan_sin", "bulan_cos"] + [f"{k}_chg" for k in PANGAN] + ["kurs_chg"]


def latih_model_pilihan(d, nama, prm):
    """Melatih model terpilih pada seluruh data; mengembalikan (model, daftar_fitur)."""
    if nama == "v6 (model utama)":
        fitur, par = prm["fitur"], prm["param"]
    elif nama == "v6 + BBM + hari raya (varian)":
        fitur, par = FITUR_C + list(FITUR_KALENDER) + ["rata2_kota"], {"min_samples_leaf": 20, "max_features": 0.5}
    elif nama == "Demonstrasi: RF pohon bebas (hafalan)":
        fitur, par = prm["fitur"], {"min_samples_leaf": 1, "max_features": 0.5}
    else:
        jenis = {"Baseline: rata-rata global": "global", "Baseline: rata-rata per bulan kalender": "kalender",
                 "Baseline: bulan lalu (naif)": "lalu"}[nama]
        fitur = ["bulan_num", "inflasi_lag1"]
        return _Baseline(jenis).fit(d[fitur], d["inflasi_bulanan"]), fitur
    return latih_model(d, fitur, par, prm["n_estimators"], prm["random_state"]), fitur


# ----------------------------------------------------------------------
# Prediksi satu bulan dari isian pengguna (halaman Forecasting, mode "Isi data sendiri")
# ----------------------------------------------------------------------
def isian_otomatis(riwayat, daerah, t, rata2):
    """Nilai awal isian untuk daerah dan bulan t beserta sumbernya.
    Inflasi dan harga diambil dari data bila bulannya tersedia. Inflasi 2 dan 3 bulan sebelumnya yang tidak ada
    di data diisi rata-rata historis daerah. Isian lain yang tidak ada di data dibiarkan kosong (None)."""
    h = riwayat[riwayat["daerah"] == daerah].set_index("t")
    out = {}
    for k in (1, 2, 3):
        if (t - k) in h.index:
            out[f"lag{k}"] = (float(h.loc[t - k, "inflasi_bulanan"]), f"data BPS {label(t - k)}")
        elif k > 1:
            out[f"lag{k}"] = (float(rata2), "rata-rata historis daerah")
        else:
            out[f"lag{k}"] = (None, "belum ada di data, wajib diisi")
    for kunci, tt in (("lalu", t - 1), ("ini", t)):
        ada = tt in h.index
        out[kunci] = ({k: (float(h.loc[tt, k]) if ada else None) for k in KOLOM_HARGA},
                      f"data {label(tt)}" if ada else "belum ada di data")
    return out


def fitur_isian(lag, harga_lalu, harga_ini, bulan_num, rata2):
    """Fitur model dari isian. lag = [lag1, lag2, lag3]; lag2/lag3 None -> rata-rata historis daerah.
    harga_ini None (per komoditas) -> harga dianggap tidak berubah (perubahan 0%)."""
    f = {}
    for k in (1, 2, 3):
        v = lag[k - 1]
        f[f"inflasi_lag{k}"] = float(rata2 if v is None else v)
    for kol in KOLOM_HARGA:
        lalu, ini = harga_lalu[kol], harga_ini.get(kol)
        f[f"{kol}_chg"] = 0.0 if ini is None else (float(ini) / float(lalu) - 1) * 100
    f["bulan_sin"] = np.sin(2 * np.pi * bulan_num / 12)
    f["bulan_cos"] = np.cos(2 * np.pi * bulan_num / 12)
    f["rata2_kota"] = float(rata2)
    return f
