"""Dashboard Prediksi Inflasi Daerah (rancang bangun).

Menjalankan:  streamlit run app.py
Semua data dibaca dari folder 'keluaran' (dihasilkan oleh notebook).
Opsional: letakkan 'provinsi.geojson' di folder 'keluaran' agar wilayah provinsi ikut diwarnai pada peta.
"""
import datetime
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

import peta_util as pe
import prediksi_util as pu

st.set_page_config(page_title="Dashboard Prediksi Inflasi Daerah", layout="wide")
DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keluaran")
st.markdown("<style>.block-container{padding-top:1.8rem;} [data-testid='stMetricValue']{font-size:1.9rem;}</style>",
            unsafe_allow_html=True)


# ======================================================================
# Pemuatan data
# ======================================================================
@st.cache_data
def muat_semua():
    baca = lambda f: pd.read_csv(os.path.join(DIR, f))
    with open(os.path.join(DIR, "ringkasan.json"), encoding="utf-8") as fh:
        ringkasan = json.load(fh)
    per_fold = baca("rmse_per_fold.csv")
    return {
        "hasil": baca("hasil_prediksi_walkforward.csv"),
        "tabel": baca("tabel_hasil_naskah.csv").set_index("Model"),
        "ablasi": baca("ablasi_fitur.csv").set_index("Model"),
        "importance": baca("importance_fitur.csv"),
        "per_fold": per_fold.set_index(per_fold.columns[0]),
        "koordinat": baca("koordinat_daerah.csv"),
        "ringkasan": ringkasan,
        "t_akhir": int(baca("data_bersih.csv")["t"].max()),
    }


@st.cache_resource
def muat_dasar():
    with open(os.path.join(DIR, "model_params.json"), encoding="utf-8") as fh:
        prm = json.load(fh)
    riwayat = pu.muat_data_bersih(os.path.join(DIR, "data_bersih.csv"))
    return prm, riwayat, pu.bangun_fitur(riwayat, prm["harga_bulan_berjalan"])


@st.cache_resource
def muat_model(nama):
    """Model terpilih dilatih ulang dari data bersih (tidak bergantung pada versi pickle). Mengembalikan (model, prm, riwayat, rata2, fitur)."""
    prm, riwayat, d = muat_dasar()
    model, fitur = pu.latih_model_pilihan(d, nama, prm)
    return model, prm, riwayat, float(d["inflasi_bulanan"].mean()), fitur


@st.cache_data
def hitung_forecast(nama, daerah, horizon, pangan_pct, kurs_pct, harga_awal=None):
    """Forecast rekursif dengan model 'nama'. daerah=None berarti semua daerah. harga_awal: tuple pasangan (kolom, nilai) untuk bulan pertama."""
    model, prm, riwayat, _, fitur = muat_model(nama)
    sub = riwayat if daerah is None else riwayat[riwayat["daerah"] == daerah]
    asumsi = {c: pangan_pct for c in pu.PANGAN}
    asumsi["kurs"] = kurs_pct
    ha = None if harga_awal is None else pd.DataFrame([dict(harga_awal)], index=[daerah])
    return pu.forecast_semua(model, fitur, sub, horizon, asumsi, prm["harga_bulan_berjalan"], ha)


def info_model():
    """Label model aktif dan peringatan sesuai kelompoknya."""
    kel = pu.MODEL_PILIHAN[MODEL_AKTIF]
    st.caption(f"Model aktif: **{MODEL_AKTIF}** — ganti di menu samping.")
    if kel == "Demonstrasi":
        st.error("Model demonstrasi: menghafal data latih dan tidak dipakai untuk prediksi. Ditampilkan hanya sebagai pembanding.")
    elif kel == "Varian":
        st.warning("Model varian di luar rancangan proposal. Bulan ke depan dianggap tanpa kenaikan BBM; Ramadan dan Lebaran mengikuti kalender resmi.")
    elif kel == "Baseline":
        st.info("Tebakan sederhana sebagai pembanding, bukan model Random Forest.")


@st.cache_data
def muat_geo():
    """Batas provinsi (opsional) dan pemetaan kota -> provinsi."""
    geo = pe.muat_geojson(os.path.join(DIR, "provinsi.geojson"), maks_titik=1500)
    if geo is None:
        return None, {}
    return geo, pe.petakan_ke_fitur(geo, pd.read_csv(os.path.join(DIR, "koordinat_daerah.csv")))


D = muat_semua()
HASIL, TABEL, ABLASI, IMP, RINGKAS = D["hasil"], D["tabel"], D["ablasi"], D["importance"], D["ringkasan"]
T_UJI, T_AKHIR = set(HASIL["t"].unique()), D["t_akhir"]
BULAN_OPSI = {pu.label(t): t for t in range(min(T_UJI), T_AKHIR + 13)}          # 'Jan 2023' ... 'Des 2026'
KOL_PRED = {"aktual": "Aktual", "prediksi_rf": "Prediksi Random Forest", "pred_rata2_global": "Tebakan rata-rata (baseline)"}


# ======================================================================
# Komponen bersama
# ======================================================================
def kartu(kolom, judul, nilai, bantuan=None):
    with kolom:
        with st.container(border=True):
            st.metric(judul, nilai, help=bantuan)


def pilih_bulan(key, default):
    opsi = list(BULAN_OPSI)
    lab = st.selectbox("Bulan", opsi, index=opsi.index(default), key=key)
    return BULAN_OPSI[lab], lab


def kategori_bulan(t):
    if t in T_UJI:
        return "uji"
    return "depan" if T_AKHIR < t <= T_AKHIR + 12 else "luar"


# ======================================================================
# Halaman
# ======================================================================
def page_ringkasan():
    st.title("Ringkasan")
    lo, hi = RINGKAS["ci95"]
    c = st.columns(4)
    kartu(c[0], "RMSE model", f"{RINGKAS['rmse_model']:.3f}")
    kartu(c[1], "RMSE baseline terkuat", f"{RINGKAS['rmse_baseline_terbaik']:.3f}", RINGKAS["baseline_terbaik"])
    kartu(c[2], "Rasio RMSE", f"{RINGKAS['rasio_rmse']:.3f}", f"Interval 95%: {lo:.3f} – {hi:.3f}. Rentang yang mencakup 1 berarti selisih belum terbukti.")
    kartu(c[3], "R² out-of-sample", f"{RINGKAS['r2_oos']:.3f}", "Dibanding tebakan rata-rata global; positif = lebih baik dari rata-rata.")
    st.subheader("Rata-rata nasional per bulan")
    nas = HASIL.groupby(["t", "periode"])[["aktual", "prediksi_rf", "pred_rata2_global"]].mean().reset_index().set_index("periode")
    st.line_chart(nas[["aktual", "prediksi_rf", "pred_rata2_global"]].rename(columns=KOL_PRED))
    with st.expander("Perbandingan semua model"):
        st.dataframe(TABEL.round(4))
    with st.expander("RMSE per fold"):
        st.dataframe(D["per_fold"].round(3))


def gambar_peta(df, geo=None):
    """Peta Indonesia dengan tampilan terkunci (tanpa zoom/geser, tanpa negara lain): siluet pulau + penanda berpendar."""
    import pydeck as pdk
    lapis = []
    if geo is not None:
        lapis.append(pdk.Layer("GeoJsonLayer", data=geo, stroked=True, filled=True, get_fill_color=[38, 52, 78, 255],
                               get_line_color=[100, 120, 150, 140], line_width_min_pixels=1, pickable=False))
    lapis.append(pdk.Layer("ScatterplotLayer", data=df, get_position="[lon, lat]", get_fill_color="[r, g, b, 55]",
                           get_radius=95000, radius_min_pixels=13, radius_max_pixels=36, pickable=False))
    lapis.append(pdk.Layer("ScatterplotLayer", data=df, get_position="[lon, lat]", get_fill_color="[r, g, b, 240]",
                           get_line_color=[255, 255, 255, 190], stroked=True, line_width_min_pixels=1,
                           get_radius=28000, radius_min_pixels=5, radius_max_pixels=9, pickable=True))
    tip = {"html": "<div style='min-width:150px'><b>{daerah}</b><hr style='margin:5px 0;border:0;border-top:1px solid #34476a'/>"
                   "{teks}<br/><span style='color:rgb({r},{g},{b})'>&#9679;</span> {kelas}</div>",
           "style": {"backgroundColor": "#0f1b2d", "color": "#e5e7eb", "border": "1px solid #34476a",
                     "borderRadius": "10px", "padding": "10px", "fontFamily": "sans-serif"}}
    kw = dict(layers=lapis, initial_view_state=pdk.ViewState(latitude=-2.6, longitude=118.0, zoom=3.55),
              map_provider=None, map_style=None, tooltip=tip)
    try:
        deck = pdk.Deck(views=[pdk.View(type="MapView", controller=False)], **kw)   # controller=False: tidak bisa zoom/geser
    except Exception:
        deck = pdk.Deck(**kw)
    st.pydeck_chart(deck, height=400)


def yoy_desember(tahun, nas_aktual, nas_prediksi):
    """Inflasi tahunan (%) per Desember = gabungan 12 inflasi bulanan Jan-Des; None jika ada bulan yang tidak tersedia."""
    nilai = []
    for m in range(1, 13):
        t = (tahun - 2021) * 12 + m
        if t in nas_aktual.index:
            nilai.append(nas_aktual[t])
        elif nas_prediksi is not None and t in nas_prediksi.index:
            nilai.append(nas_prediksi[t])
        else:
            return None
    return (np.prod([1 + v / 100 for v in nilai]) - 1) * 100


def page_peta():
    st.title("Peta Inflasi")
    geo, peta = muat_geo()
    info_model()
    _, _, riwayat, _, _ = muat_model(MODEL_AKTIF)
    nas_aktual = riwayat.groupby("t")["inflasi_bulanan"].mean()

    hari = datetime.date.today()
    t_now = (hari.year - 2021) * 12 + hari.month
    t_target = min(max(t_now, T_AKHIR + 1), T_AKHIR + 12)
    horizon = t_target - T_AKHIR
    lab = pu.label(t_target)
    tahun_t = 2021 + (t_target - 1) // 12
    h_des = (tahun_t - 2021) * 12 + 12 - T_AKHIR
    h_max = max(horizon, h_des) if 1 <= h_des <= 12 else horizon
    f = hitung_forecast(MODEL_AKTIF, None, h_max, 0.0, 0.0)
    nas_prediksi = f.groupby("t")["prediksi"].mean()
    h = f[f["t"] == t_target]
    nilai = dict(zip(h["daerah"], h["prediksi"]))
    outlook = yoy_desember(tahun_t, nas_aktual, nas_prediksi)

    k = st.columns(2)
    kartu(k[0], f"Prediksi nasional {lab}", f"{h['prediksi'].mean():.2f}%",
          "Rata-rata prediksi inflasi bulanan 63 daerah (skenario harga stabil).")
    kartu(k[1], f"Perkiraan inflasi tahunan Des {tahun_t}", "n/a" if outlook is None else f"{outlook:.2f}%",
          "Gabungan inflasi bulanan Jan–Des: data aktual ditambah skenario.")

    df = h.merge(D["koordinat"], on="daerah").reset_index(drop=True)
    df["nilai"] = df["prediksi"]
    df["teks"] = [f"Prediksi: {v:.2f}%" for v in df["nilai"]]
    kls = [pu.kelas_warna(v) for v in df["nilai"]]
    df["kelas"] = [x[0] for x in kls]
    df["r"], df["g"], df["b"] = [x[1][0] for x in kls], [x[1][1] for x in kls], [x[1][2] for x in kls]
    gambar_peta(df, geo)
    chip = lambda rgb, t: (f"<span style='display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:5px;"
                           f"background:rgb({rgb[0]},{rgb[1]},{rgb[2]})'></span>{t}")
    st.markdown("&nbsp;&nbsp;".join(chip(rgb, t) for _, _, t, rgb in pu.KELAS_INFLASI), unsafe_allow_html=True)
    if geo is None:
        st.info("Untuk menampilkan garis pulau Indonesia, unduh berkas batas provinsi sekali, lalu muat ulang halaman:")
        st.code("curl -L -o keluaran/provinsi.geojson "
                "https://raw.githubusercontent.com/ans-4175/peta-indonesia-geojson/master/indonesia-prov.geojson", language="bash")

    with st.expander("Nilai per daerah"):
        st.dataframe(h[["daerah", "prediksi"]].sort_values("prediksi", ascending=False).rename(columns={"prediksi": "Prediksi (%)"}).round(3))


def page_forecast():
    st.title("Forecasting")
    mode = st.radio("Cara prediksi", ["Skenario dari data terakhir", "Isi data sendiri"], horizontal=True, key="fc_mode")
    if mode == "Isi data sendiri":
        page_isian()
        return
    info_model()
    model, prm, riwayat, rata2, _ = muat_model(MODEL_AKTIF)
    c1, c2 = st.columns([2, 1])
    with c1:
        daerah = st.selectbox("Daerah", sorted(riwayat["daerah"].unique()), key="fc_daerah")
    with c2:
        t, lab = pilih_bulan("fc_bulan", "Jan 2026")
    kat = kategori_bulan(t)

    if kat == "uji":
        hh = HASIL[HASIL["daerah"] == daerah].sort_values("t")[["t", "periode", "aktual", "pred_rata2_global"]]
        if MODEL_AKTIF == "v6 (model utama)":
            hh["prediksi"] = HASIL[HASIL["daerah"] == daerah].sort_values("t")["prediksi_rf"].values
        else:
            P = muat_pembanding()
            if P is None:
                st.info("Data pembanding belum ada (jalankan Bagian 12b notebook). Hasil uji hanya tersedia untuk v6.")
                return
            q = P[(P["model"] == MODEL_AKTIF) & (P["skema"] == "Walk-forward (uji resmi)") & (P["daerah"] == daerah)]
            hh = hh.merge(q[["t", "prediksi"]], on="t", how="left")
        r = hh[hh["t"] == t].iloc[0]
        k = st.columns(3)
        kartu(k[0], f"Aktual {lab}", f"{r['aktual']:.2f}%")
        kartu(k[1], "Prediksi model aktif", f"{r['prediksi']:.2f}%")
        kartu(k[2], "Tebakan rata-rata", f"{r['pred_rata2_global']:.2f}%")
        st.caption("Prediksi di luar sampel (walk-forward). Satu bulan tidak membuktikan apa pun; ukuran kinerja ada di Ringkasan dan Evaluasi Model.")
        st.line_chart(hh.set_index("periode")[["aktual", "prediksi", "pred_rata2_global"]]
                      .rename(columns={"aktual": "Aktual", "prediksi": MODEL_AKTIF, "pred_rata2_global": "Tebakan rata-rata (baseline)"}))
        return
    if kat == "luar":
        st.info("Pilih bulan dalam periode uji (Jan 2023 – Des 2025) atau 12 bulan setelah data terakhir.")
        return

    horizon = t - T_AKHIR
    terakhir = riwayat[(riwayat["daerah"] == daerah) & (riwayat["t"] == T_AKHIR)].iloc[0]
    harga_awal = None
    if prm["harga_bulan_berjalan"]:
        st.markdown(f"**Harga dan kurs {pu.label(T_AKHIR + 1)}** (bulan pertama prediksi). Nilai awal adalah nilai {pu.label(T_AKHIR)}; ganti dengan data sebenarnya.")
        kol = st.columns(4)
        nilai = {}
        for i, k in enumerate(pu.KOLOM_HARGA):
            nilai[k] = kol[i % 4].number_input(k, value=float(round(terakhir[k])), min_value=0.0, step=1.0, format="%.0f",
                                               key=f"fc_in_{daerah}_{k}")
        harga_awal = tuple(sorted(nilai.items()))
    pangan = kurs = 0.0
    if horizon > 1:
        st.caption(f"Untuk bulan setelah {pu.label(T_AKHIR + 1)}, harga pangan dan kurs dianggap tetap.")

    if st.button("Hitung prediksi"):
        f = hitung_forecast(MODEL_AKTIF, daerah, horizon, pangan, kurs, harga_awal)
        target = f[f["t"] == t].iloc[0]
        k = st.columns(2)
        kartu(k[0], f"Prediksi inflasi {lab}", f"{target['prediksi']:.2f}%")
        kartu(k[1], "Rata-rata historis", f"{rata2:.2f}%")
        g = f.set_index("periode")[["prediksi"]].rename(columns={"prediksi": "Prediksi"})
        g["Rata-rata historis"] = rata2
        st.line_chart(g)
        with st.expander("Tabel"):
            st.dataframe(f[["periode", "prediksi"]].round(3))


def page_isian():
    """Prediksi satu bulan dari data yang diisi pengguna (tanpa rantai prediksi, tanpa batas bulan)."""
    nama = list(pu.MODEL_PILIHAN)[0]                        # selalu model utama
    model, prm, riwayat, _, fitur = muat_model(nama)
    st.caption(f"Model: **{nama}**. Prediksi dihitung langsung dari isian di bawah untuk satu bulan.")
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        daerah = st.selectbox("Daerah", sorted(riwayat["daerah"].unique()), key="is_daerah")
    with c2:
        bulan = st.selectbox("Bulan", pu.BULAN_PENUH, index=0, key="is_bulan")
    with c3:
        tahun = st.number_input("Tahun", min_value=2021, max_value=2100, value=2026, step=1, key="is_tahun",
                                help="Tahun tidak memengaruhi model. Tahun hanya dipakai untuk mengisi otomatis data yang tersedia.")
    bulan_num = pu.BULAN_PENUH.index(bulan) + 1
    t = (int(tahun) - 2021) * 12 + bulan_num
    rata2 = float(pu.rata2_kota_riwayat(riwayat)[daerah])
    awal = pu.isian_otomatis(riwayat, daerah, t, rata2)
    kunci = f"{daerah}_{t}"

    st.markdown("**Inflasi bulan-bulan sebelumnya (%)**")
    k = st.columns(3)
    lag = []
    for i, judul in enumerate([f"Inflasi {pu.label(t - 1)} (wajib)", f"Inflasi {pu.label(t - 2)} (opsional)",
                               f"Inflasi {pu.label(t - 3)} (opsional)"]):
        nilai, sumber = awal[f"lag{i + 1}"]
        lag.append(k[i].number_input(judul, value=nilai, step=0.01, format="%.2f", key=f"is_lag{i + 1}_{kunci}",
                                     help=f"Nilai awal: {sumber}."))
        k[i].caption(f"Nilai awal: {sumber}")

    def isian_harga(judul, kelompok):
        nilai_awal, sumber = awal[kelompok]
        st.markdown(f"**{judul}**")
        st.caption(f"Nilai awal: {sumber}")
        kol = st.columns(4)
        return {h: kol[i % 4].number_input(h, value=nilai_awal[h], min_value=0.0, step=1.0, format="%.0f",
                                           key=f"is_{kelompok}_{h}_{kunci}")
                for i, h in enumerate(pu.KOLOM_HARGA)}

    harga_lalu = isian_harga(f"Harga pangan (Rp) dan kurs {pu.label(t - 1)} (wajib)", "lalu")
    harga_ini = isian_harga(f"Harga pangan (Rp) dan kurs {pu.label(t)} (disarankan)", "ini")

    if st.button("Hitung prediksi", key="is_hitung"):
        if lag[0] is None:
            st.error(f"Isi inflasi {pu.label(t - 1)} terlebih dahulu.")
            return
        kosong = [h for h, v in harga_lalu.items() if not v]
        if kosong:
            st.error(f"Isi harga {pu.label(t - 1)} untuk: {', '.join(kosong)}.")
            return
        harga_ini = {h: (v if v else None) for h, v in harga_ini.items()}
        tetap = [h for h, v in harga_ini.items() if v is None]
        f = pu.fitur_isian(lag, harga_lalu, harga_ini, bulan_num, rata2)
        hasil = float(model.predict(pd.DataFrame([f])[fitur])[0])
        k = st.columns(2)
        kartu(k[0], f"Prediksi inflasi {pu.label(t)}", f"{hasil:.2f}%")
        kartu(k[1], "Rata-rata historis daerah", f"{rata2:.2f}%")
        if tetap:
            st.info(f"Harga {pu.label(t)} untuk {', '.join(tetap)} tidak diisi, sehingga dianggap tidak berubah dari bulan sebelumnya.")
        if lag[1] is None or lag[2] is None:
            st.info("Inflasi dua atau tiga bulan sebelumnya yang kosong diisi dengan rata-rata historis daerah.")
        with st.expander("Masukan yang dipakai model"):
            st.dataframe(pd.DataFrame({"Fitur": list(f), "Nilai": [round(float(v), 4) for v in f.values()]}),
                         hide_index=True)


def page_evaluasi():
    st.title("Evaluasi Model")
    tab1, tab2, tab3, tab4 = st.tabs(["Aktual vs prediksi", "Peringkat daerah", "Kontribusi variabel", "Pembanding model"])
    with tab1:
        daerah = st.selectbox("Daerah", sorted(HASIL["daerah"].unique()), key="ev_daerah")
        h = HASIL[HASIL["daerah"] == daerah].sort_values("t")
        mae_m = float((h["aktual"] - h["prediksi_rf"]).abs().mean())
        mae_b = float((h["aktual"] - h["pred_rata2_global"]).abs().mean())
        k = st.columns(2)
        kartu(k[0], "MAE model", f"{mae_m:.3f}")
        kartu(k[1], "MAE tebakan rata-rata", f"{mae_b:.3f}")
        st.line_chart(h.set_index("periode")[["aktual", "prediksi_rf", "pred_rata2_global"]].rename(columns=KOL_PRED))
        st.caption("Garis prediksi sering meleset pada bulan dengan guncangan nasional.")
    with tab2:
        pd_ = HASIL.assign(gm=(HASIL["aktual"] - HASIL["prediksi_rf"]).abs(), gb=(HASIL["aktual"] - HASIL["pred_rata2_global"]).abs())
        per = pd_.groupby("daerah")[["gm", "gb"]].mean().rename(columns={"gm": "MAE model", "gb": "MAE tebakan rata-rata"})
        st.write(f"Model lebih baik dari tebakan rata-rata di **{int((per['MAE model'] < per['MAE tebakan rata-rata']).sum())} dari {len(per)}** daerah.")
        urut = st.radio("Urutkan", ["MAE model terbesar", "MAE model terkecil"], horizontal=True, key="ev_urut")
        tampil = per.sort_values("MAE model", ascending=(urut == "MAE model terkecil")).head(15)
        st.bar_chart(tampil)
    with tab3:
        st.write("**A** hanya riwayat inflasi dan musim, **B** + perubahan harga pangan, **C** + perubahan kurs, **K** C + rata-rata historis kota (model utama).")
        kolom = [c for c in ["MAE", "RMSE", "R2 OOS (vs rata-rata global)", "RMSE vs A (%)"] if c in ABLASI.columns]
        st.dataframe(ABLASI[kolom].round(4))
        kol_imp = [c for c in IMP.columns if c.lower().startswith("kenaikan")][0]
        st.bar_chart(IMP.sort_values(kol_imp, ascending=False).head(15).set_index("Fitur")[[kol_imp]])
        st.caption("Selisih kecil pada 36 bulan uji sebaiknya tidak dianggap nyata. Importance: makin besar kenaikan RMSE saat fitur diacak, makin penting fitur itu.")
    with tab4:
        tampil_pembanding()


SKEMA_INFO = {
    "Walk-forward (uji resmi)": "Model dilatih hanya dengan bulan-bulan sebelumnya lalu diuji pada 6 bulan berikutnya, digeser maju 6 kali "
                                "(Jan 2023 – Des 2025). Ini ukuran kinerja yang dipakai penelitian.",
    "Holdout 80/20 tanpa shuffle": "Data diurutkan menurut waktu lalu dipotong sekali: 80% bulan awal untuk latih, 20% bulan terakhir untuk uji "
                                   "(train_test_split, shuffle=False). Hanya satu periode uji.",
    "Data latih (in-sample)": "Model dinilai pada data yang sudah dipakai untuk melatihnya. Angka di sini menunjukkan seberapa baik model "
                              "MENGINGAT data lama, bukan kemampuan meramal bulan baru.",
}


@st.cache_data
def muat_pembanding():
    f = os.path.join(DIR, "pembanding_model.csv")
    return pd.read_csv(f) if os.path.exists(f) else None


def ringkas_pembanding(x):
    e = x["aktual"] - x["prediksi"]
    ss = float(((x["aktual"] - x["aktual"].mean()) ** 2).sum())
    return pd.Series({"RMSE": float(np.sqrt((e ** 2).mean())), "MAE": float(e.abs().mean()),
                      "R²": 1 - float((e ** 2).sum()) / ss if ss > 0 else np.nan,
                      "% dalam ±0,5 poin": float((e.abs() <= 0.5).mean() * 100)})


def tampil_pembanding():
    P = muat_pembanding()
    if P is None:
        st.info("Data pembanding belum ada. Jalankan Bagian 12b di notebook, lalu salin `pembanding_model.csv` ke folder keluaran.")
        return
    model_urut = list(dict.fromkeys(P["model"]))
    kelompok = dict(zip(P["model"], P["kelompok"]))
    skema_urut = ["Walk-forward (uji resmi)", "Holdout 80/20 tanpa shuffle", "Data latih (in-sample)"]

    skema = st.radio("Skema evaluasi", skema_urut, horizontal=True, key="pb_skema")
    st.caption(SKEMA_INFO[skema])
    S = P[P["skema"] == skema]

    tab = S.groupby("model", sort=False).apply(ringkas_pembanding).reindex(model_urut)
    tab.insert(0, "Kelompok", [kelompok[m] for m in tab.index])
    terbaik = tab["RMSE"].idxmin()
    st.dataframe(tab.style.format({"RMSE": "{:.3f}", "MAE": "{:.3f}", "R²": "{:.3f}", "% dalam ±0,5 poin": "{:.0f}%"})
                 .highlight_min(subset=["RMSE", "MAE"], color="#1f5130").highlight_max(subset=["R²", "% dalam ±0,5 poin"], color="#1f5130"),
                 use_container_width=True)
    st.write(f"RMSE terkecil pada skema ini: **{terbaik}**.")
    if skema == "Data latih (in-sample)":
        st.warning("Pada skema ini model yang paling bebas (pohon bebas) terlihat paling akurat karena menghafal data. "
                   "Bandingkan dengan skema walk-forward untuk melihat kemampuan meramal yang sebenarnya.")

    c1, c2 = st.columns([2, 1])
    with c1:
        pilih = st.multiselect("Model yang ditampilkan di grafik", model_urut,
                               default=[m for m in model_urut if m.startswith(("v6 (", "Demonstrasi"))], key="pb_model")
    with c2:
        wilayah = st.selectbox("Wilayah", ["Nasional (rata-rata 63 daerah)"] + sorted(S["daerah"].unique()), key="pb_wil")
    if pilih:
        W = S if wilayah.startswith("Nasional") else S[S["daerah"] == wilayah]
        g = W[W["model"].isin(pilih)].groupby(["t", "periode", "model"])["prediksi"].mean().unstack("model")
        a = W.drop_duplicates(["t", "daerah"]).groupby(["t", "periode"])["aktual"].mean()
        g.insert(0, "Aktual", a)
        g = g.reset_index().sort_values("t").set_index("periode").drop(columns="t")
        st.line_chart(g[["Aktual"] + [m for m in pilih if m in g.columns]])

    st.subheader("Mengingat vs meramal")
    st.caption("R² model yang sama pada data latih dan pada data uji. Jarak yang besar berarti model menghafal data lama.")
    r2 = (P.groupby(["model", "skema"], sort=False).apply(lambda x: ringkas_pembanding(x)["R²"])
          .unstack("skema").reindex(model_urut)[skema_urut[::-1]])
    st.bar_chart(r2.drop(index=[m for m in r2.index if m.startswith("Baseline: bulan lalu")]), stack=False)
    st.dataframe(r2.style.format("{:.3f}"), use_container_width=True)
    st.caption("R² pada halaman ini dibandingkan dengan rata-rata data yang sedang dinilai, sehingga sedikit berbeda dari R² out-of-sample di Ringkasan "
               "(yang dibandingkan dengan tebakan rata-rata dari data latih). "
               "Baseline bulan lalu tidak digambar di grafik karena R²-nya sangat negatif. "
               "Model varian (BBM + hari raya) berada di luar rancangan proposal dan hanya ditampilkan sebagai pembanding. "
               "Model demonstrasi tidak dipakai untuk prediksi.")


def page_tentang():
    st.title("Tentang")
    st.markdown(f"""
**Data.** Inflasi bulanan 63 daerah, harga enam komoditas pangan, dan kurs (Maret 2021 – Desember 2025). Sumber: BPS, Badan Pangan Nasional, dan Bank Indonesia.

**Metode.** Random Forest dengan fitur riwayat inflasi (lag 1–3), perubahan persen harga pangan dan kurs, pola musim, dan rata-rata historis tiap kota. Model diuji dengan *walk-forward*
({RINGKAS['n_bulan_uji']} bulan uji) dan dibandingkan dengan tebakan sederhana (rata-rata, bulan lalu, rata-rata per bulan kalender, Ridge).

**Forecasting.** Untuk bulan setelah data terakhir, dashboard membuat *skenario* rekursif dengan asumsi perubahan harga yang dipilih pengguna. Hasilnya bukan ramalan pasti.

**Isi data sendiri.** Pada halaman Forecasting, pengguna dapat mengisi inflasi bulan-bulan sebelumnya serta harga pangan dan kurs untuk memprediksi satu bulan mana pun. Isian terisi otomatis dari data bila bulannya tersedia. Apabila inflasi dua dan tiga bulan sebelumnya tidak tersedia, dashboard memakai rata-rata historis inflasi daerah tersebut. Harga bulan berjalan yang tidak diisi dianggap tidak berubah dari bulan sebelumnya.

**Peta.** Titik memakai koordinat perkiraan pusat kota. Warna mengikuti ambang tampilan yang bukan sasaran resmi.

**Keterbatasan.**
- Pada data uji, Random Forest **belum terbukti lebih baik** dari baseline terkuat (rasio RMSE {RINGKAS['rasio_rmse']:.3f}; interval 95% {RINGKAS['ci95'][0]:.3f} – {RINGKAS['ci95'][1]:.3f}).
- Sekitar {RINGKAS['porsi_efek_bulan']:.0%} variasi inflasi adalah efek bulan yang sama di semua daerah (guncangan nasional), yang tidak dapat dijelaskan fitur khas daerah.
- Hanya {RINGKAS['n_bulan_uji']} bulan uji; tidak ada variabel kebijakan (BBM, tarif listrik) atau kalender hari raya.
""")


# ======================================================================
# Navigasi kiri: daftar dengan ikon
# ======================================================================
halaman = [st.Page(page_ringkasan, title="Ringkasan", icon=":material/dashboard:", url_path="ringkasan", default=True),
           st.Page(page_peta, title="Peta Inflasi", icon=":material/map:", url_path="peta"),
           st.Page(page_forecast, title="Forecasting", icon=":material/query_stats:", url_path="forecasting"),
           st.Page(page_evaluasi, title="Evaluasi Model", icon=":material/analytics:", url_path="evaluasi"),
           st.Page(page_tentang, title="Tentang", icon=":material/info:", url_path="tentang")]
MODEL_AKTIF = st.sidebar.selectbox("Model untuk Peta dan Forecasting", list(pu.MODEL_PILIHAN), index=0, key="model_aktif",
                                   help="Model utama adalah v6. Model lain disediakan sebagai pembanding.")
st.navigation(halaman).run()
