"""Fungsi pemetaan wilayah (opsional): mewarnai provinsi dari nilai kota-kota di dalamnya.

Tidak bergantung pada nama properti di berkas GeoJSON: kota dicocokkan ke provinsi
lewat koordinat (titik di dalam poligon).
"""
import json
import math
import os


def muat_geojson(path, maks_titik=300):
    """Baca FeatureCollection GeoJSON dan sederhanakan cincin poligon. Mengembalikan None jika berkas tidak ada/rusak."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            geo = json.load(fh)
        fitur = geo["features"]
    except Exception:
        return None
    hasil = []
    for f in fitur:
        g = f.get("geometry") or {}
        tipe, koor = g.get("type"), g.get("coordinates")
        if tipe == "Polygon":
            poligon = [koor]
        elif tipe == "MultiPolygon":
            poligon = koor
        else:
            continue
        baru = [[_sederhanakan(r, maks_titik) for r in poly] for poly in poligon]
        hasil.append({"type": "Feature", "properties": dict(f.get("properties") or {}),
                      "geometry": {"type": "MultiPolygon", "coordinates": baru}})
    return {"type": "FeatureCollection", "features": hasil} if hasil else None


def _sederhanakan(ring, maks):
    if len(ring) <= maks:
        return ring
    k = math.ceil(len(ring) / maks)
    r = ring[::k]
    if r[-1] != r[0]:
        r = r + [r[0]]
    return r if len(r) >= 4 else ring


def _dalam(lon, lat, ring):
    """Uji titik-dalam-poligon (ray casting) untuk satu cincin [[lon, lat], ...]."""
    dalam = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = ring[i][0], ring[i][1], ring[j][0], ring[j][1]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi:
            dalam = not dalam
        j = i
    return dalam


def petakan_ke_fitur(geo, koordinat):
    """dict {daerah: indeks fitur provinsi}. koordinat: DataFrame dengan kolom daerah, lat, lon."""
    kotak = []
    for f in geo["features"]:
        xs = [p[0] for poly in f["geometry"]["coordinates"] for p in poly[0]]
        ys = [p[1] for poly in f["geometry"]["coordinates"] for p in poly[0]]
        kotak.append((min(xs), max(xs), min(ys), max(ys)))
    peta = {}
    for _, r in koordinat.iterrows():
        lon, lat, cocok = float(r["lon"]), float(r["lat"]), None
        for i, f in enumerate(geo["features"]):
            x0, x1, y0, y1 = kotak[i]
            if not (x0 <= lon <= x1 and y0 <= lat <= y1):
                continue
            if any(_dalam(lon, lat, poly[0]) for poly in f["geometry"]["coordinates"]):
                cocok = i
                break
        if cocok is None:                       # kota di pesisir bisa jatuh di luar poligon yang disederhanakan
            terdekat, jarak = None, 1e9
            for i, f in enumerate(geo["features"]):
                for poly in f["geometry"]["coordinates"]:
                    for x, y in poly[0]:
                        d = (x - lon) ** 2 + (y - lat) ** 2
                        if d < jarak:
                            terdekat, jarak = i, d
            cocok = terdekat if jarak < 4.0 else None   # maksimum sekitar 2 derajat
        if cocok is not None:
            peta[r["daerah"]] = cocok
    return peta


def isi_warna(geo, peta, nilai_per_daerah, fungsi_kelas, abu=(45, 60, 85), alfa=150, alfa_abu=90):
    """Salinan geo dengan properti 'fill' = rata-rata nilai kota di tiap provinsi, diwarnai oleh fungsi_kelas(v)->(label, rgb)."""
    kumpul = {}
    for daerah, i in peta.items():
        if daerah in nilai_per_daerah:
            kumpul.setdefault(i, []).append(nilai_per_daerah[daerah])
    baru = {"type": "FeatureCollection", "features": []}
    for i, f in enumerate(geo["features"]):
        p = dict(f["properties"])
        if i in kumpul:
            v = sum(kumpul[i]) / len(kumpul[i])
            rgb = fungsi_kelas(v)[1]
            p["fill"] = [rgb[0], rgb[1], rgb[2], alfa]
        else:
            p["fill"] = [abu[0], abu[1], abu[2], alfa_abu]
        baru["features"].append({"type": "Feature", "properties": p, "geometry": f["geometry"]})
    return baru


# ----------------------------------------------------------------------
# Peta statis bergaya dashboard Bappenas (satu gambar tetap, tanpa zoom)
# ----------------------------------------------------------------------
KELAS_BAPPENAS = [(-1e9, 0.0, "< 0% (deflasi)", (205, 225, 236)),
                  (0.0, 0.25, "0 – 0,25%", (0, 128, 0)),
                  (0.25, 0.5, "0,25 – 0,5%", (249, 166, 26)),
                  (0.5, 1.0, "0,5 – 1%", (222, 105, 30)),
                  (1.0, 1e9, "≥ 1%", (161, 19, 30))]


def kelas_bappenas(v):
    for lo, hi, lab, rgb in KELAS_BAPPENAS:
        if lo <= v < hi:
            return lab, rgb
    return KELAS_BAPPENAS[-1][2], KELAS_BAPPENAS[-1][3]


def figur_peta(geo, peta, nilai, info):
    """Gambar peta provinsi berwarna (rata-rata kota sampel per provinsi) beserta panel angka di kanan.

    nilai : dict {daerah: nilai}
    info  : dict dengan kunci prediksi_judul, prediksi_angka, prediksi_catatan, outlook_judul, outlook_angka,
            realisasi_judul, realisasi (list pasangan (label, angka)).
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as Poli, Rectangle

    BG, TERANG, BIRU = "#4F8197", "#EAF2F6", "#A9D1F7"
    isi = isi_warna(geo, peta, nilai, kelas_bappenas, abu=(120, 150, 165), alfa=255, alfa_abu=255)
    patches, warna = [], []
    for f in isi["features"]:
        c = tuple(v / 255 for v in f["properties"]["fill"])
        for poly in f["geometry"]["coordinates"]:
            patches.append(Poli(poly[0], closed=True))
            warna.append(c)

    fig = plt.figure(figsize=(12, 3.9), facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 0.77, 1.0], facecolor=BG)
    ax.add_collection(PatchCollection(patches, facecolors=warna, edgecolors="#86B39C", linewidths=0.3))
    ax.set_xlim(94.5, 141.5)
    ax.set_ylim(-11.3, 6.3)
    ax.set_aspect("equal")
    ax.axis("off")

    ov = fig.add_axes([0, 0, 1, 1], facecolor="none")          # lapisan teks di atas peta (koordinat 0-1)
    ov.set_xlim(0, 1)
    ov.set_ylim(0, 1)
    ov.axis("off")
    # legenda kiri-bawah
    ov.text(0.014, 0.335, "legenda", color=TERANG, fontsize=8, va="bottom")
    for i, (_, _, lab, rgb) in enumerate(KELAS_BAPPENAS):
        y = 0.285 - i * 0.052
        ov.add_patch(Rectangle((0.014, y), 0.011, 0.034, color=tuple(v / 255 for v in rgb), transform=ov.transData))
        ov.text(0.032, y + 0.017, lab, color=TERANG, fontsize=7, va="center")
    # panel angka kanan
    x = 0.985
    ov.text(x, 0.94, info["prediksi_judul"], color=TERANG, fontsize=9, ha="right", va="top")
    ov.text(x, 0.88, info["prediksi_angka"], color=BIRU, fontsize=44, ha="right", va="top")
    ov.text(x, 0.675, info["prediksi_catatan"], color=TERANG, fontsize=6.5, ha="right", va="top", alpha=0.85)
    ov.text(x, 0.555, info["outlook_judul"], color=TERANG, fontsize=9, ha="right", va="top")
    ov.text(x, 0.505, info["outlook_angka"], color="#D6E4EA", fontsize=38, ha="right", va="top")
    ov.text(x, 0.285, info["realisasi_judul"], color=TERANG, fontsize=7.5, ha="right", va="top")
    kotak = info["realisasi"]
    lebar, jarak = 0.068, 0.008
    for i, (lab, angka) in enumerate(reversed(kotak)):
        x1 = x - i * (lebar + jarak)
        ov.add_patch(Rectangle((x1 - lebar, 0.07), lebar, 0.19, color="#2E5566", alpha=0.75, transform=ov.transData))
        ov.text(x1 - lebar / 2, 0.20, angka, color=TERANG, fontsize=13, ha="center", va="center")
        ov.text(x1 - lebar / 2, 0.11, lab, color=TERANG, fontsize=7, ha="center", va="center", alpha=0.85)
    return fig


# ----------------------------------------------------------------------
# Data poligon berwarna untuk peta interaktif (pydeck PolygonLayer)
# ----------------------------------------------------------------------
def _nama_provinsi(props):
    """Tebak nama provinsi dari properti GeoJSON (nama properti tidak diketahui pasti); None jika tidak ada."""
    pilihan = ("propinsi", "provinsi", "prov", "name_1", "state", "nama", "name")
    for k in sorted(props, key=lambda x: (str(x).lower() not in pilihan, str(x))):
        v = props[k]
        if isinstance(v, str) and any(c.isalpha() for c in v):
            return v.title()
    return None


def baris_poligon(geo, peta, nilai, fungsi_kelas, alfa=205, abu=(70, 85, 110)):
    """Satu baris per poligon: polygon, fill, r, g, b, wilayah, kota, teks, kelas.
    Warna provinsi = rata-rata nilai kota sampel di dalamnya; provinsi tanpa kota sampel berwarna abu."""
    kota = {}
    for d, i in peta.items():
        if d in nilai:
            kota.setdefault(i, []).append(d)
    baris = []
    for i, f in enumerate(geo["features"]):
        wilayah = _nama_provinsi(f["properties"]) or "Wilayah"
        if i in kota:
            v = sum(nilai[d] for d in kota[i]) / len(kota[i])
            lab, rgb = fungsi_kelas(v)
            daftar = sorted(kota[i])
            nama_kota = ", ".join(d.title() for d in daftar[:3]) + (" dll." if len(daftar) > 3 else "")
            teks = f"Prediksi: {v:.2f}% ({len(daftar)} kota sampel)"
            fill = [rgb[0], rgb[1], rgb[2], alfa]
        else:
            lab, rgb, nama_kota, teks = "tanpa kota sampel", abu, "Tidak ada kota sampel", "Tidak ada data"
            fill = [abu[0], abu[1], abu[2], 120]
        for poly in f["geometry"]["coordinates"]:
            baris.append({"polygon": poly[0], "fill": fill, "r": rgb[0], "g": rgb[1], "b": rgb[2],
                          "wilayah": wilayah, "kota": nama_kota, "teks": teks, "kelas": lab})
    return baris
