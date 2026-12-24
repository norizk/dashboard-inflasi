# Dashboard Prediksi Inflasi Daerah

## Menjalankan (Python 3.10+)
```bash
cd dashboard_inflasi
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Buka alamat yang tampil di terminal (biasanya http://localhost:8501).

## Halaman
| Halaman | Isi |
|---|---|
| Ringkasan | Kinerja model utama vs baseline (walk-forward), rata-rata nasional aktual vs prediksi |
| Peta Inflasi | Prediksi 63 daerah untuk bulan berjalan dengan **model yang dipilih di menu samping** |
| Forecasting | Periode uji (2023–2025): aktual vs prediksi walk-forward model terpilih. Bulan ke depan: isi harga dan kurs bulan pertama untuk memperkirakan inflasi bulan itu (nowcasting); bulan berikutnya berupa skenario dengan harga tetap |
| Evaluasi Model | Aktual vs prediksi per daerah, peringkat daerah, kontribusi variabel, dan **Pembanding model** (6 model × 3 skema evaluasi) |
| Tentang | Data, metode, dan keterbatasan |

## Pilihan model (menu samping, untuk Peta dan Forecasting)
| Model | Kelompok |
|---|---|
| Model utama | Model penelitian |
| Model varian (BBM + hari raya) | Di luar rancangan proposal, pembanding |
| Baseline: rata-rata global / per bulan kalender / bulan lalu | Tebakan sederhana |
| Demonstrasi: RF pohon bebas (hafalan) | Contoh model yang menghafal; tidak dipakai untuk prediksi |

Ringkasan dan tiga tab pertama Evaluasi selalu memakai model utama (hasil resmi penelitian).

## Isi folder
| Berkas | Fungsi |
|---|---|
| `app.py` | Aplikasi dashboard |
| `prediksi_util.py` | Fitur, kalender hari raya, model pilihan, forecasting rekursif, kelas warna |
| `peta_util.py` | Fungsi peta |
| `.streamlit/config.toml` | Tema |
| `keluaran/` | Hasil notebook yang dibaca dashboard (termasuk `pembanding_model.csv`) |
| `keluaran/koordinat_daerah.csv` | Koordinat perkiraan pusat kota |

## Tentang model di dashboard
Saat dibuka, dashboard melatih model terpilih dari `keluaran/data_bersih.csv` dan `keluaran/model_params.json`
(data, fitur, parameter, dan random_state sama dengan notebook), lalu menyimpannya di memori aplikasi.
Prediksi model utama identik dengan berkas `model_v6_utama.joblib` di paket model. Cara ini dipilih agar dashboard
tidak bergantung pada versi scikit-learn saat berkas model disimpan.

## Memperbarui data
Jalankan ulang notebook, lalu salin isi folder `keluaran` hasil notebook ke folder `keluaran` di sini
(kecuali `koordinat_daerah.csv`, yang hanya ada di paket dashboard).

## Catatan
- Prediksi paling bermakna untuk bulan berjalan; bulan ke-4 dan seterusnya praktis hanya pola musiman.
- Input di luar rentang data latih (mis. kurs naik >3% sebulan) membuat prediksi kurang andal.
- Ambang warna peta adalah ambang tampilan, bukan sasaran resmi.
