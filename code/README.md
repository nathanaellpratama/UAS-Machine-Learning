# Kode UAS Machine Learning

Tiga tugas: prioritas pemeriksaan fraud, prediksi penjualan ritel, dan segmentasi pelanggan. Semuanya memakai machine learning klasik.

## Satu perintah

Jalankan dari folder teratas repo:

```
python code/run_all.py --data-dir ../data --work-dir ../work
```

Perintah ini membuat ulang semua tabel dan gambar laporan di `code/hasil/` serta tiga CSV di folder teratas: `prediksi_klasifikasi.csv`, `prediksi_regresi.csv`, dan `cluster.csv`.

| Opsi | Guna |
|---|---|
| `--task ritel` | Menjalankan satu tugas (`ritel`, `fraud`, atau `segmentasi`). Boleh diulang. |
| `--sample` | Uji cepat dengan sebagian data. Menulis ke `<work-dir>/sampel` saja, bukan ke hasil akhir. |

Durasi tiap tugas dan versi paket yang dipakai pada proses terakhir ada di `code/hasil/lingkungan.json`.

## Environment

Python 3.11 di Windows 11. Versi paket dikunci di `code/requirements.txt`: numpy 2.2.6, pandas 2.3.3, pyarrow 27.0.0, scikit-learn 1.9.1, lightgbm 4.7.0, xgboost 3.2.0, scipy 1.17.1, matplotlib 3.11.2.

```
conda create -n uas-ml --override-channels -c conda-forge python=3.11 pip
conda activate uas-ml
pip install -r code/requirements.txt
```

Perangkat yang dipakai: Intel i7-12700H, RAM 16 GB, NVIDIA RTX 3060 Laptop 6 GB. GPU hanya dipakai XGBoost pada tugas fraud. Tanpa GPU, model itu pindah ke CPU dan angkanya bisa sedikit berbeda. Semua model ritel berjalan di CPU karena XGBoost dengan loss absolut di GPU memberi hasil yang berubah setiap kali dilatih, walaupun seed-nya sama.

Siapkan sekitar 4 GB ruang kosong untuk cache di `--work-dir`. Cache tidak diperbarui otomatis: kalau kode fitur diubah, pakai `--work-dir` baru atau kosongkan folder lamanya.

## Letak data

Dataset tidak ada di repo. Ekstrak ketiga ZIP dari dosen, lalu arahkan `--data-dir` ke folder induknya:

```
data/
  fraud/        fitur.csv, sample_submission.csv, train/, validation/, test/
  ritel/        train.csv, validation.csv, test.csv, stok.csv, sample_submission.csv
  segmentasi/   berkas Parquet dan sample_submission.csv
```

## Isi folder

| Berkas | Isi |
|---|---|
| `run_all.py` | Menjalankan ketiga tugas, masing-masing di proses sendiri |
| `ritel.py`, `fraud.py`, `segmentasi.py` | Fitur, perbandingan model, analisis, dan prediksi akhir |
| `common.py` | Seed, argumen, pengukur waktu dan memori, penyimpanan tabel |
| `check_submission.py` | Pemeriksa format CSV, isi repo, dan notebook |
| `tests/` | Tes kebocoran waktu, metrik, dan pembagian data |
| `hasil/` | Tabel dan gambar yang dipakai laporan dan notebook |
| `notebooks/` | Satu notebook per tugas, sudah dijalankan |

Notebook membaca tabel di `hasil/`. Ubah `JALANKAN_ULANG = True` di sel pertama untuk memproses dari data mentah.

## Seed dan model

Seed utama 42 (`common.SEED`). Ulangan stabilitas segmentasi memakai seed 0-4, dan ulangan XGBoost fraud memakai lima seed di `fraud.SEED_ULANG`.

Proses penuh dijalankan dua kali dari folder kerja kosong di laptop ini. Ketiga CSV identik baris demi baris, begitu juga semua tabel fraud dan ritel di luar durasi dan memori. Di antara keduanya, kode hanya berubah pada format label grafik ritel, nama dua segmen, perhitungan ukuran kelompok uji, dan dua kolom tambahan di `segmentasi_penempatan_khusus.csv`. Di segmentasi, KMeans berjalan di banyak thread, sehingga angka beberapa kandidat bergeser sedikit: R² paling besar 0,00003 dan ARI paling besar 0,001. Model terpilih dan isi setiap segmen tetap sama.

File model tidak dimasukkan ke repo. `run_all.py` melatihnya ulang dan menyimpannya di `--work-dir`: `ritel/ritel_model.txt` untuk ritel dan `fraud/model_*` untuk fraud. Segmentasi dibangun ulang dari data setiap kali dijalankan.

## Pemeriksaan

```
python -m pytest code/tests -p no:cacheprovider
python code/check_submission.py --data-dir ../data
```
