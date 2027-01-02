# Kontribusi kelompok

Semua anggota wajib membaca dan menyetujui file ini sebelum dikumpulkan.

## Pekerjaan tiap anggota

| Nama | NIM | Akun GitHub | Pekerjaan | Pull request yang sudah di-merge |
|---|---|---|---|---|
| Nathanael Liongky Pratama | 101032300014 | [nathanaellpratama](https://github.com/nathanaellpratama) | Kode, tes, dan notebook ketiga tugas di `code/`, serta ketiga CSV prediksi. Versi awalnya ditulis dengan Claude Code. | [Ritel dan kode bersama](https://github.com/telkom-ml-kelompok-7-2026/UAS-Machine-Learning/pull/1), [Fraud](https://github.com/telkom-ml-kelompok-7-2026/UAS-Machine-Learning/pull/2), [Segmentasi](https://github.com/telkom-ml-kelompok-7-2026/UAS-Machine-Learning/pull/3) |
| Prasta Arya Seta | 101032330051 | [kwa23](https://github.com/kwa23) | Merge pull request #1, #2, dan #3, pembuatan `laporan.pdf` dan tabel `code/hasil/`, melengkapi `kontribusi.md`. | Laporan dan kontribusi [#1](https://github.com/telkom-ml-kelompok-7-2026/UAS-Machine-Learning/pull/1), [#2](https://github.com/telkom-ml-kelompok-7-2026/UAS-Machine-Learning/pull/2), [#3](https://github.com/telkom-ml-kelompok-7-2026/UAS-Machine-Learning/pull/3) |

Repo kelompok: https://github.com/telkom-ml-kelompok-7-2026/UAS-Machine-Learning

## Penggunaan AI

Alat:

- **Claude Code** (model Claude Opus 5.6), 28 Desember 2026, 1 Januari 2027, dan 2 Januari 2027: kode, notebook, dan versi awal laporan.
- **Claude** di aplikasi Claude (model Claude Opus 5.6), 2 Januari 2027: pengecekan laporan.


| Dipakai untuk | Cara hasilnya diperiksa |
|---|---|
| Kode ritel: fitur, model, backtest, ablation, simulasi pesanan | Tes otomatis bahwa penjualan setelah cutoff tidak mengubah fitur; backtest Desember 2023 |
| Kode fraud: cache, fitur riwayat, perbandingan model, antrean harian | Tes otomatis bahwa transaksi berikutnya tidak mengubah riwayat; hitungan riwayat dicocokkan dengan kolom bawaan dataset |
| Kode segmentasi: agregasi, clustering, stabilitas, nama dan aksi segmen | Rekonsiliasi jumlah pesanan, pembayaran, dan interaksi; tes batas hari; validasi pada hari 541-630 |
| Pemilihan model dan setelan | Mengikuti metrik utama yang ditetapkan sebelum model dibandingkan |
| Notebook dan laporan | Angka dibaca langsung dari tabel `code/hasil/`; halaman PDF diperiksa sebagai gambar |
| Pemeriksaan akhir | Agen AI kedua yang tidak ikut menulis mencocokkan hasil dengan soal, lalu memeriksa ulang setelah temuannya diperbaiki |
| Pencocokan `laporan.pdf` sebelum dikumpulkan | Skrip mencocokkan 787 angka di Tabel 3-15 dengan `code/hasil/` tanpa selisih; jumlah baris, header, ID ganda, dan rentang nilai ketiga CSV diperiksa; 24 tes otomatis di `code/tests` dijalankan ulang di Linux (Python 3.13) dan lulus |

