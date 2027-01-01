"""Pemeriksa kumpulan tugas. Mencetak SEMUA LOLOS hanya kalau tidak ada satu pun kegagalan.

    python code/check_submission.py --data-dir ../data
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import REPO, argumen

ENAM = {"laporan.pdf", "kontribusi.md", "code", "prediksi_klasifikasi.csv", "prediksi_regresi.csv", "cluster.csv"}
gagal: list[str] = []


def cek(ok, pesan):
    print(("  ok     " if ok else "  GAGAL  ") + pesan)
    if not ok:
        gagal.append(pesan)
    return ok


def periksa_csv(nama, acuan, kunci, nilai, baris):
    print(nama)
    f = REPO / nama
    if not cek(f.is_file(), "file ada"):
        return None
    mentah = f.read_bytes()
    cek(not mentah.startswith(b"\xef\xbb\xbf"), "UTF-8 tanpa BOM")
    try:
        mentah.decode("utf-8")
        cek(True, "terbaca sebagai UTF-8")
    except UnicodeDecodeError:
        cek(False, "terbaca sebagai UTF-8")
        return None
    with open(f, encoding="utf-8", newline="") as h:
        cek(next(csv.reader(h)) == [kunci, nilai], f"header persis {kunci},{nilai} tanpa index")
    d = pd.read_csv(f, dtype={kunci: str})
    cek(len(d) == baris, f"{baris:,} baris")
    cek(not d.isna().any().any(), "tidak ada nilai kosong")
    cek(d[kunci].is_unique, "ID tidak berulang")
    s = pd.read_csv(acuan, usecols=[kunci], dtype=str)[kunci]
    cek(set(s) == set(d[kunci]) and len(s) == len(d), "ID sama persis dengan sample_submission")
    if not cek(pd.api.types.is_numeric_dtype(d[nilai]), f"{nilai} numerik dengan titik desimal"):
        return None
    cek(np.isfinite(d[nilai].to_numpy("float64")).all(), f"{nilai} berhingga")
    return d[nilai]


def main():
    a = argumen(__doc__).parse_args()
    data = Path(a.data_dir)
    v = periksa_csv("prediksi_klasifikasi.csv", data / "fraud" / "sample_submission.csv", "event_id", "probability", 500_000)
    if v is not None:
        cek(v.between(0, 1).all(), "probability antara 0 dan 1")
        cek(v.nunique() > 1000, "probability bukan nilai contoh")
    v = periksa_csv("prediksi_regresi.csv", data / "ritel" / "sample_submission.csv", "id", "unit", 128_000)
    if v is not None:
        cek((v >= 0).all(), "unit tidak negatif")
        cek(v.nunique() > 1000, "unit bukan nilai contoh")
    v = periksa_csv("cluster.csv", data / "segmentasi" / "sample_submission.csv", "customer_id", "cluster", 500_000)
    if v is not None:
        cek(pd.api.types.is_integer_dtype(v), "label bilangan bulat")
        cek(v.between(-1, 9999).all(), "label -1 atau 0 sampai 9999")
        cek(2 <= v[v >= 0].nunique() <= 30, f"jumlah label 2-30 (sekarang {v[v >= 0].nunique()})")
        cek((v == -1).sum() <= 50_000, f"noise maksimal 50.000 (sekarang {(v == -1).sum()})")

    print("struktur repo")
    ada = {f.name for f in REPO.iterdir() if f.name != ".git"}
    cek(ada == ENAM, "level teratas tepat enam item" + (f"; lebih {sorted(ada - ENAM)}, kurang {sorted(ENAM - ada)}" if ada != ENAM else ""))
    for f in ("README.md", "requirements.txt", "run_all.py", "check_submission.py", "ritel.py", "fraud.py", "segmentasi.py", "common.py"):
        cek((REPO / "code" / f).is_file(), f"code/{f} ada")
    berkas = [f for f in REPO.rglob("*") if f.is_file() and ".git" not in f.parts]
    besar = [str(f.relative_to(REPO)) for f in berkas if f.stat().st_size > 100 * 2**20]
    cek(not besar, f"tidak ada file di atas 100 MB {besar or ''}")
    nama_data = {"train.csv", "validation.csv", "test.csv", "stok.csv", "fitur.csv", "sample_submission.csv"}
    bocor = [str(f.relative_to(REPO)) for f in berkas if f.suffix in (".parquet", ".zip") or f.name in nama_data]
    cek(not bocor, f"tidak ada dataset di repo {bocor or ''}")
    lap = REPO / "laporan.pdf"
    cek(lap.is_file() and lap.stat().st_size > 50_000 and lap.read_bytes()[:5] == b"%PDF-", "laporan.pdf ada dan berupa PDF")
    kon = REPO / "kontribusi.md"
    cek(kon.is_file() and "AI" in kon.read_text(encoding="utf-8"), "kontribusi.md ada dan memuat penggunaan AI")

    print("notebook")
    for nama in ("1_fraud", "2_ritel", "3_segmentasi"):
        f = REPO / "code" / "notebooks" / f"{nama}.ipynb"
        if not cek(f.is_file(), f"{nama}.ipynb ada"):
            continue
        sel = [c for c in json.loads(f.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
        cek(bool(sel) and all(c.get("execution_count") for c in sel), f"{nama}: semua sel sudah dijalankan")
        cek(not any(o["output_type"] == "error" for c in sel for o in c["outputs"]), f"{nama}: tidak ada error")

    print()
    if gagal:
        print(f"{len(gagal)} KEGAGALAN")
        for g in gagal:
            print(" -", g)
        sys.exit(1)
    print("SEMUA LOLOS")


if __name__ == "__main__":
    main()
