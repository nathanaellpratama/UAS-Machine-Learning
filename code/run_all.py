"""Satu perintah untuk menghasilkan ulang semua tabel laporan dan ketiga CSV.

    python code/run_all.py --data-dir ../data --work-dir ../work

--task ritel|fraud|segmentasi menjalankan satu tugas. --sample menguji alur dengan sebagian data
dan menulis ke <work-dir>/sampel saja. Tiap tugas berjalan di proses sendiri agar memori dilepas.
"""
from __future__ import annotations

import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from common import HASIL, KODE, argumen, hardware, log, simpan_json

TUGAS = ["ritel", "fraud", "segmentasi"]
PAKET = ["numpy", "pandas", "pyarrow", "scikit-learn", "lightgbm", "xgboost", "scipy", "matplotlib"]


def main():
    p = argumen(__doc__)
    p.add_argument("--task", choices=TUGAS, action="append", help="boleh diulang; bawaan: semua tugas")
    a = p.parse_args()
    durasi = {}
    for t in a.task or TUGAS:
        log(f"=== {t} ===")
        t0 = time.perf_counter()
        perintah = [sys.executable, "-W", "ignore", str(KODE / f"{t}.py"), "--data-dir", a.data_dir, "--work-dir", a.work_dir]
        kode = subprocess.run(perintah + (["--sample"] if a.sample else [])).returncode
        if kode:
            sys.exit(f"Tugas {t} gagal dengan exit code {kode}.")
        durasi[t] = round(time.perf_counter() - t0, 1)
    folder = Path(a.work_dir) / "sampel" / "hasil" if a.sample else HASIL
    if not a.task:
        simpan_json({"python": platform.python_version(), "sistem": platform.platform(), "hardware": hardware(True),
                     "paket": {k: version(k) for k in PAKET}, "durasi_detik": durasi}, "lingkungan.json", folder)
    log("selesai", durasi)


if __name__ == "__main__":
    main()
