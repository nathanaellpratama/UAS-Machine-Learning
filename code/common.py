"""Fungsi bersama: argumen, log, pengukur waktu dan memori, penyimpanan tabel."""
from __future__ import annotations

import argparse
import json
import os
import platform
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

SEED = 42
KODE = Path(__file__).resolve().parent
REPO = KODE.parent
HASIL = KODE / "hasil"
# palet kategorikal yang sudah divalidasi untuk buta warna; abu-abu khusus baseline
WARNA = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ABU = "#8a8a8a"
THREADS = max(1, min(10, (os.cpu_count() or 2) - 2))


def log(*pesan):
    print(time.strftime("%H:%M:%S"), *pesan, flush=True)


class Ukur:
    """Catat durasi dan puncak memori selama blok `with`.

    `puncak_mb` adalah RAM seluruh proses (RSS), termasuk data yang sudah dimuat sebelumnya; `puncak_mb - awal_mb`
    adalah tambahannya. Dengan gpu=True, `vram_mb` mencatat tambahan memori GPU menurut nvidia-smi.
    """

    def __init__(self, nama="", gpu=False):
        self.nama, self.gpu, self.vram_mb = nama, gpu, float("nan")

    def __enter__(self):
        self._p = psutil.Process()
        self.awal_mb = self._p.memory_info().rss / 2**20
        self.puncak_mb = self.awal_mb
        self._henti = threading.Event()
        self._t = [threading.Thread(target=self._pantau, daemon=True)]
        if self.gpu:
            self._v = [memori_gpu()]
            self._t.append(threading.Thread(target=self._pantau_gpu, daemon=True))
        for t in self._t:
            t.start()
        self.t0 = time.perf_counter()
        return self

    def _pantau(self):
        while not self._henti.wait(0.05):
            self.puncak_mb = max(self.puncak_mb, self._p.memory_info().rss / 2**20)

    def _pantau_gpu(self):
        while not self._henti.wait(0.3):
            self._v.append(memori_gpu())

    def __exit__(self, *galat):
        self.detik = time.perf_counter() - self.t0
        self._henti.set()
        for t in self._t:
            t.join()
        if self.gpu:
            self.vram_mb = max(self._v) - self._v[0]
        self.puncak_mb = max(self.puncak_mb, self._p.memory_info().rss / 2**20)
        if self.nama and galat[0] is None:
            log(f"{self.nama}: {self.detik:.1f} dtk, puncak RAM {self.puncak_mb:.0f} MB")


def hardware(gpu: bool = False) -> str:
    cpu = platform.processor() or platform.machine()
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    ram = psutil.virtual_memory().total / 2**30
    return f"{cpu}, RAM {ram:.0f} GB" + (f", {nama_gpu()}" if gpu else "")


def memori_gpu() -> float:
    """Memori GPU yang terpakai (MB) oleh semua proses; NaN kalau nvidia-smi tidak ada."""
    import subprocess

    try:
        return float(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=20).stdout.split()[0])
    except Exception:
        return float("nan")


def nama_gpu() -> str:
    import subprocess

    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:
        return ""


def simpan_tabel(df: pd.DataFrame, nama: str, folder: Path | None = None) -> Path:
    folder = Path(folder or HASIL)
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / nama, index=False, float_format="%.6g", encoding="utf-8", lineterminator="\n")
    log("tabel", nama, df.shape)
    return folder / nama


def simpan_json(isi: dict, nama: str, folder: Path | None = None):
    folder = Path(folder or HASIL)
    folder.mkdir(parents=True, exist_ok=True)

    def ubah(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    (folder / nama).write_text(json.dumps(isi, indent=1, ensure_ascii=False, default=ubah), encoding="utf-8")


def argumen(deskripsi: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=deskripsi)
    p.add_argument("--data-dir", default=str(REPO.parent / "data"), help="folder berisi ritel/, fraud/, segmentasi/")
    p.add_argument("--work-dir", default=str(REPO.parent / "work"), help="folder cache, model, dan log")
    p.add_argument("--sample", action="store_true", help="uji cepat dengan sebagian data; tidak menulis hasil akhir")
    return p


def koma(desimal: int):
    """Format angka sumbu dengan koma desimal."""
    return lambda v, _=None: f"{v:.{desimal}f}".replace(".", ",")


def gaya():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": .7, "axes.axisbelow": True, "figure.dpi": 110,
                         "savefig.dpi": 180, "savefig.bbox": "tight", "axes.edgecolor": "#888888", "legend.fontsize": 8})
