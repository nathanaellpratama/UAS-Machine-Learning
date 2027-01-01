"""Tugas 1: urutan transaksi untuk antrean pemeriksaan fraud (250 per hari).

Data dibaca per file, setiap fitur diringkas ke paling banyak 255 bin (uint8) dengan batas
bin dari sampel train. Matriks penuh float32 (10,24 GB) tidak pernah dibuat.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import ABU, HASIL, REPO, SEED, THREADS, WARNA, Ukur, argumen, gaya, hardware, koma, log, simpan_json, simpan_tabel

BAGIAN = {"train": range(1, 17), "validation": range(17, 19), "test": range(19, 21)}
N_FILE = 250_000
META = ["event_id", "day", "second", "account_id", "merchant_id", "device_id"]
KAPASITAS = 250
SINYAL = [f"signal_{i:02d}" for i in range(1, 17)]
KATEGORI = ["channel", "transaction_type", "funding_source", "currency", "checkout_mode", "auth_method", "region",
            "origin_app", "home_region", "language", "preferred_channel", "account_group", "membership",
            "merchant_category", "merchant_region", "merchant_segment", "merchant_group", "provider", "os", "browser",
            "brand", "network_type", "network_zone", "entry_point"]


def bagian_file(i: int) -> str:
    return "train" if i <= 16 else "validation" if i <= 18 else "test"


def berkas(data_dir, i: int) -> Path:
    return Path(data_dir) / "fraud" / bagian_file(i) / f"part-{i:03d}.parquet"


def daftar_fitur(data_dir) -> tuple[list[str], list[str]]:
    k = pd.read_csv(Path(data_dir) / "fraud" / "fitur.csv")
    riwayat = k["group"].str.startswith("Riwayat")
    dasar, hist = k.loc[~riwayat, "feature"].tolist(), k.loc[riwayat, "feature"].tolist()
    assert len(dasar) == 80 and len(hist) == 432 and not set(META) & set(dasar + hist)
    return dasar, hist


# ---------------------------------------------------------------- metrik
def antrean(event_id, day, skor, kapasitas=KAPASITAS) -> np.ndarray:
    """True untuk `kapasitas` skor tertinggi per hari; seri diputus event_id terkecil."""
    urut = np.lexsort((event_id, -np.asarray(skor, "float64"), day))
    d = np.asarray(day)[urut]
    awal = np.r_[0, np.flatnonzero(np.diff(d)) + 1]
    peringkat = np.arange(len(d)) - np.repeat(awal, np.diff(np.r_[awal, len(d)]))
    pilih = np.zeros(len(d), bool)
    pilih[urut[peringkat < kapasitas]] = True
    return pilih


def nilai(m: pd.DataFrame, skor, kapasitas=KAPASITAS) -> dict:
    """Recall dan precision pada antrean harian setelah semua hari digabung, plus AP."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = m["is_fraud"].to_numpy()
    q = antrean(m["event_id"].to_numpy(), m["day"].to_numpy(), skor, kapasitas)
    return {"recall_250": y[q].sum() / y.sum(), "precision_250": y[q].mean(),
            "ap": average_precision_score(y, skor), "auc": roc_auc_score(y, skor)}


# ---------------------------------------------------------------- riwayat buatan sendiri
def sebelum(kunci, waktu, nilai_=None):
    """Untuk tiap baris: banyak kejadian, jumlah `nilai_`, dan waktu terakhir pada kunci yang sama
    dengan waktu STRIKTLY lebih kecil. Kejadian pada detik yang sama tidak ikut dihitung."""
    n = len(kunci)
    urut = np.lexsort((waktu, kunci))
    k, t = kunci[urut], waktu[urut]
    i = np.arange(n)
    grup = np.r_[True, k[1:] != k[:-1]]
    seri = grup | np.r_[True, t[1:] != t[:-1]]
    g0 = np.maximum.accumulate(np.where(grup, i, 0))
    s0 = np.maximum.accumulate(np.where(seri, i, 0))
    banyak = np.empty(n, "int32")
    banyak[urut] = s0 - g0
    akhir = np.full(n, -1, "int64")
    akhir[urut] = np.where(s0 > g0, t[np.maximum(s0 - 1, 0)], -1)
    if nilai_ is None:
        return banyak, akhir
    c = np.r_[0.0, np.cumsum(nilai_[urut], dtype="float64")]
    jumlah = np.empty(n, "float64")
    jumlah[urut] = c[s0] - c[g0]
    return banyak, akhir, jumlah


def jendela(kunci, waktu, lebar, nilai_=None):
    """Banyak kejadian (atau jumlah `nilai_`) pada kunci yang sama di rentang [t - lebar, t)."""
    _, kode = np.unique(kunci, return_inverse=True)
    skala = int(waktu.max()) + 1
    g = kode.astype("int64") * skala
    urut = np.argsort(g + waktu, kind="stable")
    s = (g + waktu)[urut]
    kiri = np.searchsorted(s, g + np.maximum(waktu - lebar, 0), "left")
    kanan = np.searchsorted(s, g + waktu, "left")
    if nilai_ is None:
        return kanan - kiri
    c = np.r_[0.0, np.cumsum(np.asarray(nilai_, "float64")[urut])]
    return c[kanan] - c[kiri]


URUTAN = ["detik_sejak_akun", "detik_sejak_perangkat", "detik_sejak_merchant", "akun_perangkat_30h", "akun_merchant_30h",
          "perangkat_merchant_30h", "akun_baru_di_perangkat_30h", "perangkat_baru_di_akun_30h", "z_nominal_akun", "z_nominal_merchant",
          "porsi_perangkat_ini_30h"]
LEBAR = 30 * 86_400


def fitur_urutan(akun, merchant, perangkat, waktu, nominal) -> np.ndarray:
    """Riwayat buatan sendiri, berhenti tepat sebelum transaksi yang dinilai. Tidak memakai label.

    Hitungan memakai jendela 30 hari. Hitungan kumulatif sejak hari 1 terus membesar sehingga
    sebarannya di validasi berbeda dari train.
    """
    akun, merchant, perangkat = (np.asarray(v, "int64") for v in (akun, merchant, perangkat))
    waktu = np.asarray(waktu, "int64")
    la = np.log1p(np.asarray(nominal, "float64"))
    besar = 10**8
    n_a, t_a, s_a = sebelum(akun, waktu, la)
    _, _, s2_a = sebelum(akun, waktu, la * la)
    n_m, t_m, s_m = sebelum(merchant, waktu, la)
    _, _, s2_m = sebelum(merchant, waktu, la * la)
    _, t_d = sebelum(perangkat, waktu)
    ad = akun * besar + perangkat
    n_ad = jendela(ad, waktu, LEBAR)
    baru = sebelum(ad, waktu)[0] == 0  # pasangan akun-perangkat yang pertama kali terlihat

    def lama(t):
        return np.where(t >= 0, waktu - t, -1)

    def z(n, s, s2):
        rata = (s + 5 * 11.5) / (n + 5)
        ragam = np.maximum((s2 + 5 * (11.5**2 + 1)) / (n + 5) - rata**2, 0.05)
        return (la - rata) / np.sqrt(ragam)

    F = [lama(t_a), lama(t_d), lama(t_m), n_ad, jendela(akun * besar + merchant, waktu, LEBAR),
         jendela(perangkat * besar + merchant, waktu, LEBAR), jendela(perangkat, waktu, LEBAR, baru), jendela(akun, waktu, LEBAR, baru),
         z(n_a, s_a, s2_a), z(n_m, s_m, s2_m), (n_ad + 0.5) / (jendela(akun, waktu, LEBAR) + 1.0)]
    return np.stack([np.asarray(f, "float32") for f in F], 1)


TURUNAN = ["nominal_per_acuan", "nominal_per_keranjang", "nominal_per_batas", "nominal_per_rata_akun_30h",
           "nominal_per_rata_toko_30h", "laju_akun", "laju_perangkat", "laju_toko", "perangkat_vs_akun_30h",
           "porsi_tamu_akun_30h", "porsi_tamu_perangkat_30h", "sinyal_hilang", "sinyal_rata", "sinyal_maks"]


def fitur_turunan(d: pd.DataFrame) -> np.ndarray:
    """Rasio dari kolom baris yang sama; semua bahannya diketahui saat transaksi terjadi."""
    f = {k: d[k].to_numpy().astype("float32") for k in
         ["amount_rp", "reference_amount_rp", "basket_ref_rp", "limit_rp", "acct_30d_txn", "acct_30d_value_k",
          "shop_30d_txn", "shop_30d_value_k", "acct_1d_txn", "dev_1d_txn", "shop_1d_txn", "dev_30d_txn",
          "acct_30d_new_device", "dev_30d_new_device"]}
    s = d[SINYAL].to_numpy().astype("float32")
    hilang = s < 0
    s[hilang] = np.nan
    a = f["amount_rp"]
    rata = np.nan_to_num(np.nanmean(np.where(hilang.all(1)[:, None], 0, s), 1))
    maks = np.nanmax(np.where(hilang.all(1)[:, None], 0, s), 1)
    return np.stack([
        a / (f["reference_amount_rp"] + 1), a / (f["basket_ref_rp"] + 1), a / (f["limit_rp"] + 1),
        a / 1000 / ((f["acct_30d_value_k"] + 100) / (f["acct_30d_txn"] + 1)),
        a / 1000 / ((f["shop_30d_value_k"] + 100) / (f["shop_30d_txn"] + 1)),
        (f["acct_1d_txn"] + 0.1) / (f["acct_30d_txn"] / 30 + 0.1), (f["dev_1d_txn"] + 0.1) / (f["dev_30d_txn"] / 30 + 0.1),
        (f["shop_1d_txn"] + 0.1) / (f["shop_30d_txn"] / 30 + 0.1), (f["dev_30d_txn"] + 1) / (f["acct_30d_txn"] + 1),
        f["acct_30d_new_device"] / (f["acct_30d_txn"] + 1), f["dev_30d_new_device"] / (f["dev_30d_txn"] + 1),
        hilang.sum(1), rata, maks], 1).astype("float32")


# ---------------------------------------------------------------- cache ber-bin
def muat_meta(data_dir, i: int) -> pd.DataFrame:
    kolom = META + (["is_fraud"] if i <= 18 else [])
    return pq.read_table(berkas(data_dir, i), columns=kolom).to_pandas()


def siapkan_cache(data_dir, work_dir, file_=range(1, 21), langkah_sampel=20) -> Path:
    """Tulis satu matriks uint8 per file: 80 + 432 + turunan + urutan. Batas bin dari train saja."""
    out = Path(work_dir) / "fraud" / "cache"
    out.mkdir(parents=True, exist_ok=True)
    dasar, hist = daftar_fitur(data_dir)
    nama = dasar + hist + TURUNAN + URUTAN
    file_ = list(file_)
    kurang = [i for i in file_ if not (out / f"bin_{i:03d}.npy").exists()]
    if not kurang:
        return out
    # 1. riwayat buatan sendiri membutuhkan urutan seluruh transaksi (hanya kolom ringkas)
    log("fraud: menghitung riwayat buatan sendiri")
    m = pd.concat([pq.read_table(berkas(data_dir, i), columns=META[1:] + ["amount_rp"]).to_pandas() for i in file_],
                  ignore_index=True)
    urutan = fitur_urutan(m["account_id"], m["merchant_id"], m["device_id"],
                          m["day"].to_numpy("int64") * 86_400 + m["second"].to_numpy(), m["amount_rp"])
    del m
    # 2. batas bin: kuantil dari setiap baris ke-20 pada file train
    log("fraud: batas bin dari sampel train")
    f_batas = out / "batas_bin.npz"
    if not f_batas.exists():
        contoh = []
        for j, i in enumerate(file_):
            if i > 16:
                continue
            d = pq.read_table(berkas(data_dir, i), columns=dasar + hist).to_pandas().iloc[::langkah_sampel]
            u = urutan[j * N_FILE:(j + 1) * N_FILE][::langkah_sampel]
            contoh.append(np.concatenate([d.to_numpy("float32"), fitur_turunan(d), u], 1))
        S = np.concatenate(contoh)
        del contoh
        batas = {}
        for j, k in enumerate(nama):
            unik = np.unique(S[:, j])
            if len(unik) > 254:
                unik = np.unique(np.quantile(S[:, j], np.linspace(0, 1, 255)).astype("float32"))
            batas[k] = ((unik[1:] + unik[:-1]) / 2).astype("float32")
        np.savez(f_batas, **batas)
        del S
    z = np.load(f_batas)
    batas = {k: z[k] for k in z.files}
    # 3. tulis per file
    from concurrent.futures import ThreadPoolExecutor

    for i in kurang:
        j = file_.index(i)
        d = pq.read_table(berkas(data_dir, i), columns=dasar + hist).to_pandas()
        X = np.empty((len(d), len(nama)), "uint8", order="F")
        tur, uru = fitur_turunan(d), urutan[j * N_FILE:(j + 1) * N_FILE]

        def satu(c):
            k = nama[c]
            v = d[k].to_numpy() if c < 512 else (tur[:, c - 512] if c < 512 + len(TURUNAN)
                                                  else uru[:, c - 512 - len(TURUNAN)])
            X[:, c] = np.searchsorted(batas[k], v.astype("float32"), side="right")

        with ThreadPoolExecutor(4) as ex:
            list(ex.map(satu, range(len(nama))))
        np.save(out / f"bin_{i:03d}.npy", X)
        muat_meta(data_dir, i).to_parquet(out / f"meta_{i:03d}.parquet")
        log("fraud: cache", i)
        del d, X
    (out / "nama_fitur.json").write_text(json.dumps(nama))
    return out


def meta(cache, file_) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(Path(cache) / f"meta_{i:03d}.parquet") for i in file_], ignore_index=True)


def nama_fitur(cache) -> list[str]:
    return json.loads((Path(cache) / "nama_fitur.json").read_text())


def matriks(cache, i, kolom) -> np.ndarray:
    idx = [nama_fitur(cache).index(k) for k in kolom]
    return np.asarray(np.load(Path(cache) / f"bin_{i:03d}.npy", mmap_mode="r")[:, idx])


# ---------------------------------------------------------------- model
def pakai_gpu() -> bool:
    import xgboost as xgb

    try:
        xgb.train({"device": "cuda", "verbosity": 0}, xgb.DMatrix(np.zeros((8, 2)), np.zeros(8)), 1)
        return bool(xgb.build_info().get("USE_CUDA"))
    except Exception:
        return False


def ambil_baris(y, i, frac, seed=SEED):
    """Undersampling hanya untuk kelas normal pada file latih; bobot 1/frac menjaga skala probabilitas."""
    if frac >= 1:
        return np.ones(len(y), bool), np.ones(len(y), "float32")
    m = (y == 1) | (np.random.default_rng(seed + i).random(len(y)) < frac)
    return m, np.where(y[m] == 1, 1.0, 1 / frac).astype("float32")


def data_latih(cache, file_, kolom, frac, seed=SEED):
    X, Y, W = [], [], []
    for i in file_:
        y = meta(cache, [i])["is_fraud"].to_numpy()
        m, w = ambil_baris(y, i, frac, seed)
        X.append(matriks(cache, i, kolom)[m])
        Y.append(y[m])
        W.append(w)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(W)


def latih_xgb(cache, file_, kolom, frac, gpu, ronde=1000, nominal=False, seed=SEED, **par):
    """`nominal=True` menandai kode kategori sebagai kategori; bawaannya pohon membelah menurut urutan kode."""
    import xgboost as xgb

    tipe = dict(feature_names=list(kolom), feature_types=["c" if nominal and k in KATEGORI else "q" for k in kolom])

    class Aliran(xgb.DataIter):
        def __init__(self):
            self.i = 0
            super().__init__()

        def next(self, masuk):
            if self.i == len(file_):
                return 0
            X, y, w = data_latih(cache, [file_[self.i]], kolom, frac, seed)
            masuk(data=X, label=y, weight=w, **tipe)
            self.i += 1
            return 1

        def reset(self):
            self.i = 0

    D = xgb.QuantileDMatrix(Aliran(), max_bin=256, enable_categorical=nominal)
    d = dict(objective="binary:logistic", max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.5, min_child_weight=50,
             reg_lambda=5, seed=seed, max_bin=256, device="cuda" if gpu else "cpu", nthread=THREADS)
    m = xgb.train({**d, **par}, D, ronde)
    n = D.num_row()

    def f(X):
        return m.predict(xgb.DMatrix(X, enable_categorical=nominal, **tipe))

    return f, m, n


def latih_lgb(cache, file_, kolom, frac, ronde=500, **par):
    import lightgbm as lgb

    X, y, w = data_latih(cache, file_, kolom, frac)
    d = dict(objective="binary", num_leaves=15, learning_rate=0.05, min_data_in_leaf=200, feature_fraction=0.5,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, seed=SEED, num_threads=THREADS, verbose=-1, max_bin=255,
             deterministic=True, force_row_wise=True)
    m = lgb.train({**d, **par}, lgb.Dataset(X, y, weight=w, feature_name=list(kolom)), ronde)
    return m.predict, m, len(y)


def latih_lr(cache, file_, kolom, frac, C=0.02, **_):
    """Regresi logistik. Kode kategori menjadi indikator; fitur lain menjadi skor normal dari kuantil train.
    Sinyal -1 diisi rata-rata (0) dan diberi kolom penanda sendiri."""
    from scipy.stats import norm
    from sklearn.linear_model import LogisticRegression

    X, y, w = data_latih(cache, file_, kolom, frac)
    num = [j for j, k in enumerate(kolom) if k not in KATEGORI]
    kat = [j for j, k in enumerate(kolom) if k in KATEGORI]
    peta = np.zeros((256, len(kolom)), "float32")
    for j in num:
        h = np.bincount(X[:, j], w, 256)
        sinyal = kolom[j] in SINYAL
        if sinyal:
            h[0] = 0
        q = (np.cumsum(h) - h / 2) / h.sum()
        z = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))
        mu = (z * h).sum() / h.sum()
        sd = np.sqrt((h * (z - mu) ** 2).sum() / h.sum()) + 1e-6
        peta[:, j] = (z - mu) / sd
        if sinyal:
            peta[0, j] = 0
    level = {j: np.flatnonzero(np.bincount(X[:, j], minlength=256) >= 200)[1:] for j in kat}

    def rancang(X):
        A = [np.stack([peta[X[:, j], j] for j in num], 1)]
        s = [j for j, k in enumerate(kolom) if k in SINYAL]
        if s:
            A.append((X[:, s] == 0).astype("float32"))
        for j in kat:
            A.append((X[:, [j]] == level[j][None]).astype("float32"))
        return np.concatenate(A, 1)

    m = LogisticRegression(C=C, max_iter=300, tol=1e-3).fit(rancang(X), y, sample_weight=w)
    return (lambda Z: m.predict_proba(rancang(Z))[:, 1]), m, len(y)


LATIH = {"XGBoost": latih_xgb, "LightGBM": latih_lgb, "Regresi logistik": latih_lr}


def latih_dan_skor(cache, algo, latih, uji, kolom, frac, gpu, **par):
    if algo == "XGBoost":
        par["gpu"] = gpu
    with Ukur(f"fraud {algo} {len(kolom)} fitur frac={frac}", gpu and algo == "XGBoost") as u:
        f, m, n = LATIH[algo](cache, list(latih), kolom, frac, **par)
    p = np.concatenate([f(matriks(cache, i, kolom)) for i in uji]).astype("float64")
    return p, {"detik": u.detik, "ram_mb": u.puncak_mb, "vram_mb": u.vram_mb, "baris_latih": n, "jumlah_fitur": len(kolom)}, m


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def gabung(daftar):
    r = np.mean([logit(p) for p in daftar], 0)
    return 1 / (1 + np.exp(-r))


def kalibrasi(p, y):
    """Platt: regresi logistik satu variabel pada logit skor di luar data latih. Naik terus, jadi urutan antrean tidak berubah."""
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
    a, b = float(m.intercept_[0]), float(m.coef_[0, 0])
    assert b > 0
    return (lambda q: 1 / (1 + np.exp(-(a + b * logit(q))))), {"geser": a, "kemiringan": b}


def bootstrap_hari(m, skor: dict, acuan, n=1000):
    """Ambil ulang hari validasi; selang 95% untuk recall dan untuk selisih terhadap `acuan`."""
    hari = np.unique(m["day"])
    y = m["is_fraud"].to_numpy()
    pos = np.array([y[m["day"] == d].sum() for d in hari])
    kena = {k: np.array([y[(m["day"] == d).to_numpy() & q].sum() for d in hari]) for k, q in
            ((k, antrean(m["event_id"].to_numpy(), m["day"].to_numpy(), p)) for k, p in skor.items())}
    idx = np.random.default_rng(SEED).integers(0, len(hari), (n, len(hari)))
    r = {k: v[idx].sum(1) / pos[idx].sum(1) for k, v in kena.items()}
    q = lambda v: np.quantile(v, [.025, .975])
    return pd.DataFrame([{"model": k, "recall_bawah": q(v)[0], "recall_atas": q(v)[1], "selisih": (v - r[acuan]).mean(),
                          "selisih_bawah": q(v - r[acuan])[0], "selisih_atas": q(v - r[acuan])[1]} for k, v in r.items()])


PASANGAN = [  # pertanyaan, model A, model B; yang dilaporkan recall A - recall B pada hari yang sama
    ("menambah 432 riwayat, regresi logistik", "Regresi logistik | 80 + 432 riwayat", "Regresi logistik | 80 transaksi + profil, normal 5%"),
    ("menambah 432 riwayat, LightGBM", "LightGBM | 80 + 432 riwayat", "LightGBM | 80 transaksi + profil, normal 10%"),
    ("menambah 432 riwayat, XGBoost", "XGBoost | 80 + 432 riwayat", "XGBoost | 80 transaksi + profil"),
    ("hanya 432 riwayat vs 80 fitur", "XGBoost | 432 riwayat saja", "XGBoost | 80 transaksi + profil"),
    ("60 fitur terpilih vs 512 fitur", "XGBoost | 60 terpilih", "XGBoost | 80 + 432 riwayat"),
    ("100 fitur terpilih vs 512 fitur", "XGBoost | 100 terpilih", "XGBoost | 80 + 432 riwayat"),
    ("kode kategori nominal vs berurutan", "XGBoost | 80 fitur, kode kategori nominal", "XGBoost | 80 transaksi + profil"),
    ("undersampling 20% vs semua baris normal", "XGBoost | 80 transaksi + profil", "XGBoost | 80 fitur, tanpa undersampling"),
    ("XGBoost vs regresi logistik, 80 fitur", "XGBoost | 80 transaksi + profil", "Regresi logistik | 80 transaksi + profil")]


def beda_berpasangan(m, skor, folder):
    """Selisih recall antar dua model dengan selang 95% dari pengambilan ulang hari yang sama."""
    baris = []
    for tanya, a, b in PASANGAN:
        t = bootstrap_hari(m, {a: skor[a], b: skor[b]}, b).set_index("model").loc[a]
        beda = nilai(m, skor[a])["recall_250"] - nilai(m, skor[b])["recall_250"]
        baris.append({"perbandingan": tanya, "model_a": a, "model_b": b, "selisih_recall": beda, "bawah": t["selisih_bawah"], "atas": t["selisih_atas"]})
    simpan_tabel(pd.DataFrame(baris), "fraud_beda_berpasangan.csv", folder)


# ---------------------------------------------------------------- alur lengkap
def audit(data_dir, cache, file_, folder):
    """Fraud rate per hari dan per bagian, serta uji ketiadaan sinyal."""
    from scipy.stats import chi2_contingency

    M = meta(cache, file_)
    hari = M.groupby("day")["is_fraud"].agg(["mean", "sum", "size"]).reset_index()
    hari["bagian"] = np.where(hari["day"] <= 160, "train", "validation")
    simpan_tabel(hari.rename(columns={"mean": "fraud_rate", "sum": "fraud", "size": "transaksi"}), "fraud_per_hari.csv", folder)
    b = M.assign(bagian=np.where(M["day"] <= 160, "train", "validation")).groupby("bagian")["is_fraud"].agg(["size", "sum", "mean"])
    t, v = b.loc["train"], b.loc["validation"]
    pg = (t["sum"] + v["sum"]) / (t["size"] + v["size"])
    z = (v["mean"] - t["mean"]) / np.sqrt(pg * (1 - pg) * (1 / t["size"] + 1 / v["size"]))
    simpan_tabel(b.reset_index().rename(columns={"size": "transaksi", "sum": "fraud", "mean": "fraud_rate"}).assign(z_beda=z),
                 "fraud_rate_bagian.csv", folder)
    # -1: tabel kontingensi hilang x fraud di train
    n = {s: np.zeros((2, 2)) for s in SINYAL}
    rata = {s: np.zeros((2, 2)) for s in SINYAL}
    hv = {s: np.zeros(2) for s in SINYAL}
    for i in file_:
        d = pq.read_table(berkas(data_dir, i), columns=SINYAL + ["is_fraud"]).to_pandas()
        y = d["is_fraud"].to_numpy()
        for s in SINYAL:
            h = d[s].to_numpy() == -1
            if i <= 16:
                n[s] += np.bincount(h * 2 + y, minlength=4).reshape(2, 2)
                rata[s] += [[d[s].to_numpy()[~h & (y == c)].sum(dtype=float), (~h & (y == c)).sum()] for c in (0, 1)]
            else:
                hv[s] += [h.sum(), len(h)]
    simpan_tabel(pd.DataFrame([{"sinyal": s, "persen_hilang_train": 100 * n[s][1].sum() / n[s].sum(),
                                "persen_hilang_validasi": 100 * hv[s][0] / max(hv[s][1], 1),
                                "fraud_rate_hilang": n[s][1, 1] / n[s][1].sum(), "fraud_rate_ada": n[s][0, 1] / n[s][0].sum(),
                                "p_value": chi2_contingency(n[s])[1], "rata_normal": rata[s][0, 0] / rata[s][0, 1],
                                "rata_fraud": rata[s][1, 0] / rata[s][1, 1]} for s in SINYAL]), "fraud_sinyal_hilang.csv", folder)


def cocokkan_riwayat(data_dir, cache, file_, uji, folder):
    """Bandingkan fungsi `jendela` buatan sendiri dengan kolom riwayat bawaan pada seluruh baris validasi."""
    M = meta(cache, file_)
    waktu = M["day"].to_numpy("int64") * 86_400 + M["second"].to_numpy("int64")
    akhir = np.zeros(len(M), bool)
    akhir[-N_FILE * len(uji):] = True
    asli = pd.concat([pq.read_table(berkas(data_dir, i), columns=["acct_30d_txn", "dev_7d_txn"]).to_pandas() for i in uji])
    baris = []
    for k, kunci, hari in (("acct_30d_txn", "account_id", 30), ("dev_7d_txn", "device_id", 7)):
        kami = jendela(M[kunci].to_numpy("int64"), waktu, hari * 86_400)[akhir]
        baris.append({"kolom": k, "baris": len(kami), "persen_sama": 100 * (kami == asli[k].to_numpy()).mean(),
                      "selisih_maksimum": np.abs(kami - asli[k].to_numpy()).max()})
    simpan_tabel(pd.DataFrame(baris), "fraud_cocok_riwayat.csv", folder)


ULANG = ["XGBoost | 80 transaksi + profil", "XGBoost | 80 fitur, kode kategori nominal", "XGBoost | 80 + 432 riwayat"]
SEED_ULANG = (SEED, 142, 242, 342, 442)
SETELAN = {"kedalaman 2, eta 0,15": dict(max_depth=2, eta=.15), "kedalaman 3, eta 0,1": dict(max_depth=3, eta=.1),
           "kedalaman 4, eta 0,05": dict(), "kedalaman 6, eta 0,05": dict(max_depth=6, ronde=600)}


def pilih(tab: pd.DataFrame) -> str:
    """Recall@250 tertinggi; kandidat dalam 0,5% relatif dianggap hampir seri dan diputus dengan AP."""
    t = tab[tab["recall_250"] >= tab["recall_250"].max() * 0.995]
    return t.sort_values("ap", ascending=False)["model"].iloc[0]


def utama(args, folder=None, keluaran=None):
    folder, keluaran = Path(folder or HASIL), Path(keluaran or REPO)
    kerja = Path(args.work_dir) / ("sampel" if args.sample else "")
    TR, VA, TE = ([14, 15, 16], [17], [19]) if args.sample else (list(range(1, 17)), [17, 18], [19, 20])
    ronde = dict(ronde=60) if args.sample else {}
    with Ukur("fraud: cache") as uc:
        cache = siapkan_cache(args.data_dir, kerja, TR + VA + TE)
    gpu = pakai_gpu()
    hw, hw_cpu = hardware(gpu), hardware()
    dasar, hist = daftar_fitur(args.data_dir)
    buatan = TURUNAN + URUTAN
    audit(args.data_dir, cache, TR + VA, folder)
    cocokkan_riwayat(args.data_dir, cache, TR + VA, VA, folder)
    V = meta(cache, VA)

    # 1. tuning di dalam train: dua lipatan waktu maju
    lipat = [(TR[:-4], TR[-4:-2]), (TR[:-2], TR[-2:])] if not args.sample else [(TR[:-1], TR[-1:])]
    baris = []
    for nama, par in SETELAN.items():
        for j, (a, b) in enumerate(lipat):
            p, info, _ = latih_dan_skor(cache, "XGBoost", a, b, dasar, 0.2, gpu, **{**par, **ronde})
            baris.append({"setelan": nama, "lipatan": j + 1, **nilai(meta(cache, b), p), "detik": info["detik"]})
    t = pd.DataFrame(baris).groupby("setelan", sort=False)[["recall_250", "ap", "auc", "detik"]].mean().reset_index()
    simpan_tabel(t, "fraud_tuning.csv", folder)
    par = SETELAN[t.sort_values(["recall_250"], ascending=False)["setelan"].iloc[0]]
    log("fraud: setelan", par)

    # 2. seleksi fitur hanya dari train: gain model penuh, lalu peringkat
    kolom = dasar + hist + buatan
    skor, info, model = {}, {}, {}

    def coba(nama, algo, kol, frac, **pp):
        skor[nama], info[nama], model[nama] = latih_dan_skor(cache, algo, TR, VA, kol, frac, gpu, **{**pp, **ronde})
        info[nama].update(algoritma=algo, fitur=nama.split("| ")[1], porsi_normal=frac)
        log(nama, {k: round(float(v), 4) for k, v in nilai(V, skor[nama]).items()})

    coba("XGBoost | semua + buatan sendiri", "XGBoost", kolom, 0.2, **par)
    g = pd.Series(model["XGBoost | semua + buatan sendiri"].get_score(importance_type="total_gain")).reindex(kolom).fillna(0)
    g = (g / g.sum()).sort_values(ascending=False)
    grup = {**{k: "transaksi/profil" for k in dasar}, **{k: "riwayat" for k in hist}, **{k: "buatan sendiri" for k in buatan}}
    simpan_tabel(pd.DataFrame({"fitur": g.index, "grup": [grup[k] for k in g.index], "porsi_gain": g.values}).head(100),
                 "fraud_fitur_terpilih.csv", folder)
    atas60, atas100 = list(g.index[:60]), list(g.index[:100])

    # 3. kandidat, semuanya pada baris validasi yang sama
    coba("Regresi logistik | 80 transaksi + profil", "Regresi logistik", dasar, 0.1)
    coba("Regresi logistik | 80 + 432 riwayat", "Regresi logistik", dasar + hist, 0.05)
    coba("Regresi logistik | 100 terpilih", "Regresi logistik", atas100, 0.1)
    coba("Regresi logistik | 80 transaksi + profil, normal 5%", "Regresi logistik", dasar, 0.05)  # porsi sama dengan model 512 fitur
    coba("LightGBM | 80 transaksi + profil", "LightGBM", dasar, 0.2)
    coba("LightGBM | 80 transaksi + profil, normal 10%", "LightGBM", dasar, 0.1)
    coba("LightGBM | 80 + 432 riwayat", "LightGBM", dasar + hist, 0.1)
    coba("LightGBM | 100 terpilih", "LightGBM", atas100, 0.2)
    coba("XGBoost | 80 transaksi + profil", "XGBoost", dasar, 0.2, **par)
    coba("XGBoost | 80 + 432 riwayat", "XGBoost", dasar + hist, 0.2, **par)
    coba("XGBoost | 432 riwayat saja", "XGBoost", hist, 0.2, **par)
    coba("XGBoost | 60 terpilih", "XGBoost", atas60, 0.2, **par)
    coba("XGBoost | 100 terpilih", "XGBoost", atas100, 0.2, **par)
    coba("XGBoost | 80 fitur, tanpa undersampling", "XGBoost", dasar, 1.0, **par)
    coba("XGBoost | 100 terpilih, tanpa undersampling", "XGBoost", atas100, 1.0, **par)
    coba("XGBoost | 80 fitur, kode kategori nominal", "XGBoost", dasar, 0.2, nominal=True, **par)
    anggota = ["XGBoost | 100 terpilih, tanpa undersampling", "LightGBM | 100 terpilih", "Regresi logistik | 100 terpilih"]
    ens = "Rata-rata logit | 100 terpilih, 3 algoritma"
    skor[ens] = gabung([skor[k] for k in anggota])
    info[ens] = {"detik": sum(info[k]["detik"] for k in anggota), "ram_mb": max(info[k]["ram_mb"] for k in anggota), "vram_mb": info[anggota[0]]["vram_mb"],
                 "baris_latih": info[anggota[0]]["baris_latih"], "jumlah_fitur": 100, "algoritma": "Ensemble",
                 "fitur": "100 terpilih, 3 algoritma", "porsi_normal": 1.0}
    acuan = "Regresi logistik | 80 transaksi + profil"
    nominal = np.concatenate([pq.read_table(berkas(args.data_dir, i), columns=["amount_rp"])["amount_rp"].to_numpy() for i in VA])
    y = V["is_fraud"].to_numpy()
    baris = []
    for k, p in skor.items():
        q = antrean(V["event_id"].to_numpy(), V["day"].to_numpy(), p)
        baris.append({"model": k, **nilai(V, p), "recall_nominal": nominal[q & (y == 1)].sum() / nominal[y == 1].sum(), **info[k],
                      "hardware": hw if k.startswith(("XGB", "Rata")) else hw_cpu})
    tab = pd.DataFrame(baris).merge(bootstrap_hari(V, skor, acuan), on="model")
    beda_berpasangan(V, skor, folder)
    terpilih = pilih(tab)
    simpan_tabel(tab.sort_values("recall_250", ascending=False), "fraud_eksperimen.csv", folder)
    log("fraud: terpilih", terpilih)

    # 3b. derau pelatihan: seed model dan seed undersampling diganti, baris validasi tetap
    baris = []
    for k in ULANG:
        for sd in SEED_ULANG[:2] if args.sample else SEED_ULANG:
            s_ = skor[k] if sd == SEED else latih_dan_skor(cache, "XGBoost", TR, VA, {"XGBoost | 80 + 432 riwayat": dasar + hist}.get(k, dasar), 0.2, gpu,
                                                          **{**par, **ronde, "seed": sd, "nominal": "nominal" in k})[0]
            baris.append({"model": k, "seed": sd, **nilai(V, s_)})
    simpan_tabel(pd.DataFrame(baris), "fraud_ulang_seed.csv", folder)

    set_kolom = {"80 transaksi + profil": dasar, "80 fitur, tanpa undersampling": dasar, "80 fitur, kode kategori nominal": dasar,
                 "80 transaksi + profil, normal 5%": dasar, "80 transaksi + profil, normal 10%": dasar, "432 riwayat saja": hist,
                 "80 + 432 riwayat": dasar + hist, "semua + buatan sendiri": kolom, "60 terpilih": atas60}
    par_akhir = {"XGBoost": {**par, **ronde}, "LightGBM": ronde, "Regresi logistik": {}}

    def latih_terpilih(latih, uji, simpan=False):
        """Model terpilih dengan setelan yang sama, dilatih pada file `latih`, memberi skor pada file `uji`."""
        hasil, lama_ = [], 0.0
        for k in (anggota if terpilih == ens else [terpilih]):
            a = info[k]["algoritma"]
            pt, it, mt = latih_dan_skor(cache, a, latih, uji, set_kolom.get(info[k]["fitur"], atas100), info[k]["porsi_normal"], gpu,
                                        **par_akhir[a], **({"nominal": True} if "nominal" in k else {}))
            hasil.append(pt)
            lama_ += it["detik"]
            if simpan and hasattr(mt, "save_model"):
                mt.save_model(str(kerja / "fraud" / f"model_{a.replace(chr(32), chr(95))}.{'json' if a == 'XGBoost' else 'txt'}"))
        return (gabung(hasil) if len(hasil) > 1 else hasil[0]), lama_

    # 3c. kalibrasi: dipelajari dari 20 hari terakhir train dengan model yang belum melihat hari itu, lalu diperiksa di validasi
    a_, b_ = lipat[-1]
    kal, koef = kalibrasi(latih_terpilih(a_, b_)[0], meta(cache, b_)["is_fraud"].to_numpy())
    mentah, p = skor[terpilih], kal(skor[terpilih])

    # 4. antrean harian dan trade-off
    eid, hari = V["event_id"].to_numpy(), V["day"].to_numpy()
    q = antrean(eid, hari, p)
    assert np.array_equal(q, antrean(eid, hari, mentah))
    ph = V.assign(q=q, tp=q & (y == 1)).groupby("day").agg(fraud=("is_fraud", "sum"), diperiksa=("q", "sum"), tertangkap=("tp", "sum")).reset_index()
    ph["precision"], ph["recall"] = ph["tertangkap"] / ph["diperiksa"], ph["tertangkap"] / ph["fraud"]
    simpan_tabel(ph, "fraud_antrean_harian.csv", folder)
    nh = V["day"].nunique()
    baris = []
    for kap in (50, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 2000):
        for nama, s in (("terpilih", p), ("baseline", skor[acuan])):
            qk = antrean(eid, hari, s, kap)
            tp = int(y[qk].sum())
            baris.append({"kapasitas": kap, "skor": nama, "recall": tp / y.sum(), "precision": tp / qk.sum(),
                          "sah_diperiksa_per_hari": (qk.sum() - tp) / nh, "fraud_lolos_per_hari": (y.sum() - tp) / nh,
                          "nominal_lolos_juta_per_hari": nominal[(y == 1) & ~qk].sum() / nh / 1e6})
    simpan_tabel(pd.DataFrame(baris), "fraud_tradeoff.csv", folder)
    des = pd.qcut(pd.Series(p).rank(method="first"), 20, labels=False).to_numpy()
    simpan_tabel(pd.DataFrame({"kelompok": np.arange(1, 21), "rata_probabilitas": [p[des == j].mean() for j in range(20)],
                               "rata_sebelum_kalibrasi": [mentah[des == j].mean() for j in range(20)],
                               "fraud_rate": [y[des == j].mean() for j in range(20)]}), "fraud_kalibrasi.csv", folder)
    from sklearn.metrics import log_loss

    simpan_tabel(pd.DataFrame([{"skor": nm, "rata_semua": v.mean(), "rata_antrean": v[q].mean(), "aktual_semua": y.mean(), "aktual_antrean": y[q].mean(),
                                "log_loss": log_loss(y, v), **koef} for nm, v in (("sebelum kalibrasi", mentah), ("sesudah kalibrasi", p))]),
                 "fraud_kalibrasi_antrean.csv", folder)

    # 5. analisis error: satu false alarm dan satu fraud lolos
    penjelas = terpilih if info[terpilih]["algoritma"] == "XGBoost" else anggota[0]
    analisis_error(args.data_dir, cache, VA, V, p, q, nominal, model[penjelas], set_kolom.get(info[penjelas]["fitur"], atas100), folder)

    # 6. latih ulang train + validation, lalu prediksi test
    pt, detik = latih_terpilih(TR + VA, TE, simpan=True)
    kal_akhir, koef_akhir = kalibrasi(mentah, y)  # aturan yang sama, digeser ke 20 hari terakhir yang labelnya ada
    pt = kal_akhir(pt)
    T = meta(cache, TE)
    sub = pd.DataFrame({"event_id": T["event_id"], "probability": np.round(np.clip(pt, 0, 1), 10)})
    if not args.sample:
        acuan_id = pd.read_csv(Path(args.data_dir) / "fraud" / "sample_submission.csv", usecols=["event_id"])
        sub = acuan_id.merge(sub, on="event_id", how="left", validate="one_to_one")
        assert sub["probability"].notna().all() and len(sub) == 500_000
    keluaran.mkdir(parents=True, exist_ok=True)
    sub.to_csv(keluaran / "prediksi_klasifikasi.csv", index=False, lineterminator="\n")
    np.savez_compressed(kerja / "fraud" / "pred_val.npz", y=y, p=p, b=skor[acuan], day=hari)
    s = tab.set_index("model")
    simpan_json({"terpilih": terpilih, "baseline": acuan, "recall_model": s.loc[terpilih, "recall_250"],
                 "recall_baseline": s.loc[acuan, "recall_250"], "rata_prob_validasi": p.mean(), "rata_prob_test": pt.mean(),
                 "fraud_rate_validasi": y.mean(), "detik_cache": uc.detik, "detik_refit": detik, "gpu": gpu,
                 "recall_maksimum_teoretis": float(np.minimum(ph["fraud"], KAPASITAS).sum() / y.sum()),
                 "terbaik_ap": s["ap"].idxmax(), "terbaik_auc": s["auc"].idxmax(), "terbaik_nominal": s["recall_nominal"].idxmax(),
                 "setelan_xgb": par, "model_penjelas": penjelas, "kalibrasi_akhir": koef_akhir}, "fraud_ringkas.json", folder)
    gambar(folder)


def analisis_error(data_dir, cache, VA, V, p, q, nominal, model, kolom, folder):
    import xgboost as xgb

    y = V["is_fraud"].to_numpy()
    rank = V.assign(p=p).sort_values(["day", "p", "event_id"], ascending=[True, False, True]).groupby("day").cumcount() + 1
    rank = rank.sort_index().to_numpy()
    fa = np.flatnonzero(q & (y == 0))
    fn = np.flatnonzero(~q & (y == 1))
    i_fa = fa[np.argmax(p[fa])]  # transaksi sah dengan skor tertinggi
    i_fn = fn[np.argmax(nominal[fn])]  # fraud lolos dengan nominal terbesar
    dasar, hist = daftar_fitur(data_dir)
    X = np.concatenate([matriks(cache, i, kolom) for i in VA])
    mat = lambda A: xgb.DMatrix(A, feature_names=list(kolom), feature_types=model.feature_types, enable_categorical=True)
    kontrib = model.predict(mat(X[[i_fa, i_fn]]), pred_contribs=True)
    contoh = X[(y == 1)][:3000]
    rata_fraud = model.predict(mat(contoh), pred_contribs=True).mean(0)
    baris, ringkas = [], []
    for jenis, i, c in (("false alarm", i_fa, kontrib[0]), ("fraud lolos", i_fn, kontrib[1])):
        f, r = VA[i // N_FILE], i % N_FILE
        d = pq.read_table(berkas(data_dir, f)).slice(r, 1).to_pandas()
        assert int(d["event_id"].iloc[0]) == int(V["event_id"].iloc[i])
        nilai_ = {k: float(d[k].iloc[0]) for k in dasar + hist}
        nilai_.update(zip(TURUNAN, fitur_turunan(d)[0].astype(float)))
        ringkas.append({"jenis": jenis, "event_id": int(V["event_id"].iloc[i]), "hari": int(V["day"].iloc[i]),
                        "probabilitas": p[i], "peringkat_harian": int(rank[i]), "nominal_rp": int(nominal[i]),
                        **{k: nilai_[k] for k in ("reference_amount_rp", "guest_device", "pair_age_days", "account_location_match",
                                                  "currency", "session_seconds", "hour", "signal_01", "signal_05", "signal_09", "sinyal_rata", "sinyal_hilang")}})
        for j in np.argsort(-np.abs(c[:-1]))[:10]:
            baris.append({"jenis": jenis, "fitur": kolom[j], "nilai": nilai_.get(kolom[j], np.nan), "kontribusi_logit": c[j],
                          "kontribusi_rata_fraud": rata_fraud[j]})
    simpan_tabel(pd.DataFrame(ringkas), "fraud_contoh_error.csv", folder)
    simpan_tabel(pd.DataFrame(baris), "fraud_contoh_kontribusi.csv", folder)
    kel = {"tertangkap": q & (y == 1), "fraud lolos": ~q & (y == 1), "false alarm": q & (y == 0), "sah tidak diperiksa": ~q & (y == 0)}
    kunci = ["signal_01", "signal_05", "signal_09", "guest_device", "pair_age_days", "session_seconds", "amount_rp", "account_location_match"]
    d = pd.concat([pq.read_table(berkas(data_dir, i), columns=kunci).to_pandas() for i in VA], ignore_index=True)
    sinyal = [k for k in kunci if k in SINYAL]
    d[sinyal] = d[sinyal].where(d[sinyal] >= 0)  # -1 berarti tidak tersedia, jadi tidak ikut dirata-ratakan
    simpan_tabel(pd.DataFrame([{"kelompok": k, "transaksi": int(m.sum()), "nominal_total_juta": nominal[m].sum() / 1e6,
                                "peringkat_median": np.median(rank[m]), **{c: d.loc[m, c].mean() for c in kunci}} for k, m in kel.items()]),
                 "fraud_profil_error.csv", folder)
    dekat = (rank > 250) & (rank <= 500)
    simpan_tabel(pd.DataFrame([{"kelompok": "peringkat 1-250", "fraud": int(y[q].sum()), "nominal_juta": nominal[q & (y == 1)].sum() / 1e6},
                               {"kelompok": "peringkat 251-500", "fraud": int(y[dekat].sum()), "nominal_juta": nominal[dekat & (y == 1)].sum() / 1e6},
                               {"kelompok": "peringkat > 500", "fraud": int(y[rank > 500].sum()), "nominal_juta": nominal[(rank > 500) & (y == 1)].sum() / 1e6}]),
                 "fraud_metrik_menyesatkan.csv", folder)


def gambar(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gaya()
    folder = Path(folder)
    h = pd.read_csv(folder / "fraud_per_hari.csv")
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.plot(h["day"], 100 * h["fraud_rate"], color="#b6d5f8", lw=1, label="Harian")
    ax.plot(h["day"], 100 * h["fraud_rate"].rolling(10, center=True, min_periods=5).mean(), color=WARNA[0], lw=2, label="Rata-rata 10 hari")
    ax.axvline(160.5, color=WARNA[1], ls="--", lw=1.2)
    ax.text(161.5, ax.get_ylim()[0] + .02, "validasi", color=WARNA[1], fontsize=8)
    ax.set_xlabel("Hari")
    ax.set_ylabel("Fraud rate (%)")
    ax.yaxis.set_major_formatter(koma(2))
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0))
    fig.savefig(folder / "fraud_rate_harian.png")
    plt.close(fig)
    t = pd.read_csv(folder / "fraud_tradeoff.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for nama, w in (("terpilih", WARNA[0]), ("baseline", ABU)):
        u = t[t["skor"] == nama]
        ax[0].plot(u["kapasitas"], 100 * u["recall"], color=w, marker="o", ms=3, label=nama)
        ax[1].plot(u["sah_diperiksa_per_hari"], u["fraud_lolos_per_hari"], color=w, marker="o", ms=3, label=nama)
    ax[0].axvline(250, color=WARNA[1], ls="--", lw=1.2)
    ax[0].set_xlabel("Kapasitas pemeriksaan per hari")
    ax[0].set_ylabel("Recall (%)")
    ax[1].set_xlabel("Transaksi sah diperiksa per hari")
    ax[1].set_ylabel("Fraud lolos per hari")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "fraud_tradeoff.png")
    plt.close(fig)


if __name__ == "__main__":
    a = argumen(__doc__).parse_args()
    if a.sample:
        utama(a, Path(a.work_dir) / "sampel" / "hasil", Path(a.work_dir) / "sampel")
    else:
        utama(a)
