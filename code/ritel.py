"""Tugas 2: perkiraan penjualan ritel empat pekan dari satu titik waktu (cutoff).

Konvensi: pekan diberi indeks 0..155 (0 = 3 Jan 2022). `cutoff` = c berarti penjualan
pekan 0..c-1 sudah diketahui dan targetnya pekan c..c+3. Validasi c=148, test c=152.
Panel lengkap (32.000 pasangan x 156 pekan), jadi data disimpan sebagai matriks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common import ABU, HASIL, REPO, SEED, THREADS, WARNA, Ukur, argumen, gaya, hardware, koma, log, simpan_json, simpan_tabel

N_PEKAN, H = 156, 4
C_VALID, C_TEST = 148, 152
C_TUNING = (96, 100, 140, 144)  # Nov 2023, Des 2023, Sep 2024, Okt 2024: semua di dalam train
C_DESEMBER = 100
AWAL_ORIGIN = 60  # perlu 52 + 8 pekan riwayat untuk indeks musiman
KOLOM = ["awal_pekan", "cabang", "produk", "kategori", "harga_normal_rp", "diskon_persen",
         "pajangan_utama", "acara_cabang"]
DISKON = np.array([0, 5, 10, 15, 20, 25, 30])


# ---------------------------------------------------------------- data
def muat(data_dir, work_dir) -> dict:
    """Baca ketiga CSV menjadi matriks pasangan x pekan. `id` hanya dipakai untuk submission."""
    simpan = Path(work_dir) / "ritel" / "panel.npz"
    if not simpan.exists():
        root = Path(data_dir) / "ritel"
        bagian = []
        for nama in ("train", "validation", "test"):
            pakai = KOLOM + (["unit"] if nama != "test" else ["id"])
            d = pd.read_csv(root / f"{nama}.csv", usecols=pakai, parse_dates=["awal_pekan"],
                            dtype={"cabang": "category", "produk": "category", "kategori": "category"})
            d["bagian"] = nama
            for k in ("cabang", "produk", "kategori"):
                d[k] = d[k].astype(str)
            bagian.append(d)
        d = pd.concat(bagian, ignore_index=True)
        del bagian
        d["pekan"] = ((d["awal_pekan"] - pd.Timestamp("2022-01-03")).dt.days // 7).astype("int16")
        if d.duplicated(["cabang", "produk", "pekan"]).any() or len(d) != 32_000 * N_PEKAN:
            raise ValueError("Panel ritel tidak lengkap atau berulang.")
        d = d.sort_values(["cabang", "produk", "pekan"], kind="stable")

        def m(k, tipe):
            return d[k].to_numpy().reshape(-1, N_PEKAN).astype(tipe)

        cab, prod, kat = m("cabang", str)[:, 0], m("produk", str)[:, 0], m("kategori", str)[:, 0]
        uji = d[d["pekan"] >= C_TEST]
        simpan.parent.mkdir(parents=True, exist_ok=True)
        np.savez(simpan, U=m("unit", "float32"), D=m("diskon_persen", "uint8"), P=m("pajangan_utama", "uint8"),
                 A=m("acara_cabang", "uint8"), R=m("harga_normal_rp", "float32"), cabang=cab, produk=prod,
                 kategori=kat, id_uji=uji["id"].to_numpy().astype(str).reshape(-1, H))
    z = np.load(simpan)
    p = {k: z[k] for k in z.files}
    for k in ("cabang", "produk", "kategori"):
        p["nama_" + k], p[k] = np.unique(p[k], return_inverse=True)
    return p


def potong(p: dict, n_produk: int) -> dict:
    """Subset kecil (sebagian produk, semua cabang dan pekan) untuk uji cepat."""
    m = p["produk"] < n_produk
    q = {k: (v[m] if not k.startswith("nama_") else v) for k, v in p.items()}
    return q


# ---------------------------------------------------------------- metrik
def wape(y, f) -> float:
    y, f = np.asarray(y, float), np.asarray(f, float)
    return 100 * np.abs(y - f).sum() / y.sum()


def rmse(y, f) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(f, float)) ** 2)))


def bias(y, f) -> float:
    return 100 * (np.sum(f, dtype=float) / np.sum(y, dtype=float) - 1)


def slow_seller(p, cutoff) -> np.ndarray:
    """Kuartil terbawah rata-rata unit per pasangan, 52 pekan terakhir sebelum cutoff."""
    r = p["U"][:, cutoff - 52:cutoff].mean(1)
    return r <= np.quantile(r, 0.25)


def ringkas_error(p, cutoff, f) -> dict:
    y = p["U"][:, cutoff:cutoff + H]
    promo = (p["D"][:, cutoff:cutoff + H] > 0) | (p["P"][:, cutoff:cutoff + H] == 1)
    lambat = slow_seller(p, cutoff)
    return {"wape": wape(y, f), "rmse": rmse(y, f), "bias_persen": bias(y, f),
            "wape_slow_seller": wape(y[lambat], f[lambat]), "wape_promo": wape(y[promo], f[promo]),
            "wape_nonpromo": wape(y[~promo], f[~promo]), **{f"bias_pekan{h + 1}": bias(y[:, h], f[:, h]) for h in range(H)}}


# ---------------------------------------------------------------- dekomposisi perkalian
def faktor_promo(p, c, jendela=104, iterasi=5):
    """Efek perkalian per kategori yang ditaksir hanya dari pekan [c-jendela, c).

    unit ~ level_pasangan x pekan_kategori x diskon_kategori x pajangan_kategori x acara.
    Pemutakhiran jumlah-aktual / jumlah-taksiran sama dengan regresi Poisson log-linear.
    """
    a = max(0, c - jendela)
    u = p["U"][:, a:c].astype("float64")
    n, t = u.shape
    k = np.broadcast_to(p["kategori"][:, None], (n, t))
    di = np.searchsorted(DISKON, p["D"][:, a:c])
    nk = len(p["nama_kategori"])
    kunci = {"diskon": k * 7 + di, "pajangan": k * 2 + p["P"][:, a:c], "acara": p["A"][:, a:c].astype(int),
             "pekan": k * t + np.arange(t)}
    ukuran = {"diskon": nk * 7, "pajangan": nk * 2, "acara": 2, "pekan": nk * t}
    ef = {s: np.ones(ukuran[s]) for s in kunci}
    kunci = {s: v.ravel().astype("int32") for s, v in kunci.items()}
    jml = {s: np.bincount(kunci[s], u.ravel(), ukuran[s]) for s in kunci}
    level = u.mean(1)
    mu = np.repeat(level, t)
    for _ in range(iterasi):
        for s in ("pekan", "diskon", "pajangan", "acara"):
            r = jml[s] / np.maximum(np.bincount(kunci[s], mu, ukuran[s]), 1e-9)
            r[jml[s] == 0] = 1.0
            ef[s] *= r
            mu *= r[kunci[s]]
        r = u.sum(1) / np.maximum(mu.reshape(n, t).sum(1), 1e-9)
        level *= r
        mu *= np.repeat(r, t)
    ef["diskon"] = ef["diskon"].reshape(nk, 7)
    ef["diskon"] /= ef["diskon"][:, :1]
    ef["pajangan"] = ef["pajangan"].reshape(nk, 2)
    ef["pajangan"] /= ef["pajangan"][:, :1]
    ef["acara"] = ef["acara"] / ef["acara"][0]
    return ef


def pengali(p, ef, a, b):
    """Pengali promosi terjadwal (diskon, pajangan, acara) untuk pekan [a, b)."""
    k = p["kategori"][:, None]
    return (ef["diskon"][k, np.searchsorted(DISKON, p["D"][:, a:b])] * ef["pajangan"][k, p["P"][:, a:b]]
            * ef["acara"][p["A"][:, a:b]])


GRUP = {
    "rencana": ["diskon", "pajangan", "acara", "pengali_promo", "harga", "rasio_harga", "diskon_pekan_lalu",
                "promo_4pekan_lalu"],
    "kalender": ["horizon", "pekan_tahun", "musim_kategori", "musim_produk", "musim_produk_1th"],
    "level": ["struktur", "level_4", "level_13", "level_26", "level_52", "rata4", "rata52", "nol_26", "cv_26"],
    "dinamika": ["dev_pasangan_1", "dev_pasangan_4", "dev_produk_1", "dev_produk_2", "dev_produk_4", "dev_produk_13",
                 "dev_cabang_1", "dev_cabang_2", "dev_cabang_4", "dev_cabang_13", "tren_produk"],
    "respons": ["respons_diskon_produk", "respons_pajangan_produk", "respons_acara_cabang"],
    "identitas": ["cabang", "kategori"],
}
FITUR = [f for g in GRUP.values() for f in g]


def buat_fitur(p, c) -> np.ndarray:
    """Fitur untuk semua pasangan pada pekan c..c+3. Bentuk (pasangan*4, len(FITUR)).

    Penjualan hanya dibaca lewat U[:, :c]; rencana harga dan promosi boleh melewati cutoff.
    """
    q = dict(p, U=p["U"][:, :c])  # pemotongan eksplisit: kode di bawah tidak bisa melihat pekan >= c
    U = q["U"].astype("float64")
    n = len(U)
    kat, prod, cab = q["kategori"], q["produk"], q["cabang"]
    nk, npr, ncb = (len(p["nama_" + s]) for s in ("kategori", "produk", "cabang"))
    ef = faktor_promo(q, c)
    M = pengali(q, ef, 0, c)  # pengali promosi masa lalu
    # efek pekan per kategori, dibersihkan dari promosi, relatif terhadap level pasangan
    L52 = U[:, c - 52:].sum(1) / M[:, c - 52:].sum(1)
    pred0 = L52[:, None] * M

    def jumlah(kode, nk_, mat):
        return np.stack([np.bincount(kode, mat[:, j], nk_) for j in range(mat.shape[1])], 1)

    Wk = jumlah(kat, nk, U) / np.maximum(jumlah(kat, nk, pred0), 1e-9)  # kategori x pekan
    uP, mP = jumlah(prod, npr, U), jumlah(prod, npr, pred0)

    def rasio_musim(W, sebelum=8):
        """Rata-rata (pekan target tahun lalu) / (rata-rata `sebelum` pekan menjelang cutoff tahun lalu)."""
        hasil = []
        for th in (1, 2):
            s = c - 52 * th
            if s - sebelum >= 0:
                hasil.append(W[:, s:s + H] / np.maximum(W[:, s - sebelum:s].mean(1, keepdims=True), 1e-9))
        return hasil

    musim_k = np.mean(rasio_musim(Wk), 0)  # kategori x H
    Wp = np.maximum(uP, 0.5) / np.maximum(mP, 0.5)
    mp = rasio_musim(Wp)
    musim_p1 = mp[0]
    musim_p = np.mean(mp, 0)
    # prediksi terbaik satu langkah untuk masa lalu: level x promosi x efek pekan kategori
    E = pred0 * Wk[kat]

    def rasio(jendela, kode=None, nk_=None, susut=0.0):
        a, b = U[:, c - jendela:].sum(1), E[:, c - jendela:].sum(1)
        if kode is not None:
            a, b = np.bincount(kode, a, nk_), np.bincount(kode, b, nk_)
        r = (a + susut) / (b + susut)
        return r if kode is None else r[kode]

    W4 = Wk[:, c - 8:].mean(1)[kat]  # level kategori terkini
    lv = {}
    for j in (4, 13, 26, 52):
        lv[j] = U[:, c - j:].sum(1) / np.maximum((M * Wk[kat])[:, c - j:].sum(1), 1e-9) * W4
    level = 0.15 * lv[4] + 0.25 * lv[13] + 0.25 * lv[26] + 0.35 * lv[52]

    # respons khusus produk atau cabang terhadap promosi, disusutkan ke rata-rata kategori
    def respons(pilih, kode, nk_, susut):
        a = np.bincount(kode, (U * pilih).sum(1), nk_)
        b = np.bincount(kode, (E * pilih).sum(1), nk_)
        a0 = np.bincount(kode, (U * ~pilih).sum(1), nk_)
        b0 = np.bincount(kode, (E * ~pilih).sum(1), nk_)
        return (((a + susut) / (b + susut)) / ((a0 + susut) / (b0 + susut)))[kode]

    awal = c - 104 if c >= 104 else 0
    jd = np.zeros_like(U, bool)
    jd[:, awal:] = True
    r_diskon = respons((p["D"][:, :c] >= 15) & jd, prod, npr, 200.0)
    r_pajang = respons((p["P"][:, :c] == 1) & jd, prod, npr, 200.0)
    r_acara = respons((p["A"][:, :c] == 1) & jd, cab, ncb, 200.0)

    Mf = pengali(p, ef, c, c + H)  # rencana promosi yang sudah diketahui
    promo_lalu = (p["D"][:, c - 4:c] > 0).mean(1)
    harga_lalu = p["R"][:, c - 13:c].mean(1)
    u26 = U[:, c - 26:] / np.maximum(M[:, c - 26:], 1e-9)
    tetap = {
        "level_4": lv[4], "level_13": lv[13], "level_26": lv[26], "level_52": lv[52],
        "rata4": U[:, c - 4:].mean(1), "rata52": U[:, c - 52:].mean(1),
        "nol_26": (U[:, c - 26:] == 0).mean(1), "cv_26": u26.std(1) / np.maximum(u26.mean(1), 0.1),
        "dev_pasangan_1": rasio(1, susut=5.0), "dev_pasangan_4": rasio(4, susut=5.0),
        "dev_produk_1": rasio(1, prod, npr, 20.0), "dev_produk_2": rasio(2, prod, npr, 20.0),
        "dev_produk_4": rasio(4, prod, npr, 20.0), "dev_produk_13": rasio(13, prod, npr, 20.0),
        "dev_cabang_1": rasio(1, cab, ncb), "dev_cabang_2": rasio(2, cab, ncb),
        "dev_cabang_4": rasio(4, cab, ncb), "dev_cabang_13": rasio(13, cab, ncb),
        "tren_produk": rasio(8, prod, npr, 20.0) / rasio(26, prod, npr, 20.0),
        "respons_diskon_produk": r_diskon, "respons_pajangan_produk": r_pajang, "respons_acara_cabang": r_acara,
        "promo_4pekan_lalu": promo_lalu, "diskon_pekan_lalu": p["D"][:, c - 1], "cabang": cab, "kategori": kat,
    }
    X = np.empty((n, H, len(FITUR)), "float32")
    letak = {f: i for i, f in enumerate(FITUR)}
    for f, v in tetap.items():
        X[:, :, letak[f]] = np.asarray(v)[:, None]
    for h in range(H):
        t = c + h
        isi = {"diskon": p["D"][:, t], "pajangan": p["P"][:, t], "acara": p["A"][:, t], "pengali_promo": Mf[:, h],
               "harga": p["R"][:, t], "rasio_harga": p["R"][:, t] / harga_lalu, "horizon": h + 1,
               "pekan_tahun": t % 52, "musim_kategori": musim_k[kat, h], "musim_produk": musim_p[prod, h],
               "musim_produk_1th": musim_p1[prod, h],
               "struktur": level * Mf[:, h] * musim_k[kat, h]}
        for f, v in isi.items():
            X[:, h, letak[f]] = v
    return X.reshape(-1, len(FITUR))


def fitur_cache(p, c, folder: Path) -> np.ndarray:
    f = Path(folder) / f"fitur_c{c:03d}.npy"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, buat_fitur(p, c))
    return np.load(f)


def matriks_latih(p, cutoff, folder, kolom=FITUR, langkah=4, ambil=None):
    """Gabungkan asal pelatihan o = 60, 64, ..., cutoff-4 sehingga target o..o+3 selalu < cutoff."""
    asal = list(range(cutoff - H, AWAL_ORIGIN - 1, -langkah))[::-1]
    idx = [FITUR.index(k) for k in kolom]
    Xs, ys, os_ = [], [], []
    rng = np.random.default_rng(SEED)
    for o in asal:
        assert o + H <= cutoff
        X = fitur_cache(p, o, folder)[:, idx]
        y = p["U"][:, o:o + H].reshape(-1)
        if ambil and ambil < 1:
            m = rng.random(len(y)) < ambil
            X, y = X[m], y[m]
        Xs.append(X)
        ys.append(y)
        os_.append(np.full(len(y), o, "int16"))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(os_)


# ---------------------------------------------------------------- model
S_MIN = 0.2
NOMINAL = ("cabang", "kategori")  # kode tanpa urutan; `produk` hanya dipakai untuk mengelompokkan, bukan fitur


def latih_xgb(X, y, s, kolom, ronde=300, **par):
    """Kode cabang dan kategori ditandai sebagai kategori ('c'), jadi pohon membelah himpunan kode, bukan urutannya.

    Selalu di CPU: loss absolut XGBoost di GPU memberi hasil berbeda tiap kali dijalankan walaupun seed-nya sama.
    """
    import xgboost as xgb

    d = dict(objective="reg:absoluteerror", max_depth=7, eta=0.05, subsample=0.7, colsample_bytree=0.6,
             min_child_weight=200, seed=SEED, device="cpu", nthread=THREADS, max_bin=256)
    tipe = dict(feature_names=list(kolom), feature_types=["c" if k in NOMINAL else "q" for k in kolom], enable_categorical=True)
    m = xgb.train({**d, **par}, xgb.QuantileDMatrix(X, y / s, weight=s, max_bin=256, **tipe), ronde)
    return lambda Z: m.predict(xgb.DMatrix(Z, **tipe)), m


def latih_lgb(X, y, s, kolom, ronde=300, **par):
    import lightgbm as lgb

    d = dict(objective="l1", num_leaves=63, learning_rate=0.05, min_data_in_leaf=200, feature_fraction=0.6,
             bagging_fraction=0.7, bagging_freq=1, seed=SEED, num_threads=THREADS, verbose=-1, deterministic=True,
             force_row_wise=True)
    kat = [k for k in NOMINAL if k in kolom]
    data = lgb.Dataset(X, y / s, weight=s, feature_name=list(kolom), categorical_feature=kat)
    m = lgb.train({**d, **par}, data, ronde)
    return m.predict, m


def latih_ridge(X, y, s, kolom, alpha=10.0, potongan=200_000):
    """Ridge pada log rasio dengan persamaan normal per potongan, sehingga RAM tetap kecil.

    Kode cabang dan kategori diubah menjadi indikator, fitur lain di-log dan dibakukan.
    """
    num = [i for i, k in enumerate(kolom) if k not in NOMINAL]

    def rancang(Z):
        A = [np.log1p(np.maximum(Z[:, num], 0))]
        for k, n in (("cabang", 32), ("kategori", 6)):
            A.append(np.eye(n, dtype="float32")[Z[:, kolom.index(k)].astype(int)])
        return np.concatenate(A, 1).astype("float64")

    contoh = rancang(X[:: max(1, len(X) // potongan)])
    mu, sd = contoh.mean(0), contoh.std(0) + 1e-6
    baku = lambda Z: np.c_[(rancang(Z) - mu) / sd, np.ones(len(Z))]
    k = len(mu) + 1
    G, r = np.zeros((k, k)), np.zeros(k)
    for i in range(0, len(X), potongan):
        A = baku(X[i:i + potongan])
        w = s[i:i + potongan].astype("float64")
        t = np.log((y[i:i + potongan] + 1.0) / (w + 1.0))
        G += (A * w[:, None]).T @ A
        r += (A * w[:, None]).T @ t
    beta = np.linalg.solve(G + alpha * np.diag([1.0] * (k - 1) + [0.0]), r)
    return lambda Z: np.exp(baku(Z) @ beta), beta


# nama: (grup fitur yang dihapus, faktor yang dikeluarkan dari skala target). Tanpa level, skala target tidak ada lagi.
ABLASI = {"level": ("level", "semua"), "rencana harga dan promosi": ("rencana", "pengali_promo"), "kalender dan musim": ("kalender", "musim_kategori"),
          "dinamika": ("dinamika", None), "respons": ("respons", None), "identitas": ("identitas", None)}


def jalankan_model(p, cutoff, folder, model, tanpa=None, ambil=None, target_rasio=True, **par):
    """Latih pada asal pelatihan sebelum `cutoff`, prediksi empat pekan sekaligus."""
    kolom, pembagi = list(FITUR), None
    if tanpa:
        grup, pembagi = ABLASI[tanpa]
        if pembagi == "semua":
            pembagi, target_rasio = None, False
        buang = set(GRUP[grup]) | ({"struktur"} if pembagi else set())  # struktur memuat promosi dan musim
        kolom = [k for k in FITUR if k not in buang]
    semua = kolom + [k for k in ("struktur", pembagi) if k and k not in kolom]
    X, y, _ = matriks_latih(p, cutoff, folder, semua, ambil=ambil)
    Z = fitur_cache(p, cutoff, folder)[:, [FITUR.index(k) for k in semua]]

    def skala(A):
        v = A[:, semua.index("struktur")].copy()
        if pembagi:  # skala ikut dibersihkan dari informasi grup yang dihapus
            v /= np.maximum(A[:, semua.index(pembagi)], 1e-6)
        return np.maximum(v, S_MIN)

    s, sz = (skala(X), skala(Z)) if target_rasio else (np.ones(len(X), "float32"), 1.0)
    X, Z = X[:, :len(kolom)], Z[:, :len(kolom)]
    with Ukur(f"ritel c={cutoff} {model} tanpa={tanpa}") as u:
        if model.startswith("xgb"):
            f, m = latih_xgb(X, y, s, kolom, **par)
        elif model.startswith("lgb"):
            f, m = latih_lgb(X, y, s, kolom, **par)
        else:
            f, m = latih_ridge(X, y, s, kolom)
    pred = np.maximum(np.asarray(f(Z), "float64") * sz, 0).reshape(-1, H)
    return pred, {"detik": u.detik, "ram_mb": u.puncak_mb, "baris_latih": len(y), "jumlah_fitur": len(kolom)}, m


def baseline4(p, c):
    return np.repeat(p["U"][:, c - 4:c].mean(1, dtype="float64")[:, None], H, 1)


def tahun_lalu(p, c):
    return p["U"][:, c - 52:c - 52 + H].astype("float64")


# ---------------------------------------------------------------- alur lengkap
def simulasi_karton(p, data_dir, pred_uji, sisa_val, sisa_kalibrasi, pred_val, pred_kal, folder):
    """Tantangan tambahan: satu pesanan per pasangan, tanpa vs dengan stok pengaman."""
    st = pd.read_csv(Path(data_dir) / "ritel" / "stok.csv")
    kunci = pd.DataFrame({"cabang": p["nama_cabang"][p["cabang"]], "produk": p["nama_produk"][p["produk"]]})
    st = kunci.merge(st, on=["cabang", "produk"], how="left", validate="one_to_one")
    total = pred_uji.sum(1)
    batas = np.quantile(pred_kal, np.linspace(0, 1, 11)[1:-1])
    kel = lambda v: np.searchsorted(batas, v)
    q80 = np.array([np.quantile(sisa_kalibrasi[kel(pred_kal) == g], 0.8) for g in range(10)])
    stok, isi = st["stok_awal"].to_numpy(), st["isi_karton"].to_numpy()
    pesan = {}
    pesan["tanpa pengaman"] = np.ceil(np.maximum(total - stok, 0) / isi) * isi
    pesan["pengaman kuantil 80%"] = np.ceil(np.maximum(total * q80[kel(total)] - stok, 0) / isi) * isi
    rng = np.random.default_rng(SEED)
    g_val, g_uji = kel(pred_val), kel(total)
    baris = []
    kolam = [np.flatnonzero(g_val == g) for g in range(10)]
    skenario = []
    for _ in range(200):
        r = np.empty(len(total))
        for g in range(10):
            m = g_uji == g
            r[m] = sisa_val[rng.choice(kolam[g] if len(kolam[g]) else np.arange(len(sisa_val)), m.sum())]
        skenario.append(total * r)
    for nama, o in pesan.items():
        biaya, sisa, kurang = [], [], []
        for d in skenario:
            akhir = stok + o - d
            sisa.append(np.maximum(akhir, 0).sum())
            kurang.append(np.maximum(-akhir, 0).sum())
            biaya.append(1000 * sisa[-1] + 4000 * kurang[-1])
        baris.append({"kebijakan": nama, "karton": (o / isi).sum(), "unit_dipesan": o.sum(),
                      "biaya_rata_juta": np.mean(biaya) / 1e6, "biaya_p95_juta": np.quantile(biaya, .95) / 1e6,
                      "unit_sisa_rata": np.mean(sisa), "unit_kurang_rata": np.mean(kurang)})
    simpan_tabel(pd.DataFrame(baris), "ritel_restock.csv", folder)


# dari termurah; urutannya tetap supaya pilihan tidak bergantung pada kesibukan komputer saat dijalankan
URUTAN_BIAYA = ["Struktur Poisson", "Ridge log-rasio", "LightGBM Poisson rasio", "LightGBM L1 rasio", "XGBoost L1 rasio",
                "XGBoost L1 unit mentah", "Rata-rata XGBoost dan LightGBM"]


def pilih(tabel: pd.DataFrame, toleransi=0.005) -> str:
    """WAPE terendah; kandidat yang selisihnya di bawah 0,5% relatif dianggap seri dan yang paling murah dipilih."""
    t = tabel[tabel["model"].isin(URUTAN_BIAYA)]
    seri = t.loc[t["wape"] <= t["wape"].min() * (1 + toleransi), "model"].tolist()
    return next(m for m in URUTAN_BIAYA if m in seri)


SETELAN = {"LightGBM 63 daun (dasar)": ("lgb", {}), "LightGBM 31 daun": ("lgb", {"num_leaves": 31}), "LightGBM 127 daun": ("lgb", {"num_leaves": 127}),
           "LightGBM loss Poisson": ("lgb", {"objective": "poisson"}), "XGBoost kedalaman 7 (dasar)": ("xgb", {}),
           "XGBoost kedalaman 5": ("xgb", {"max_depth": 5}), "XGBoost kedalaman 9": ("xgb", {"max_depth": 9})}


def utama(args, folder=None, keluaran=None):
    folder, keluaran = Path(folder or HASIL), Path(keluaran or REPO)
    p = muat(args.data_dir, args.work_dir)
    fd = Path(args.work_dir) / "ritel" / "fitur"
    if args.sample:
        p = potong(p, 40)
        fd = Path(args.work_dir) / "sampel" / "ritel_fitur"
    hw = hardware()
    log("ritel: data", p["U"].shape)
    with Ukur("ritel: fitur") as uf:
        for c in range(AWAL_ORIGIN, C_TEST + 1, H):
            fitur_cache(p, c, fd)

    # 1. data dan pembagian waktu
    U, promo = p["U"], (p["D"] > 0) | (p["P"] == 1)
    baris = []
    for nama, a, b in (("train", 0, C_VALID), ("validation", C_VALID, C_TEST), ("test", C_TEST, N_PEKAN)):
        u = U[:, a:b]
        baris.append({"bagian": nama, "pekan": b - a, "baris": u.size, "rata_unit": np.nan if nama == "test" else u.mean(dtype=float),
                      "persen_nol": np.nan if nama == "test" else 100 * (u == 0).mean(),
                      "persen_diskon": 100 * (p["D"][:, a:b] > 0).mean(), "persen_pajangan": 100 * p["P"][:, a:b].mean(),
                      "persen_acara": 100 * p["A"][:, a:b].mean()})
    simpan_tabel(pd.DataFrame(baris), "ritel_data.csv", folder)

    # lonjakan akhir tahun: rata-rata unit tiap pekan dibagi empat pekan sebelum awal November
    awal_ = pd.date_range("2022-01-03", periods=N_PEKAN, freq="7D")
    baris = []
    for a in (44, 96, C_VALID):
        dasar_ = U[:, a - H:a].mean(dtype=float)
        baris.append({"mulai": awal_[a].strftime("%Y-%m-%d"), **{f"pekan_{h + 1}": U[:, a + h].mean(dtype=float) / dasar_ if a + h < C_TEST else np.nan for h in range(8)}})
    simpan_tabel(pd.DataFrame(baris), "ritel_lonjakan.csv", folder)

    # 2. tuning hanya di dalam train
    baris = []
    for nama, (m_, par) in SETELAN.items():
        for c in C_TUNING:
            f, info, _ = jalankan_model(p, c, fd, m_, ambil=0.5, **par)
            baris.append({"setelan": nama, "cutoff": c, "wape": wape(U[:, c:c + H], f), "detik": info["detik"]})
    t = pd.DataFrame(baris).pivot_table(index="setelan", columns="cutoff", values="wape", sort=False)
    t.columns = [f"wape_c{c}" for c in t.columns]
    t["rata_wape"] = t.mean(axis=1)
    simpan_tabel(t.reset_index(), "ritel_tuning.csv", folder)

    # 3. kandidat pada validasi resmi, baris yang sama untuk semua
    pred, info = {}, {}
    kosong = {"detik": 0.0, "ram_mb": np.nan, "baris_latih": 0, "jumlah_fitur": 0}
    pred["Baseline rata-rata 4 pekan"], info["Baseline rata-rata 4 pekan"] = baseline4(p, C_VALID), kosong
    pred["Pekan sama tahun lalu"], info["Pekan sama tahun lalu"] = tahun_lalu(p, C_VALID), kosong
    pred["Struktur Poisson"] = fitur_cache(p, C_VALID, fd)[:, FITUR.index("struktur")].astype("float64").reshape(-1, H)
    with Ukur("struktur satu cutoff") as us:  # diukur langsung, termasuk penyusunan semua fitur satu cutoff
        buat_fitur(p, C_VALID)
    info["Struktur Poisson"] = {"detik": us.detik, "ram_mb": us.puncak_mb, "baris_latih": 104 * len(U), "jumlah_fitur": 5}
    kandidat = {"Ridge log-rasio": ("ridge", {}), "XGBoost L1 rasio": ("xgb", {}), "LightGBM L1 rasio": ("lgb", {}),
                "LightGBM Poisson rasio": ("lgb", {"objective": "poisson"}),
                "XGBoost L1 unit mentah": ("xgb", {"target_rasio": False, "min_child_weight": 50})}
    for nama, (m, par) in kandidat.items():
        pred[nama], info[nama], _ = jalankan_model(p, C_VALID, fd, m, **par)
    g = "Rata-rata XGBoost dan LightGBM"
    pred[g] = (pred["XGBoost L1 rasio"] + pred["LightGBM L1 rasio"]) / 2
    info[g] = {**info["XGBoost L1 rasio"], "detik": info["XGBoost L1 rasio"]["detik"] + info["LightGBM L1 rasio"]["detik"]}
    for a in ABLASI:
        nama = f"LightGBM tanpa {a}"
        pred[nama], info[nama], _ = jalankan_model(p, C_VALID, fd, "lgb", tanpa=a)
    y = U[:, C_VALID:C_TEST].astype("float64")
    t = pd.DataFrame([{"model": k, **ringkas_error(p, C_VALID, f), **info[k], "hardware": hw} for k, f in pred.items()])
    simpan_tabel(t, "ritel_eksperimen.csv", folder)
    terpilih = pilih(t)
    log("ritel: terpilih", terpilih)
    f, b = pred[terpilih], pred["Baseline rata-rata 4 pekan"]

    # 4. rincian error
    lambat = slow_seller(p, C_VALID)
    pr = promo[:, C_VALID:C_TEST]
    potongan = {"semua": np.ones_like(pr), "slow seller": np.repeat(lambat[:, None], H, 1),
                "bukan slow seller": np.repeat(~lambat[:, None], H, 1), "pekan promo": pr, "pekan tanpa promo": ~pr}
    awal = pd.date_range("2022-01-03", periods=N_PEKAN, freq="7D")
    for h in range(H):
        m = np.zeros_like(pr)
        m[:, h] = True
        potongan[f"pekan {awal[C_VALID + h]:%d-%m-%Y}"] = m
    for k, nama in enumerate(p["nama_kategori"]):
        potongan[f"kategori {nama}"] = np.repeat((p["kategori"] == k)[:, None], H, 1)
    simpan_tabel(pd.DataFrame([{"potongan": k, "baris": int(m.sum()), "unit_aktual": y[m].sum(),
                                "wape_baseline": wape(y[m], b[m]), "wape_model": wape(y[m], f[m]),
                                "bias_model": bias(y[m], f[m]), "mae_model": np.abs(y[m] - f[m]).mean()}
                               for k, m in potongan.items()]), "ritel_potongan.csv", folder)
    e = np.abs(y - f)
    i, h = np.unravel_index(np.argsort(-e, axis=None)[:15], e.shape)
    t4 = C_VALID + h
    U52, D52 = U[i, C_VALID - 52:C_VALID], p["D"][i, C_VALID - 52:C_VALID]
    simpan_tabel(pd.DataFrame({"cabang": p["nama_cabang"][p["cabang"][i]], "produk": p["nama_produk"][p["produk"][i]],
                               "kategori": p["nama_kategori"][p["kategori"][i]], "pekan": awal[t4].strftime("%Y-%m-%d"),
                               "diskon": p["D"][i, t4], "pajangan": p["P"][i, t4], "acara": p["A"][i, t4],
                               "rata52": U52.mean(1), "maks52": U52.max(1),
                               "diskon_saat_maks52": D52[np.arange(len(i)), U52.argmax(1)], "diskon_tertinggi52": D52.max(1),
                               "aktual": y[i, h], "prediksi": f[i, h], "selisih": f[i, h] - y[i, h],
                               "harga_rp": p["R"][i, t4], "nilai_selisih_rp": e[i, h] * p["R"][i, t4],
                               "porsi_error_total_persen": 100 * e[i, h] / e.sum()}), "ritel_kesalahan_terbesar.csv", folder)
    # contoh metrik menyesatkan: pasangan sangat lambat, memprediksi nol vs prediksi model
    m = np.repeat((U[:, C_VALID - 52:C_VALID].mean(1) < 1)[:, None], H, 1)
    contoh = [{"prediksi": nama, "pasangan": int(m[:, 0].sum()), "wape": wape(y[m], v[m]), "rmse": rmse(y[m], v[m]),
               "bias_persen": bias(y[m], v[m]), "unit_aktual": y[m].sum(), "unit_prediksi": v[m].sum()}
              for nama, v in (("selalu nol", np.zeros_like(y)), ("rata-rata 52 pekan", np.repeat(U[:, C_VALID - 52:C_VALID].mean(1, dtype=float)[:, None], H, 1)),
                              (terpilih, f), ("LightGBM Poisson rasio", pred["LightGBM Poisson rasio"]))] if m.any() else []
    simpan_tabel(pd.DataFrame(contoh), "ritel_metrik_menyesatkan.csv", folder)

    # 5. backtest Desember 2023 (cutoff 100) dengan prosedur yang sama
    y23 = U[:, C_DESEMBER:C_DESEMBER + H]
    bt = {"Baseline rata-rata 4 pekan": baseline4(p, C_DESEMBER), "Pekan sama tahun lalu": tahun_lalu(p, C_DESEMBER),
          "Struktur Poisson": fitur_cache(p, C_DESEMBER, fd)[:, FITUR.index("struktur")].astype("float64").reshape(-1, H)}
    for nama, (m_, par) in list(kandidat.items())[:4]:
        bt[nama], _, _ = jalankan_model(p, C_DESEMBER, fd, m_, **par)
    bt[g] = (bt["XGBoost L1 rasio"] + bt["LightGBM L1 rasio"]) / 2
    simpan_tabel(pd.DataFrame([{"model": k, **ringkas_error(p, C_DESEMBER, v),
                                **{f"wape_pekan{h + 1}": wape(y23[:, h], v[:, h]) for h in range(H)}} for k, v in bt.items()]),
                 "ritel_backtest_desember.csv", folder)

    # 6. latih ulang sampai 1 Desember 2024 lalu prediksi test
    def akhir(nama, c):
        if nama == "Struktur Poisson":
            return fitur_cache(p, c, fd)[:, FITUR.index("struktur")].astype("float64").reshape(-1, H), kosong, None
        if nama == g:
            a_, i_, m_ = jalankan_model(p, c, fd, "xgb")
            return (a_ + jalankan_model(p, c, fd, "lgb")[0]) / 2, i_, m_
        m_, par = kandidat[nama]
        return jalankan_model(p, c, fd, m_, **par)

    uji, info_uji, model = akhir(terpilih, C_TEST)
    if hasattr(model, "save_model"):
        lgbm = hasattr(model, "feature_importance")
        gn = dict(zip(model.feature_name(), model.feature_importance("gain"))) if lgbm else model.get_score(importance_type="total_gain")
        gp = pd.DataFrame({"fitur": list(gn), "gain": list(gn.values())})
        gp["porsi"] = gp["gain"] / gp["gain"].sum()
        simpan_tabel(gp.sort_values("porsi", ascending=False)[["fitur", "porsi"]], "ritel_fitur_penting.csv", folder)
        model.save_model(str(Path(args.work_dir) / ("sampel" if args.sample else "ritel") / ("ritel_model.txt" if lgbm else "ritel_model.json")))
    keluaran.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"id": p["id_uji"].ravel(), "unit": np.round(uji.ravel(), 4)})
    if not args.sample:
        acuan = pd.read_csv(Path(args.data_dir) / "ritel" / "sample_submission.csv", usecols=["id"])
        sub = acuan.merge(sub, on="id", how="left", validate="one_to_one")
        assert sub["unit"].notna().all() and len(sub) == 128_000
    sub.to_csv(keluaran / "prediksi_regresi.csv", index=False, lineterminator="\n")

    # 7. simulasi karton: kalibrasi pengaman dari backtest Okt 2024, skenario risiko dari validasi
    kal, _, _ = akhir(terpilih, 144)
    if not args.sample:
        simulasi_karton(p, args.data_dir, uji, y.sum(1) / np.maximum(f.sum(1), .5),
                        U[:, 144:148].sum(1) / np.maximum(kal.sum(1), .5), f.sum(1), kal.sum(1), folder)
    simpan_json({"terpilih": terpilih, "wape_model": wape(y, f), "wape_baseline": wape(y, b),
                 "batas_slow_seller": float(np.quantile(U[:, C_VALID - 52:C_VALID].mean(1), .25)),
                 "jumlah_slow_seller": int(lambat.sum()), "detik_fitur": uf.detik, "detik_refit": info_uji["detik"],
                 "rata_prediksi_test_per_pekan": uji.mean(0), "rata_aktual_validasi_per_pekan": y.mean(0),
                 "rata_aktual_des2023_per_pekan": y23.mean(0)}, "ritel_ringkas.json", folder)
    np.savez(Path(args.work_dir) / ("sampel/ritel_pred.npz" if args.sample else "ritel/pred.npz"), y=y, f=f, b=b, uji=uji, y23=y23, f23=bt.get(terpilih))
    gambar(p, y, f, b, uji, t, folder)


def gambar(p, y, f, b, uji, t, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as md
    import matplotlib.pyplot as plt

    gaya()
    awal = pd.date_range("2022-01-03", periods=N_PEKAN, freq="7D")
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    r = p["U"][:, :C_TEST].mean(0)
    ax.plot(awal[:C_TEST], r, color=WARNA[0], lw=1.3, label="Aktual")
    ax.plot(awal[C_VALID:C_TEST], f.mean(0), color=WARNA[1], lw=2, marker="o", ms=4, label="Prediksi validasi")
    ax.plot(awal[C_VALID:C_TEST], b.mean(0), color=ABU, lw=1.6, ls="--", label="Baseline")
    ax.plot(awal[C_TEST:], uji.mean(0), color=WARNA[2], lw=2, marker="s", ms=4, label="Prediksi test")
    ax.set_ylabel("Rata-rata unit per baris")
    ax.yaxis.set_major_formatter(koma(0))
    ax.xaxis.set_major_locator(md.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(md.DateFormatter("%b %Y"))
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.18), frameon=False)
    fig.savefig(Path(folder) / "ritel_tren.png")
    plt.close(fig)
    u = t[~t["model"].str.contains("tanpa|mentah|tahun lalu")].sort_values("wape", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.barh(u["model"], u["wape"], color=[ABU if "Baseline" in m else WARNA[0] for m in u["model"]], height=.62)
    for i, v in enumerate(u["wape"]):
        ax.text(v + .3, i, f"{v:.2f}".replace(".", ","), va="center", fontsize=8)
    ax.set_xlabel("WAPE validasi (%), lebih kecil lebih baik")
    ax.grid(axis="y", visible=False)
    fig.savefig(Path(folder) / "ritel_model.png")
    plt.close(fig)


if __name__ == "__main__":
    a = argumen(__doc__).parse_args()
    if a.sample:
        utama(a, Path(a.work_dir) / "sampel" / "hasil", Path(a.work_dir) / "sampel")
    else:
        utama(a)
