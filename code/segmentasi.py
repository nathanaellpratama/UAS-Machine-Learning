"""Tugas 3: segmentasi 500.000 pelanggan marketplace.

`agregasi(data_dir, batas)` membaca pesanan, sesi, ulasan, dan voucher secara terpisah, hanya
sampai hari `batas`, lalu menggabungkan ringkasannya ke daftar pelanggan (one_to_one).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import HASIL, REPO, SEED, THREADS, WARNA, Ukur, argumen, gaya, hardware, koma, log, simpan_json, simpan_tabel

N = 500_000
BATAS_BENTUK, BATAS_AKHIR = 540, 630
NK = 30  # kategori produk
JENDELA = (30, 90, 180)


def _baca(path, kolom, batas, nama_hari="day"):
    """Baca parquet dan buang semua baris setelah `batas`."""
    t = pq.read_table(path, columns=kolom, filters=[(nama_hari, "<=", batas)])
    return {k: t.column(k).to_numpy() for k in kolom}


def _tambah(wadah, cid, nilai=None):
    wadah += np.bincount(cid, nilai, N + 1)


def _bulan(folder, batas):
    return [Path(folder) / f"part-{i:03d}.parquet" for i in range(1, (batas - 1) // 30 + 2)]


def _jam(h):
    """0 dini hari 00-05, 1 pagi 06-11, 2 siang 12-17, 3 petang 18-23. Di laporan, "malam" berarti 18.00-05.59 (3 dan 0)."""
    return h // 6


def ringkas_pesanan(root, batas, produk) -> dict:
    kat = np.zeros(25_001, "int16")
    kat[produk["product_id"]] = produk["category_id"]
    harga = np.zeros(25_001, "int64")
    harga[produk["product_id"]] = produk["list_price_rp"]
    nol = lambda: np.zeros(N + 1)
    A = {k: nol() for k in ["n", "bayar", "qty", "sub", "gratis_ongkir", "akhir_pekan", "hari_beli",
                            "awal_bulan", "log_harga", "log_harga2", "jeda", "jeda2"]}
    for j in range(4):
        A[f"jam{j}"] = nol()
    for j in range(1, 6):
        A[f"bayar_cara{j}"] = nol()
    for w in JENDELA:
        A[f"n_{w}"], A[f"bayar_{w}"], A[f"hari_{w}"] = nol(), nol(), nol()
    K = np.zeros((N + 1) * NK, "float32")
    pertama, terakhir = np.full(N + 1, 9999, "int32"), np.zeros(N + 1, "int32")
    cek = {"pesanan": 0, "bayar": 0, "rumus_salah": 0, "pesanan_voucher": 0, "diskon": 0}
    for f in _bulan(Path(root) / "transactions", batas):
        d = _baca(f, ["customer_id", "day", "hour", "product_id", "quantity", "voucher_id", "discount_rp", "shipping_rp",
                      "paid_rp", "payment_method"], batas)
        c, hari = d["customer_id"].astype("int64"), d["day"].astype("int32")
        h = harga[d["product_id"]]
        sub = h * d["quantity"]
        bayar = d["paid_rp"].astype("int64")
        cek["pesanan"] += len(c)
        cek["bayar"] += int(bayar.sum())
        cek["pesanan_voucher"] += int((d["voucher_id"] > 0).sum())
        cek["diskon"] += int(d["discount_rp"].sum(dtype="int64"))
        cek["rumus_salah"] += int((sub - d["discount_rp"] + d["shipping_rp"] != bayar).sum())
        lh = np.log(h)
        for k, v in {"n": None, "bayar": bayar, "qty": d["quantity"], "sub": sub, "gratis_ongkir": d["shipping_rp"] == 0,
                     "akhir_pekan": (hari - 1) % 7 >= 5, "awal_bulan": (hari - 1) % 30 < 5, "log_harga": lh,
                     "log_harga2": lh * lh}.items():
            _tambah(A[k], c, v)
        jam = _jam(d["hour"])
        for j in range(4):
            _tambah(A[f"jam{j}"], c, jam == j)
        for j in range(1, 6):
            _tambah(A[f"bayar_cara{j}"], c, d["payment_method"] == j)
        K += np.bincount(c * NK + kat[d["product_id"]] - 1, minlength=len(K)).astype("float32")
        # hari belanja unik dan jeda antar hari belanja
        u = np.unique(c * 1000 + hari)
        cu, hu = u // 1000, (u % 1000).astype("int32")
        _tambah(A["hari_beli"], cu)
        for w in JENDELA:
            m, mu = hari > batas - w, hu > batas - w
            _tambah(A[f"n_{w}"], c[m])
            _tambah(A[f"bayar_{w}"], c[m], bayar[m])
            _tambah(A[f"hari_{w}"], cu[mu])
        sama = np.r_[False, cu[1:] == cu[:-1]]
        sblm = np.where(sama, np.r_[0, hu[:-1]], terakhir[cu])
        g = np.where(sblm > 0, hu - sblm, 0).astype("float64")
        _tambah(A["jeda"], cu, g)
        _tambah(A["jeda2"], cu, g * g)
        np.minimum.at(pertama, cu, hu)
        np.maximum.at(terakhir, cu, hu)
    A["pertama"], A["terakhir"] = pertama, terakhir
    return {k: v[1:] for k, v in A.items()}, K.reshape(N + 1, NK)[1:], cek


def ringkas_voucher(root, batas, produk):
    """Pesanan bervoucher, dicocokkan ke `vouchers.parquet` (many_to_one), lalu diringkas per pelanggan."""
    v = pd.read_parquet(Path(root) / "vouchers.parquet")
    p = produk[["product_id", "category_id", "list_price_rp"]]
    A, cek = {"voucher": np.zeros(N + 1), "diskon": np.zeros(N + 1)}, {"voucher_salah": 0}
    for f in _bulan(Path(root) / "transactions", batas):
        d = pq.read_table(f, columns=["customer_id", "day", "product_id", "quantity", "voucher_id", "discount_rp"],
                          filters=[("day", "<=", batas), ("voucher_id", ">", 0)]).to_pandas()
        m = d.merge(v, on="voucher_id", how="left", validate="many_to_one").merge(p, on="product_id", how="left", validate="many_to_one", suffixes=("", "_produk"))
        assert len(m) == len(d)
        sub = m["list_price_rp"].astype("int64") * m["quantity"]
        potongan = np.minimum(sub * m["discount_pct"] / 100, m["cap_rp"])
        sah = ((m["category_id"] == m["category_id_produk"]) & m["day"].between(m["start_day"], m["end_day"])
               & (sub >= m["min_basket_rp"]) & ((potongan - m["discount_rp"]).abs() <= 1))
        cek["voucher_salah"] += int((~sah).sum())
        c = d["customer_id"].to_numpy("int64")
        _tambah(A["voucher"], c)
        _tambah(A["diskon"], c, d["discount_rp"])
    return {k: w[1:] for k, w in A.items()}, cek


def periksa_ulasan(root) -> dict:
    """Ulasan dihubungkan lewat `order_id`: pelanggan harus sama, 1-14 hari sesudah pesanan, paling banyak satu per pesanan."""
    t = pd.concat([pq.read_table(f, columns=["order_id", "customer_id", "day"]).to_pandas() for f in _bulan(Path(root) / "transactions", BATAS_AKHIR)],
                  ignore_index=True)
    u = pq.read_table(Path(root) / "customer_reviews.parquet", columns=["order_id", "customer_id", "review_day"]).to_pandas()
    m = u.merge(t, on="order_id", how="left", validate="one_to_one", suffixes=("", "_pesanan"))
    return {"order_id_berulang": int(t["order_id"].duplicated().sum()), "ulasan_tanpa_pesanan": int(m["day"].isna().sum()),
            "ulasan_beda_pelanggan": int((m["customer_id"] != m["customer_id_pesanan"]).sum()),
            "ulasan_di_luar_1_14_hari": int((~(m["review_day"] - m["day"]).between(1, 14)).sum())}


def ringkas_sesi(root, batas, produk):
    kat = np.zeros(25_001, "int16")
    kat[produk["product_id"]] = produk["category_id"]
    nol = lambda: np.zeros(N + 1)
    A = {k: nol() for k in ["interaksi", "sesi", "simpan", "keranjang", "bagikan", "durasi", "sesi_akhir_pekan"]}
    for j in range(4):
        A[f"sesi_jam{j}"] = nol()
    for w in JENDELA:
        A[f"sesi_{w}"] = nol()
    K = np.zeros((N + 1) * NK, "float32")
    terakhir = np.zeros(N + 1, "int32")
    cek = {"interaksi": 0, "sesi": 0}
    for f in _bulan(Path(root) / "browsing_history", batas):
        d = _baca(f, ["session_id", "customer_id", "day", "hour", "product_id", "event_type", "dwell_sec"], batas)
        c = d["customer_id"].astype("int64")
        cek["interaksi"] += len(c)
        _tambah(A["interaksi"], c)
        for k, j in (("simpan", 2), ("keranjang", 3), ("bagikan", 4)):
            _tambah(A[k], c, d["event_type"] == j)
        _tambah(A["durasi"], c, np.log1p(d["dwell_sec"]))
        _, i = np.unique(d["session_id"], return_index=True)  # satu baris per sesi
        cek["sesi"] += len(i)
        c, hari, jam = c[i], d["day"][i].astype("int32"), _jam(d["hour"][i])
        _tambah(A["sesi"], c)
        _tambah(A["sesi_akhir_pekan"], c, (hari - 1) % 7 >= 5)
        for j in range(4):
            _tambah(A[f"sesi_jam{j}"], c, jam == j)
        for w in JENDELA:
            _tambah(A[f"sesi_{w}"], c[hari > batas - w])
        K += np.bincount(c * NK + kat[d["product_id"][i]] - 1, minlength=len(K)).astype("float32")
        np.maximum.at(terakhir, c, hari)
    A["sesi_terakhir"] = terakhir
    return {k: v[1:] for k, v in A.items()}, K.reshape(N + 1, NK)[1:], cek


def ringkas_ulasan(root, batas):
    """Ulasan disaring dengan `review_day`: ulasan yang belum masuk pada hari `batas` tidak dihitung."""
    d = _baca(Path(root) / "customer_reviews.parquet", ["customer_id", "review_day", "stars", "topic"], batas, "review_day")
    c = d["customer_id"].astype("int64")
    b = lambda v=None: np.bincount(c, v, N + 1)[1:]
    A = {"ulasan": b(), "bintang": b(d["stars"]), "bintang_rendah": b(d["stars"] <= 3)}
    for j in range(1, 6):
        A[f"topik{j}"] = b(d["topic"] == j)
    return A, {"ulasan": len(c)}


def agregasi(data_dir, batas) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """Ringkasan mentah per pelanggan, matriks kategori belanja dan penelusuran, serta angka rekonsiliasi."""
    root = Path(data_dir) / "segmentasi"
    if not (root / "customers.parquet").exists():
        root = Path(data_dir)
    produk = pq.read_table(root / "products.parquet").to_pandas()
    pel = pd.read_parquet(root / "customers.parquet").sort_values("customer_id", ignore_index=True)
    assert np.array_equal(pel["customer_id"], np.arange(1, N + 1))
    ids = np.arange(1, N + 1)
    p, Kp, c1 = ringkas_pesanan(root, batas, produk)
    s, Ks, c2 = ringkas_sesi(root, batas, produk)
    u, c3 = ringkas_ulasan(root, batas)
    v, c4 = ringkas_voucher(root, batas, produk)
    df = pel
    for blok in (p, s, u, v):  # tiap ringkasan sudah satu baris per pelanggan
        b = pd.DataFrame(blok).assign(customer_id=ids)
        df = df.merge(b, on="customer_id", how="left", validate="one_to_one")
    sesudah = {"pesanan": "n", "bayar": "bayar", "interaksi": "interaksi", "sesi": "sesi", "ulasan": "ulasan",
               "pesanan_voucher": "voucher", "diskon": "diskon"}  # dihitung dari tabel yang sudah digabung
    cek = {**c1, **c2, **c3, **c4, "batas": batas, **{f"{a}_sesudah": int(df[b].sum()) for a, b in sesudah.items()}, "baris_pelanggan": len(df)}
    return df, Kp, Ks, cek


def masa_depan(data_dir, awal, akhir) -> pd.DataFrame:
    """Jumlah pesanan, total bayar, dan hari belanja pada hari [awal, akhir]; hanya untuk evaluasi."""
    root = Path(data_dir) / "segmentasi"
    n, r, h = np.zeros(N + 1), np.zeros(N + 1), np.zeros(N + 1)
    for i in range((awal - 1) // 30 + 1, (akhir - 1) // 30 + 2):
        d = _baca(root / "transactions" / f"part-{i:03d}.parquet", ["customer_id", "day", "paid_rp"], akhir)
        m = d["day"] >= awal
        c = d["customer_id"][m].astype("int64")
        _tambah(n, c)
        _tambah(r, c, d["paid_rp"][m])
        _tambah(h, np.unique(c * 1000 + d["day"][m]) // 1000)
    return pd.DataFrame({"pesanan": n[1:], "bayar": r[1:], "hari": h[1:]})


# ---------------------------------------------------------------- fitur
RFM = ["recency", "frequency", "monetary"]
BLOK = {
    # lama keanggotaan tidak ikut; semua intensitas dibagi lama terdaftar (paparan)
    "aktivitas": ["laju_pesanan", "laju_belanja", "laju_hari", "laju_pesanan_90", "laju_belanja_90", "laju_hari_180",
                  "kebaruan", "laju_sesi"],
    "perubahan": ["tren_pesanan", "tren_sesi", "variasi_jeda"],
    "promosi": ["porsi_voucher", "kedalaman_diskon", "porsi_gratis_ongkir"],
    "waktu": ["porsi_dini_hari", "porsi_pagi", "porsi_petang", "porsi_akhir_pekan"],
    "kategori": ["konsentrasi_kategori", "ragam_kategori", "tingkat_harga", "unit_per_pesanan", "nilai_pesanan"],
    "penelusuran": ["sesi_per_pesanan", "porsi_simpan", "porsi_keranjang", "durasi_interaksi", "ragam_jelajah",
                    "sesi_dini_hari"],
    "ulasan": ["porsi_ulasan", "rata_bintang"],
}
FITUR = [f for b in BLOK.values() for f in b]


def fitur_rfm(d: pd.DataFrame, batas: int) -> pd.DataFrame:
    """RFM persis seperti notebook dosen: 631 (batas+1) sebagai penanda tanpa pesanan."""
    return pd.DataFrame({"recency": np.where(d["terakhir"] == 0, batas + 1, batas - d["terakhir"]),
                         "frequency": d["n"], "monetary": d["bayar"]}).astype("float64")


def _porsi(k, n, m=6.0):
    """Porsi yang disusutkan ke rata-rata populasi sebanyak `m` kejadian semu, lalu arcsin-akar.

    Pelanggan dengan sedikit kejadian mendekati rata-rata, bukan 0% atau 100%.
    """
    k, n = np.asarray(k, "float64"), np.asarray(n, "float64")
    p = k.sum() / max(n.sum(), 1)
    return np.arcsin(np.sqrt(np.clip((k + m * p) / (n + m), 0, 1)))


def _rata(jumlah, n, m=3.0):
    jumlah, n = np.asarray(jumlah, "float64"), np.asarray(n, "float64")
    return (jumlah + m * jumlah.sum() / max(n.sum(), 1)) / (n + m)


def fitur_perilaku(d: pd.DataFrame, Kp, Ks, batas: int) -> pd.DataFrame:
    """30-an fitur dari pesanan, sesi, ulasan, dan voucher. `d` harus sudah dipotong pada `batas`."""
    d = d[d["signup_day"] <= batas]
    i = d.index.to_numpy()
    Kp, Ks = Kp[i].astype("float64"), Ks[i].astype("float64")
    lama = (batas - d["signup_day"] + 1).to_numpy("float64")
    n, s = d["n"].to_numpy(), d["sesi"].to_numpy()

    def laju(k, w=None, prior=15.0):
        """log(kejadian per 30 hari terdaftar); prior 15 hari menahan akun yang baru beberapa hari."""
        e = lama if w is None else np.minimum(lama, w)
        k = np.asarray(k, "float64")
        r0 = k.sum() / e.sum()
        return 30 * (k + prior * r0) / (e + prior)

    aov = np.log(d["bayar"].sum() / n.sum())
    f = {
        "laju_pesanan": np.log(laju(n)), "laju_belanja": np.log1p(laju(d["bayar"]) / 1000),
        "laju_hari": np.log(laju(d["hari_beli"])), "laju_pesanan_90": np.log1p(laju(d["n_90"], 90)),
        "laju_belanja_90": np.log1p(laju(d["bayar_90"], 90) / 1000), "laju_hari_180": np.log1p(laju(d["hari_180"], 180)),
        # hari tanpa belanja, dibatasi lama terdaftar sehingga akun baru tidak dianggap lama hilang
        "kebaruan": -np.log1p(np.where(n > 0, batas - d["terakhir"], lama)),
        "laju_sesi": np.log(laju(s)),
        "tren_pesanan": np.log((laju(d["n_180"], 180, 30) + .1) / (laju(n, None, 30) + .1)),
        "tren_sesi": np.log((laju(d["sesi_180"], 180, 30) + .1) / (laju(s, None, 30) + .1)),
        "porsi_voucher": _porsi(d["voucher"], n), "kedalaman_diskon": _porsi(d["diskon"], d["sub"], 6 * 180_000.0),
        "porsi_gratis_ongkir": _porsi(d["gratis_ongkir"], n),
        "porsi_dini_hari": _porsi(d["jam0"], n), "porsi_pagi": _porsi(d["jam1"], n), "porsi_petang": _porsi(d["jam3"], n),
        "porsi_akhir_pekan": _porsi(d["akhir_pekan"], n),
        "tingkat_harga": _rata(d["log_harga"], n), "unit_per_pesanan": np.log(_rata(d["qty"], n)),
        "nilai_pesanan": np.log((d["bayar"] + 3 * np.exp(aov)) / (n + 3)),
        "sesi_per_pesanan": np.log((s + 3) / (n + 3)),
        "porsi_simpan": _porsi(d["simpan"], d["interaksi"]), "porsi_keranjang": _porsi(d["keranjang"], d["interaksi"]),
        "durasi_interaksi": _rata(d["durasi"], d["interaksi"]), "sesi_dini_hari": _porsi(d["sesi_jam0"], s),
        "porsi_ulasan": _porsi(d["ulasan"], n), "rata_bintang": _rata(d["bintang"], d["ulasan"]),
    }
    pop = Kp.sum(0) / Kp.sum()
    Q = (Kp + 6 * pop) / (n[:, None] + 6)
    f["konsentrasi_kategori"] = np.log((Q**2).sum(1))
    f["ragam_kategori"] = np.log1p((Kp > 0).sum(1)) - 0.5 * np.log1p(n)
    Qs = (Ks + 6 * Ks.sum(0) / Ks.sum()) / (s[:, None] + 6)
    f["ragam_jelajah"] = -np.log((Qs**2).sum(1))
    m = np.maximum(d["hari_beli"].to_numpy() - 1, 0)
    rj = np.where(m > 0, d["jeda"] / np.maximum(m, 1), 0)
    vj = np.where(m > 1, d["jeda2"] / np.maximum(m, 1) - rj**2, 0)
    cv = np.where(m > 1, np.sqrt(np.maximum(vj, 0)) / np.maximum(rj, 1), 0)
    f["variasi_jeda"] = (cv * m + 3 * 0.9) / (m + 3)
    X = pd.DataFrame({k: np.asarray(f[k], "float64") for k in FITUR}, index=d["customer_id"].to_numpy())
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Fitur segmentasi memuat nilai tidak berhingga.")
    return X


def r2_terpisah(label, Y, seed=SEED, noise=-1) -> np.ndarray:
    """R2 per kolom Y (log1p): rerata segmen dari separuh pelanggan, diuji pada separuh lain, dua arah."""
    label = np.asarray(label)
    Y = np.asarray(Y, "float64")
    _, kode = np.unique(label, return_inverse=True)
    nk = kode.max() + 1
    acak = np.random.default_rng(seed).permutation(len(Y)) % 2
    hasil = []
    for a in (0, 1):
        latih, uji = acak == a, acak != a
        umum = Y[latih].mean(0)
        jml = np.maximum(np.bincount(kode[latih], minlength=nk), 1)
        ada = np.bincount(kode[latih], minlength=nk) > 0
        rr = []
        for j in range(Y.shape[1]):
            mu = np.where(ada, np.bincount(kode[latih], Y[latih, j], nk) / jml, umum[j])
            pred = np.where(label == noise, umum[j], mu[kode])[uji]
            y = Y[uji, j]
            rr.append(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        hasil.append(rr)
    return np.mean(hasil, 0)


# ---------------------------------------------------------------- representasi
POLA = [f for f in FITUR if f not in BLOK["aktivitas"] + BLOK["perubahan"]]
PENGALI_POLA = 0.5
N_PC_POLA = 3
UTAMA = "Indeks aktivitas + 3 PC pola"


def baku(X):
    X = np.asarray(X, "float64")
    return (X - X.mean(0)) / X.std(0)


def latih_indeks(X_lama: pd.DataFrame, Y_lama: np.ndarray):
    """Indeks aktivitas: regresi dari fitur jendela lama ke perilaku 90 hari sesudahnya yang juga sudah lewat."""
    import lightgbm as lgb

    return [lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=200, subsample=0.5,
                              subsample_freq=1, random_state=SEED, n_jobs=THREADS, verbose=-1, deterministic=True,
                              force_row_wise=True).fit(X_lama.to_numpy(), Y_lama[:, j]) for j in range(3)]


def hitung_indeks(model, X: pd.DataFrame) -> np.ndarray:
    G = np.stack([m.predict(X.to_numpy()) for m in model], 1)
    v = baku(G).mean(1)
    return (v - v.mean()) / v.std()


def pc_pola(X: pd.DataFrame, n=N_PC_POLA):
    from sklearn.decomposition import PCA

    m = PCA(n, svd_solver="covariance_eigh").fit(baku(X[POLA]))
    U = m.transform(baku(X[POLA]))
    return U / U[:, 0].std(), m


def susun(indeks, U, pengali=PENGALI_POLA):
    return np.c_[indeks, pengali * U].astype("float32")


# ---------------------------------------------------------------- algoritma dan stabilitas
N_LATIH, N_WARD, N_SILUET = 60_000, 8_000, 5_000


def terdekat(A, pusat):
    return np.argmin(((A**2).sum(1)[:, None] - 2 * A @ pusat.T + (pusat**2).sum(1)[None]), 1)


def kelompokkan(A, algo, k, seed=SEED, n_latih=N_LATIH):
    """Latih pada sampel acak pelanggan, lalu beri label ke SEMUA pelanggan dengan aturan eksplisit.

    KMeans dan Ward: pusat terdekat (Euclid). GMM: komponen dengan probabilitas posterior terbesar.
    """
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.mixture import GaussianMixture

    rng = np.random.default_rng(seed)
    A = np.ascontiguousarray(A, "float32")
    n = N_WARD if algo == "Ward" else n_latih
    S = A[rng.choice(len(A), min(n, len(A)), replace=False)]
    if algo == "KMeans":
        pusat = KMeans(k, n_init=5, random_state=seed).fit(S).cluster_centers_
        return terdekat(A, pusat)
    if algo == "GMM":
        m = GaussianMixture(k, covariance_type="full", n_init=2, reg_covar=1e-4, max_iter=200, random_state=seed).fit(S.astype("float64"))
        return m.predict(A.astype("float64"))
    lab = AgglomerativeClustering(k, linkage="ward").fit_predict(S)
    return terdekat(A, np.stack([S[lab == j].mean(0) for j in range(k)]))


def representasi(X_lama, Y_lama, X, d, batas):
    """Semua representasi pada satu batas hari. Bagian terpandu belajar dari (X_lama, Y_lama), yang sudah lewat sebelum `batas`."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.decomposition import PCA

    with Ukur("indeks aktivitas") as u:
        model = latih_indeks(X_lama, Y_lama)
        ind = hitung_indeks(model, X)
    U, pca_pola = pc_pola(X)
    Z = baku(X)
    pca = PCA(8, svd_solver="covariance_eigh").fit(Z)
    pls = PLSRegression(5, scale=False).fit(baku(X_lama), Y_lama)
    return {"RFM (3 fitur)": baku(np.log1p(fitur_rfm(d, batas).to_numpy()[X.index.to_numpy() - 1])), "31 fitur dibakukan": Z,
            "PCA 8 komponen": pca.transform(Z), "PLS 5 komponen": pls.transform(Z), UTAMA: susun(ind, U)}, (model, ind, U, pca, pca_pola, u.detik)


def segmenkan(A, algo, k, belum, seed=SEED, n_latih=N_LATIH):
    """`k` cluster (label 0..k-1) ditambah satu segmen aturan (label k) untuk pelanggan yang belum pernah memesan.

    Porsi dan recency mereka tidak ada, hanya isian rata-rata. Aturan ini sama untuk semua representasi dan algoritma.
    """
    L = np.full(len(A), k)
    L[~belum] = kelompokkan(A[~belum], algo, k, seed, n_latih)
    return L


def rfm_notebook(R, seed=SEED):
    """Model awal dosen: MiniBatchKMeans 4 cluster pada RFM, semua pelanggan, tanpa segmen aturan."""
    from sklearn.cluster import MiniBatchKMeans

    return MiniBatchKMeans(4, batch_size=8192, n_init=3, random_state=seed).fit_predict(R.astype("float32"))


def cocok(a, b) -> float:
    """Porsi pelanggan yang tetap di segmen yang sama setelah nomor segmen dipasangkan optimal (Hungarian)."""
    from scipy.optimize import linear_sum_assignment

    T = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(T, (a, b), 1)
    i, j = linear_sum_assignment(-T)
    return T[i, j].sum() / len(a)


def uji_kandidat(nama, A, algo, k, belum, Y, Zp, Zs, sampel, seeds=(0, 1, 2), n_latih=N_LATIH):
    """Ukur satu kandidat. ARI dihitung tanpa segmen aturan, karena segmen itu selalu sama dan akan menaikkan angkanya."""
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    buat = (lambda s: rfm_notebook(A, s)) if algo == "MiniBatchKMeans" else (lambda s: segmenkan(A, algo, k, belum, s, n_latih))
    with Ukur() as u:
        L = buat(seeds[0])
    L_ = [L] + [buat(s) for s in seeds[1:]]
    Lb = [x[~belum] for x in L_]
    pas = [(i, j) for i in range(len(L_)) for j in range(i)]
    r = r2_terpisah(L, Y)
    uk = np.bincount(L, minlength=k if algo == "MiniBatchKMeans" else k + 1)
    s = L[sampel]
    return {"representasi": nama, "algoritma": algo, "k": k, "dimensi": A.shape[1], "r2": r.mean(), "r2_pesanan": r[0], "r2_bayar": r[1],
            "r2_hari": r[2], "r2_pola": r2_terpisah(L, Zp).mean(), "ari": np.mean([adjusted_rand_score(Lb[i], Lb[j]) for i, j in pas]),
            "tetap_bersama": np.mean([cocok(Lb[i], Lb[j]) for i, j in pas]),
            "siluet_ruang_sama": silhouette_score(Zs, s) if len(np.unique(s)) > 1 else np.nan,
            "siluet_ruang_sendiri": silhouette_score(np.asarray(A[sampel], "float64"), s) if len(np.unique(s)) > 1 else np.nan,
            "terkecil_persen": 100 * uk.min() / len(L), "detik": u.detik, "ram_tambahan_mb": u.puncak_mb - u.awal_mb, "ram_mb": u.puncak_mb,
            "sampel_latih": len(A) if algo == "MiniBatchKMeans" else N_WARD if algo == "Ward" else n_latih}


ARI_MIN, UKURAN_MIN, K_MAKS, POLA_MIN = 0.80, 1.0, 10, 0.10


def syarat(t: pd.DataFrame) -> pd.Series:
    """Stabil, tidak terlalu kecil, jumlahnya masih bisa dikelola, dan berbeda pola. Tidak memakai perilaku sesudah batas hari."""
    return (t["ari"] >= ARI_MIN) & (t["terkecil_persen"] >= UKURAN_MIN) & (t["k"] <= K_MAKS) & (t["r2_pola"] >= POLA_MIN)


def pilih(t: pd.DataFrame, skor="r2") -> pd.Series:
    """R2 perilaku ke depan tertinggi di antara kandidat yang memenuhi `syarat`."""
    return t[syarat(t)].sort_values(skor, ascending=False).iloc[0]


# ---------------------------------------------------------------- profil
def tabel_profil(d: pd.DataFrame, Kp, X: pd.DataFrame, L, batas) -> pd.DataFrame:
    """Angka mentah per segmen (rasio agregat, bukan rata-rata porsi per orang) dan populasi."""
    i = X.index.to_numpy() - 1
    d, K = d.iloc[i].reset_index(drop=True).copy(), Kp[i]
    lama = batas - d["signup_day"] + 1
    d["recency"] = np.where(d["terakhir"] == 0, np.nan, batas - d["terakhir"])
    d["_puncak"] = np.where(d["n"] >= 5, K.max(1) / np.maximum(d["n"], 1), np.nan)
    baris = []
    for s in [-1, *range(L.max() + 1)]:
        m = np.ones(len(L), bool) if s < 0 else L == s
        g = d[m]
        n, ss, it = g["n"].sum(), g["sesi"].sum(), g["interaksi"].sum()
        baris.append({"segmen": "Populasi" if s < 0 else str(s), "pelanggan": int(m.sum()), "porsi_persen": 100 * m.mean(),
                      "median_recency": g["recency"].median(), "median_pesanan": g["n"].median(), "median_belanja_ribu": g["bayar"].median() / 1000,
                      "pesanan_per_30hari": 30 * n / lama[m].sum(), "pesanan_90hari": g["n_90"].mean(),
                      "rasio_laju_90": (g["n_90"].sum() / np.minimum(lama[m], 90).sum()) / max(n / lama[m].sum(), 1e-9),
                      "nilai_pesanan_ribu": g["bayar"].sum() / max(n, 1) / 1000, "persen_voucher": 100 * g["voucher"].sum() / max(n, 1),
                      "persen_malam": 100 * (g["jam0"].sum() + g["jam3"].sum()) / max(n, 1), "persen_pagi": 100 * g["jam1"].sum() / max(n, 1),
                      "persen_dini_hari": 100 * g["jam0"].sum() / max(n, 1), "sesi_per_30hari": 30 * ss / lama[m].sum(),
                      "persen_kategori_utama": 100 * g["_puncak"].mean(), "unit_per_pesanan": g["qty"].sum() / max(n, 1),
                      "sesi_per_pesanan": ss / max(n, 1), "persen_simpan": 100 * g["simpan"].sum() / max(it, 1),
                      "persen_keranjang": 100 * g["keranjang"].sum() / max(it, 1), "ulasan_per_100_pesanan": 100 * g["ulasan"].sum() / max(n, 1),
                      "bintang": g["bintang"].sum() / max(g["ulasan"].sum(), 1), "median_lama_hari": lama[m].median(),
                      "persen_akun_baru_90": 100 * (lama[m] <= 90).mean(), "persen_tanpa_pesanan": 100 * (g["n"] == 0).mean(),
                      "persen_tanpa_aktivitas": 100 * ((g["n"] == 0) & (g["sesi"] == 0)).mean(), "persen_notifikasi": 100 * g["notifications_on"].mean()})
    return pd.DataFrame(baris)


def pasangan_rfm(P: pd.DataFrame, R: np.ndarray, Xp: np.ndarray, L):
    """Pasangan segmen dengan jarak RFM kecil tetapi jarak pola besar, tanpa segmen aturan (label terbesar)."""
    k = L.max()
    cr = np.stack([R[L == s].mean(0) for s in range(k)])
    cp = np.stack([Xp[L == s].mean(0) for s in range(k)])
    baris = [{"a": a, "b": b, "jarak_rfm": np.linalg.norm(cr[a] - cr[b]), "jarak_pola": np.linalg.norm(cp[a] - cp[b])}
             for a in range(k) for b in range(a + 1, k)]
    t = pd.DataFrame(baris)
    t["rasio"] = t["jarak_pola"] / (t["jarak_rfm"] + 0.05)
    return t.sort_values("rasio", ascending=False)


BELUM = "Belum pernah belanja"
AKSI = {  # nama: (aksi, isi program, ukuran keberhasilan)
    "Pelanggan inti": ("tanpa kontak", "Sudah sering belanja tanpa diskon; pantau saja.", "belanja 90 hari per pelanggan"),
    "Aktif belanja malam": ("rekomendasi", "Produk dari beberapa kategori, dikirim pukul 18-21.", "pesanan 90 hari per pelanggan"),
    "Aktif, terpusat satu kategori": ("rekomendasi", "Isi ulang dan produk baru di kategori utamanya, dikirim pagi sampai siang.", "pesanan 90 hari per pelanggan"),
    "Aktif, beragam waktu": ("rekomendasi", "Produk baru di kategori utamanya.", "pesanan 90 hari per pelanggan"),
    "Aktif, pemburu voucher": ("voucher", "Voucher dengan belanja minimum di atas nilai pesanan biasanya.", "margin setelah diskon per pelanggan"),
    "Menengah belanja malam": ("rekomendasi", "Produk dari beberapa kategori, dikirim pukul 18-21.", "persen membeli dalam 90 hari"),
    "Menengah, terpusat satu kategori": ("rekomendasi", "Pengingat isi ulang di kategori utamanya, dikirim pagi sampai siang.", "persen membeli dalam 90 hari"),
    "Menengah, beragam waktu": ("rekomendasi", "Produk terlaris di kategori utamanya.", "persen membeli dalam 90 hari"),
    "Menengah, pemburu voucher": ("voucher", "Voucher berbatas waktu.", "persen membeli dalam 90 hari"),
    "Banyak melihat, jarang membeli": ("rekomendasi", "Produk yang pernah dilihat atau disimpan.", "persen membeli dalam 90 hari"),
    "Mulai menjauh": ("ajakan kembali", "Ajakan kembali tanpa diskon di kategori utamanya.", "persen membeli dalam 90 hari"),
    "Tidak aktif": ("tanpa kontak", "Tidak dikirimi pesan massal; hanya kelompok uji yang dihubungi.", "persen membeli dalam 90 hari"),
    BELUM: ("rekomendasi", "Produk terlaris untuk pesanan pertama; yang pernah melihat produk mendapat produk itu.", "persen membeli dalam 90 hari"),
}


def beri_nama(P: pd.DataFrame) -> list[str]:
    """Nama dari aturan atas profil, sehingga tidak bergantung pada nomor segmen. Setiap kata di nama punya syaratnya sendiri."""
    pop, nama = P.iloc[0], []
    for _, r in P.iloc[1:].iterrows():
        i = lambda k: r[k] / pop[k]
        laju = i("pesanan_per_30hari")
        tingkat = "Aktif" if laju >= 1.2 else "Menengah"
        if r["persen_tanpa_pesanan"] > 99:
            s = BELUM
        elif r["rasio_laju_90"] < 0.2:
            s = "Tidak aktif"
        elif i("sesi_per_pesanan") > 2:
            s = "Banyak melihat, jarang membeli"
        elif r["rasio_laju_90"] < 0.6:
            s = "Mulai menjauh"
        elif laju > 2.5 and i("persen_voucher") < 1:
            s = "Pelanggan inti"
        elif i("persen_voucher") > 1.5:
            s = f"{tingkat}, pemburu voucher"
        elif i("persen_malam") > 1.3:
            s = f"{tingkat} belanja malam"
        elif i("persen_kategori_utama") > 1.2:
            s = f"{tingkat}, terpusat satu kategori"
        else:
            s = f"{tingkat}, beragam waktu"
        nama.append(s)
    return nama


PEMBEDA = {"Pelanggan inti": ("pesanan_per_30hari", "nilai_pesanan_ribu"), "Aktif belanja malam": ("persen_malam", "pesanan_per_30hari"),
           "Aktif, terpusat satu kategori": ("persen_kategori_utama", "persen_malam"), "Aktif, beragam waktu": ("pesanan_per_30hari", "persen_kategori_utama"),
           "Aktif, pemburu voucher": ("persen_voucher", "pesanan_per_30hari"), "Menengah belanja malam": ("persen_malam", "persen_pagi"),
           "Menengah, terpusat satu kategori": ("persen_kategori_utama", "persen_malam"), "Menengah, beragam waktu": ("pesanan_per_30hari", "persen_kategori_utama"),
           "Menengah, pemburu voucher": ("persen_voucher", "pesanan_per_30hari"), "Banyak melihat, jarang membeli": ("sesi_per_pesanan", "pesanan_per_30hari"),
           "Mulai menjauh": ("rasio_laju_90", "median_recency"), "Tidak aktif": ("rasio_laju_90", "median_recency"), BELUM: ("persen_tanpa_pesanan", "sesi_per_30hari")}
SATUAN = {"median_recency": 0, "pesanan_per_30hari": 2, "rasio_laju_90": 2, "nilai_pesanan_ribu": 0, "persen_voucher": 1, "persen_malam": 1, "persen_pagi": 1,
          "persen_kategori_utama": 1, "persen_tanpa_pesanan": 1, "sesi_per_30hari": 2, "unit_per_pesanan": 2, "sesi_per_pesanan": 2, "ulasan_per_100_pesanan": 1}


def ukuran_uji(ukuran, d, tersedia) -> dict:
    """Orang per kelompok uji. Efek minimum dinaikkan bertahap kalau dua kelompok tidak muat di segmen itu."""
    if d is None:
        return {"dasar": np.nan, "efek_minimum": np.nan, "n_per_kelompok": np.nan}
    if ukuran.startswith("persen"):
        q = d["depan_persen_beli"] / 100
        dasar, efek, langkah, ragam = 100 * q, 2.0, 0.5, 1e4 * q * (1 - q)
    else:
        k = "pesanan" if ukuran.startswith("pesanan") else "belanja_ribu"
        dasar, ragam = d[f"depan_{k}"], d[f"depan_sd_{k}"] ** 2
        efek, langkah = 0.05 * dasar, 0.01 * dasar
    hitung = lambda e: np.ceil(2 * (1.96 + 0.8416) ** 2 * ragam / e**2)
    while 2 * hitung(efek) > tersedia:
        efek += langkah
    return {"dasar": dasar, "efek_minimum": efek, "n_per_kelompok": hitung(efek)}


def tabel_aksi(P630, P540) -> pd.DataFrame:
    """Nama, aksi, dua angka pembeda terhadap populasi, dan ukuran kelompok uji.

    Ukuran sampel: alfa 5% dua arah, daya 80%. Untuk ukuran persen membeli, efek minimum 2 poin persen;
    untuk pesanan atau belanja per pelanggan, efek minimum 5% dari rata-rata. Keduanya dinaikkan kalau segmennya
    terlalu kecil untuk dua kelompok. Angka dasarnya perilaku hari
    541-630 pada segmen bernama sama yang dibentuk dari data hari 1-540.
    """
    n630, n540 = beri_nama(P630), beri_nama(P540)
    pop, baris = P630.iloc[0], []
    for nama, (_, r) in zip(n630, P630.iloc[1:].iterrows()):
        beda = PEMBEDA[nama]
        sama = [j for j, m in enumerate(n540) if m == nama]
        d = P540.iloc[1 + sama[0]] if sama else None
        aksi, isi, ukuran = AKSI[nama]
        baris.append({"segmen": r["segmen"], "nama": nama, "pelanggan": r["pelanggan"], "porsi_persen": r["porsi_persen"], "aksi": aksi, "program": isi,
                      "pembeda_1": beda[0], "nilai_1": round(r[beda[0]], SATUAN[beda[0]]), "populasi_1": round(pop[beda[0]], SATUAN[beda[0]]),
                      "pembeda_2": beda[1], "nilai_2": round(r[beda[1]], SATUAN[beda[1]]), "populasi_2": round(pop[beda[1]], SATUAN[beda[1]]),
                      "ukuran_keberhasilan": ukuran, "segmen_540": sama[0] if sama else -1, **ukuran_uji(ukuran, d, r["pelanggan"])})
    return pd.DataFrame(baris)


# ---------------------------------------------------------------- alur lengkap
def agregasi_cache(args, batas):
    f = Path(args.work_dir) / "segmentasi" / f"agregat_{batas}.parquet"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        with Ukur(f"segmentasi: agregasi sampai hari {batas}") as u:
            d, Kp, Ks, cek = agregasi(args.data_dir, batas)
        np.savez(f.with_suffix(".npz"), Kp=Kp, Ks=Ks)
        cek["detik"], cek["ram_mb"] = u.detik, u.puncak_mb
        f.with_suffix(".json").write_text(__import__("json").dumps(cek))
        d.to_parquet(f)
    z = np.load(f.with_suffix(".npz"))
    return pd.read_parquet(f), z["Kp"], z["Ks"], __import__("json").loads(f.with_suffix(".json").read_text())


def utama(args, folder=None, keluaran=None):
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score

    folder, keluaran = Path(folder or HASIL), Path(keluaran or REPO)
    hw = hardware()
    awal, lama, bentuk, akhir = (agregasi_cache(args, b) for b in (BATAS_BENTUK - 180, BATAS_BENTUK - 90, BATAS_BENTUK, BATAS_AKHIR))
    if args.sample:  # 40.000 pelanggan pertama sudah cukup untuk menguji alur
        awal, lama, bentuk = ((x[0].iloc[:40_000], x[1][:40_000], x[2][:40_000], x[3]) for x in (awal, lama, bentuk))

    # 1. audit
    simpan_tabel(pd.DataFrame([{"batas_hari": c["batas"], "ukuran": a, "sebelum": c[b], "sesudah": c[e], "selisih": c[e] - c[b]}
                               for c in (bentuk[3], akhir[3]) for a, b, e in (
        ("jumlah pesanan", "pesanan", "pesanan_sesudah"), ("total paid_rp", "bayar", "bayar_sesudah"),
        ("jumlah interaksi", "interaksi", "interaksi_sesudah"), ("jumlah sesi", "sesi", "sesi_sesudah"), ("jumlah ulasan", "ulasan", "ulasan_sesudah"),
        ("pesanan bervoucher", "pesanan_voucher", "pesanan_voucher_sesudah"), ("total discount_rp", "diskon", "diskon_sesudah"))]
    ), "segmentasi_rekonsiliasi.csv", folder)
    salah = {"pesanan yang tidak cocok dengan rumus paid_rp": akhir[3]["rumus_salah"],
             "voucher di luar kategori, periode, belanja minimum, atau nilai diskonnya": akhir[3]["voucher_salah"]}
    salah.update({k.replace("_", " "): v for k, v in periksa_ulasan(Path(args.data_dir) / "segmentasi").items()})
    simpan_tabel(pd.DataFrame({"pemeriksaan": salah.keys(), "jumlah_salah": salah.values()}), "segmentasi_periksa_data.csv", folder)
    d630 = akhir[0]
    kelompok = {"semua pelanggan": np.ones(len(d630), bool), "terdaftar setelah hari 540": d630["signup_day"] > 540,
                "tanpa pesanan": d630["n"] == 0, "tanpa sesi": d630["sesi"] == 0, "tanpa pesanan dan tanpa sesi": (d630["n"] == 0) & (d630["sesi"] == 0)}
    simpan_tabel(pd.DataFrame([{"kelompok": k, "pelanggan": int(np.sum(m)), "persen": 100 * np.mean(m)} for k, m in kelompok.items()]),
                 "segmentasi_kelompok_khusus.csv", folder)

    # 2. fitur dan target; target 541-630 hanya untuk menilai
    X0 = fitur_perilaku(*lama[:3], BATAS_BENTUK - 90)
    X = fitur_perilaku(*bentuk[:3], BATAS_BENTUK)
    ulang = lambda a, b, idx: np.log1p(masa_depan(args.data_dir, a, b).to_numpy()[idx - 1])
    Y0, Y = ulang(451, 540, X0.index.to_numpy()), ulang(541, 630, X.index.to_numpy())
    belum = bentuk[0]["n"].to_numpy()[X.index.to_numpy() - 1] == 0
    Z = baku(X)
    Zp = Z[:, [FITUR.index(f) for f in POLA]]
    rep, (model0, ind, U, pca, pca_pola, detik_indeks) = representasi(X0, Y0, X, bentuk[0], BATAS_BENTUK)
    simpan_tabel(pd.DataFrame({"komponen": np.arange(1, 9), "varians_persen": 100 * pca.explained_variance_ratio_,
                               "kumulatif_persen": 100 * np.cumsum(pca.explained_variance_ratio_)}), "segmentasi_pca.csv", folder)
    Zr = pca.inverse_transform(pca.transform(Z))

    def tersisa(A):  # porsi variasi tiap fitur yang masih bisa dipulihkan secara linear dari representasi A
        A = np.c_[A, np.ones(len(A))].astype("float64")
        return 1 - ((Z - A @ np.linalg.lstsq(A, Z, rcond=None)[0]) ** 2).mean(0)

    simpan_tabel(pd.DataFrame({"fitur": FITUR, "r2_pca8": 1 - ((Z - Zr) ** 2).mean(0), "r2_pls5": tersisa(rep["PLS 5 komponen"]),
                               "r2_indeks_pola": tersisa(rep[UTAMA])}), "segmentasi_info_bertahan.csv", folder)
    muat_ = pd.DataFrame(pca_pola.components_.T, columns=[f"PC{j + 1}" for j in range(N_PC_POLA)])
    simpan_tabel(muat_.assign(fitur=POLA)[["fitur", *muat_.columns]], "segmentasi_pc_pola.csv", folder)

    # 3. kandidat: sampel siluet tetap untuk semua
    sampel = np.random.default_rng(SEED).choice(len(Z), min(N_SILUET, len(Z)), replace=False)
    Zs = Z[sampel]
    ks = (4, 8) if args.sample else (4, 6, 8, 9, 10, 12)
    algo_lain = (6,) if args.sample else (6, 8, 9, 10)

    def daftar(rep_, ind_, U_):
        """Semua kandidat (nama, matriks, algoritma, jumlah cluster, sampel latih) dengan urutan yang tetap."""
        yield "RFM notebook awal", rep_["RFM (3 fitur)"], "MiniBatchKMeans", 4, N_LATIH
        for nama, A in rep_.items():
            for k in ks:
                yield nama, A, "KMeans", k, N_LATIH
        for w in (0.8, 1.1):
            yield f"Indeks + pola, bobot pola {w}".replace(".", ","), susun(ind_, U_, w), "KMeans", 9, N_LATIH
        for k in ks[:3]:
            yield "Indeks aktivitas saja", ind_[:, None], "KMeans", k, N_LATIH
        for algo in ("GMM", "Ward"):
            for nama in ("RFM (3 fitur)", UTAMA):
                for k in algo_lain:
                    yield nama, rep_[nama], algo, k, N_LATIH
        for k in algo_lain[-2:]:  # KMeans dengan sampel sekecil Ward, supaya algoritmanya bisa dibandingkan adil
            yield f"{UTAMA} (sampel {N_WARD})", rep_[UTAMA], "KMeans", k, N_WARD

    baris = []
    for nama, A, algo, k, n_latih in daftar(rep, ind, U):
        baris.append(uji_kandidat(nama, A, algo, k, belum, Y, Zp, Zs, sampel, n_latih=n_latih))
        log("segmentasi:", nama, algo, k, round(baris[-1]["r2"], 4))
    T = pd.DataFrame(baris).assign(hardware=hw)
    T["layak"] = syarat(T)
    simpan_tabel(T, "segmentasi_eksperimen.csv", folder)
    best = pilih(T)
    nama, algo, k = best["representasi"], best["algoritma"], int(best["k"])
    assert nama in rep, nama
    A = rep[nama]
    log("segmentasi: terpilih", nama, algo, k, round(best["r2"], 4))

    # 4. apakah pemilihan ini hanya cocok untuk hari 541-630? Ulangi skornya satu jendela lebih awal (hari 451-540)
    Xa = fitur_perilaku(*awal[:3], BATAS_BENTUK - 180)
    Ya = ulang(BATAS_BENTUK - 179, BATAS_BENTUK - 90, Xa.index.to_numpy())
    repa, (_, inda, Ua, *_) = representasi(Xa, Ya, X0, lama[0], BATAS_BENTUK - 90)
    beluma = lama[0]["n"].to_numpy()[X0.index.to_numpy() - 1] == 0
    T["r2_jendela_awal"] = [r2_terpisah(rfm_notebook(B, 0) if al == "MiniBatchKMeans" else segmenkan(B, al, kk, beluma, 0, nl), Y0).mean()
                            for _, B, al, kk, nl in daftar(repa, inda, Ua)]
    best_awal = pilih(T, "r2_jendela_awal")
    simpan_tabel(T[["representasi", "algoritma", "k", "r2_jendela_awal", "r2", "layak"]].sort_values("r2_jendela_awal", ascending=False),
                 "segmentasi_cek_jendela.csv", folder)
    log("segmentasi: pemenang di jendela 451-540", best_awal["representasi"], best_awal["algoritma"], int(best_awal["k"]))

    # 5. stabilitas kandidat terbaik: 5 subsampel berbeda, pelanggan yang dibandingkan sama, tanpa segmen aturan
    LL = [segmenkan(A, algo, k, belum, s) for s in range(5)]
    r2_ulangan = [r2_terpisah(l_, Y).mean() for l_ in LL]
    LL = [l_[~belum] for l_ in LL]
    simpan_tabel(pd.DataFrame([{"ulangan_a": i, "ulangan_b": j, "ari": adjusted_rand_score(LL[i], LL[j]), "tetap_bersama_persen": 100 * cocok(LL[i], LL[j])} for i in range(5) for j in range(i + 1, 5)]), "segmentasi_stabilitas.csv", folder)

    # 6. validasi waktu: segmen hari 1-540 vs perilaku hari 541-630
    def urutkan(L, nilai_):
        """Nomor 0 untuk rata-rata indeks tertinggi; segmen aturan tetap bernomor terakhir."""
        peringkat = np.argsort(np.argsort([*(-nilai_[L == s].mean() for s in range(L.max())), np.inf]))
        return peringkat[L]

    L540 = urutkan(segmenkan(A, algo, k, belum), ind)
    P540 = tabel_profil(bentuk[0], bentuk[1], X, L540, BATAS_BENTUK)
    F = np.expm1(Y)
    P540 = P540.join(pd.DataFrame([{"depan_pesanan": F[m, 0].mean(), "depan_belanja_ribu": F[m, 1].mean() / 1000, "depan_hari": F[m, 2].mean(),
                                    "depan_persen_beli": 100 * (F[m, 0] > 0).mean(), "depan_sd_pesanan": F[m, 0].std(), "depan_sd_belanja_ribu": F[m, 1].std() / 1000}
                                   for m in [np.ones(len(L540), bool), *[L540 == s for s in range(k + 1)]]]))
    simpan_tabel(P540, "segmentasi_validasi_waktu.csv", folder)
    # contoh metrik menyesatkan: segmen dari indeks aktivitas saja, R2 tinggi tetapi pola belanjanya sama
    Li = segmenkan(ind[:, None], "KMeans", 4, belum)
    Lr = segmenkan(rep["RFM (3 fitur)"], "KMeans", k, belum)
    kunci = ["persen_voucher", "persen_malam", "persen_pagi", "persen_kategori_utama", "sesi_per_pesanan"]
    contoh = []
    for nm, l_ in (("Indeks aktivitas saja, 4 cluster", Li), (f"RFM, {k} cluster", Lr), (f"{nama}, {k} cluster", L540)):
        q = tabel_profil(bentuk[0], bentuk[1], X, l_, BATAS_BENTUK).iloc[1:]
        q = q[q["pesanan_per_30hari"] > 0]
        contoh.append({"segmentasi": nm, "r2": r2_terpisah(l_, Y).mean(), "r2_pola": r2_terpisah(l_, Zp).mean(),
                       **{f"{x}_{a}": getattr(q[x], a)() for x in kunci for a in ("min", "max")}})
    simpan_tabel(pd.DataFrame(contoh), "segmentasi_metrik_menyesatkan.csv", folder)
    pr = pasangan_rfm(P540, rep["RFM (3 fitur)"], Zp, L540)
    simpan_tabel(pr.head(10), "segmentasi_pasangan_rfm.csv", folder)
    # segmen RFM terbaik dengan jumlah segmen yang sama, untuk pembanding
    simpan_json({"terpilih": {"representasi": nama, "algoritma": algo, "k": k}, "r2": best["r2"], "r2_ulangan": r2_ulangan, "ari": best["ari"], "r2_pola": best["r2_pola"],
                 "r2_rfm_k_sama": T[(T.representasi == "RFM (3 fitur)") & (T.algoritma == "KMeans") & (T.k == k)]["r2"].iloc[0] if k in ks else None,
                 "r2_rfm_notebook_k4": T.loc[T.representasi == "RFM notebook awal", "r2"].iloc[0],
                 "r2_rfm_terbaik": T[T.representasi.str.startswith("RFM") & (T.k <= K_MAKS)]["r2"].max(),
                 "pelanggan_540": len(X), "belum_belanja_540": int(belum.sum()), "detik_indeks": detik_indeks,
                 "pemenang_jendela_awal": {**best_awal[["representasi", "algoritma", "k", "r2_jendela_awal", "r2"]].to_dict()}, "pasangan_rfm": [int(pr.iloc[0]["a"]), int(pr.iloc[0]["b"])],
                 "r2_dipilih_siluet": T.sort_values("siluet_ruang_sama", ascending=False).iloc[0][["representasi", "algoritma", "k", "r2", "siluet_ruang_sama"]].to_dict(),
                 "r2_indeks_tanpa_segmen": r2_langsung(model0, X, Y)}, "segmentasi_ringkas.json", folder)

    # 7. bangun ulang sampai hari 630 untuk semua pelanggan
    X1 = fitur_perilaku(*akhir[:3], BATAS_AKHIR)
    assert len(X1) == N
    ind1 = hitung_indeks(latih_indeks(X, Y), X1)
    belum1 = akhir[0]["n"].to_numpy() == 0
    if nama == UTAMA:
        A1 = susun(ind1, pc_pola(X1)[0])
    elif nama.startswith("RFM"):
        A1 = baku(np.log1p(fitur_rfm(akhir[0], BATAS_AKHIR).to_numpy()))
    elif nama.startswith("PCA"):
        A1 = PCA(8, svd_solver="covariance_eigh").fit_transform(baku(X1))
    elif nama.startswith("PLS"):
        A1 = PLSRegression(5, scale=False).fit(Z, Y).transform(baku(X1))
    else:
        A1 = baku(X1)
    with Ukur("segmentasi: model akhir") as um:
        L1 = urutkan(segmenkan(A1, algo, k, belum1), ind1)
    P630 = tabel_profil(akhir[0], akhir[1], X1, L1, BATAS_AKHIR)
    simpan_tabel(P630, "segmentasi_profil.csv", folder)
    simpan_tabel(tabel_aksi(P630, P540), "segmentasi_aksi.csv", folder)
    pindah = L1[X.index.to_numpy() - 1]
    simpan_tabel(pd.DataFrame(np.array([np.bincount(pindah[L540 == s], minlength=k + 1) for s in range(k + 1)]),
                              columns=[f"menjadi_{j}" for j in range(k + 1)]).rename_axis("segmen_540").reset_index(), "segmentasi_perpindahan.csv", folder)
    baru = (akhir[0]["signup_day"] > BATAS_BENTUK).to_numpy()
    n1 = akhir[0]["n"].to_numpy()
    belanja = baru & (n1 > 0)
    simpan_tabel(pd.DataFrame({"segmen": range(k + 1), "pelanggan_baru": np.bincount(L1[baru], minlength=k + 1),
                               "baru_sudah_belanja": np.bincount(L1[belanja], minlength=k + 1),
                               "median_pesanan_baru": pd.Series(n1[belanja]).groupby(L1[belanja]).median().reindex(range(k + 1)).to_numpy(),
                               "tanpa_pesanan": np.bincount(L1[(akhir[0]["n"] == 0).to_numpy()], minlength=k + 1),
                               "tanpa_aktivitas": np.bincount(L1[((akhir[0]["n"] == 0) & (akhir[0]["sesi"] == 0)).to_numpy()], minlength=k + 1)}),
                 "segmentasi_penempatan_khusus.csv", folder)
    ids = pd.read_csv(Path(args.data_dir) / "segmentasi" / "sample_submission.csv", usecols=["customer_id"])
    hasil = ids.merge(pd.DataFrame({"customer_id": X1.index, "cluster": L1.astype(int)}), on="customer_id", how="left", validate="one_to_one")
    assert hasil["cluster"].notna().all() and len(hasil) == N
    keluaran.mkdir(parents=True, exist_ok=True)
    hasil.astype({"cluster": int}).to_csv(keluaran / "cluster.csv", index=False, lineterminator="\n")
    if not args.sample:
        np.savez_compressed(Path(args.work_dir) / "segmentasi" / "label.npz", L540=L540, L630=L1, ind=ind, U=U, sampel=sampel)
    simpan_json({"ari_540_630": adjusted_rand_score(L540, pindah), "tetap_540_630": cocok(L540, pindah), "detik_model_akhir": um.detik, "ram_model_akhir_mb": um.puncak_mb}, "segmentasi_akhir.json", folder)
    gambar(T, P630, folder)


def r2_langsung(model, X, Y):
    """Batas atas praktis: R2 indeks sebagai prediksi langsung, tanpa dipadatkan menjadi segmen."""
    return float(np.mean([1 - ((Y[:, j] - m.predict(X.to_numpy())) ** 2).mean() / Y[:, j].var() for j, m in enumerate(model)]))


PETA = {"pesanan_per_30hari": "Pesanan per 30 hari", "rasio_laju_90": "90 hari terakhir vs biasanya", "nilai_pesanan_ribu": "Nilai pesanan",
        "persen_voucher": "Pakai voucher", "persen_malam": "Belanja malam (18-06)", "persen_pagi": "Belanja pagi (06-12)",
        "persen_kategori_utama": "Terpusat 1 kategori", "unit_per_pesanan": "Unit per pesanan", "sesi_per_pesanan": "Sesi per pesanan",
        "ulasan_per_100_pesanan": "Ulasan per 100 pesanan"}


def gambar(T, P, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    gaya()
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
    m = (T["algoritma"] == "KMeans") & (T["dimensi"] > 1) & ~T["representasi"].str.contains("bobot|sampel")
    for i, (nama, g) in enumerate(T[m].groupby("representasi", sort=False)):
        w = WARNA[i]
        ax[0].plot(g["k"], g["r2"], marker="o", ms=4, lw=1.8, color=w, label=nama)
        ax[1].plot(g["k"], g["ari"], marker="o", ms=4, lw=1.8, color=w)
    ax[1].axhline(ARI_MIN, color="#555555", ls="--", lw=1)
    ax[1].text(ax[1].get_xlim()[0] + .1, ARI_MIN + .01, "batas 0,80", fontsize=7.5, color="#555555")
    ax[0].set_ylabel("R² perilaku hari 541-630")
    ax[1].set_ylabel("ARI antar ulangan")
    for a in ax:
        a.set_xlabel("Jumlah cluster")
        a.yaxis.set_major_formatter(koma(2))
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.14))
    fig.tight_layout()
    fig.savefig(Path(folder) / "segmentasi_kandidat.png")
    plt.close(fig)
    # indeks terhadap populasi = 100; warna memakai log rasio agar 50 dan 200 sama jauhnya
    pop, seg = P.iloc[0], P.iloc[1:].assign(nama=beri_nama(P)).query("nama != @BELUM")  # tanpa pesanan: semua angka belanjanya nol
    I = np.array([[100 * r[k] / pop[k] for k in PETA] for _, r in seg.iterrows()], dtype=float)
    fig, ax = plt.subplots(figsize=(7.4, 0.33 * len(seg) + 1.5))
    ax.imshow(np.log2(np.maximum(I, 10) / 100), cmap=LinearSegmentedColormap.from_list("bg", ["#257de0", "#f2f2f2", "#f47230"]), vmin=-1.5, vmax=1.5, aspect="auto")
    for i in range(I.shape[0]):
        for j in range(I.shape[1]):
            ax.text(j, i, f"{I[i, j]:.0f}", ha="center", va="center", fontsize=8, color="#1a1a1a")
    ax.set_xticks(range(len(PETA)), PETA.values(), rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(seg)), [f"{s}. {m}" for s, m in zip(seg["segmen"], seg["nama"])], fontsize=8)
    ax.grid(False)
    ax.tick_params(length=0)
    fig.savefig(Path(folder) / "segmentasi_peta.png")
    plt.close(fig)


if __name__ == "__main__":
    a = argumen(__doc__).parse_args()
    if a.sample:
        utama(a, Path(a.work_dir) / "sampel" / "hasil", Path(a.work_dir) / "sampel")
    else:
        utama(a)
