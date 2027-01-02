"""Tes kebocoran waktu dan keutuhan agregasi segmentasi pada data sintetis kecil."""
import numpy as np
import pandas as pd
import pytest

import segmentasi as S

NP_, BATAS = 400, 545  # 545 jatuh di tengah berkas bulan ke-19


def tulis(akar, ubah_masa_depan=False):
    rng = np.random.default_rng(3)
    (akar / "transactions").mkdir(parents=True)
    (akar / "browsing_history").mkdir()
    prod = pd.DataFrame({"product_id": np.arange(1, 25_001), "category_id": rng.integers(1, 31, 25_000), "brand_id": 1,
                         "list_price_rp": rng.integers(10, 900, 25_000) * 1000, "seller_id": 1})
    prod.to_parquet(akar / "products.parquet")
    pd.DataFrame({"voucher_id": [7, 99], "start_day": 1, "end_day": 630, "category_id": 1, "discount_pct": 5, "min_basket_rp": 0,
                  "cap_rp": 10**6}).to_parquet(akar / "vouchers.parquet")
    daftar = np.where(rng.random(NP_) < .6, 1, rng.integers(2, 631, NP_))
    pd.DataFrame({"customer_id": np.arange(1, NP_ + 1), "signup_day": daftar, "region_id": 1, "acquisition_channel": 1,
                  "device_family": 1, "notifications_on": 1}).to_parquet(akar / "customers.parquet")
    n = 9000
    c = rng.integers(1, NP_ - 20, n)  # 20 pelanggan terakhir tanpa pesanan
    hari = np.sort(rng.integers(1, 631, n))
    p, q, dis, ong = rng.integers(1, 25_001, n), rng.integers(1, 4, n), rng.integers(0, 5, n) * 1000, rng.integers(0, 3, n) * 5000
    T = pd.DataFrame({"order_id": np.arange(1, n + 1), "customer_id": c, "day": hari, "hour": rng.integers(0, 24, n), "product_id": p,
                      "quantity": q, "voucher_id": (dis > 0) * 7, "discount_rp": dis, "shipping_rp": ong,
                      "paid_rp": prod["list_price_rp"].to_numpy()[p - 1] * q - dis + ong, "payment_method": rng.integers(1, 6, n)})
    B = pd.DataFrame({"session_id": np.arange(1, n + 1), "customer_id": rng.integers(1, NP_ + 1, n), "day": hari, "hour": rng.integers(0, 24, n),
                      "product_id": p, "event_type": rng.integers(1, 5, n), "dwell_sec": rng.integers(1, 200, n)})
    B = pd.concat([B, B.iloc[::3]]).sort_values("session_id")
    V = T.iloc[::5][["order_id", "customer_id", "day"]].copy()
    V["review_day"] = V["day"] + rng.integers(1, 15, len(V))
    V["stars"], V["topic"] = rng.integers(1, 6, len(V)), rng.integers(1, 6, len(V))
    V = V.drop(columns="day")
    if ubah_masa_depan:
        m = T["day"] > BATAS
        T.loc[m, ["customer_id", "quantity", "paid_rp", "voucher_id"]] = [1, 9, 10**8, 99]
        B.loc[B["day"] > BATAS, ["customer_id", "event_type"]] = [2, 3]
        r = V["review_day"] > BATAS  # termasuk ulasan terlambat untuk pesanan sebelum batas
        assert (r & V["order_id"].isin(T.loc[~m, "order_id"])).any()
        V.loc[r, ["customer_id", "stars"]] = [3, 1]
    for i in range(1, 22):
        for nama, D in (("transactions", T), ("browsing_history", B)):
            D[(D["day"] - 1) // 30 + 1 == i].to_parquet(akar / nama / f"part-{i:03d}.parquet", index=False)
    V.to_parquet(akar / "customer_reviews.parquet", index=False)
    return T, B, V


@pytest.fixture()
def dua(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "N", NP_)
    a = tulis(tmp_path / "a" / "segmentasi")
    tulis(tmp_path / "b" / "segmentasi", True)
    return S.agregasi(tmp_path / "a", BATAS), S.agregasi(tmp_path / "b", BATAS), a


def test_masa_depan_tidak_mengubah_fitur(dua):
    (d1, k1, s1, _), (d2, k2, s2, _), _ = dua
    pd.testing.assert_frame_equal(d1, d2)
    pd.testing.assert_frame_equal(S.fitur_perilaku(d1, k1, s1, BATAS), S.fitur_perilaku(d2, k2, s2, BATAS))
    pd.testing.assert_frame_equal(S.fitur_rfm(d1, BATAS), S.fitur_rfm(d2, BATAS))


def test_rekonsiliasi_dan_hitung_manual(dua):
    (d, K, _, cek), _, (T, B, V) = dua
    t = T[T["day"] <= BATAS]
    assert cek["pesanan"] == cek["pesanan_sesudah"] == len(t) and cek["bayar"] == cek["bayar_sesudah"] == t["paid_rp"].sum()
    assert cek["interaksi"] == cek["interaksi_sesudah"] == (B["day"] <= BATAS).sum()
    assert cek["pesanan_voucher"] == cek["pesanan_voucher_sesudah"] == (t["voucher_id"] > 0).sum()
    assert cek["diskon"] == cek["diskon_sesudah"] == t["discount_rp"].sum()
    assert cek["ulasan_sesudah"] == (V["review_day"] <= BATAS).sum() and cek["rumus_salah"] == 0
    g = t.groupby("customer_id")
    assert len(d) == NP_ and np.allclose(d["n"], g.size().reindex(d["customer_id"], fill_value=0))
    assert np.allclose(d["hari_beli"], g["day"].nunique().reindex(d["customer_id"], fill_value=0))
    assert np.allclose(d["jeda"], (g["day"].max() - g["day"].min()).reindex(d["customer_id"], fill_value=0))
    assert np.allclose(d["n_90"], t[t["day"] > BATAS - 90].groupby("customer_id").size().reindex(d["customer_id"], fill_value=0))
    assert np.allclose(K.sum(1), d["n"]) and (d["n"] == 0).sum() >= 20


def test_hanya_pelanggan_terdaftar(dua):
    (d, K, Ks, _), _, _ = dua
    X = S.fitur_perilaku(d, K, Ks, BATAS)
    assert set(X.index) == set(d.loc[d["signup_day"] <= BATAS, "customer_id"]) and np.isfinite(X.to_numpy()).all()


def test_r2_tidak_bergantung_nomor_dan_noise():
    rng = np.random.default_rng(0)
    L = rng.integers(0, 4, 4000)
    Y = L[:, None] * 1.0 + rng.normal(size=(4000, 3))
    assert np.allclose(S.r2_terpisah(L, Y), S.r2_terpisah((L * 7 + 3) % 28, Y))
    assert abs(S.r2_terpisah(rng.integers(0, 4, 4000), Y).mean()) < 0.01
    assert abs(S.r2_terpisah(np.full(4000, -1), Y).mean()) < 0.01


def test_cocok_tidak_terpengaruh_nomor():
    a = np.array([0, 0, 1, 1, 2, 2])
    assert S.cocok(a, np.array([2, 2, 0, 0, 1, 1])) == 1.0
    assert S.cocok(a, np.array([2, 2, 0, 0, 1, 0])) == pytest.approx(5 / 6)


def test_rekonsiliasi_dihitung_dari_tabel_gabungan(dua):
    """Angka "sesudah" harus sama dengan jumlah kolom pada tabel yang sudah digabung, sampai rupiah terakhir."""
    (d, _, _, cek), _, _ = dua
    for a, k in (("bayar", "bayar"), ("diskon", "diskon"), ("pesanan", "n"), ("sesi", "sesi")):
        assert int(d[k].sum()) == cek[f"{a}_sesudah"] == cek[a]


def test_segmen_aturan_untuk_yang_belum_belanja():
    rng = np.random.default_rng(0)
    A, belum = rng.normal(size=(3000, 3)), np.arange(3000) % 10 == 0
    for algo in ("KMeans", "GMM", "Ward"):
        L = S.segmenkan(A, algo, 4, belum, 1, 1000)
        assert set(L[belum]) == {4} and set(L[~belum]) == {0, 1, 2, 3}


def test_syarat_dan_pemilihan():
    t = pd.DataFrame({"ari": [.9, .7, .9, .9], "terkecil_persen": [3, 3, .5, 3], "k": [8, 8, 8, 12], "r2_pola": .2, "r2": [.3, .5, .6, .7]})
    assert S.syarat(t).tolist() == [True, False, False, False] and S.pilih(t)["r2"] == .3


def test_kelompok_uji_muat_di_segmen():
    d = {"depan_persen_beli": 50.0, "depan_pesanan": 2.0, "depan_sd_pesanan": 3.0}
    besar, kecil = S.ukuran_uji("persen membeli dalam 90 hari", d, 500_000), S.ukuran_uji("persen membeli dalam 90 hari", d, 18_000)
    assert besar["efek_minimum"] == 2.0 and kecil["efek_minimum"] > 2.0
    for ukuran in ("persen membeli dalam 90 hari", "pesanan 90 hari per pelanggan"):
        assert 2 * S.ukuran_uji(ukuran, d, 3_000)["n_per_kelompok"] <= 3_000
