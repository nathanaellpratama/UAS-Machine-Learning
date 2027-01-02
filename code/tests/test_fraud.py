"""Tes kebocoran waktu fraud, aturan antrean harian, dan metrik."""
import numpy as np
import pandas as pd
import pytest

import fraud as F


@pytest.fixture()
def transaksi():
    rng = np.random.default_rng(1)
    n = 4000
    waktu = np.sort(rng.integers(0, 3 * 86_400, n))
    return dict(akun=rng.integers(1, 200, n), merchant=rng.integers(1, 60, n), perangkat=rng.integers(1, 250, n),
                waktu=waktu, nominal=rng.integers(5_000, 900_000, n))


def test_masa_depan_tidak_mengubah_riwayat(transaksi):
    """Hapus atau acak semua transaksi setelah titik t: fitur sebelum t harus identik."""
    penuh = F.fitur_urutan(**transaksi)
    for potong in (500, 2000, 3500):
        t = transaksi["waktu"][potong]
        m = transaksi["waktu"] <= t
        np.testing.assert_allclose(F.fitur_urutan(**{k: v[m] for k, v in transaksi.items()}), penuh[m], rtol=1e-5)
        acak = {k: v.copy() for k, v in transaksi.items()}
        acak["nominal"][~m] = 1
        acak["akun"][~m] = 7
        np.testing.assert_allclose(F.fitur_urutan(**acak)[m], penuh[m], rtol=1e-5)


def test_detik_yang_sama_tidak_dihitung():
    n, akhir = F.sebelum(np.array([1, 1, 1, 2]), np.array([10, 20, 20, 20]))
    assert n.tolist() == [0, 1, 1, 0] and akhir.tolist() == [-1, 10, 10, -1]


def test_banding_hitung_manual(transaksi, monkeypatch):
    monkeypatch.setattr(F, "LEBAR", 86_400)  # data uji hanya 3 hari, jadi jendelanya dipersempit
    f = F.fitur_urutan(**transaksi)
    a, t, d = transaksi["akun"], transaksi["waktu"], transaksi["perangkat"]
    pertama = np.array([not ((a == a[j]) & (d == d[j]) & (t < t[j])).any() for j in range(len(a))])
    for i in (10, 777, 2500, 3999):
        lalu = (a == a[i]) & (t < t[i])
        dekat = (t < t[i]) & (t >= t[i] - 86_400)
        nilai = dict(zip(F.URUTAN, f[i]))
        assert nilai["akun_perangkat_30h"] == (dekat & (a == a[i]) & (d == d[i])).sum()
        assert nilai["detik_sejak_akun"] == (t[i] - t[lalu].max() if lalu.any() else -1)
        assert nilai["perangkat_baru_di_akun_30h"] == (dekat & (a == a[i]) & pertama).sum()


def test_antrean_seri_id_terkecil():
    q = F.antrean(np.array([5, 3, 9, 1, 2]), np.array([1, 1, 1, 2, 2]), np.array([.5, .5, .9, .1, .1]), kapasitas=2)
    assert q.tolist() == [False, True, True, True, True]
    q = F.antrean(np.array([5, 3, 9]), np.array([1, 1, 1]), np.array([.5, .5, .5]), kapasitas=1)
    assert q.tolist() == [False, True, False]


def test_recall_digabung_semua_hari():
    m = pd.DataFrame({"event_id": range(6), "day": [1, 1, 1, 2, 2, 2], "is_fraud": [1, 1, 1, 0, 0, 1]})
    r = F.nilai(m, np.array([.9, .8, .7, .1, .2, .9]), kapasitas=1)
    assert r["recall_250"] == pytest.approx(2 / 4) and r["precision_250"] == 1.0


def test_identitas_dan_label_bukan_fitur():
    terlarang = set(F.META) | {"is_fraud"}
    assert not terlarang & set(F.TURUNAN + F.URUTAN)


def test_pembagian_waktu():
    assert [F.bagian_file(i) for i in (1, 16, 17, 18, 19, 20)] == ["train"] * 2 + ["validation"] * 2 + ["test"] * 2
