"""Tes kebocoran waktu ritel: penjualan setelah cutoff tidak boleh mengubah fitur apa pun."""
import numpy as np
import pytest

import ritel as R


@pytest.fixture(scope="module")
def panel():
    """Panel sintetis kecil dengan struktur kolom yang sama."""
    rng = np.random.default_rng(0)
    nc, npr = 4, 30
    cab, prod = (a.ravel() for a in np.meshgrid(np.arange(nc), np.arange(npr), indexing="ij"))
    n = nc * npr
    D = rng.choice(R.DISKON, (n, R.N_PEKAN), p=[.7, .05, .07, .06, .06, .03, .03]).astype("uint8")
    return {"U": rng.poisson(rng.gamma(2, 10, (n, 1)), (n, R.N_PEKAN)).astype("float32"), "D": D,
            "P": rng.binomial(1, .13, (n, R.N_PEKAN)).astype("uint8"),
            "A": rng.binomial(1, .14, (n, R.N_PEKAN)).astype("uint8"),
            "R": np.full((n, R.N_PEKAN), 20_000, "float32"), "cabang": cab, "produk": prod, "kategori": prod % 6,
            "nama_cabang": np.arange(nc), "nama_produk": np.arange(npr), "nama_kategori": np.arange(6)}


@pytest.mark.parametrize("cutoff", [100, 148, 152])
def test_unit_setelah_cutoff_tidak_mengubah_fitur(panel, cutoff):
    asli = R.buat_fitur(panel, cutoff)
    for pengganti in (0.0, 1e6, np.nan):
        U = panel["U"].copy()
        U[:, cutoff:] = pengganti
        np.testing.assert_array_equal(asli, R.buat_fitur(dict(panel, U=U), cutoff))
    assert np.isfinite(asli).all()


def test_unit_sebelum_cutoff_memang_dipakai(panel):
    """Kontrol: tes di atas bermakna karena perubahan sebelum cutoff terlihat."""
    U = panel["U"].copy()
    U[:, 147] += 50
    assert not np.array_equal(R.buat_fitur(panel, 148), R.buat_fitur(dict(panel, U=U), 148))


def test_target_latih_berhenti_sebelum_cutoff(panel, tmp_path):
    _, _, asal = R.matriks_latih(panel, 148, tmp_path)
    assert asal.max() + R.H <= 148


def test_id_dan_stok_bukan_fitur():
    assert not {"id", "stok_awal", "isi_karton", "produk", "unit"} & set(R.FITUR)


def test_slow_seller_dari_masa_lalu(panel):
    U = panel["U"].copy()
    U[:, 148:] = 1e6
    np.testing.assert_array_equal(R.slow_seller(panel, 148), R.slow_seller(dict(panel, U=U), 148))


def test_wape():
    assert R.wape([0, 10, 10], [5, 10, 5]) == pytest.approx(50.0)
