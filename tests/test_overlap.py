import pytest
from _builders import H9, H10, T

from mipso_uctp.parser import _bits
from mipso_uctp.problem import time_overlap


@pytest.mark.parametrize("a, b, expected", [
    # hari sama, jam identik
    (T("1000000", H9), T("1000000", H9), True),
    # hari sama, overlap sebagian (09:00-10:00 vs 09:30-10:30)
    (T("1000000", H9), T("1000000", H9 + 6), True),
    # bersebelahan: 09:00-10:00 lalu 10:00-11:00 -> TIDAK beririsan
    (T("1000000", H9), T("1000000", H10), False),
    # jam sama, hari beda
    (T("1000000", H9), T("0100000", H9), False),
    # MWF vs Rabu saja -> ada hari sama
    (T("1010100", H9), T("0010000", H9), True),
    # TTh vs MWF -> tidak ada hari sama
    (T("0101000", H9), T("1010100", H9), False),
    # satu kelas memuat yang lain (09:00-11:00 vs 09:30-10:00)
    (T("1000000", H9, 24), T("1000000", H9 + 6, 6), True),
    # waktu sama tapi dates (tanggal semester) tidak beririsan
    (T("1000000", H9, dates="11110000"), T("1000000", H9, dates="00001111"), False),
    # dates beririsan sebagian
    (T("1000000", H9, dates="11110000"), T("1000000", H9, dates="00011111"), True),
])
def test_time_overlap(a, b, expected):
    assert time_overlap(a, b) is expected
    assert time_overlap(b, a) is expected        # simetris


def test_dates_padding_right():
    # bitstring pendek di-pad nol di kanan (asumsi: tanggal acuan sama)
    assert _bits("11", 4) == 0b1100
    assert _bits("1111", 4) & _bits("11", 4) == 0b1100
    assert _bits("0011", 4) & _bits("11", 4) == 0
