"""Smoke test on a real Scan (compression-paper file_4, GigaFRoST 300x2016, 1001 projections); skipped where the data is not mounted."""
import os
import time

import pytest

from tomohub import stats
from tomohub.scan import Scan, propose_tiff_folder

FILE4 = "/myhome/data/sdate/shared/compression_paper/file_4_extracted"
pytestmark = pytest.mark.skipif(not os.path.isdir(FILE4), reason="file_4 not mounted")


@pytest.fixture(scope="module")
def real():
    return Scan(propose_tiff_folder(FILE4))


def test_proposal_matches_the_documented_layout(real):
    s = real.spec["source"]
    assert real.n == 1001 and real.shape == (300, 2016)
    assert s["darks"] == [0, 10] and s["flats"] == [10, 110] and s["projections"] == [110, 1111] and s["trailing_flats"] == [1111, 1211]
    assert real.angles[-1] - real.angles[0] == pytest.approx(180.0, abs=0.2)


def test_trailing_flats_are_copies_of_the_leading_ones(real):
    # DATA_REPORT section 6 asked whether the 100 trailing flats are genuine; here they are bit-identical to the leading flats
    assert real.flat_report()["identical"] is True


def test_frame_stats_on_the_real_scan(real, tmp_path):
    t0 = time.time()
    fs = stats.frame_stats(real, "corrected", pixel_stride=4, cache_dir=str(tmp_path))
    print(f"frame_stats on file_4: {time.time() - t0:.1f}s")
    assert len(fs["mean"]) == 1001 and (fs["mean"] > 0).all()
