import pytest

from tomohub.scan import Scan
from tomohub.synthetic import make_tiff_scan


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("synth") / "scan")
    spec, info = make_tiff_scan(folder)
    return spec, info


@pytest.fixture
def scan(synth):
    import copy
    spec, info = synth
    s = Scan(copy.deepcopy(spec))
    s.info = info
    return s
