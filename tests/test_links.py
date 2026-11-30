"""M5d: the global slice cursor (cursor group "global" mirrors global.cursor) and the camera link group of the 3D panels."""
import pytest

from tomohub.errors import TomoHubError
from tomohub.scene import Scene


def cursors(sc):
    return {k: p["params"].get("cursor") for k, p in sc.state["panels"].items() if p["type"] in ("viewer", "ortho")}


def test_global_cursor_follows_the_header_and_the_panels():
    sc = Scene(None)
    sc.apply({"panels": {"new:a": {"type": "viewer", "params": {"cursor": [1, 2, 3]}, "link": {}}, "new:b": {"type": "viewer", "link": {}}, "new:o": {"type": "ortho", "link": {}}, "new:v": {"type": "volume3d"}}})
    assert sc.state["global"]["cursor"] is None                                                                      # (panels made with an empty link start outside the global group)
    sc.apply({"panels": {"p1": {"link": {"cursor": "global"}}, "p2": {"link": {"cursor": "global"}}}})
    assert sc.state["global"]["cursor"] == [1, 2, 3] and cursors(sc)["p1"] == cursors(sc)["p2"] == [1, 2, 3]         # the first to join lends its cursor
    sc.apply({"global": {"cursor": [5, 6, 7]}})
    assert cursors(sc)["p1"] == cursors(sc)["p2"] == [5, 6, 7]
    sc.apply({"panels": {"p2": {"params": {"cursor": [9, 8, 7]}}}})                                                  # moving a member moves the global cursor and the others
    assert sc.state["global"]["cursor"] == [9, 8, 7] and cursors(sc)["p1"] == [9, 8, 7]
    sc.apply({"panels": {"p3": {"link": {"cursor": "global"}}}})                                                      # an Ortho view can follow too, and takes the value
    assert cursors(sc)["p3"] == [9, 8, 7]
    sc.apply({"panels": {"p2": {"link": {"cursor": "vol"}}}})                                                         # leaving the group: it stops following
    sc.apply({"global": {"cursor": [1, 1, 1]}})
    assert cursors(sc)["p1"] == cursors(sc)["p3"] == [1, 1, 1] and cursors(sc)["p2"] == [9, 8, 7]
    with pytest.raises(TomoHubError):
        sc.apply({"global": {"cursor": [1, 2]}})
    with pytest.raises(TomoHubError):
        sc.apply({"panels": {"p4": {"link": {"cursor": "global"}}}})                                                  # a Volume panel has no cursor


def test_3d_panels_share_a_camera_group_by_default():
    sc = Scene(None)
    sc.apply({"panels": {"new:o": {"type": "ortho"}, "new:v": {"type": "volume3d"}}})
    assert sc.state["panels"]["p1"]["link"] == {"camera": "cam", "cursor": "global"}          # the Ortho view follows the global slice cursor by default, the Volume panel has no cursor
    assert sc.state["panels"]["p2"]["link"] == {"camera": "cam"}
    sc.apply({"panels": {"p1": {"params": {"camera": {"azimuth": 80, "elevation": 10, "zoom": 2}}}}})
    assert sc.state["panels"]["p2"]["params"]["camera"] == {"azimuth": 80.0, "elevation": 10.0, "zoom": 2.0}
    sc.apply({"panels": {"p2": {"link": {"camera": None}}}})                                                          # leave the group: independent again
    sc.apply({"panels": {"p1": {"params": {"camera": {"azimuth": -20}}}}})
    assert sc.state["panels"]["p2"]["params"]["camera"]["azimuth"] == 80.0


def test_the_projection_panel_can_hide_the_rotation_centre_line():
    sc = Scene(None)
    sc.apply({"panels": {"new:p": {"type": "projection"}}})
    assert sc.state["panels"]["p1"]["params"]["show_centre"] is True
    sc.apply({"panels": {"p1": {"params": {"show_centre": False}}}})
    assert sc.state["panels"]["p1"]["params"]["show_centre"] is False


def test_new_viewers_and_ortho_views_follow_the_global_cursor_by_default():
    sc = Scene(None)
    sc.apply({"panels": {"new:a": {"type": "viewer"}, "new:b": {"type": "viewer", "params": {"display": "diff", "against": "r2"}}, "new:o": {"type": "ortho"}}})
    assert all(sc.state["panels"][p]["link"]["cursor"] == "global" for p in ("p1", "p2", "p3"))
    sc.apply({"global": {"cursor": [4, 5, 6]}})
    assert cursors(sc) == {"p1": [4, 5, 6], "p2": [4, 5, 6], "p3": [4, 5, 6]}
    sc.apply({"panels": {"p2": {"link": {"cursor": None}}}})                                                          # one panel can step out
    sc.apply({"global": {"cursor": [1, 1, 1]}})
    assert cursors(sc)["p2"] == [4, 5, 6] and cursors(sc)["p1"] == [1, 1, 1]
