import json

import pytest

from tomohub.scene import HISTORY_DEPTH, Scene, SceneError, merge_patch, schema_text

LIM = {"n_projections": 48, "detector_shape": [24, 40]}


def S(**kw):
    return Scene(limits=LIM, **kw)


def test_merge_patch_rfc7396():
    assert merge_patch({"a": {"b": 1, "c": 2}}, {"a": {"b": None, "d": 3}}) == {"a": {"c": 2, "d": 3}}
    assert merge_patch({"a": [1, 2]}, {"a": [3]}) == {"a": [3]}


def test_new_panels_get_ids_and_free_cells_and_ids_are_never_reused():
    s = S()
    r = s.apply({"panels": {"new:a": {"type": "projection"}, "new:b": {"type": "sinogram", "params": {"row": 5}}}})
    assert r["new_panels"] == {"new:a": "p1", "new:b": "p2"}
    assert s.state["panels"]["p1"]["grid"] == {"row": 0, "col": 0, "w": 1, "h": 1} and s.state["panels"]["p2"]["grid"]["col"] == 1
    s.apply({"panels": {"p1": None}})
    assert s.apply({"panels": {"new:c": {"type": "plot"}}})["new_panels"] == {"new:c": "p3"}   # p1 is not reused


def test_a_bad_patch_changes_nothing_and_says_what_would_work():
    s = S()
    s.apply({"panels": {"new:a": {"type": "projection"}}})
    before = json.dumps(s.state, sort_keys=True)
    for patch, code in [({"panels": {"p1": {"params": {"colormap": "jet"}}}}, "invalid_value"),
                        ({"panels": {"p1": {"params": {"nope": 1}}}}, "unknown_key"),
                        ({"global": {"projection": 99}}, "out_of_range"),
                        ({"global": {"mode": "optical"}}, "invalid_value"),
                        ({"panels": {"new:x": {"type": "sinogram", "params": {"row": 24}}}}, "out_of_range"),
                        ({"panels": {"new:x": {"type": "projection", "grid": {"row": 0, "col": 0, "w": 1, "h": 1}}}}, "grid_overlap"),
                        ({"panels": {"new:x": {"type": "teapot"}}}, "invalid_value"),
                        ({"panels": {"new:x": {"type": "frame_stats", "params": {"keys": ["mean", "bogus"]}}}}, "invalid_value"),
                        ({"layout": {"columns": 9}}, "invalid_value"), ({"surprise": 1}, "unknown_key")]:
        with pytest.raises(SceneError) as e:
            s.apply(patch)
        assert e.value.code == code and e.value.hint, patch
        assert json.dumps(s.state, sort_keys=True) == before


def test_atomic_failure_in_the_second_half_of_a_patch():
    s = S()
    with pytest.raises(SceneError):
        s.apply({"global": {"projection": 3}, "panels": {"new:a": {"type": "projection", "params": {"colormap": "jet"}}}})
    assert s.state["global"]["projection"] == 0 and not s.state["panels"]


def test_range_forms():
    s = S()
    s.apply({"panels": {"new:a": {"type": "projection", "params": {"range": [0.0, 2.0]}}}})
    s.apply({"panels": {"p1": {"params": {"range": {"percentile": [2, 98]}}}}})
    s.apply({"panels": {"p1": {"params": {"range": None}}}})
    for bad in ([2, 1], {"percentile": [50, 40]}, "auto"):
        with pytest.raises(SceneError):
            s.apply({"panels": {"p1": {"params": {"range": bad}}}})


def test_type_change_resets_params():
    s = S()
    s.apply({"panels": {"new:a": {"type": "projection", "params": {"colormap": "magma"}}}})
    s.apply({"panels": {"p1": {"type": "sinogram"}}})
    assert s.state["panels"]["p1"]["params"]["colormap"] == "gray" and "show_mask" not in s.state["panels"]["p1"]["params"]


def test_undo_and_history_depth():
    s = S()
    for i in range(1, HISTORY_DEPTH + 6):
        s.apply({"global": {"projection": i}}, note=f"n{i}")
    assert s.undo_depth == HISTORY_DEPTH
    last = s.state["global"]["projection"]
    assert s.undo(1) == 1 and s.state["global"]["projection"] == last - 1
    assert s.undo(100) == HISTORY_DEPTH - 1 and s.undo(1) == 0   # history is bounded: the oldest states are gone


def test_save_restore_and_corrupt_file(tmp_path):
    f = str(tmp_path / "scene.json")
    s = Scene(f, limits=LIM)
    s.apply({"sources": {"scan": {"workspace": "w"}}, "panels": {"new:a": {"type": "frame_stats"}}, "global": {"projection": 7}})
    s2 = Scene(f, limits=LIM)
    assert s2.state == s.state and s2.restore_warning is None
    open(f, "w").write('{"schema": 1, "bogus": 1}')
    s3 = Scene(f, limits=LIM)
    assert s3.restore_warning and not s3.state["panels"] and (tmp_path / "scene.bak.json").exists()


def test_schema_text_lists_every_panel_and_default():
    t = schema_text()
    for w in ("projection", "sinogram", "frame_stats", "plot", "colormap", "mark_unselected", "Display mode"):
        assert w in t


# ---- colour-range link groups
def _two(s):
    s.apply({"panels": {"new:a": {"type": "projection"}, "new:b": {"type": "sinogram"}, "new:c": {"type": "projection", "link": {}}}})
    return s


def test_new_range_panels_join_g0_and_share_a_manual_range(tmp_path):
    s = _two(Scene(str(tmp_path / "s.json"), limits=LIM))
    assert [s.state["panels"][p]["link"] for p in ("p1", "p2", "p3")] == [{"range": "g0"}, {"range": "g0"}, {}]
    s.apply({"panels": {"p2": {"params": {"range": [0.5, 2.0]}}}})
    assert s.state["panels"]["p1"]["params"]["range"] == [0.5, 2.0] and s.state["panels"]["p2"]["params"]["range"] == [0.5, 2.0]
    assert s.state["panels"]["p3"]["params"]["range"] is None                    # not in the group
    s.apply({"panels": {"p1": {"params": {"range": None}}}})                     # back to automatic, for the whole group
    assert s.state["panels"]["p2"]["params"]["range"] is None


def test_joining_a_group_takes_its_range_and_leaving_keeps_the_own(tmp_path):
    s = _two(Scene(str(tmp_path / "s.json"), limits=LIM))
    s.apply({"panels": {"p1": {"params": {"range": [1.0, 3.0]}}, "p3": {"params": {"range": [9.0, 10.0]}}}})
    s.apply({"panels": {"p3": {"link": {"range": "g0"}}}})
    assert s.state["panels"]["p3"]["params"]["range"] == [1.0, 3.0]              # the stale own range does not leak into the group
    s.apply({"panels": {"p3": {"link": {"range": None}}}})
    s.apply({"panels": {"p3": {"params": {"range": [4.0, 5.0]}}}})
    assert s.state["panels"]["p1"]["params"]["range"] == [1.0, 3.0] and s.state["panels"]["p3"]["params"]["range"] == [4.0, 5.0]


def test_changing_the_display_mode_resets_manual_ranges(tmp_path):
    s = _two(Scene(str(tmp_path / "s.json"), limits=LIM))
    s.apply({"panels": {"p1": {"params": {"range": [1.0, 3.0]}}}})
    s.apply({"global": {"mode": "counts"}})
    assert s.state["panels"]["p1"]["params"]["range"] is None and s.state["panels"]["p2"]["params"]["range"] is None
    s.apply({"global": {"mode": "corrected"}, "panels": {"p1": {"params": {"range": [0.0, 1.0]}}}})     # a range named in the same patch wins
    assert s.state["panels"]["p2"]["params"]["range"] == [0.0, 1.0]


def test_a_frame_stats_panel_cannot_join_a_range_group(tmp_path):
    s = Scene(str(tmp_path / "s.json"), limits=LIM)
    with pytest.raises(SceneError) as e:
        s.apply({"panels": {"new:a": {"type": "frame_stats", "link": {"range": "g0"}}}})
    assert e.value.code == "invalid_value"


# ---- link groups for the Slice viewer: cursor, zoom and range
def test_viewers_share_cursor_zoom_and_range_through_the_default_group(tmp_path):
    s = Scene(str(tmp_path / "s.json"), limits=LIM)
    s.apply({"panels": {"new:a": {"type": "viewer"}, "new:b": {"type": "viewer", "params": {"recon": "r2"}}, "new:c": {"type": "viewer", "params": {"display": "diff", "against": "r2"}}}})
    P = type('P', (), {'__getitem__': lambda self, k: s.state['panels'][k]})()      # always the current state
    assert P["p1"]["link"] == P["p2"]["link"] == {"cursor": "global", "zoom": "vol", "range": "vol"}      # the slices follow the header's global sliders by default
    assert P["p3"]["link"] == {"cursor": "global", "zoom": "vol"}                                # a difference viewer has its own colour range
    s.apply({"panels": {"p1": {"params": {"cursor": [3, 40, 50], "views": {"z": [2.0, 10, 20]}, "range": [0.0, 1.0]}}}})
    for pid in ("p2", "p3"):
        assert P[pid]["params"]["cursor"] == [3, 40, 50] and P[pid]["params"]["views"] == {"z": [2.0, 10.0, 20.0]}
    assert P["p2"]["params"]["range"] == [0.0, 1.0] and P["p3"]["params"]["range"] is None
    s.apply({"panels": {"p2": {"link": {"zoom": None}}}})                                      # leave the zoom group, keep the cursor group
    s.apply({"panels": {"p1": {"params": {"views": None}}, "p2": {"params": {"cursor": [5, 6, 7]}}}})
    assert P["p1"]["params"]["views"] is None and P["p2"]["params"]["views"] == {"z": [2.0, 10.0, 20.0]}      # p2 no longer follows the zoom
    assert all(P[p]["params"]["cursor"] == [5, 6, 7] for p in ("p1", "p3"))                              # but still the cursor
    s.apply({"panels": {"p2": {"link": {"zoom": "vol"}}}})
    assert P["p2"]["params"]["views"] is None                                                  # joining takes the group's value


def test_link_kinds_are_checked_per_panel_type(tmp_path):
    s = Scene(str(tmp_path / "s.json"), limits=LIM)
    s.apply({"panels": {"new:a": {"type": "projection"}, "new:b": {"type": "viewer"}}})
    for bad in ({"p1": {"link": {"cursor": "g0"}}}, {"p2": {"link": {"zoom": "bad name!"}}}, {"p2": {"link": {"camera": "g0"}}}):
        with pytest.raises(SceneError):
            s.apply({"panels": bad})


def test_panel_labels_and_the_colour_bar_option(tmp_path):
    s = Scene(str(tmp_path / "s.json"), limits=LIM)
    s.apply({"panels": {"new:a": {"type": "viewer", "label": "centre 1009.2"}, "new:b": {"type": "projection"}}})
    assert s.state["panels"]["p1"]["label"] == "centre 1009.2" and "label" not in s.state["panels"]["p2"]
    assert s.state["panels"]["p1"]["params"]["colorbar"] is False and s.state["panels"]["p2"]["params"]["colorbar"] is False
    s.apply({"panels": {"p2": {"label": "raw look", "params": {"colorbar": True}}}})
    assert s.state["panels"]["p2"]["label"] == "raw look" and s.state["panels"]["p2"]["params"]["colorbar"] is True
    s.apply({"panels": {"p2": {"label": None}}})                                          # null clears the label
    assert "label" not in s.state["panels"]["p2"]
    with pytest.raises(SceneError):
        s.apply({"panels": {"p2": {"label": "x" * 81}}})
    with pytest.raises(SceneError):
        s.apply({"panels": {"p2": {"label": 5}}})
