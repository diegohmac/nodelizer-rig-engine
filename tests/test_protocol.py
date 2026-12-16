"""The protocol: JSON lines on stdout, stable error codes and exit codes, refused paths, the .npz
layouts, and PROTOCOL.md kept in step with the code."""
import json
import re
import sys
import zipfile

import numpy as np
import pytest

import rigfiles
from conftest import REPO, run_python, run_step, schema_validator

sys.path.insert(0, str(REPO))
from engine import events, layout, plainnpz, workspace  # noqa: E402
from engine.unirig import capture  # noqa: E402


def _error(run, code, exit_code=1):
    assert run.code == exit_code, run
    assert len([e for e in run.events if e["type"] in ("result", "error")]) == 1
    assert run.last["type"] == "error" and run.last["code"] == code, run.last
    assert run.last["code"] in events.ERROR_CODES
    return run.last


def _read_file(path, model="skintokens", **extra):
    arrays = {
        "format": plainnpz.text(layout.READ_FORMAT), "model": plainnpz.text(model),
        "engine_version": plainnpz.text("test"), "source_name": plainnpz.text("x.glb"),
        "has_skeleton": np.bool_(False), "bone_count": np.int64(0),
        "vertices": np.random.rand(10, 3), "faces": np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32),
    }
    if model == "unirig":
        arrays.update(vertex_normals=np.zeros((10, 3), np.float32), face_normals=np.zeros((2, 3), np.float32),
                      armature_bone_count=np.int64(0))
    arrays.update(extra)
    plainnpz.save(path, arrays)
    return path


# --- command line -------------------------------------------------------------------------------

def test_no_step(engine):
    _error(run_step(engine), "bad_arguments", 2)
    _error(run_step(engine, "dance"), "bad_arguments", 2)


def test_help_prints_nothing_on_stdout_but_the_error(engine):
    run = run_step(engine, "read", "--help")
    _error(run, "bad_arguments", 2)
    assert "--model" in run.stderr


def test_missing_option(engine, work):
    _error(run_step(engine, "read", "--model", "skintokens", "--work", work), "bad_arguments", 2)


def test_output_outside_the_work_folder(engine, inputs, work, scratch):
    run = run_step(engine, "read", "--model", "skintokens", "--input", inputs / "mine_rodin.glb",
                   "--output", scratch / "elsewhere.npz", "--work", work)
    _error(run, "bad_arguments", 2)
    run = run_step(engine, "read", "--model", "skintokens", "--input", inputs / "mine_rodin.glb",
                   "--output", work / ".." / "escape.npz", "--work", work)
    _error(run, "bad_arguments", 2)


def test_outputs_are_never_overwritten(engine, inputs, work):
    (work / "taken.npz").write_bytes(b"")
    run = run_step(engine, "read", "--model", "skintokens", "--input", inputs / "mine_rodin.glb",
                   "--output", work / "taken.npz", "--work", work)
    _error(run, "bad_arguments", 2)


def test_relative_and_missing_inputs(engine, work):
    _error(run_step(engine, "read", "--model", "unirig", "--input", "model.glb", "--output", work / "a.npz",
                    "--work", work), "bad_arguments", 2)
    _error(run_step(engine, "read", "--model", "unirig", "--input", work / "missing.glb", "--output",
                    work / "a.npz", "--work", work), "bad_input")
    (work / "notes.txt").write_text("x", encoding="utf-8")
    _error(run_step(engine, "read", "--model", "unirig", "--input", work / "notes.txt", "--output",
                    work / "a.npz", "--work", work), "bad_input")


def _fake_weights(folder, model="skintokens"):
    """Files at the right paths with the wrong bytes: enough to pass the presence check."""
    from engine.weights import WEIGHTS

    for rel in WEIGHTS[model]:
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(b"not the weights")
    return folder


def test_rig_option_checks(engine, work):
    read = _read_file(work / "x.read.npz")
    base = ["rig", "--input", read, "--output", work / "x.rig.npz", "--work", work, "--weights", work / "w"]
    _error(run_step(engine, *base, "--model", "skintokens", "--seed", "-1"), "bad_arguments", 2)
    _error(run_step(engine, *base, "--model", "skintokens", "--seed", str(2**32)), "bad_arguments", 2)
    _error(run_step(engine, *base, "--model", "skintokens", "--seed", "1", "--stage", "skin"), "bad_arguments", 2)
    _error(run_step(engine, *base, "--model", "unirig", "--seed", "1"), "bad_arguments", 2)
    _error(run_step(engine, *base, "--model", "unirig", "--seed", "1", "--stage", "skeleton", "--keep-skeleton"),
           "bad_arguments", 2)
    _error(run_step(engine, *base, "--model", "skintokens", "--seed", "1", "--standard-names", "maybe"),
           "bad_arguments", 2)
    _error(run_step(engine, *base, "--model", "skintokens", "--seed", "1", "--device", "-1"), "bad_arguments", 2)
    no_weights = [a for a in base if a not in ("--weights", work / "w")]
    _error(run_step(engine, *no_weights, "--model", "skintokens", "--seed", "1"), "bad_arguments", 2)


def _skeleton_doc(**fields):
    return dict({"format": "rig-engine/skeleton/1", "names": ["Hips", "Tail"], "parents": [-1, 0],
                 "joints": [[0, 0, 0], [0, 0, 1]], "tails": [[0, 0, 1], [0, 0, 2]]}, **fields)


def _rig_options(work, model):
    read = _read_file(work / "a.read.npz", model=model)
    return ["rig", "--input", read, "--output", work / "a.rig.npz", "--work", work, "--model", model,
            "--seed", "1", "--weights", work / "absent"]


@pytest.mark.parametrize("model,stage", [("skintokens", []), ("unirig", ["--stage", "skin"])])
def test_given_skeleton_options(engine, work, model, stage):
    path = work / "bones.json"
    path.write_text(json.dumps(_skeleton_doc()), encoding="utf-8")
    base = _rig_options(work, model)
    supplied = ["--skeleton", path]
    for opts in ([], ["--standard-names", "off"]):
        _error(run_step(engine, *base, *stage, *supplied, *opts), "bad_weights")
    for conflict in (["--keep-skeleton"], ["--standard-names", "on"]):
        _error(run_step(engine, *base, *stage, *supplied, *conflict), "bad_arguments", 2)
    _error(run_step(engine, *base, "--stage", "skeleton", *supplied), "bad_arguments", 2)
    _error(run_step(engine, *base, "--stage", "skeleton", "--keep-skeleton"), "bad_arguments", 2)
    _error(run_step(engine, *base, "--stage", "skeleton"), "bad_weights")


@pytest.mark.parametrize("key,value", [
    ("format", "rig-engine/skeleton/2"), ("extra", 0),
    ("names", ["Hips", "Hips"]), ("names", ["", "Tail"]), ("names", ["x" * 101, "Tail"]),
    ("names", ["Hips", 3]), ("parents", [-1, -1]), ("parents", [-1, 1]), ("parents", [-1, 2]),
    ("parents", [0, -1]), ("parents", [-1, False]), ("parents", [-1]), ("joints", [[0, 0, 0]]),
    ("joints", [[0, 0, 0], [0, 1]]), ("joints", [[0, 0, 0], [0, 0, float("nan")]]),
    ("joints", [[0, 0, 0], [0, 0, float("inf")]]), ("tails", [[0, 0, 0], [0, 0, "1"]]),
    ("tails", [[0, 0, 0], [0, 0, True]]),
])
def test_invalid_skeleton_data(engine, work, key, value):
    path = work / "bones.json"
    path.write_text(json.dumps(_skeleton_doc(**{key: value})), encoding="utf-8")
    error = _error(run_step(engine, *_rig_options(work, "skintokens"), "--skeleton", path), "bad_input")
    assert error["path"] == str(path)


def test_skeleton_file_needs_two_bones(engine, work):
    path = work / "one.json"
    path.write_text(json.dumps(_skeleton_doc(names=["Hips"], parents=[-1],
                                            joints=[[0, 0, 0]], tails=[[0, 0, 1]])), encoding="utf-8")
    error = _error(run_step(engine, *_rig_options(work, "skintokens"), "--skeleton", path), "bad_input")
    assert "at least two" in error["message"]


def test_skeleton_file_boundary(engine, work, tmp_path):
    base = _rig_options(work, "skintokens")
    valid = json.dumps(_skeleton_doc()).encode("utf-8")
    outside = tmp_path / "bones.json"
    outside.write_bytes(valid)
    link = work / "linked.json"
    link.symlink_to(outside)
    folder_link = work / "outside"
    folder_link.symlink_to(tmp_path, target_is_directory=True)
    inside = work / "bones.json"
    for bad_path in (outside, link, folder_link / "bones.json", inside):
        _error(run_step(engine, *base, "--skeleton", bad_path), "bad_input")
    _error(run_step(engine, *base, "--skeleton", "bones.json"), "bad_arguments", 2)
    exact_limit = valid.ljust(1024 * 1024, b" ")
    inside.write_bytes(exact_limit)
    _error(run_step(engine, *base, "--skeleton", inside), "bad_weights")
    for bad_data in (exact_limit + b" ", valid[:-1], valid + b"\xff", b"[]",
                     valid.replace(b'"names":', b'"names": [], "names":')):
        inside.write_bytes(bad_data)
        _error(run_step(engine, *base, "--skeleton", inside), "bad_input")


@pytest.mark.parametrize("model,stage,given", [
    ("skintokens", "skeleton", False), ("skintokens", None, True), ("unirig", "skin", True),
])
def test_protocol_2_rig_result_and_file(work, monkeypatch, model, stage, given):
    from types import SimpleNamespace

    from engine import cli
    from engine.skintokens import rig as skintokens
    from engine.steps import rig
    from engine.unirig import rig as unirig

    argv = _rig_options(work, model)
    if stage is not None:
        argv.extend(("--stage", stage))
    if given:
        path = work / "bones.json"
        path.write_text(json.dumps(_skeleton_doc()), encoding="utf-8")
        argv.extend(("--skeleton", path))
    args = cli.build_parser().parse_args(list(map(str, argv)))
    raw_read = (work / "a.read.npz").read_bytes()
    monkeypatch.setattr(rig.workspace, "set_environment", lambda *a: None)
    monkeypatch.setattr(rig.workspace, "check_code", lambda *a: work)
    monkeypatch.setattr(rig.weights, "folder", lambda *a: work)
    stats = dict(device=0, free_bytes=100, total_bytes=100, card="test")
    mock_cuda = SimpleNamespace(max_memory_allocated=lambda *a: 1, max_memory_reserved=lambda *a: 1)
    monkeypatch.setattr(rig.torchenv, "import_torch", lambda: SimpleNamespace(cuda=mock_cuda))
    monkeypatch.setattr(rig.torchenv, "card", lambda *a: stats)
    monkeypatch.setattr(rig.torchenv, "versions", lambda *a: dict(python="3", torch="2"))

    def fake_rig(_root, _weights, _path, arrays, *options, **kwargs):
        assert (kwargs["given"] is not None) == given
        assert bool(arrays["has_skeleton"]) == given
        assert options[2 if model == "skintokens" else 3] == (not given)
        joints = kwargs["given"]["joints"] if given else np.array([[0., 0, 0], [1., 0, 1]])
        local = np.repeat(np.eye(4)[None], 2, axis=0)
        local[:, :3, 3] = joints
        made = dict(matrix_local=local, parents=np.array([-1, 0]), joint_names=np.array(["Hips", "Tail"]),
                    vertices=arrays["vertices"], skin=np.ones((10, 2)) / 2)
        result_stage = "skeleton" if stage == "skeleton" else "final"
        skeleton, names = ("kept", "kept") if given else ("made", "numbered")
        if model == "skintokens":
            generated = rigfiles.skintokens_rig_from_read(made, skeleton=skeleton, names_source=names)
            if result_stage == "skeleton":
                generated["stage"] = plainnpz.text(result_stage)
                del generated["skin"]
        else:
            generated = rigfiles.unirig_rig_from_read(dict(made, names=made["joint_names"], faces=arrays["faces"],
                                                           joints=joints, tails=kwargs["given"]["tails"]),
                                                       result_stage, skeleton=skeleton, names_source=names)
        info = dict(stage=result_stage, bones=2, skeleton=skeleton, names=names, fingerprints={})
        if result_stage == "skeleton":
            info["skeleton_tokens"] = 9
        return generated, info

    monkeypatch.setattr(skintokens if model == "skintokens" else unirig, "rig", fake_rig)
    info = rig.run(args, SimpleNamespace(progress=lambda *args, **fields: None))
    result = dict(info, type="result", step="rig", protocol=2, seconds=0, forbidden_modules_loaded=[])
    schema_validator().validate(result)
    assert result.get("given") is (True if given else None)
    assert (work / "a.read.npz").read_bytes() == raw_read
    output = plainnpz.load(work / "a.rig.npz")
    assert plainnpz.as_text(output["format"]) == "rig-engine/rig/2"
    np.testing.assert_array_equal(output["vertices_read"], plainnpz.load(work / "a.read.npz")["vertices"])
    if given:
        np.testing.assert_array_equal(output["joints_read"], _skeleton_doc()["joints"])


def test_a_reindexed_table_is_written_in_row_order(tmp_path):
    """Both models put a given skeleton's bones back in order with skin[:, order], which NumPy makes in
    column order. The app's reader takes row order only, so the writer must never pass that on."""
    skin = np.arange(12, dtype=np.float32).reshape(4, 3)[:, np.array([2, 0, 1])]
    assert not skin.flags.c_contiguous
    plainnpz.save(tmp_path / "a.npz", {"skin": skin})
    with zipfile.ZipFile(tmp_path / "a.npz") as archive, archive.open("skin.npy") as entry:
        assert np.lib.format.read_magic(entry) == (1, 0)
        assert np.lib.format.read_array_header_1_0(entry)[:2] == ((4, 3), False)
    np.testing.assert_array_equal(plainnpz.load(tmp_path / "a.npz")["skin"], skin)


def test_skeleton_not_kept_reason_is_required():
    base = dict(type="error", step="rig", protocol=2, seconds=0, code="skeleton_not_kept", message="kept check")
    validator = schema_validator()
    assert not validator.is_valid(base)
    assert not validator.is_valid(dict(base, reason="unavailable"))
    assert not validator.is_valid(dict(base, code="bad_input", reason="moved"))
    for reason in ("too_many", "changed", "moved"):
        validator.validate(dict(base, reason=reason, keep_check={}))


def test_rig_refuses_a_read_file_for_the_other_model(engine, work):
    read = _read_file(work / "x.read.npz", model="unirig")
    error = _error(run_step(engine, "rig", "--model", "skintokens", "--input", read, "--output",
                            work / "x.rig.npz", "--work", work, "--weights", work, "--seed", "1"), "bad_input")
    assert "read the file again" in error["message"]


@pytest.mark.parametrize("model", ["skintokens", "unirig"])
def test_rig_names_the_missing_weights(engine, work, model):
    """Weights live outside the engine folder; a folder without them fails before PyTorch loads."""
    from engine.weights import WEIGHTS

    read = _read_file(work / "x.read.npz", model=model)
    args = ["rig", "--model", model, "--input", read, "--output", work / "x.rig.npz", "--work", work,
            "--weights", work / "empty", "--seed", "1"] + (["--stage", "skin"] if model == "unirig" else [])
    (work / "empty").mkdir()
    run = run_step(engine, *args)
    error = _error(run, "bad_weights")
    assert sorted(error["missing"]) == sorted(WEIGHTS[model])
    assert "loading_libraries" not in [e.get("stage") for e in run.events]
    assert not (work / "x.rig.npz").exists()


def test_rig_without_a_card(engine, work):
    """Weights in place (wrong bytes, which only loading would notice): the card check comes first."""
    read = _read_file(work / "x.read.npz")
    weights = _fake_weights(work / "weights")
    run = run_step(engine, "rig", "--model", "skintokens", "--input", read, "--output", work / "x.rig.npz",
                   "--work", work, "--weights", weights, "--seed", "1", "--device", "3")
    _error(run, "no_cuda")
    assert [e["stage"] for e in run.events if e["type"] == "progress"][:2] == ["starting", "loading_libraries"]


def test_cache_folder_after_a_kill(engine, work):
    """A marker left by a process that is gone means a step was killed: its CUDA cache is emptied and the
    marker removed. A live marker (this test's own process) leaves the cache alone."""
    read = _read_file(work / "x.read.npz")
    weights = _fake_weights(work / "weights")
    cache = work / "cache-kept"
    (cache / "cuda").mkdir(parents=True)
    (cache / "cuda" / "kernel.bin").write_bytes(b"x")
    (cache / ".in-use-999999").write_text("")  # no such process
    args = ["rig", "--model", "skintokens", "--input", read, "--output", work / "x.rig.npz", "--work", work,
            "--weights", weights, "--seed", "1", "--cache", cache]
    _error(run_step(engine, *args), "no_cuda")
    assert not (cache / "cuda" / "kernel.bin").exists() and (cache / "cuda").is_dir()
    assert sorted(p.name for p in cache.iterdir()) == ["cuda"], "markers left behind"
    (cache / "cuda" / "kernel.bin").write_bytes(b"x")
    import os

    (cache / f".in-use-{os.getpid()}").write_text("")
    (cache / ".in-use-999999").write_text("")
    _error(run_step(engine, *args), "no_cuda")
    assert (cache / "cuda" / "kernel.bin").exists(), "a live process's cache was emptied"


def test_write_checks_the_rig_file(engine, inputs, work):
    rig = rigfiles.skintokens_rig_from_read({
        "matrix_local": np.tile(np.eye(4), (2, 1, 1)), "parents": np.array([-1, 0]),
        "joint_names": plainnpz.texts(["a", "b"]), "vertices": np.zeros((3, 3)), "skin": np.ones((3, 2)) / 2})
    rig["skin"] = rig["skin"][:2]  # rows that don't match the vertices
    path = work / "bad.rig.npz"
    plainnpz.save(path, rig)
    _error(run_step(engine, "write", "--rig", path, "--input", inputs / "mine_rodin.glb", "--output",
                    work / "out.glb", "--work", work), "bad_input")


def test_reserved_names_are_refused_as_outputs(engine, inputs, work):
    for name in (".hidden.npz", "tmp", "cache"):
        run = run_step(engine, "read", "--model", "skintokens", "--input", inputs / "mine_rodin.glb",
                       "--output", work / name, "--work", work)
        _error(run, "bad_arguments", 2)


def test_probe_without_a_card(engine, work):
    weights = _fake_weights(work / "weights")
    run = run_step(engine, "probe", "--work", work, "--weights", f"skintokens={weights}",
                   "--weights", f"unirig={work / 'none'}", "--verify-weights")
    result = run.result
    assert result["cuda_available"] is False and result["devices"] == [] and result["default_device"] is None
    assert result["package"]["protocol"] == 2 and result["package"]["python"] == "python/tools/python.exe"
    st, ur = result["models"]["skintokens"], result["models"]["unirig"]
    assert st["code"] and st["weights"] is False and st["needs_free_bytes"] == int(5.5 * 2**30)
    assert all(f["present"] and not f["ok"] for f in st["verified"].values())
    assert ur["weights"] is False and len(ur["missing_weights"]) == 2 and ur["needs_free_bytes"] == int(7.5 * 2**30)


def test_probe_light(engine):
    run = run_step(engine, "probe", "--light")
    result = run.result
    assert result["light"] and "models" not in result and result["devices"] == []


def test_device_choice():
    from engine.steps import torchenv

    cards = [{"index": 0, "name": "a", "total_bytes": 8}, {"index": 1, "name": "b", "total_bytes": 24},
             {"index": 2, "name": "c", "total_bytes": 24}]
    assert torchenv.choose(cards, None) == 1  # most memory, lowest number on a tie
    assert torchenv.choose(cards, 2) == 2
    with pytest.raises(events.EngineError) as caught:
        torchenv.choose(cards, 5)
    assert caught.value.code == "no_cuda"
    with pytest.raises(events.EngineError):
        torchenv.choose([], None)


def test_a_step_needs_no_environment(engine, inputs, work):
    """The app's launcher passes only Windows' own five variables. With nothing at all here, the engine
    sets its own folders, every one inside the work folder."""
    run = run_step(engine, "read", "--model", "unirig", "--input", inputs / "mine_rodin.glb", "--output",
                   work / "a.npz", "--work", work, env={})
    assert run.result["faces"] > 0
    assert (work / "cache" / "home").is_dir() and (work / "tmp").is_dir()


# --- .npz files and layouts ---------------------------------------------------------------------

def test_plain_files_round_trip(tmp_path):
    arrays = {"a": np.arange(5, dtype=np.int32), "b": plainnpz.texts(["Zé", "mixamorig:Hips"]),
              "c": np.bool_(True), "d": plainnpz.text("text"), "e": np.random.rand(3, 4, 4).astype(np.float32)}
    plainnpz.save(tmp_path / "x.npz", arrays)
    back = plainnpz.load(tmp_path / "x.npz")
    for key, value in arrays.items():
        assert back[key].dtype == np.asarray(value).dtype
        np.testing.assert_array_equal(back[key], value)
    assert plainnpz.as_texts(back["b"]) == ["Zé", "mixamorig:Hips"]
    with pytest.raises(TypeError):
        plainnpz.save(tmp_path / "y.npz", {"x": np.array([None, 1], dtype=object)})
    assert not (tmp_path / "y.npz").exists()


def test_read_layout_checks(tmp_path):
    good = plainnpz.load(_read_file(tmp_path / "a.npz"))
    assert layout.check_read(good) == "skintokens"
    bad = dict(good, faces=np.array([[0, 1, 99]], dtype=np.int32))
    with pytest.raises(events.EngineError, match="outside"):
        layout.check_read(bad)
    bad = dict(good, has_skeleton=np.bool_(True))
    with pytest.raises(events.EngineError, match="lacks"):
        layout.check_read(bad)
    bad = dict(good, format=plainnpz.text("something/else"))
    with pytest.raises(events.EngineError):
        layout.check_read(bad)


def test_rig_layout_checks():
    rig = rigfiles.skintokens_rig_from_read({
        "matrix_local": np.tile(np.eye(4), (3, 1, 1)), "parents": np.array([-1, 0, 1]),
        "joint_names": plainnpz.texts(["a", "b", "c"]), "vertices": np.zeros((4, 3)), "skin": np.ones((4, 3)) / 3})
    assert layout.check_rig(rig) == ("skintokens", "final")
    stage = dict(rig, stage=plainnpz.text("skeleton"))
    stage.pop("skin")
    assert layout.check_rig(stage) == ("skintokens", "skeleton")
    for key in ("vertices_read", "joints_read"):
        missing = dict(rig)
        missing.pop(key)
        with pytest.raises(events.EngineError, match=key):
            layout.check_rig(missing)
        with pytest.raises(events.EngineError, match=key):
            layout.check_rig(dict(rig, **{key: np.full_like(rig[key], np.inf)}))
    for change, message in [({"parents": np.array([-1, -1, 1], np.int32)}, "one root"),
                            ({"names": plainnpz.texts(["a", "a", "c"])}, "repeated"),
                            ({"skin": np.full((4, 3), np.nan)}, "not numbers"),
                            ({"stage": plainnpz.text("skeleton")}, "stage")]:
        with pytest.raises(events.EngineError, match=message):
            layout.check_rig(dict(rig, **change))


def test_unirig_export_arguments_round_trip():
    recorder = capture.Recorder()
    recorder(object(), path="x.fbx", vertices=np.random.rand(5, 3).astype(np.float32),
             joints=np.random.rand(3, 3), skin=np.random.rand(5, 3), parents=[None, np.int64(0), 1],
             names=np.array(["a", "b", "mixamorig:c"]), faces=np.array([[0, 1, 2]]), group_per_vertex=4,
             tails=np.random.rand(3, 3), use_extrude_bone=False, use_connect_unique_child=False)
    call = recorder.calls[0]
    back = capture.to_call(capture.to_arrays(call))
    assert back["parents"] == [None, 0, 1] and back["names"] == ["a", "b", "mixamorig:c"]
    for key in ("vertices", "joints", "skin", "faces", "tails"):
        assert back[key].dtype == call[key].dtype
        np.testing.assert_array_equal(back[key], call[key])
    for key in capture.OPTION_ARGUMENTS:
        assert back[key] == call[key], key
    with pytest.raises(TypeError):
        recorder(object(), path="x", vertices=None, joints=None, skin=None, parents=[], names=[], colour="red")


def test_unirig_raw_data_without_pickle(engine, tmp_path):
    """The patched RawData saves plain arrays and loads them back as upstream's pickled files did:
    parents an object array of int and None, names a text array."""
    result = run_python(
        "import sys, json, numpy as np\n"
        "sys.path.insert(0, sys.argv[1] + '/models/unirig')\n"
        "from src.data.raw_data import RawData, RawSkin\n"
        "raw = RawData(vertices=np.random.rand(4, 3).astype(np.float32), vertex_normals=None,\n"
        "              faces=np.array([[0, 1, 2]]), face_normals=None, joints=np.random.rand(3, 3).astype(np.float32),\n"
        "              skin=np.random.rand(4, 3).astype(np.float32), parents=[None, 0, 1], names=['a', 'b', 'c'],\n"
        "              matrix_local=None, path=None, cls=None)\n"
        "raw.save(sys.argv[2])\n"
        "back = RawData.load(sys.argv[2])\n"
        "with np.load(sys.argv[2], allow_pickle=False) as data: files = sorted(data.files)\n"
        "print(json.dumps({'parents': list(back.parents), 'pdtype': str(back.parents.dtype),\n"
        "    'names': back.names.tolist(), 'ndtype': back.names.dtype.kind, 'files': files,\n"
        "    'no_skin': back.no_skin.tolist(), 'same': bool((back.joints == raw.joints).all())}))\n",
        engine, tmp_path / "raw_data.npz")
    assert result["parents"] == [None, 0, 1] and result["pdtype"] == "object"
    assert result["names"] == ["a", "b", "c"] and result["ndtype"] == "U"
    assert result["files"] == ["faces", "joints", "names", "parents", "skin", "vertices"]
    assert result["same"] and result["no_skin"] == [False, False, False]


# --- PROTOCOL.md in step with the code ------------------------------------------------------------

def _table_names(section):
    text = (REPO / "PROTOCOL.md").read_text(encoding="utf-8")
    match = re.search(rf"^## {re.escape(section)}\n(.*?)(?=^## )", text, re.S | re.M)
    assert match, f"PROTOCOL.md has no section {section}"
    return [m for m in re.findall(r"^\| `([^`]+)` \|", match.group(1), re.M)]


def test_protocol_lists_every_error_code():
    assert _table_names("Error codes") == list(events.ERROR_CODES)


def test_protocol_lists_every_environment_variable():
    assert _table_names("Environment") == list(workspace.ENVIRONMENT)


def test_model_errors_become_stable_codes():
    class OutOfMemoryError(RuntimeError):
        pass

    from engine import guard

    assert events.model_failure(OutOfMemoryError("CUDA out of memory"), "x").code == "out_of_memory"
    assert events.model_failure(ValueError("all input arrays must have the same shape"), "x").code == "rig_failed"
    assert events.model_failure(guard.ForbiddenImport("no bpy here"), "x").code == "forbidden_module"
    kept = events.EngineError("skeleton_not_kept", "x")
    assert events.model_failure(kept, "y") is kept


def test_heartbeat_lines_are_whole(tmp_path):
    """The heartbeat thread and the main thread write at once; every line stays whole and valid."""
    import io
    import time

    from conftest import check_lines

    stream = io.StringIO()
    log = events.Events(stream, "rig")
    log.starting()
    log.start_heartbeat()
    log.progress("generating")
    time.sleep(events.HEARTBEAT_AFTER + 1.0)
    for _ in range(2000):
        log.progress("generating")
    time.sleep(events.HEARTBEAT_AFTER + 1.0)
    log.error("rig_failed", "done")
    time.sleep(1.0)
    lines = check_lines(stream.getvalue())
    beats = [e for e in lines if e.get("heartbeat")]
    assert len(beats) >= 2 and all(b["stage"] == "generating" for b in beats)
    assert lines[-1]["type"] == "error", "a heartbeat came after the last line"


def test_events_are_single_json_lines(tmp_path):
    import io

    stream = io.StringIO()
    log = events.Events(stream, "rig")
    log.progress("card", free_bytes=np.int64(5), card="Zé")
    log.error("rig_failed", "two\nlines")
    log.progress("saving")  # nothing after the last line
    lines = stream.getvalue().splitlines()
    assert len(lines) == 2 and all(line.isascii() for line in lines)
    first = json.loads(lines[0])
    assert first["free_bytes"] == 5 and first["card"] == "Zé" and first["protocol"] == 2
    with pytest.raises(ValueError):
        events.EngineError("no_such_code", "x")


def test_protocol_lists_every_weight_file():
    from engine.weights import CONFIGS, WEIGHTS

    text = (REPO / "PROTOCOL.md").read_text(encoding="utf-8")
    section = text.split("## Weights\n", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| (SkinTokens|UniRig) \| `([^`]+)` \| `([0-9a-f]{64})` \|", section, re.M)
    listed = {(m.lower(), path, digest) for m, path, digest in rows}
    want = {(m, p, d) for m, files in WEIGHTS.items() for p, d in files.items()}
    want |= {(m, f"engine/models/{m}/{p}", d) for m, files in CONFIGS.items() for p, d in files.items()}
    assert listed == want


def test_protocol_lists_what_the_app_passes():
    import importlib.util

    spec = importlib.util.spec_from_file_location("kit", REPO / "windows-kit" / "run_engine_kit.py")
    kit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kit)
    assert _table_names("Passed by the app") == list(kit.WINDOWS_VARIABLES)
