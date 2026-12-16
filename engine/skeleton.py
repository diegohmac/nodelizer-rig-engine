"""Read a skeleton supplied separately from the model's read file."""
import json

import numpy as np

from . import plainnpz, workspace
from .events import EngineError
from .skintokens.asset_io import SKELETON_FIELDS

FORMAT = "rig-engine/skeleton/1"
MAX_BYTES = 1024 * 1024


def _object(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("repeated JSON key")
    return fields


def _points(data, key, bones):
    rows = data[key]
    if not isinstance(rows, list) or len(rows) != bones or any(
        not isinstance(row, list) or len(row) != 3 or any(type(v) not in (int, float) for v in row)
        for row in rows
    ):
        raise ValueError(f"{key} must have three numbers for each bone")
    points = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError(f"{key} must contain finite coordinates")
    return points


def load(value, work):
    path = workspace.input_file(value, (), "skeleton file")
    if not workspace.same_or_inside(path, work):
        raise EngineError("bad_input", "the skeleton file must be inside the work folder", path=str(path))
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("the file exceeds 1 MiB")
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_object)
        if not isinstance(data, dict) or set(data) != {"format", "names", "parents", "joints", "tails"} \
                or data["format"] != FORMAT:
            raise ValueError(f"expected {FORMAT}")
        names = data["names"]
        if not isinstance(names, list) or len(names) < 2 or any(
            not isinstance(name, str) or not 1 <= len(name) <= 100 for name in names
        ) or len(set(names)) != len(names):
            raise ValueError("expected at least two unique bone names of 1 to 100 characters")
        for name in names:
            name.encode("utf-8")
        bones = len(names)
        parents = data["parents"]
        if not isinstance(parents, list) or len(parents) != bones or type(parents[0]) is not int \
                or parents[0] != -1 or any(type(p) is not int or not 0 <= p < i for i, p in enumerate(parents[1:], 1)):
            raise ValueError("expected one root first and every parent before its child")
        return dict(names=plainnpz.texts(names), parents=np.array(parents, dtype=np.int32),
                    joints=_points(data, "joints", bones), tails=_points(data, "tails", bones))
    except (OSError, ValueError, OverflowError, RecursionError) as error:
        raise EngineError("bad_input", f"invalid skeleton file: {error}", path=str(path)) from error


def inject(arrays, given, model):
    joints, tails = given["joints"], given["tails"]
    bones = len(joints)
    local = np.repeat(np.eye(4)[None], bones, axis=0)
    local[:, :3, 3] = joints
    common = dict(has_skeleton=np.bool_(True), bone_count=np.int64(bones), parents=given["parents"], matrix_local=local)
    if model == "skintokens":
        arrays = {key: value for key, value in arrays.items() if key not in SKELETON_FIELDS}
        arrays.update(common, joint_names=given["names"], lengths=np.linalg.norm(tails - joints, axis=1),
                      armature_name=plainnpz.text("Armature"),
                      skin=np.broadcast_to(np.float32(0), (len(arrays["vertices"]), bones)))
    else:
        arrays = dict(arrays)
        arrays.pop("skin", None)
        arrays.update(common, names=given["names"], joints=joints, tails=tails, armature_bone_count=np.int64(bones))
    return arrays
