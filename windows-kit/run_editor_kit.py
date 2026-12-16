"""Run the Rig Editor's two engine paths on Windows and write one JSON report."""

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # This command starts Python with -I.
import run_engine_kit as kit

PACKAGE = kit.ROOT / "package"
PYTHON = PACKAGE / "python" / "tools" / "python.exe"
CONTAINER = "Nodelizer.RigEngine"
FIXTURE = kit.CHARACTERS["example_tira"]
BONES = {"skintokens": 22, "unirig": 52}
JOINT_TOLERANCE = 1e-5
WEIGHT_TOLERANCE = 1e-5
SKELETON_FILE_LIMIT = 1024 * 1024


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checks_pass(checks):
    return all(check["passed"] for check in checks.values())


def step(label, args, reads, writes, logs, *, card=0, expected_error=None, output=None):
    record = kit.run_step(label, args, [PACKAGE, *reads], writes, logs, True,
                          package=PACKAGE, container=CONTAINER, card_index=card, announce=False)
    event = record["last"]
    if expected_error is None:
        matched = record["ok"]
        if args[0] == "rig":
            memory = event.get("memory") or {}
            matched = matched and memory.get("device") == card and memory.get("peak_allocated_bytes", 0) > 0
    else:
        code, reason = expected_error
        record["expected_error"] = {"code": code, "reason": reason}
        record["output_absent"] = not output.exists()
        matched = (record["exit"] == 1 and event.get("type") == "error"
                   and event.get("code") == code and event.get("reason") == reason and record["output_absent"])
    record["passed"] = (matched and record["first_line_is_starting"] and event.get("protocol") == 2
                        and not record["stdout_lines_not_json"] and not record["schema_problems"]
                        and not record["forbidden_imported"] and not record["forbidden_reported"]
                        and record["card_peak_mib"] is not None)
    # Keep the error that explains a failed test in the file the owner sends back.
    if not record["passed"]:
        record["stderr_tail"] = (logs / f"{label}.stderr.txt").read_text(encoding="utf-8")[-6000:]
    status = "passed" if record["passed"] else "failed"
    print(f"    {label}: {status} ({record['seconds']} s)", flush=True)
    return record


def skeleton_file(names, parents, joints, height):
    import numpy as np

    tails = joints.copy()
    first_child = {}
    for child, parent in enumerate(parents[1:], 1):
        first_child.setdefault(parent, child)
    for bone, parent in enumerate(parents):
        if bone in first_child:
            tails[bone] = joints[first_child[bone]]
        else:
            tails[bone] += (joints[bone] - joints[parent]) * 0.5
        if np.array_equal(tails[bone], joints[bone]):
            tails[bone, 2] += height * 0.02
    return dict(format="rig-engine/skeleton/1", names=names, parents=parents,
                joints=joints.tolist(), tails=tails.tolist())


def scaled_error(actual, expected, height):
    import numpy as np

    expected = np.asarray(expected)
    if actual.shape != expected.shape or not len(actual) or not np.isfinite(actual).all():
        return None
    error = float(np.linalg.norm(actual - expected, axis=1).max() / height)
    return error if math.isfinite(error) else None


def check_skin(path, given, vertices, height, result):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        skin = data["skin"]
        names, parents = data["names"].tolist(), data["parents"].tolist()
        joints_error = scaled_error(data["joints_read"], given["joints"], height)
        vertices_error = scaled_error(data["vertices_read"], vertices, height)
        finite = bool(np.isfinite(skin).all())
        shape = (len(vertices), len(given["names"]))
        weight_error = float(np.abs(skin.sum(axis=1, dtype=np.float64) - 1).max()) if finite and skin.shape == shape else None
        return {
            "kept": {"passed": result.get("given") is True and result.get("stage") == "final"
                     and result.get("skeleton") == result.get("names") == "kept"
                     and result.get("bones") == len(given["names"])
                     and str(data["format"]) == "rig-engine/rig/2"},
            "names_in_order": {"passed": names == given["names"], "actual": names},
            "parents_in_order": {"passed": parents == given["parents"], "actual": parents},
            "exact_joints": {"passed": joints_error is not None and joints_error <= JOINT_TOLERANCE,
                             "largest_error_over_height": joints_error},
            "vertices_in_read_order": {"passed": vertices_error is not None and vertices_error <= JOINT_TOLERANCE,
                                       "largest_error_over_height": vertices_error},
            "skin": {"passed": skin.shape == shape and finite and skin.flags.c_contiguous
                     and weight_error is not None and weight_error <= WEIGHT_TOLERANCE,
                     "shape": list(skin.shape), "finite": finite, "row_order": bool(skin.flags.c_contiguous),
                     "largest_weight_sum_error": weight_error},
        }


def run_case(model, report, folder, cache, card):
    import numpy as np

    work = folder / model
    work.mkdir()
    logs = folder / "logs" / model
    source = work / FIXTURE.name
    shutil.copyfile(FIXTURE, source)
    read = work / "mesh.read.npz"
    weights = kit.WEIGHTS / model
    steps = report["steps"]
    checks = report["checks"]

    def rig(label, *options, read_path=read, expected_error=None):
        output = work / f"{label}.rig.npz"
        steps.append(step(label, ["rig", "--model", model, "--input", read_path, "--output", output,
                                  "--work", work, "--weights", weights, "--cache", cache, "--seed", kit.SEED,
                                  "--device", card, *options], [weights], [work, cache], logs,
                          card=card, expected_error=expected_error, output=output))
        return output

    steps.append(step("read", ["read", "--model", model, "--input", source, "--output", read, "--work", work],
                      [], [work], logs, card=card))
    if not steps[-1]["passed"]:
        return

    with np.load(read, allow_pickle=False) as data:
        vertices = data["vertices"]
    height = float(np.ptp(vertices[:, 2].astype(np.float64)))  # The read file is Z up.
    if not math.isfinite(height) or height <= 0:
        raise ValueError("The character has no finite height")
    report["height"] = height
    skin_stage = ["--stage", "skin"] if model == "unirig" else []
    rig("missing", *skin_stage, "--skeleton", work / "missing.json", expected_error=("bad_input", None))

    bone_count = 700 if model == "skintokens" else 20_000
    joints = np.tile(vertices[0].astype(np.float64), (bone_count, 1))
    joints[:, 2] += np.linspace(0, height, bone_count)
    too_many = work / "too-many.json"
    write_json(too_many, skeleton_file([f"extra_{i}" for i in range(bone_count)],
                                       list(range(-1, bone_count - 1)), joints, height))
    if model == "skintokens":
        if too_many.stat().st_size > SKELETON_FILE_LIMIT:
            raise ValueError("The token limit case must fit inside the skeleton file limit")
        rig("too_many", "--skeleton", too_many, expected_error=("skeleton_not_kept", "too_many"))
    else:
        # UniRig has no documented bone count limit. Exercise the protocol's file size limit.
        if too_many.stat().st_size <= SKELETON_FILE_LIMIT:
            raise ValueError("The oversized skeleton case must exceed the skeleton file limit")
        rig("oversized_skeleton", *skin_stage, "--skeleton", too_many, expected_error=("bad_input", None))
        steps[-1]["input_bytes"] = too_many.stat().st_size

    skeleton = rig("skeleton", "--stage", "skeleton")
    result = steps[-1]["last"]
    if not skeleton.is_file() or not steps[-1]["passed"]:
        return
    with np.load(skeleton, allow_pickle=False) as data:
        names, parents = data["names"].tolist(), data["parents"].tolist()
        joints = data["joints_read"].astype(np.float64)
        checks["skeleton_only"] = {
            "passed": (result.get("stage") == "skeleton" and result.get("skeleton") == "made"
                       and result.get("bones") == len(names) == BONES[model] and "skin" not in data
                       and "skin" not in result.get("fingerprints", {}) and str(data["format"]) == "rig-engine/rig/2"
                       and (model != "skintokens" or result.get("skeleton_tokens", 0) > 0)),
            "bones": len(names), "expected_bones": BONES[model],
        }
    edited = joints + [0, 0, height * 0.02]
    movement = scaled_error(edited, joints, height)
    checks["joints_moved_before_skinning"] = {"passed": movement is not None and abs(movement - 0.02) <= 1e-12,
                                               "largest_move_over_height": movement}
    given = skeleton_file(names, parents, edited, height)
    given_path = work / "edited.json"
    write_json(given_path, given)
    skinned = rig("given_skin", *skin_stage, "--skeleton", given_path)
    if steps[-1]["passed"]:
        checks.update(check_skin(skinned, given, vertices, height, steps[-1]["last"]))

    if model == "skintokens":
        # A branch cannot be decoded faithfully when two of its joints share one token position.
        fork = next(parent for parent in range(len(parents)) if parents.count(parent) > 1)
        child = parents.index(fork)
        edited[child] = edited[fork]
        changed = work / "changed.json"
        write_json(changed, skeleton_file(names, parents, edited, height))
        rig("changed", "--skeleton", changed, expected_error=("skeleton_not_kept", "changed"))
    else:
        # UniRig's reader can see more bones in the armature than it can reach from its first root.
        # Present that read layout to Keep its skeleton without altering the engine or the fixture.
        with np.load(read, allow_pickle=False) as data:
            changed = dict(data)
        changed.update(has_skeleton=np.bool_(True), bone_count=np.int64(len(names)), names=np.asarray(names),
                       parents=np.asarray(parents), armature_bone_count=np.int64(len(names) + 1))
        changed_read = work / "changed.read.npz"
        np.savez(changed_read, **changed)
        rig("changed", *skin_stage, "--keep-skeleton", read_path=changed_read,
            expected_error=("skeleton_not_kept", "changed"))

    required = {"skeleton_only", "joints_moved_before_skinning", "kept", "names_in_order", "parents_in_order",
                "exact_joints", "vertices_in_read_order", "skin"}
    report["passed"] = required <= checks.keys() and checks_pass(checks) and all(s["passed"] for s in steps)


def run(folder, report):
    expected = json.loads((kit.HERE / "expected.json").read_text(encoding="utf-8"))
    engine = json.loads((PACKAGE / "ENGINE.json").read_text(encoding="utf-8"))
    report["engine"] = engine
    if (engine.get("platform"), engine.get("protocol"), engine.get("engine_version")) != (
            "win32-x64", expected["protocol"], expected["engine_version"]):
        raise ValueError(f"The package must contain the Windows protocol 2 engine, version {expected['engine_version']}")

    offline = subprocess.run([str(PYTHON), "-I", "-B", str(kit.ROOT / "kit" / "check.py"), "offline"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    report["offline_check"] = {"exit": offline.returncode, "stdout": offline.stdout, "stderr": offline.stderr}
    if offline.returncode != 0:
        raise RuntimeError("The kit's offline check failed. See engine-kit\\README.md.")

    work, cache, logs = folder / "probe", folder / "cuda-cache", folder / "logs" / "probe"
    work.mkdir()
    cache.mkdir()
    light = step("probe_light", ["probe", "--light", "--work", work], [], [work], logs)
    report["probe"] = {"light": light}
    card = light["last"].get("default_device")
    if not light["passed"]:
        raise RuntimeError(f"The light probe failed: {light.get('error') or light['schema_problems'][:2]}")
    if type(card) is not int:
        raise RuntimeError("The light probe could not find a usable NVIDIA card")
    device = next(device for device in light["last"]["devices"] if device["index"] == card)
    report["card"] = dict(device, driver=light["last"].get("driver") or kit.smi("driver_version", card))

    weight_folders = [kit.WEIGHTS / model for model in BONES]
    weight_args = [arg for path in weight_folders for arg in ("--weights", f"{path.name}={path}")]
    full = step("probe_full", ["probe", "--work", work, "--verify-weights", *weight_args],
                weight_folders, [work], logs, card=card)
    report["probe"]["full"] = full
    if not full["passed"] or full["last"].get("cuda_available") is not True:
        raise RuntimeError("The full probe could not start CUDA")

    for model in BONES:
        print(f"== {model}", flush=True)
        case = {"model": model, "passed": False, "steps": [], "checks": {}}
        report["cases"].append(case)
        installed = full["last"].get("models", {}).get(model, {})
        try:
            if installed.get("code") is not True or installed.get("weights") is not True or not installed.get("verified"):
                raise RuntimeError(f"Pinned code or weights are missing or failed verification for {model}")
            run_case(model, case, folder, cache, card)
        except Exception as error:
            case["error"] = f"{type(error).__name__}: {error}"
    report["passed"] = bool(report["card"]["driver"]) and all(case["passed"] for case in report["cases"])


def main():
    if sys.platform != "win32":
        print("Windows is untested. Run this kit on Windows with an NVIDIA card.", file=sys.stderr)
        return 2
    folder = Path(tempfile.mkdtemp(prefix="rig-editor-results-", dir=kit.ROOT))
    report = {"schema": 1, "kind": "rig-editor-windows-test", "passed": False, "windows": "untested",
              "container": CONTAINER, "input": FIXTURE.name, "seed": kit.SEED, "cases": []}
    try:
        run(folder, report)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    if any(case["steps"] for case in report["cases"]):
        report["windows"] = "passed" if report["passed"] else "incomplete or failed"
    output = folder / "rig-editor-windows-results.json"
    write_json(output, report)
    print(f"Windows: {report['windows']}. Send back {output}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
