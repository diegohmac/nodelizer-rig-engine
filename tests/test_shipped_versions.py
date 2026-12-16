"""What broke on Windows when Python and PyTorch were updated. The image has the versions the engine ships."""
import os
import stat
import subprocess
import sys

from conftest import REPO

sys.path.insert(0, str(REPO))
from engine import workspace  # noqa: E402


def test_a_scratch_folder_has_the_work_folders_permissions(tmp_path):
    """Python 3.11.10 and later give a folder made with mode 0o700 permissions of its own on Windows, which
    shut the sandbox out. So it must be made like any other folder."""
    before = os.umask(0o022)
    try:
        made = workspace.scratch_folder(tmp_path, "rig")
        other = workspace.scratch_folder(tmp_path, "rig")
    finally:
        os.umask(before)
    assert made.parent == tmp_path and made.name.startswith(".rig-") and made != other
    assert stat.S_IMODE(made.stat().st_mode) == 0o755


def test_nothing_else_in_the_engine_makes_a_private_folder():
    found = [path for path in [*(REPO / "engine").rglob("*.py"), *(REPO / "standin").rglob("*.py")]
             if any(word in path.read_text(encoding="utf-8").replace("Not tempfile.mkdtemp", "")
                    for word in ("mkdtemp", "TemporaryDirectory", "mkstemp", "NamedTemporaryFile"))]
    assert found == []


CHECKPOINT = """
import pathlib, sys
sys.path.insert(0, {repo!r})
import torch
from box import Box
from engine.unirig import rig
path = pathlib.Path({path!r})
torch.save({{"state_dict": {{"w": torch.arange(3.0)}},
            "hyper_parameters": {{"config": Box({{"a": {{"b": 2}}, "lr": 0.1}})}}}}, path)
state = rig._read_checkpoint(path)
assert torch.equal(state["state_dict"]["w"], torch.arange(3.0))
class Bad:
    def __reduce__(self):
        return (eval, ("1",))
torch.save({{"state_dict": {{}}, "bad": Bad()}}, path)
try:
    rig._read_checkpoint(path)
except Exception as error:
    print("refused", type(error).__name__)
"""


def test_a_checkpoint_with_box_settings_loads_and_code_is_still_refused(tmp_path):
    code = CHECKPOINT.format(repo=str(REPO), path=str(tmp_path / "skin.ckpt"))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.strip() == "refused UnpicklingError"

