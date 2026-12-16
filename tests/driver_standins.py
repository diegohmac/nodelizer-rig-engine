"""Driver checks in a child process with the pinned preprocessing and no checkpoints."""
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch


MODEL, ACTION, ENGINE, WORK = sys.argv[1:]
sys.path.insert(0, ENGINE)
from engine import modelpath, skeleton
from engine.events import EngineError

modelpath.use(MODEL)
ROOT = Path(ENGINE) / "models" / MODEL
WORK = Path(WORK)
VERTICES = np.array([[-0.5, 0, 0], [1, 0, 0], [-0.5, 0.75, 0], [-0.5, 0, 1.25]])
FACES = np.array([[0, 1, 2], [0, 2, 3]])
SHIFT = np.array([3, -3, 3])
GIVEN = dict(names=np.array(["root", "left", "left_tip", "right", "right_tip", "right_end"]),
             parents=np.array([-1, 0, 1, 0, 3, 4], np.int32),
             joints=np.array([[0, 0, 0.2], [-0.4, 0, 0.7], [-0.5, 0, 1], [0.4, 0, 0.7],
                              [0.5, 0, 1], [0.68, 0, 1.5]]))
GIVEN["tails"] = GIVEN["joints"] + [0, 0, 0.1]
EVENTS = SimpleNamespace(progress=lambda *args: None)


def updated_skeleton(scale, shift):
    return dict(GIVEN, joints=GIVEN["joints"] * scale + shift, tails=GIVEN["tails"] * scale + shift)


def expect_reason(run, code, reason):
    try:
        run()
    except EngineError as error:
        assert error.code == code and error.details.get("reason") == reason, (error.code, error.details)
        return error
    raise AssertionError(f"expected {code} {reason}")


def standin_module(name, **members):
    module = ModuleType(name)
    module.__dict__.update(members)
    sys.modules[name] = module
    return module


def skintokens():
    from engine.devices import choose
    from engine.skintokens import rig
    from src.data.augment import AugmentAffine
    from src.tokenizer.spec import TokenizeInput
    from src.tokenizer.tokenizer_part import TokenizerPart

    tokenizer = TokenizerPart.parse(num_discrete=256, continuous_range=(-1, 1), cls_token_id={}, parts_token_id={})
    affine = AugmentAffine.parse()
    device = choose("cpu", sys.platform, "float32")

    class Processor:
        def __init__(self):
            self.switch_token_id = tokenizer.eos
            self.eos_token_id = 300

        def __call__(self, input_ids, scores):
            assert not (input_ids == tokenizer.eos).any()
            return scores + 1

    upstream = Processor.__call__
    standin_module("src.model.tokenrig", VocabSwitchingLogitsProcessor=Processor)

    def encode(joints, parents):
        return tokenizer.tokenize(input=TokenizeInput(joints=joints, parents=parents))

    class Model:
        tokens_per_skin = 4
        incomplete = False

        def generate(self, *, only_ids, **kwargs):
            assert only_ids is True
            processor = Processor()
            ids = torch.tensor([[tokenizer.eos], [0]])
            scores = processor(ids, torch.zeros((2, 301)))
            assert scores[0, 300] == 0 and torch.isneginf(scores[0, :300]).all()
            assert (scores[1] == 1).all()
            scores = processor(ids[:1], torch.zeros((1, 301)))
            assert scores[0, 300] == 0 and torch.isneginf(scores[0, :300]).all()
            tokens = encode(np.array([[0, 0, 0], [0.25, 0, 0.5]]), [-1, 0])
            if self.incomplete:
                tokens = tokens[:-1]
            return SimpleNamespace(output_ids=torch.tensor([*tokens, 300]))

        def predict_step(self, batch, *, skeleton_tokens):
            decoded = tokenizer.detokenize(ids=skeleton_tokens[0])
            skin = batch["vertices"][0, :, :1] + 1 + torch.arange(len(decoded.parents))
            return {"results": [SimpleNamespace(detokenize_output=decoded, skin_pred=skin)]}

    model = Model()
    rig._load_model = lambda *args: (model, tokenizer, affine)
    rig._adapt = lambda *args: None
    rig.seeding.fetch_like_a_worker = lambda batches, torch: next(batches)

    class DatasetConfig:
        @classmethod
        def parse(cls, **kwargs):
            assert kwargs["num_workers"] == 0
            return cls()

        def split_by_cls(self):
            return {"articulation": SimpleNamespace(datapath=loader)}

    def dataloader():
        lazy = loader.loader()
        lazy.cls, lazy.path = "articulation", str(WORK)
        asset = lazy.load()
        affine.transform(asset)
        vertices = torch.tensor(asset.vertices[None], dtype=torch.float32)
        batch = dict(model_input=[SimpleNamespace(asset=asset)], vertices=vertices,
                     normals=torch.zeros_like(vertices), cls=[asset.cls])
        if asset.joints is not None:
            ids = encode(asset.joints, asset.parents)
            batch.update(skeleton_tokens=torch.tensor([ids.tolist()]), skeleton_mask=torch.ones((1, len(ids))))
        return {"articulation": [batch]}

    model._process_fn = None
    loader = SimpleNamespace(loader=None)
    standin_module("src.data.datapath", LazyAsset=type("LazyAsset", (), {}))
    standin_module("src.data.dataset", DatasetConfig=DatasetConfig,
                   RigDatasetModule=lambda **kwargs: SimpleNamespace(predict_dataloader=dataloader))

    def run(scale=1, shift=0, given=None, stage=None, keep=False):
        old_local = np.repeat(np.eye(4)[None], 2, axis=0)
        old_local[1, 2, 3] = 0.14
        arrays = dict(vertices=VERTICES * scale + shift, faces=FACES, has_skeleton=np.bool_(True),
                      joint_names=np.array(["old_root", "old_tail"]), parents=np.array([-1, 0]),
                      matrix_local=old_local, matrix_basis=old_local[None], skin=np.zeros((4, 2)))
        if given is not None:
            arrays = skeleton.inject(arrays, given, MODEL)
            assert "matrix_basis" not in arrays
        return rig.rig(ROOT, WORK, WORK / "read.npz", arrays, 11, keep, False, torch, device, EVENTS,
                       stage=stage, given=given)

    if ACTION == "skeleton":
        base, info = run(stage="skeleton")
        moved, _ = run(40, SHIFT, stage="skeleton")
        assert info["stage"] == "skeleton" and info["skeleton_tokens"] == 9
        assert "skin" not in info["fingerprints"] and "skin" not in base
        np.testing.assert_allclose(moved["joints_read"], base["joints_read"] * 40 + SHIFT, atol=1e-4 * 60, rtol=0)
        np.testing.assert_allclose(moved["vertices_read"], VERTICES * 40 + SHIFT, atol=1e-5, rtol=0)
        model.incomplete = True
        error = expect_reason(lambda: run(stage="skeleton"), "rig_failed", None)
        assert error.message == "SkinTokens made no complete skeleton"
        assert Processor.__call__ is upstream
    elif ACTION == "keep":
        base, _ = run(given=GIVEN)
        edited = updated_skeleton(40, SHIFT)
        moved, info = run(40, SHIFT, given=edited)
        assert info["skeleton"] == info["names"] == "kept"
        for key in ("names", "parents"):
            np.testing.assert_array_equal(moved[key], edited[key])
        np.testing.assert_array_equal(moved["joints_read"], edited["joints"])
        np.testing.assert_array_equal(moved["joints"], moved["matrix_local"][:, :3, 3])
        np.testing.assert_allclose(moved["joints"], base["joints"], atol=1e-4, rtol=0)
        np.testing.assert_allclose(moved["skin"], base["skin"], atol=1e-4, rtol=0)
        np.testing.assert_allclose(moved["skin"].sum(axis=1), 1, atol=1e-5, rtol=0)
        np.testing.assert_allclose(moved["vertices_read"], VERTICES * 40 + SHIFT, atol=1e-5, rtol=0)
        automatic, _ = run(keep=True)
        np.testing.assert_array_equal(automatic["joints_read"], [[0, 0, 0], [0, 0, 0.14]])
    else:
        # A bone at the upper corner clips to the last bin on all three axes.
        step = 2 / 256
        parents = np.array([-1, 0])
        exact = np.array([[0, 0, 0], [1, 1, 1]])
        rounded = SimpleNamespace(joints=exact - [step, step, step], parents=parents)
        check = rig._check_kept(rounded, exact, parents, tokenizer)
        assert 1.5 * step < check["worst_bone_distance"] <= np.sqrt(3) * step + 1e-6
        rounded.joints[1, 0] -= step
        expect_reason(lambda: rig._check_kept(rounded, exact, parents, tokenizer), "skeleton_not_kept", "moved")
        same_bin = dict(GIVEN, joints=GIVEN["joints"].copy())
        same_bin["joints"][1] = same_bin["joints"][0] + 0.00001
        expect_reason(lambda: run(given=same_bin), "skeleton_not_kept", "changed")
        big = dict(names=np.array([f"bone_{i}" for i in range(219)]), parents=np.array([-1] + [0] * 218),
                   joints=np.linspace(0, 1, 219 * 3).reshape((219, 3)))
        big["tails"] = big["joints"] + 0.1
        expect_reason(lambda: run(given=big), "skeleton_not_kept", "too_many")


def unirig():
    from box import Box

    from engine.unirig import capture, rig
    from src.data.asset import Asset
    from src.data.augment import AugmentAffine, AugmentAffineConfig
    from src.data.raw_data import RawData

    affine = AugmentAffine(AugmentAffineConfig.parse(Box(normalize_into=[-1, 1])))
    raw_order = [0, 3, 4, 5, 1, 2]
    weights = np.arange(24, dtype=np.float32).reshape(4, 6) / 24
    upstream_order, upstream_affine = Asset.set_order_by_names, AugmentAffine.transform

    def run(scale, shift, stage):
        given = updated_skeleton(scale, shift)
        old = dict(vertices=(VERTICES * scale + shift).astype(np.float32), faces=FACES,
                   vertex_normals=np.zeros((4, 3), np.float32), face_normals=np.zeros((2, 3), np.float32),
                   has_skeleton=np.bool_(True), names=np.array(["old", "tail"]), parents=np.array([-1, 0]),
                   joints=np.array([[0, 0, 0], [0, 0, 1]]))
        arrays = skeleton.inject(old, given, MODEL)
        scratch = WORK / f"{stage}-{scale}"
        scratch.mkdir()
        folder = rig._prepare_input(WORK / "unused.npz", arrays, stage, scratch, given=stage == "skin")
        original = RawData.load(str(folder / "raw_data.npz"))
        asset = Asset.from_raw_data(original, cls=None, path=str(folder), data_name="raw_data.npz")
        preprocessing = capture.Preprocessing()
        with preprocessing.record(Asset, AugmentAffine):
            if stage == "skin":
                asset.set_order_by_names(original.names[raw_order].tolist())
            affine.transform(asset)
        assert (Asset.set_order_by_names, AugmentAffine.transform) == (upstream_order, upstream_affine)
        recorder = capture.Recorder()
        if stage == "skin":
            recorder(None, "s.fbx", asset.vertices, asset.joints, weights[:, raw_order], asset.parents, original.names,
                     faces=asset.faces, tails=asset.tails)
        else:
            recorder(None, "s.fbx", asset.vertices, np.array([[0, 0, 0], [0.1, 0, 0.5]]), None, [None, 0],
                     ["root", "tip"], faces=asset.faces)
        result = capture.to_arrays(recorder.calls[0])
        if stage == "skin":
            np.testing.assert_array_equal(preprocessing.order, raw_order)
            rig._skin_arrays(result, arrays, preprocessing, keeping=True)
            np.testing.assert_array_equal(result["skin"], weights)
            np.testing.assert_array_equal(result["parents"], GIVEN["parents"])
            np.testing.assert_array_equal(result["names"], GIVEN["names"])
            np.testing.assert_array_equal(result["joints_read"], given["joints"])
            np.testing.assert_array_equal(result["tails"], asset.tails[np.argsort(raw_order)])
            for key, changed, reason in (
                ("joints", asset.joints[:-1], "changed"),
                ("joints", asset.joints + 0.01, "moved"),
                ("parents", np.array([-1, 0, 1, 2, 1, 4]), "changed"),
            ):
                bad = dict(capture.to_arrays(recorder.calls[0]), **{key: changed})
                expect_reason(lambda: rig._skin_arrays(bad, arrays, preprocessing, keeping=True),
                              "skeleton_not_kept", reason)
        rig._read_frame(result, preprocessing)
        np.testing.assert_allclose(result["vertices_read"], old["vertices"], atol=1e-5, rtol=0)
        return result

    base = run(1, 0, ACTION)
    moved = run(40, SHIFT, ACTION)
    np.testing.assert_allclose(moved["joints_read"], base["joints_read"] * 40 + SHIFT, atol=1e-4 * 60, rtol=0)
    if ACTION == "skin":
        np.testing.assert_array_equal(base["skin"], moved["skin"])


if MODEL == "skintokens":
    skintokens()
else:
    unirig()
print(json.dumps({"passed": True}))
