import numpy as np
import pytest
import torch

from lift.ablation import study
from lift.planner import ActionQueue, execution_window
from lift.vision import KEYS, RGB, augment, perturb


def test_queue_replans_after_eight_and_reset_discards_tail():
    class FakePlanner:
        device = "cpu"
        calls = 0

        def plan(self, obs, noise):
            self.calls += 1
            return execution_window(noise)

    planner = FakePlanner()
    q = ActionQueue(planner, seed=73)
    rng = torch.Generator().manual_seed(73)
    for _ in range(2):
        expected = torch.randn(1, 16, 7, generator=rng)[0, 1:9]
        actual = torch.stack([q.step({}) for _ in range(8)])
        assert torch.equal(actual, expected)
    assert planner.calls == 2
    first = q.step({})
    q.reset(73)
    assert not torch.equal(q.step({}), first)
    q.reset(73)
    assert torch.equal(q.step({}), torch.randn(1, 16, 7, generator=torch.Generator().manual_seed(73))[0, 1])
    with pytest.raises(ValueError):
        execution_window(torch.zeros(1, 8, 7))


@pytest.mark.parametrize("history", [(), (2,)])
def test_training_masks_match_reference_without_changing_actions(history):
    obs = {k: torch.ones(32, *history, n) for k, n in zip(KEYS, (3, 4, 2))}
    obs[RGB] = torch.ones(32, *history, 3, 84, 84)
    batch = {"obs": obs, "actions": torch.zeros(32, 7)}
    result = augment(batch, 83, seed=7)
    reference = obs[RGB].clone()
    levels = np.random.default_rng(900007 * 1000003 + 83).choice(3, 32, p=[.5, .25, .25])
    assert set(levels) == {0, 1, 2}
    for i, level in enumerate(levels):
        radius = 6 * level
        reference[i, ..., 42-radius:42+radius, 42-radius:42+radius] = 0
    assert torch.equal(result["obs"][RGB], reference)
    assert torch.all(obs[RGB] == 1)
    assert result["actions"] is batch["actions"]
    assert all(result["obs"][k] is obs[k] for k in KEYS[:-1])


def test_camera_corruption_is_repeatable_and_drops_object():
    raw = {k: np.zeros(n) for k, n in zip(KEYS, (3, 4, 2))}
    raw.update(agentview_image=np.full((84, 84, 3), 128, np.uint8), object=np.ones(10))
    clean = perturb(raw, "clean", 3, 0)
    assert set(clean) == set(KEYS)
    assert clean[RGB] is raw[RGB]
    assert (perturb(raw, "occlusion-24", 3, 0)[RGB] == 0).sum() == 24 * 24 * 3
    noise = perturb(raw, "noise-0.03", 3, 1)[RGB]
    assert np.array_equal(noise, perturb(raw, "noise-0.03", 3, 1)[RGB])
    assert not np.array_equal(noise, perturb(raw, "noise-0.03", 3, 2)[RGB])
    assert np.all(raw[RGB] == 128)


@pytest.mark.parametrize("field, value", [("noise_offset", 1000000), ("task", 49999), ("success", "False")])
def test_reject_misaligned_or_malformed_records(field, value):
    results = {f"{kind}-{seed}": {"records": [
        dict(task=t, noise_offset=o, success=True) for t in range(50000, 50100)
        for o in (study.OFFSETS if kind == "diffusion_policy" else (0,))]}
        for kind in ("bc", "diffusion_policy") for seed in study.SEEDS}
    results["diffusion_policy-7"]["records"][0][field] = value
    with pytest.raises(ValueError):
        study.summarize(results)


def test_ablation_freezes_selection_before_evaluation(monkeypatch, tmp_path):
    """Exercise the entire orchestration without loading simulators or weights."""
    from lift import ablation

    baseline = tmp_path / "baseline"
    out = tmp_path / "run"
    data = tmp_path / "tiny"
    data.write_bytes(b"visual")
    monkeypatch.setattr(study, "DATA", data)
    monkeypatch.setattr(study, "verify_inputs", lambda: None)
    monkeypatch.setattr(study, "setup", lambda: None)
    study.write(baseline / "audit.json", {"passed": True})
    study.write(baseline / "manifest.json", {"batch": 32, "visual_sha256": study.digest(data)})
    fixed = {f"{m}-{s}": {"selected": {"sha256": "example", "step": 8000}}
             for m in ablation.METHODS for s in ablation.SEEDS}
    study.write(baseline / "selection-frozen.json", fixed)
    counts = {"train": 0, "validation": 0, "test": 0}

    def train(args, transform):
        counts["train"] += 1
        assert transform.keywords["seed"] == args.seed
        args.out.mkdir(parents=True)
        for step in ablation.STEPS:
            (args.out / f"step-{step}.pth").touch()

    def tasks(path, ids):
        assert counts["train"] == 6
        if len(ids) == 50:
            assert counts["validation"] == 1800
            choices = study.read(out / "selection-frozen.json")
            assert len(choices) == 6
            assert all(pair["augmented"]["step"] == 2000 for pair in choices.values())

    def evaluate(path, sha, kind, task_dir, conditions, dest):
        validation = conditions == ablation.VALIDATION
        n = 20 if validation else 50
        counts["validation" if validation else "test"] += n * len(conditions)
        # Later checkpoints win under occlusion, but tie on clean.
        return {key: [int(key == "clean" or path.stem != "step-2000")] * n for key in conditions}

    monkeypatch.setattr(study, "train_worker", train)
    monkeypatch.setattr(study, "tasks", tasks)
    monkeypatch.setattr(ablation, "evaluate", evaluate)
    ablation.run(baseline, out)
    assert counts == {"train": 6, "validation": 1800, "test": 4200}
    assert study.read(out / "summary.json")["bc"]["occlusion-24"][:3] == [1, 0, -1]
    with pytest.raises(FileExistsError):
        ablation.run(baseline, out)
