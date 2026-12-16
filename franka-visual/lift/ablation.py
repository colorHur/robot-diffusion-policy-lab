"""Reproduce the occlusion study with the public visual training runner."""
import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np

from .results import CONDITIONS, METHODS, SEEDS, scores, compare
from .vision import augment, camera_wrapper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import visual_study as study

VALIDATION = ("clean", "occlusion-12", "occlusion-24")
STEPS = range(2000, 10001, 2000)


def evaluate(path, sha, kind, task_dir, conditions, dest):
    if study.digest(path) != sha:
        raise ValueError("checkpoint changed after selection")
    rollout, payload = study.load_policy(path)
    cfg = rollout.policy.global_config
    if cfg.algo_name != kind or set(cfg.all_obs_keys) != set(study.KEYS):
        raise ValueError("unexpected policy or input keys")
    del payload
    tasks = study.read(task_dir / "index.json")
    env = study.new_env(cfg, wrap_raw=camera_wrapper)
    camera = env.env if cfg.train.frame_stack > 1 else env
    result = {}
    try:
        for condition in conditions:
            camera.condition = condition
            result[condition] = []
            for task in sorted(map(int, tasks)):
                initial = task_dir / f"{task}.json"
                if study.digest(initial) != tasks[str(task)]:
                    raise ValueError("initial state changed")
                camera.task = task
                record, _, _ = study.episode(rollout, env, study.read(initial), task, 0, kind)
                record.update(condition=condition, checkpoint_sha256=sha,
                              initial_state_sha256=tasks[str(task)])
                study.write(dest / condition / f"{task}.json", record)
                result[condition].append(int(record["success"]))
    finally:
        study.close_env(env)
    return result


def run(baseline, out):
    study.verify_inputs()
    if not study.DATA.exists() or not study.read(baseline / "audit.json")["passed"]:
        raise ValueError("need prepared visual data and a completed baseline")
    manifest = study.read(baseline / "manifest.json")
    if manifest["batch"] != 32 or manifest["visual_sha256"] != study.digest(study.DATA):
        raise ValueError("baseline data or batch differs")
    fixed = study.read(baseline / "selection-frozen.json")
    study.fresh(out)
    study.setup()
    study.write(out / "protocol.json", {
        "seeds": SEEDS, "steps": list(STEPS), "conditions": CONDITIONS, "offset": 0,
        "validation": [64000, 64019], "test": [65000, 65049], "batch": 32,
        "training_mix": {"clean": 0.5, "occlusion-12": 0.25, "occlusion-24": 0.25},
        "dataset_sha256": manifest["visual_sha256"],
        "source": {p.name: study.digest(p) for p in
                   [Path(__file__), Path(study.__file__), ROOT / "lift/vision.py", ROOT / "lift/results.py"]},
    })
    keys = [(m, s, f"{m}-{s}") for m in METHODS for s in SEEDS]
    for kind, seed, key in keys:
        args = argparse.Namespace(out=out / "models" / key, kind=kind, seed=seed, batch=32, updates=10000)
        study.train_worker(args, transform=partial(augment, seed=seed))

    validation = out / "validation-tasks"
    study.tasks(validation, range(64000, 64020))
    selected = {}
    for kind, seed, key in keys:
        candidates = []
        for step in STEPS:
            path = out / "models" / key / f"step-{step}.pth"
            sha = study.digest(path)
            flags = evaluate(path, sha, kind, validation, VALIDATION, out / "validation" / key / str(step))
            candidates.append(dict(step=step, sha256=sha, successes=sum(flags["clean"]), episodes=20))
        selected[key] = {"baseline": fixed[key]["selected"], "augmented": study.choose_checkpoint(candidates)}
    study.write(out / "selection-frozen.json", selected)
    test = out / "test-tasks"
    study.tasks(test, range(65000, 65050))
    block = {}
    for kind in METHODS:
        block[kind] = {}
        for variant, root in (("baseline", baseline), ("augmented", out)):
            by_seed = []
            for seed in SEEDS:
                key = f"{kind}-{seed}"
                model = selected[key][variant]
                path = root / "models" / key / f"step-{model['step']}.pth"
                by_seed.append(evaluate(path, model["sha256"], kind, test, CONDITIONS,
                                        out / "test" / variant / key))
            block[kind][variant] = {c: np.array([r[c] for r in by_seed]).T.tolist() for c in CONDITIONS}
    study.write(out / "task-counts.json", block)
    summary = {}
    for kind, groups in block.items():
        a, b = (scores(groups[v], CONDITIONS, 50) for v in ("baseline", "augmented"))
        summary[kind] = {c: compare(a[c], b[c]).tolist() for c in CONDITIONS}
    study.write(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.baseline.resolve(), args.out.resolve())
