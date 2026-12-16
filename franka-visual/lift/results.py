"""Rebuild all four tables from compact task-level sufficient statistics."""
import json
from pathlib import Path

import numpy as np

SEEDS = (7, 17, 27)
METHODS = ("bc", "diffusion_policy")
CONDITIONS = ("clean", "dark-0.7", "dark-0.4", "noise-0.03", "noise-0.08",
              "occlusion-12", "occlusion-24")
EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def interval(delta, *, original=False):
    """Draw physical tasks, keeping the matched policies and seeds together."""
    n = len(delta)
    if original:
        draws = np.random.RandomState(20261020).randint(n, size=(5000, n))
    else:
        draws = np.random.default_rng(20261021).integers(n, size=(5000, n))
    return np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])


def compare(left, right, *, original=False):
    # Shape is [task, training seed]. Noise is already averaged within seed.
    delta = (right - left).mean(axis=1)
    return np.array([left.mean(), right.mean(), delta.mean(), *interval(delta, original=original)])


def scores(block, keys, n, repeats=1):
    if set(block) != set(keys):
        raise ValueError("missing or unexpected conditions")
    arrays = {}
    for key in keys:
        a = np.asarray(block[key])
        count = repeats if key == "diffusion_policy" else 1
        if (a.shape != (n, len(SEEDS)) or a.dtype.kind not in "iu"
                or (a < 0).any() or (a > count).any()):
            raise ValueError(f"invalid success counts for {key}")
        arrays[key] = a / count
    return arrays


def tables(data):
    if set(data) != {"low_dim", "visual", "stress", "augmentation"}:
        raise ValueError("expected the four published studies")
    for stage in ("low_dim", "visual"):
        s = scores(data[stage], METHODS, 100, repeats=3)
        yield stage, compare(s["bc"], s["diffusion_policy"], original=True)
    for stage in ("stress", "augmentation"):
        if set(data[stage]) != set(METHODS):
            raise ValueError("expected both policies")
        for method in METHODS:
            block = data[stage][method]
            if stage == "stress":
                base = other = scores(block, CONDITIONS, 50)
            else:
                if set(block) != {"baseline", "augmented"}:
                    raise ValueError("expected both training variants")
                base = scores(block["baseline"], CONDITIONS, 50)
                other = scores(block["augmented"], CONDITIONS, 50)
            for key in CONDITIONS:
                reference = base["clean" if stage == "stress" else key]
                yield f"{stage}/{method}/{key}", compare(reference, other[key])


def paired_flips(group, condition):
    """Count changed outcomes at matching (task, seed) coordinates."""
    a, b = (scores(group[k], CONDITIONS, 50)[condition] for k in ("baseline", "augmented"))
    return int((b > a).sum()), int((b < a).sum())


def timings():
    samples = {"upstream": [], "optimized": []}
    selected = json.loads((EVIDENCE / "pretest.json").read_text())["selected_checkpoint_sha256"]
    for seed in SEEDS:
        run = json.loads((EVIDENCE / f"planner-{seed}.json").read_text())
        if (not run["cuda_graph"] or run["checkpoint_sha256"] != selected[f"diffusion_policy-{seed}"]
                or run["measured_pairs"] != 100 or not 0 <= run["max_abs_action_error"] <= 1e-5):
            raise ValueError(f"inconsistent benchmark for seed {seed}")
        for name in samples:
            ms = np.asarray(run["samples_ms"][name])
            if ms.shape != (100,) or not np.isfinite(ms).all() or (ms <= 0).any():
                raise ValueError("invalid timing samples")
            samples[name].extend(ms)
    return {key: np.percentile(values, [50, 95]) for key, values in samples.items()}


if __name__ == "__main__":
    data = json.loads((EVIDENCE / "task-counts.json").read_text())
    print("BC -> DP | clean -> perturbation | baseline -> augmented")
    print(f"{'comparison':46}    A (%)    B (%)   delta (pp)   95% CI (pp)")
    for label, row in tables(data):
        a, b, d, lo, hi = np.round(100 * row, 10) + 0.0
        print(f"{label:46} {a:8.2f} {b:8.2f}   {d:+8.2f}   [{lo:+.2f}, {hi:+.2f}]")
    for key in ("clean", "occlusion-24"):
        gains, losses = paired_flips(data["augmentation"]["diffusion_policy"], key)
        print(f"DP {key}: {gains} gains / {losses} losses in 150 matched task-seed pairs")
    for name, (p50, p95) in timings().items():
        print(f"{name:<12} median {p50:.2f} ms   p95 {p95:.2f} ms")
