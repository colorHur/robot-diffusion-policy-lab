"""Compare upstream and graph replanning on the same training frames and noise."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from .planner import SHAPES, VisualPlanner


def observations(path, rollout):
    with h5py.File(path, "r") as data:
        for demo in sorted(data["mask/train"].asstr()[:])[:4]:
            group = data["data"][demo]["obs"]
            for t in (1, len(group["agentview_image"]) // 2):
                obs = {k: group[k][t-1:t+1] for k in SHAPES}
                yield rollout._prepare_observation(obs)


@torch.no_grad()
def benchmark(checkpoint, data, repeats, device):
    from robomimic.utils.file_utils import policy_from_checkpoint

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rollout, payload = policy_from_checkpoint(ckpt_path=str(checkpoint), device=torch.device(device))
    rollout.start_episode()
    policy = rollout.policy
    samples = list(observations(data, rollout))
    if len(samples) != 8:
        raise ValueError("need at least four training demonstrations")
    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else lambda: None
    sync()
    start = time.perf_counter()
    planner = VisualPlanner(policy, capture=cuda)
    sync()
    setup_ms = (time.perf_counter() - start) * 1000
    times = {"upstream": [], "optimized": []}
    errors = []
    # Both paths draw one noise tensor per plan, outside graph capture.
    def upstream(obs):
        return policy._get_action_trajectory(dict(obs))

    def optimized(obs):
        return planner.plan(obs, torch.randn(1, 16, 7, device=device))

    methods = [("upstream", upstream), ("optimized", optimized)]
    for i in range(-8, repeats):
        obs = samples[i % len(samples)]
        outputs = {}
        for name, method in methods[::1 if i % 2 == 0 else -1]:
            torch.manual_seed(10000 + i)
            sync()
            start = time.perf_counter()
            outputs[name] = method(obs)
            sync()
            elapsed = (time.perf_counter() - start) * 1000
            if i >= 0:
                times[name].append(elapsed)
        a, b = outputs.values()
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
        if i >= 0:
            errors.append(float((a - b).abs().max()))
    with checkpoint.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "checkpoint_sha256": sha, "step": payload["variable_state"]["step"],
        "device": torch.cuda.get_device_name() if cuda else "cpu", "cuda_graph": cuda,
        "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
        "setup_ms": setup_ms, "warmup_pairs": 8, "measured_pairs": repeats,
        "max_abs_action_error": max(errors), "input_windows": len(samples),
        "timing_ms": {k: {name: float(np.percentile(v, q)) for name, q in
                          (("p50", 50), ("p95", 95))} for k, v in times.items()},
        "samples_ms": times,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.out.exists():
        parser.error("use positive repeats and a fresh output path")
    result = benchmark(args.checkpoint, args.data, args.repeats, args.device)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["timing_ms"], result["max_abs_action_error"])
