"""Compare two closed-loop executions from a saved development state only."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .ablation import study
from .planner import ActionQueue, VisualPlanner
from .vision import KEYS, camera_wrapper


@torch.no_grad()
def check(path, initial, task):
    study.setup()
    rollout, payload = study.load_policy(path)
    cfg = rollout.policy.global_config
    stats = payload["action_normalization_stats"]["actions"]
    if np.any(stats["offset"] != 0) or np.any(stats["scale"] != 1):
        raise ValueError("queue expects identity action normalization")
    rollout.start_episode()
    planner = VisualPlanner(rollout.policy)
    seed = 424242 + task
    queue = ActionQueue(planner, seed)
    env = study.new_env(cfg, wrap_raw=camera_wrapper)
    env.env.task = task
    state = study.read(initial)
    try:
        reference, states, actions = study.episode(rollout, env, state, task, 0, "diffusion_policy")
        if reference["error"] or not len(actions):
            raise RuntimeError(reference["error"] or "empty reference")
        study.seed_all(seed)
        queue.reset(seed)
        obs = env.reset_to(study.state_native(state))
        np.testing.assert_array_equal(states[0], env.get_state()["states"])
        for i, expected in enumerate(actions):
            frame = rollout._prepare_observation({k: obs[k] for k in KEYS})
            action = queue.step(frame).cpu().numpy()
            np.testing.assert_array_equal(action, expected)
            obs, _, done, _ = env.step(action)
            np.testing.assert_array_equal(states[i+1], env.get_state()["states"])
            success = bool(env.is_success()["task"])
            if done or success:
                if i + 1 != len(actions):
                    raise RuntimeError("episode length mismatch")
                break
        if success != reference["success"]:
            raise RuntimeError("terminal flag mismatch")
        return {"development_task": task, "actions": len(actions), "states": len(states),
                "plans": reference["planning_calls"], "actions_and_states_exact": True,
                "initial_sha256": study.digest(initial), "checkpoint_sha256": study.digest(path)}
    finally:
        study.close_env(env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--initial", required=True, type=Path, help="saved development task <id>.json")
    args = parser.parse_args()
    print(check(args.checkpoint, args.initial, int(args.initial.stem)))
