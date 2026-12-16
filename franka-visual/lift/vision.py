"""Paired RGB stressors and sequence-consistent training augmentation."""
import hashlib

import numpy as np

from .results import CONDITIONS

RGB = "agentview_image"
KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", RGB)


def perturb(raw, condition, task, frame):
    """Transform the unstacked camera once. RolloutPolicy owns /255 scaling."""
    image = raw[RGB]
    if condition not in CONDITIONS or image.shape != (84, 84, 3) or image.dtype != np.uint8:
        raise ValueError("expected a registered condition and uint8 HWC image")
    result = {key: raw[key] for key in KEYS}
    if condition == "clean":
        return result
    x = image.astype(np.float32) / 255
    family, value = condition.split("-")
    if family == "dark":
        x *= np.float32(value)
    elif family == "noise":
        key = f"visual-robustness-v1/gaussian/{task}/{frame}".encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        noise = np.random.default_rng(seed).standard_normal(x.shape).astype(np.float32)
        x = np.clip(x + np.float32(value) * noise, 0, 1)
    else:
        side = int(value)
        left = (84 - side) // 2
        x[left:left + side, left:left + side] = 0
    result[RGB] = x * 255
    return result


def augment(batch, step, *, seed):
    """Choose one mask per sequence without copying images back to the CPU."""
    import torch

    obs = batch["obs"]
    x = obs[RGB]
    if (set(obs) != set(KEYS) or x.ndim not in (4, 5)
            or x.shape[-3:] != (3, 84, 84) or not x.is_floating_point()):
        raise ValueError("expected processed BCHW or BTCHW visual observations")
    rng = np.random.default_rng((seed + 900000) * 1000003 + step)
    levels = rng.choice(3, size=len(x), p=[0.5, 0.25, 0.25])
    # Only B small integers cross the bus. Broadcast over time and channels.
    radius = torch.as_tensor(levels * 6, device=x.device).view(-1, 1, 1)
    d = torch.arange(84, device=x.device)
    d = torch.maximum(41 - d, d - 42)
    mask = torch.maximum(d[:, None], d[None, :]) < radius
    masked = x.masked_fill(mask.view(len(x), *([1] * (x.ndim - 3)), 84, 84), 0)
    return {**batch, "obs": {**obs, RGB: masked}}


def camera_wrapper(base):
    from robomimic.envs.wrappers import EnvWrapper

    class Camera(EnvWrapper):
        task = 0
        condition = "clean"

        def reset_to(self, state):
            self.frame = 0
            return perturb(self.env.reset_to(state), self.condition, self.task, 0)

        def reset(self):
            self.frame = 0
            return perturb(self.env.reset(), self.condition, self.task, 0)

        def step(self, action):
            obs, reward, done, info = self.env.step(action)
            self.frame += 1
            return perturb(obs, self.condition, self.task, self.frame), reward, done, info

    return Camera(base)
