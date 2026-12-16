"""Single-stream, batch-one inference for the archived visual EMA policy."""
from collections import deque

import torch

SHAPES = {
    "robot0_eef_pos": (3,),
    "robot0_eef_quat": (4,),
    "robot0_gripper_qpos": (2,),
    "agentview_image": (3, 84, 84),
}


def execution_window(prediction, history=2, actions=8):
    """The first label is aligned with the oldest observation."""
    start = history - 1
    if start < 0 or actions < 1 or start + actions > prediction.shape[1]:
        raise ValueError("invalid temporal alignment")
    return prediction[:, start:start + actions]


class VisualPlanner:
    """Reuse the upstream encoder, U-Net and DDIM math. No policy monkey-patching.

    Inputs are already preprocessed [1, 2, ...] tensors. Noise is an explicit
    input so replay never freezes the random draw or advances a global RNG.
    Use one instance per frozen checkpoint and calling stream.
    """

    @torch.no_grad()
    def __init__(self, policy, *, capture=True):
        from copy import deepcopy

        cfg = policy.algo_config
        h = cfg.horizon
        if (h.observation_horizon, h.prediction_horizon, h.action_horizon, policy.ac_dim) != (2, 16, 8, 7):
            raise ValueError("requires the Lift 2/16/8 policy with 7-D actions")
        if (policy.ema is None or policy.nets.training or cfg.ddpm.enabled
                or not cfg.ddim.enabled or cfg.ddim.num_inference_timesteps != 10):
            raise ValueError("requires eval mode, EMA and DDIM-10")
        self.net = policy.ema.averaged_model["policy"]
        self.device = next(self.net.parameters()).device
        if self.net.training or set(policy.obs_shapes) != set(SHAPES):
            raise ValueError("requires the frozen visual EMA model")
        self.scheduler = deepcopy(policy.noise_scheduler)
        self.scheduler.set_timesteps(10)
        # The scheduler uses CPU indices. U-Net embeddings need device indices.
        self.steps = [(t, t.reshape(1).to(self.device)) for t in self.scheduler.timesteps]
        self.graph = None
        if capture:
            if self.device.type != "cuda":
                raise ValueError("CUDA graph requires a CUDA model")
            self._capture()

    def _forward(self, obs, noise):
        # Flatten batch and time exactly as robomimic time_distributed does.
        frames = {k: x.flatten(0, 1) for k, x in obs.items()}
        features = self.net["obs_encoder"](obs=frames).reshape(1, -1)
        x = noise
        for index, embedding_index in self.steps:
            eps = self.net["noise_pred_net"](sample=x, timestep=embedding_index, global_cond=features)
            x = self.scheduler.step(eps, index, x).prev_sample
        return execution_window(x)

    def _capture(self):
        self.inputs = {k: torch.zeros(1, 2, *s, device=self.device) for k, s in SHAPES.items()}
        # Preserve the HWC -> CHW view used by RolloutPolicy (channels-last kernels).
        self.inputs["agentview_image"] = torch.zeros(1, 2, 84, 84, 3, device=self.device).movedim(-1, 2)
        self.noise = torch.zeros(1, 16, 7, device=self.device)
        self.stream = torch.cuda.current_stream(self.device)
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(self.stream)
        with torch.cuda.stream(side):
            for _ in range(3):
                self._forward(self.inputs, self.noise)
        self.stream.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.output = self._forward(self.inputs, self.noise)
        self.stream.wait_stream(side)

    @torch.no_grad()
    def plan(self, obs, noise):
        if set(obs) != set(SHAPES):
            raise ValueError("expected RGB and three proprioception keys")
        for key, shape in SHAPES.items():
            self._check(obs[key], (1, 2, *shape))
        self._check(noise, (1, 16, 7))
        if self.graph is None:
            return self._forward(obs, noise)
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("use the original stream for graph replay")
        for key, value in obs.items():
            self.inputs[key].copy_(value)
        self.noise.copy_(noise)
        self.graph.replay()
        # Returned actions may still be queued when the next graph runs.
        return self.output.clone()

    def _check(self, tensor, shape):
        if tensor.shape != shape or tensor.device != self.device or tensor.dtype != torch.float32:
            raise ValueError(f"expected FP32 {shape} on {self.device}")


class ActionQueue:
    """Replan only on a cache miss. Reset before a new episode or after a fault."""

    def __init__(self, planner, seed):
        self.planner = planner
        self.generator = torch.Generator(device=planner.device)
        self.queue = deque()
        self.reset(seed)

    def reset(self, seed):
        self.queue.clear()
        self.generator.manual_seed(seed)

    def step(self, obs):
        if not self.queue:
            noise = torch.randn(1, 16, 7, device=self.planner.device, generator=self.generator)
            self.queue.extend(self.planner.plan(obs, noise)[0].unbind())
        return self.queue.popleft()
