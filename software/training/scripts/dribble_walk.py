"""Frozen HD1910 walk plus a bounded joint correction for the dribble teacher."""
import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

if __package__:
    from .duck_dribble import MAX_DELTA, SCALE, walk_input
    from .hd1910_sim import ROOT, WALK
else:
    from duck_dribble import MAX_DELTA, SCALE, walk_input
    from hd1910_sim import ROOT, WALK

WALK_FILE = ROOT / ".venv/hd1910-walk.onnx"


class DribbleWalk:
    def __init__(self, path: Path = WALK_FILE):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != WALK["sha256"]:
            raise ValueError("Expected the HD1910 walk model from docs/hd1910-cpu.md")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.policy = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
        self.name = self.policy.get_inputs()[0].name

    def __call__(self, obs, correction=None):
        # The dribble environment applies unit scale and observes the actual
        # joint offsets. Walk expects its previous action before scaling.
        rows = walk_input(obs.detach().cpu().numpy())
        base = np.concatenate([self.policy.run(None, {self.name: row[None]})[0] for row in rows])
        target = torch.from_numpy(base).to(obs.device) * SCALE
        if correction is not None:
            target += MAX_DELTA * torch.tanh(correction)
        return target
