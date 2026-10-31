# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Append zero-weight inputs to the first layer of a policy checkpoint (actor, optionally critic).

New observation terms appended after the old ones then start with no effect, so training resumes
from the old behavior. The Adam moments of the expanded weights are padded with zeros.

.. code-block:: bash

    python scripts/expand_obs_checkpoint.py <in.pt> <out.pt> --actor 83 [--critic 94]
"""

import argparse

import torch

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--actor", type=int, required=True, help="new actor input size")
p.add_argument("--critic", type=int, default=None, help="new critic input size")
args = p.parse_args()

ck = torch.load(args.src, map_location="cpu", weights_only=False)
pad = {}
for net, size in (("actor", args.actor), ("critic", args.critic)):
    if size is None:
        continue
    w = ck[f"{net}_state_dict"]["mlp.0.weight"]
    pad[tuple(w.shape)] = size
    ck[f"{net}_state_dict"]["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], size - w.shape[1])], dim=1)
    print(f"{net}: {tuple(w.shape)} -> {tuple(ck[f'{net}_state_dict']['mlp.0.weight'].shape)}")
for st in ck["optimizer_state_dict"]["state"].values():
    for k, v in st.items():
        if torch.is_tensor(v) and tuple(v.shape) in pad:
            st[k] = torch.cat([v, torch.zeros(v.shape[0], pad[tuple(v.shape)] - v.shape[1])], dim=1)
torch.save(ck, args.dst)
