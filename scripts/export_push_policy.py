# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Export a pushing checkpoint (MLP actor, no observation normalization) to TorchScript and ONNX for the robot.

No simulator needed. Input name ``obs``, output = mean action in the policy's raw units.

.. code-block:: bash

    uv run --extra rsl-rl python scripts/export_push_policy.py <run>/model.pt policies/push_3h --num_obs 83
"""

import argparse
import os

import torch
from torch import nn


def build_actor(state: dict, dims: list[int], num_obs: int, num_act: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    sizes = [num_obs, *dims]
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ELU()]
    layers.append(nn.Linear(sizes[-1], num_act))
    net = nn.Sequential(*layers)
    net.load_state_dict(state)
    return net.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out_dir")
    p.add_argument("--num_obs", type=int, required=True)
    p.add_argument("--num_act", type=int, default=5)
    p.add_argument("--dims", type=int, nargs="+", default=[256, 256, 128])
    args = p.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor = ck["actor_state_dict"]
    print("[EXPORT] actor keys:", [f"{k}{tuple(v.shape)}" for k, v in actor.items()])
    state = {k.removeprefix("mlp."): v for k, v in actor.items() if k.startswith("mlp.")}
    net = build_actor(state, args.dims, args.num_obs, args.num_act)
    os.makedirs(args.out_dir, exist_ok=True)
    x = torch.zeros(1, args.num_obs)
    torch.jit.trace(net, x).save(os.path.join(args.out_dir, "policy.pt"))
    onnx_path = os.path.join(args.out_dir, "policy.onnx")
    torch.onnx.export(net, (x,), onnx_path, input_names=["obs"], output_names=["actions"],
                      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}}, opset_version=17, dynamo=False)

    print(f"[EXPORT] {onnx_path}")


if __name__ == "__main__":
    main()
