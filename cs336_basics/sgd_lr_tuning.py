"""CS336 §4.2 学习率调参实验：用 handout 的 SGD（lr/sqrt(t+1) 衰减）看不同学习率下的 loss 行为。"""

import math
from typing import Callable, Optional

import torch


class SGD(torch.optim.Optimizer):
    """手写 SGD，按 handout 式 (20)：theta <- theta - lr / sqrt(t+1) * grad。"""

    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1
        return loss


def run(lr: float, steps: int = 10, seed: int = 0) -> list[float]:
    """跑 handout 的最小例子，返回每步的 loss。"""
    torch.manual_seed(seed)
    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = SGD([weights], lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = (weights ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


if __name__ == "__main__":
    for lr in (1e-1, 1, 1e1, 1e2, 1e3):
        losses = run(lr, steps=10)
        print(f"lr={lr:>8.1e}: " + " ".join(f"{x:.3e}" for x in losses))
