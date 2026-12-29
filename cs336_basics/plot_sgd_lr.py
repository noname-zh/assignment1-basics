"""画 CS336 §4.2 的 SGD 学习率对比图（10 步，handout 要求）。

不同量级的学习率会落到完全不同的数值范围（正常 lr 在 26 附近缓慢变化，
lr=100 塌缩到 1e-16，lr=1000 爆炸到 1e18），所以拆成三个子图、各用各的纵轴，
避免一个离谱的 lr 把正常曲线压成一条线。
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cs336_basics.sgd_lr_tuning import run

STEPS = 10
STEPS_X = list(range(1, STEPS + 1))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# ---- 左：正常学习率（线性坐标） ----
for lr in (1e-1, 1, 1e1):
    losses = run(lr, steps=STEPS)
    axes[0].plot(STEPS_X, losses, marker="o", ms=4, label=f"lr={lr:g}")
axes[0].set_title("Reasonable lr (linear scale)")
axes[0].set_ylabel("loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

# ---- 中：lr=100，塌缩（对数坐标） ----
losses = run(1e2, steps=STEPS)
ys = [x if x > 0 else float("nan") for x in losses]
axes[1].plot(STEPS_X, ys, marker="o", ms=5, color="tab:red", label="lr=100")
axes[1].set_yscale("log")
axes[1].set_title("lr=100 collapses (log scale)")
axes[1].legend()
axes[1].grid(alpha=0.3, which="both")

# ---- 右：lr=1000，发散（线性坐标） ----
losses = run(1e3, steps=STEPS)
axes[2].plot(STEPS_X, losses, marker="o", ms=5, color="tab:purple", label="lr=1000")
axes[2].set_title("lr=1000 diverges (linear scale)")
axes[2].legend()
axes[2].grid(alpha=0.3)

for ax in axes:
    ax.set_xlabel("step")
    ax.set_xticks(STEPS_X)

fig.suptitle("SGD (handout eq. 20) loss vs. step, 10 steps, different learning rates", y=1.02)
fig.tight_layout()
out = "sgd_lr_tuning.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
