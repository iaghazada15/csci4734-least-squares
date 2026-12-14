import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import make_dataset

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "legend.frameon": False,
                     "savefig.dpi": 200})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

# (a) controlled singular values
ax = axes[0]
for kappa, color, marker in [(1e4, "#257de0", "o"), (1e8, "#00b894", "s"), (1e12, "#ee7fac", "^")]:
    data = make_dataset(m=500, n=20, kappa=kappa)
    sv = np.linalg.svd(data.A, compute_uv=False)
    ax.plot(np.arange(1, 21), sv / sv[0], marker=marker, color=color, markeredgecolor="white",
            label=f"κ = 1e{int(np.log10(kappa))}")
data = make_dataset(m=1000, n=50, kappa=1e2, rank=40, mode="distributional")
sv = np.linalg.svd(data.A, compute_uv=False)
ax.plot(np.arange(1, 51), sv / sv[0], marker="D", ms=3, color="#f47230", label="rank 40 of 50 (κ = 1e2)")
ax.set(yscale="log", xlabel="index i", ylabel="σᵢ / σ₁", title="(a) Controlled singular values")
ax.legend(fontsize=8, loc=(0.52, 0.3))

# (b) Picard plot: signal and noise along each singular direction
ax = axes[1]
data = make_dataset(m=1000, n=50, kappa=1e10, noise=1e-2, mode="distributional")
U, s, Vt = np.linalg.svd(data.A, full_matrices=False)
i = np.arange(1, 51)
ax.plot(i, s, color="#6b6b6b", lw=2, label="σᵢ")
ax.plot(i, np.abs(U.T @ (data.A @ data.x_true)), "o", ms=4, color="#00b894", label="|uᵢᵀ A x*| (signal)")
ax.plot(i, np.abs(U.T @ data.b), "x", ms=4, color="#257de0", label="|uᵢᵀ b| (signal + noise)")
ax.axhline(1e-2, color="#ec4647", ls=(0, (4, 3)), lw=1.2, label="noise level 0.01")
ax.set(yscale="log", xlabel="index i", title="(b) Signal vs noise per direction (κ = 1e10)")
ax.legend(fontsize=8, loc="lower left")

fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/fig0_spectrum.png")
print("saved figures/fig0_spectrum.png")