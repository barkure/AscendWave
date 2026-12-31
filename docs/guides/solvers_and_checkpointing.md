# Solvers & Checkpointing

How to choose the right AscendWave solver, configure absorbing boundaries, size
$O(\sqrt{n_t})$ segmented checkpoints, attach forward callbacks, and verify discrete
adjoint accuracy.

---

## 1. Choosing a Solver

| Use Case | Solver | Model Inputs | Gradient Outputs |
| --- | --- | --- | --- |
| 2D / 3D acoustic seismic modeling & FWI | `scalar2d` / `scalar3d` | `velocity` (`m/s`) | `velocity`, `source_amplitudes` |
| 2D / 3D GPR & radar tomography | `maxwell2d` / `maxwell3d` | `epsilon_r`, `sigma` (`S/m`) | `epsilon_r`, `sigma`, `source_amplitudes` |
| 2D / 3D elastic P–SV / 3D full elastic FWI | `elastic2d` / `elastic3d` | `lamb`, `mu`, `buoyancy` (via `vp_vs_rho_to_lame`) | `lamb`, `mu`, `buoyancy`, `source_amplitudes` |

- Always pass `requires_grad=True` inside a `with` context manager so device wavefield
  buffers are deterministically freed as soon as `.backward(...)` finishes:

```python
with aw.maxwell3d(
    eps_r, sigma, grid_spacing=dx, dt=dt,
    source_amplitudes=wavelet, source_locations=src, receiver_locations=rec,
    pml_width=10, requires_grad=True, checkpoint_interval=20,
) as res:
    grad = res.backward(res.receivers - d_obs)
```

- For `scalar2d` / `scalar3d`, set `accuracy=4` (4th-order central FD) for standard FWI;
  `accuracy=2`, `6`, and `8` are also supported.

---

## 2. Managing HBM with Segmented Checkpointing

Retaining all `nt` forward wavefield snapshots in HBM scales as $O(n_{\text{shot}} \cdot n_t \cdot N_{\text{grid}})$
and quickly exceeds single-NPU memory on 3D multi-shot FWI. AscendWave provides uniform
segmented checkpointing controlled by `checkpoint_interval` (`k`):

| Setting | Behavior | Memory Scaling | Extra Forward Cost |
| --- | --- | --- | --- |
| `checkpoint_interval=0` | Store full forward history in HBM | $O(n_t)$ | `0×` (fastest, small grids only) |
| `checkpoint_interval=k` (`k >= 1`) | Save snapshots every `k` steps; replay each `k`-step segment on backward | $O(n_t / k + k)$ | `~1×` forward replay |
| `checkpoint_interval=None` | Automatic planning via `plan_checkpoint` (minimizes peak HBM, targeting $k \approx \sqrt{n_t}$) | $O(\sqrt{n_t})$ | `~1×` forward replay |

### Offline Memory Planning (No NPU Required)

Use `ascendwave.common.checkpoint.plan_checkpoint` to size `k` before launching a run:

```python
from ascendwave.common.checkpoint import plan_checkpoint

# Example: 3D elastic, padded shape 120 x 120 x 128, 16 shots, nt=400
state_bytes = 16 * 120 * 120 * 128 * 4  # single FP32 wavefield volume across shots
plan = plan_checkpoint(
    steps=400,
    state_bytes=state_bytes,
    checkpoint_fields=9,   # 3 velocities + 6 stresses
    history_fields=9,
    replay_fields=9,
    interval=None,         # auto-select optimal k
)
print(f"Recommended k={plan.interval}, peak={plan.estimated_peak_bytes / 1e9:.2f} GB "
      f"(vs full {plan.full_peak_bytes / 1e9:.2f} GB)")
```

For `scalar2d` / `scalar3d`, you can also pass `memory_budget_bytes` and
`memory_reserve_bytes` directly to the solver to constrain peak HBM automatically.

---

## 3. Forward Wavefield Callbacks (`scalar2d` / `scalar3d`)

To inspect or save intermediate wavefield snapshots during forward propagation without
retaining full history, attach a `forward_callback` receiving a `CallbackState`:

```python
snapshots = []

def save_slice(state):
    u = state.get_wavefield("wavefield_0", view="inner")
    snapshots.append((state.step, u.copy()))

res = aw.scalar2d(
    velocity, dx, dt,
    source_amplitudes=wavelet, source_locations=src, receiver_locations=rec,
    forward_callback=save_slice, callback_frequency=20,
)
```

`view="inner"` crops off absorbing boundary padding and 32-byte alignment padding to return
the logical domain shape.

---

## 4. Verifying Gradients (Dot-Product & Finite-Difference Checks)

All six solvers implement exact discrete adjoints. To verify a custom setup on an NPU host:

1. **Source dot-product identity** (linear in `source_amplitudes`, holds to FP32 rounding `~1e-6`):
   ```python
   lhs = np.vdot(res.receivers.astype(np.float64), cotangent)
   rhs = np.vdot(wavelet.astype(np.float64), grad.source_amplitudes)
   rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
   ```
2. **Repository-wide adjoint verification script** (runs across all six solvers on NPU):
   ```bash
   uv run python scripts/check_adjoint_dot_product.py
   ```
