# PyTorch Integration & FWI Workflows

How to compose AscendWave's native Ascend C solvers with `torch.autograd`, PyTorch
optimizers, custom misfit functions, and neural-network priors.

---

## 1. Installing the Optional PyTorch Extra

`ascendwave` core only depends on NumPy. To enable `ascendwave.pytorch`:

```bash
pip install -e ".[torch]"
```

All six native propagators are exposed as `torch.autograd.Function` operators:
- `ascendwave.pytorch.scalar2d`, `ascendwave.pytorch.scalar3d`
- `ascendwave.pytorch.maxwell2d`, `ascendwave.pytorch.maxwell3d`
- `ascendwave.pytorch.elastic2d`, `ascendwave.pytorch.elastic3d`
- `ascendwave.pytorch.vp_vs_rho_to_lame`

---

## 2. Differentiable Elastic FWI with `(vp, vs, rho)`

Because `elastic2d` and `elastic3d` parameterize the medium in Lamé constants
`(lamb, mu, buoyancy)`, use `ascendwave.pytorch.vp_vs_rho_to_lame` so PyTorch autograd
automatically applies the chain rule back to `(vp, vs)`:

```python
import torch
import ascendwave.pytorch as awt

vp = torch.tensor(vp_init, dtype=torch.float32, requires_grad=True)
vs = torch.tensor(vs_init, dtype=torch.float32, requires_grad=True)
rho = torch.tensor(rho_fixed, dtype=torch.float32)

optimizer = torch.optim.Adam([vp, vs], lr=25.0)

for it in range(50):
    optimizer.zero_grad()
    lamb, mu, buoyancy = awt.vp_vs_rho_to_lame(vp, vs, rho)
    pred = awt.elastic3d(
        lamb, mu, buoyancy, grid_spacing=(dx, dx, dx), dt=dt,
        source_amplitudes=wavelet, source_locations=src, receiver_locations=rec,
        pml_width=10, checkpoint_interval=10,
    )
    loss = 0.5 * torch.nn.functional.mse_loss(pred, d_obs, reduction="sum")
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        vp.clamp_(1500.0, 6000.0)
        vs.clamp_(800.0, 3500.0)
```

---

## 3. Dual-Parameter Electromagnetic FWI & Regularization

Because the FDTD solver is a standard PyTorch node, any differentiable loss (normalized
cross-correlation, multi-scale envelope, Huber-TV regularization) or neural
parameterization (such as an implicit neural representation) composes directly without
manual adjoint-source derivation:

```python
import torch
import ascendwave.pytorch as awt

eps_r = torch.tensor(eps_init, dtype=torch.float32, requires_grad=True)
sigma = torch.tensor(sig_init, dtype=torch.float32, requires_grad=True)

pred = awt.maxwell2d(
    eps_r, sigma, dx, dt,
    source_amplitudes=wavelet, source_locations=src, receiver_locations=rec,
    pml_width=10, checkpoint_interval=15,
)

# Data misfit + 2D Huber-TV regularization
data_loss = 0.5 * torch.sum((pred - d_obs) ** 2)
dy = eps_r[1:, :] - eps_r[:-1, :]
dx_grad = eps_r[:, 1:] - eps_r[:, :-1]
tv_loss = torch.mean(torch.sqrt(dy[:, :-1] ** 2 + dx_grad[:-1, :] ** 2 + 1e-4))
loss = data_loss + 1e-2 * tv_loss
loss.backward()
```

### Differentiating with Respect to the Source Wavelet

Passing a `torch.Tensor` with `requires_grad=True` as `source_amplitudes` also computes
exact source-wavelet gradients automatically—useful for joint source-wavelet estimation on
field data.

---

## 4. Practical Tips for FWI Stability

1. **Multi-scale frequency continuation**: Invert low-frequency bands first to build the
   kinematic background velocity/permittivity before adding higher frequencies to avoid
   cycle skipping.
2. **Two-phase dual-parameter EM schedules**: For strongly coupled $(\varepsilon_r, \sigma)$
   inversions, update $\varepsilon_r$ alone in Phase 1 (setting `sigma.requires_grad_(False)`)
   until traveltime errors settle, then jointly optimize $(\varepsilon_r, \sigma)$ in Phase 2
   to prevent early traveltime residuals from leaking into conductivity.
3. **Device selection with `torch_npu`**: If `velocity` / `epsilon_r` / `lamb` is a
   `torch_npu` tensor (e.g., `device="npu:2"`) and `device=` is omitted from `kwargs`,
   `ascendwave.pytorch` propagates that NPU index automatically.
4. **Deterministic HBM cleanup**: `_ScalarFn` / `_MaxwellFn` / `_ElasticFn` automatically
   close the underlying native NPU adjoint context inside `backward()`—even if an exception
   occurs—preventing HBM leaks across long FWI runs.
