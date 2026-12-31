# Physical & Array Conventions

Single-page reference for AscendWave's grid axis ordering, SI units, governing equations,
CFL stability conditions, acquisition tensor shapes, and discrete adjoint conventions.

---

## 1. Grid Axis Ordering & Memory Layout

All model arrays are C-contiguous IEEE-754 single-precision (`np.float32`) arrays:

- **2D solvers (`scalar2d`, `maxwell2d`, `elastic2d`)**: ordered **`(ny, nx)`** (vertical/depth axis `y` first, fast contiguous horizontal axis `x` last).
- **3D solvers (`scalar3d`, `maxwell3d`, `elastic3d`)**: ordered **`(nz, ny, nx)`** (depth/slab axis `z` first, `y` second, fast contiguous axis `x` last).

Internally, AscendWave pads the logical grid with absorbing boundary layers (`pml_width`)
and rounds the fast `x` dimension up to a multiple of **8 floats (32 bytes)** to satisfy
Da Vinci Unified Buffer (UB) DMA alignment. Cropping and boundary gradient folding are
handled automatically by `Grid2D` / `Grid3D`.

---

## 2. SI Units

All physical inputs and outputs strictly use SI units:

| Quantity | Symbol / Argument | Unit |
| --- | --- | --- |
| Grid spacing | `grid_spacing` (`dx`, `dy`, `dz`) | `m` |
| Time step / recording time | `dt`, `times` | `s` |
| Dominant frequency | `frequency`, `pml_freq` | `Hz` |
| Acoustic / seismic wavespeeds | `velocity`, `vp`, `vs` | `m/s` |
| Mass density | `rho` | `kg/m³` |
| Buoyancy | `buoyancy = 1 / rho` | `m³/kg` |
| Lamé parameters | `lamb`, `mu` | `Pa` (`N/m²`) |
| Relative dielectric permittivity | `epsilon_r` ($\varepsilon_r \ge 1$) | dimensionless |
| Electrical conductivity | `sigma` ($\sigma \ge 0$) | `S/m` |

Lamé parameter conversion (`vp_vs_rho_to_lame`):

```text
mu       = rho * vs^2
lamb     = rho * (vp^2 - 2 * vs^2)
buoyancy = 1 / rho
```

---

## 3. Governing Equations & Discretizations

All six solvers use explicit second-order leapfrog time integration in FP32:

| Solver Pair | Governing System | Wavefield Components | Spatial Stencil | Absorbing Boundary |
| --- | --- | --- | --- | --- |
| `scalar2d` / `scalar3d` | Second-order acoustic wave equation $\partial_t^2 u = v^2 \nabla^2 u + s$ | $u$ | 2nd, 4th, 6th, or 8th-order central FD (`accuracy`; default `2` in `scalar2d/3d` API, `4` typical for FWI) | Unsplit CPML |
| `maxwell2d` | 2D $\mathrm{TM}_z$ Maxwell equations | $(E_z, H_x, H_y)$ | 2nd-order Yee staggered grid | 2D CPML |
| `maxwell3d` | 3D full-vector Maxwell equations | $(E_x, E_y, E_z, H_x, H_y, H_z)$ | 2nd-order Yee staggered grid | 3D conductive absorbing shell (`pml_width`) |
| `elastic2d` | 2D P–SV velocity–stress elastodynamics | $(v_y, v_x, \tau_{yy}, \tau_{xx}, \tau_{yx})$ | 4th-order staggered Virieux grid | 2D CPML |
| `elastic3d` | 3D isotropic velocity–stress elastodynamics | $(v_z, v_y, v_x, \tau_{zz}, \tau_{yy}, \tau_{xx}, \tau_{zy}, \tau_{zx}, \tau_{yx})$ | 4th-order staggered Virieux grid | 3D 1D-profile sponge damping (`pml_width`) |

Electromagnetic constants:
- Vacuum permittivity $\varepsilon_0 = 8.854187817 \times 10^{-12}\ \text{F/m}$
- Vacuum permeability $\mu_0 = 4\pi \times 10^{-7}\ \text{H/m}$
- Speed of light $c_0 = 1/\sqrt{\varepsilon_0 \mu_0} \approx 2.99792458 \times 10^8\ \text{m/s}$

---

## 4. CFL Stability Conditions

For uniform spacing $h = \min(\Delta x, \Delta y[, \Delta z])$ and maximum wave speed $v_{\max}$:

| Solver | Maximum Stable Time Step $\Delta t$ |
| --- | --- |
| `scalar2d` / `scalar3d` | $\Delta t \le \dfrac{h}{v_{\max} \sqrt{d \sum_{j=1}^{M} |w_j|}}$ (for 4th-order 3D: $\approx 0.49\, h / v_{\max}$) |
| `maxwell2d` (Yee) | $\Delta t \le \dfrac{1}{c_{\max}\sqrt{\Delta x^{-2} + \Delta y^{-2}}}$ where $c_{\max} = c_0 / \sqrt{\varepsilon_{r,\min}}$ |
| `maxwell3d` (Yee) | $\Delta t \le \dfrac{1}{c_{\max}\sqrt{\Delta x^{-2} + \Delta y^{-2} + \Delta z^{-2}}}$ |
| `elastic2d` (4th-order) | $\Delta t \le \dfrac{6}{7} \dfrac{h}{v_{p,\max}\sqrt{2}} \approx 0.606\, h / v_{p,\max}$ |
| `elastic3d` (4th-order) | $\Delta t \le \dfrac{6}{7} \dfrac{h}{v_{p,\max}\sqrt{3}} \approx 0.495\, h / v_{p,\max}$ |

In practice, keep a 10%–20% safety margin below the theoretical bound.

---

## 5. Acquisition & Output Tensor Shapes

| Tensor | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `source_amplitudes` | `(n_shot, n_src, nt)` | `float32` | Source time series per shot and source point. |
| `source_locations` | `(n_shot, n_src, ndim)` | `int64` | Logical grid indices `(y, x)` for 2D or `(z, y, x)` for 3D (`0 <= idx < shape[axis]`). |
| `receiver_locations` | `(n_shot, n_rec, ndim)` | `int64` | Logical grid indices `(y, x)` for 2D or `(z, y, x)` for 3D. |
| `result.receivers` | `(n_shot, n_rec, nt_rec)` | `float32` | Recorded waveforms (`u` for scalar, `E_z` for Maxwell, `v_y` for elastic2d, `v_z` for elastic3d). `nt_rec = ceil(nt / receiver_stride)`. |
| `receiver_gradient` | `(n_shot, n_rec, nt_rec)` | `float32` | Cotangent $\partial \mathcal{L} / \partial d_{\mathrm{pred}}$ passed to `result.backward(...)`. |

`pml_width` accepts either a single integer (uniform on all faces) or a tuple of length `2 * ndim`:
- 2D: `(y_lo, y_hi, x_lo, x_hi)`
- 3D: `(z_lo, z_hi, y_lo, y_hi, x_lo, x_hi)`

`grid_spacing` accepts either a scalar `float` (isotropic spacing) or a tuple `(dy, dx)` (2D) / `(dz, dy, dx)` (3D). For `maxwell2d`, `dx` is positional and optional `dy` defaults to `dx`.

---

## 6. Discrete Adjoint & Dot-Product Convention

Every `result.backward(receiver_gradient)` implements the **exact discrete vector–Jacobian product (VJP)** of the forward FDTD operator $\mathcal{F}(m, s)$:

```text
<F(m, s), r>  ==  <s, F_s^*(r)>           (linear source dot-product test)
<DF(m)[dm], r> == <dm, grad_m>            (Frechet derivative / centered FD test)
```

- Model gradients are summed across all shots in the batch and have the exact logical shape of the input model arrays (`(ny, nx)` or `(nz, ny, nx)`).
- Source gradients (`grad.source_amplitudes`) have the exact shape of `source_amplitudes` (`(n_shot, n_src, nt)`).
- For an $L_2$ data misfit $\mathcal{L} = \frac{1}{2} \| d_{\mathrm{pred}} - d_{\mathrm{obs}} \|_2^2$, pass `receiver_gradient = res.receivers - d_obs`.
- In `ascendwave.pytorch`, PyTorch autograd computes the exact same discrete VJP automatically for arbitrary differentiable losses.
