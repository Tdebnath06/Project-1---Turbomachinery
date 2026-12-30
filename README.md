# 2D Incompressible Navier–Stokes Turbomachinery Cascade Solver

A lightweight, from-scratch Python/NumPy 2D incompressible Navier–Stokes solver on a staggered Marker-and-Cell (MAC) grid using spectral 2D FFT solves, implicit Brinkman volume penalization for immersed solid geometries, and a smooth periodic fringe zone for inflow/outflow problems. The solver is validated against analytical and canonical unsteady benchmarks, then applied to an idealized 2D NACA 4415 linear blade cascade pitch-to-chord (`s/c`) loss study using Denton's (1993) mixed-out stagnation pressure loss decomposition.

## Project Structure

| File | Description |
| :--- | :--- |
| [solver.py](solver.py) | `StaggeredNavierStokes2D` core solver plus smoothed SDF geometry masks (`cylinder_mask`, `naca4_cascade_mask`). |
| [validate_convergence.py](validate_convergence.py) | Taylor–Green vortex spatial convergence verification (`N = 16, 32, 64, 128`). |
| [validate_cylinder.py](validate_cylinder.py) | Unsteady `Re = 100` circular cylinder vortex-shedding Strouhal benchmark. |
| [run_cascade_sweep.py](run_cascade_sweep.py) | NACA 4415 cascade pitch-to-chord ratio sweep (`s/c = 0.8` to `1.8`) with Denton (1993) loss decomposition. |
| [taylor_green_convergence.png](taylor_green_convergence.png) | Generated log–log spatial convergence plot for the Taylor–Green vortex. |
| [cylinder_strouhal_validation.png](cylinder_strouhal_validation.png) | Generated vorticity snapshot and wake centerline probe time trace at `Re = 100`. |
| [cascade_pitch_sweep.png](cascade_pitch_sweep.png) | Generated cascade loss decomposition curve and two-passage vorticity comparison. |

## Numerical Method (`solver.py`)

### Grid
Doubly periodic staggered MAC grid with pressure `p` at cell centers `((i + 0.5) * dx, (j + 0.5) * dy)`, horizontal velocity `u` at left faces `(i * dx, (j + 0.5) * dy)`, and vertical velocity `v` at bottom faces `((i + 0.5) * dx, j * dy)`.

### Time Stepping (IMEX)
- **Advection:** 2nd-order conservative finite-volume fluxes integrated explicitly with Adams–Bashforth (AB2, using forward Euler on step 0).
- **Diffusion:** 2nd-order Crank–Nicolson solved implicitly in Fourier space via 2D FFT using the exact discrete Laplacian eigenvalues.

### Pressure Projection
Incremental pressure-correction Poisson solve:

$$
\Delta_h (\delta p) = \frac{1}{\Delta t} \nabla_h \cdot \mathbf{u}^{\ast}
$$

inverted spectrally via 2D FFT with zero-mean gauge pinning (`dp_hat[0, 0] = 0`, followed by `p -= mean(p)`).

### Immersed Solid Boundaries
Implicit Brinkman volume penalization (default permeability `eta = 1e-4`) using `tanh`-smoothed signed distance fields:

$$
\chi(X, Y) = \frac{1}{2}\left(1 - \tanh\left(\frac{\mathrm{sdf}(X, Y)}{0.5 h}\right)\right)
$$

implemented for circular cylinders (`cylinder_mask`) and closed-trailing-edge NACA 4-digit cambered airfoils (`naca4_cascade_mask`).

### Inflow / Outflow
$C^1$-smooth raised-cosine fringe zone on `[x_start, Lx]` that damps exiting wakes back toward a uniform target velocity. An integral feedback controller adjusts `u_fringe` to lock the mean axial velocity at the inlet control plane `x_inlet_ctrl` to `U_inf`.

## Requirements & Usage

Requires Python 3 with `numpy` and `matplotlib`:

```bash
pip install numpy matplotlib
```

Run the validation and cascade study scripts from the repository root:

```bash
python validate_convergence.py
python validate_cylinder.py
python run_cascade_sweep.py
```

Each script prints summary metrics to stdout, saves its corresponding `.png` figure in the repository root, and opens a Matplotlib preview window (`plt.show()`).

## Validation & Results

### Latest Recorded Results

| Benchmark / Study | Metric | Measured Value | Reference / Notes |
| :--- | :--- | :--- | :--- |
| Taylor–Green convergence | Observed order ($N = 128$) | `1.9984` (`1.9736` → `1.9934` → `1.9984`) | Max error `3.93455e-06`; add `plt.minorticks_off()` to clear overlapping x-ticks |
| Cylinder wake ($\mathrm{Re} = 100$) | Strouhal number ($\mathrm{St}$) | `0.1480` (`10.27%` error vs. `0.165`) | Open calibration item (grid spacing, Brinkman $\eta$, fringe margin) |
| Cascade sweep ($s/c = 0.8 \to 1.8$) | Wake mixing loss ($\zeta_{\mathrm{mix}}$) | `40.3%` drop (`0.2066` → `0.1234`) | Total loss $\zeta_{\mathrm{total}}$ drops `75.7%` (`2.0457` → `0.4976`); turning drops `23.23°` → `12.42°` |

### 1. Taylor–Green Vortex Spatial Convergence

Verified on a periodic $[0, 2\pi]^2$ domain with `nu = 0.05` and `T_final = 0.2` across grid resolutions $N \in \lbrace 16, 32, 64, 128 \rbrace$, scaling `dt` as $O(h)$ (`n_steps = ceil(T_final / (0.1 * h))`). The max-norm error $\lVert u - u_{\mathrm{exact}} \rVert_{\infty}$ aligns closely with the reference $N^{-2}$ slope across all tested resolutions, confirming 2nd-order spatial accuracy.

![Taylor-Green Vortex Spatial Convergence](taylor_green_convergence.png)

### 2. Circular Cylinder Strouhal Benchmark (`Re = 100`)

Simulated on a `20D × 12D` domain (`240 × 144`, `h = D/12`, blockage ~8.3%) with `dt = 0.015`, `T_final = 120`, and fringe forcing starting at `x = 16.5D` (`Lx - 3.5D`). A stationary centerline wake probe at `(x0 + 3D, y0)` records the vertical velocity $v(t)$. After the flow settles into periodic von Kármán vortex shedding (`t >= 55`), a Hanning-windowed, zero-padded FFT extracts the shedding frequency and Strouhal number $\mathrm{St} = f_{\mathrm{shed}} D / U_{\mathrm{in}}$.

- Computed Strouhal number: **`St = 0.1480`**
- Literature benchmark (Williamson 1989 / Henderson 1995): **`St = 0.165`**
- Relative error at `h = D/12`: **`10.27%`**

![Cylinder Wake Vorticity and Probe Trace at Re=100](cylinder_strouhal_validation.png)

### 3. NACA 4415 Cascade Pitch-to-Chord Sweep (`Re = 100`)

Evaluates an idealized linear cascade of NACA 4415 blades (`m = 0.04`, `p_loc = 0.40`, `t_thick = 0.15`) at a `20°` stagger angle over pitch-to-chord ratios $s/c \in \lbrace 0.8, 1.0, 1.2, 1.5, 1.8 \rbrace$. To eliminate mesh bias, the grid spacing is held fixed at `h = c/30` across all pitch ratios, with `Lx = 10c`, `dt = 0.005`, and time-averaging performed over $t \in [22, 30]$. The inlet reference plane is placed at `x = 1.5c`, the downstream wake traverse plane at `x = 4.5c` (`0.5c` downstream of the trailing edge), and the fringe starts at `x = 7.0c`.

Stagnation pressure losses are decomposed using Denton's (1993) control-volume mixing analysis, conserving mass, $x$-momentum, and $y$-momentum from the traverse plane to an equivalent uniform mixed-out state ($u_m, v_m, p_m, P_{0,\mathrm{mixed}}$):

$$
\zeta_{\mathrm{total}} = \frac{\bar P_{0,\mathrm{in}} - P_{0,\mathrm{mixed}}}{q_{\mathrm{in}}}
$$

$$
\zeta_{\mathrm{profile}} = \frac{\bar P_{0,\mathrm{in}} - \bar P_{0,\mathrm{out}}}{q_{\mathrm{in}}}
$$

$$
\zeta_{\mathrm{mix}} = \frac{\bar P_{0,\mathrm{out}} - P_{0,\mathrm{mixed}}}{q_{\mathrm{in}}}
$$

where $\bar P_{0,\mathrm{in}}$ and $\bar P_{0,\mathrm{out}}$ are mass-flux-weighted stagnation pressures and $q_{\mathrm{in}} = \frac{1}{2}(\bar u_{\mathrm{in}}^2 + \bar v_{\mathrm{in}}^2)$ is the inlet dynamic head (with unit density $\rho = 1$).

Across the sweep, all three loss coefficients decrease monotonically as $s/c$ increases from `0.8` to `1.8`. At `Re = 100`, viscous profile/boundary-layer loss ($\zeta_{\mathrm{profile}}$) dominates over wake mixing loss ($\zeta_{\mathrm{mix}}$). In the two-passage vorticity comparison, the tighter cascade (`s/c = 0.8`) exhibits stronger passage blockage and thicker, closely interacting wakes compared to the wider pitch (`s/c = 1.5`).

![NACA 4415 Cascade Loss Decomposition and Two-Passage Vorticity](cascade_pitch_sweep.png)

## References

- Denton, J. D. (1993). *Loss Mechanisms in Turbomachines*. ASME Journal of Turbomachinery.
- Williamson, C. H. K. (1989) & Henderson, R. D. (1995). Canonical `Re = 100` circular cylinder vortex-shedding benchmark (`St ≈ 0.165`).
