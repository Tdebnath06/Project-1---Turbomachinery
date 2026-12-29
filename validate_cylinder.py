import time
import numpy as np
import matplotlib.pyplot as plt
from solver import StaggeredNavierStokes2D, cylinder_mask


def run_cylinder_benchmark():
    D = 1.0
    U_inf = 1.0
    Re = 100.0
    nu = U_inf * D / Re

    # Domain: 20D x 12D (low blockage ~8.3%), h = D/12
    Lx, Ly = 20.0 * D, 12.0 * D
    Nx, Ny = 240, 144
    h = Lx / Nx
    dt = 0.015
    T_final = 120.0
    T_sample_start = 55.0

    x0, y0 = 5.0 * D, 0.5 * Ly

    sim = StaggeredNavierStokes2D(Nx, Ny, Lx, Ly, nu=nu, dt=dt, eta=1e-4)
    sim.set_solid_mask(cylinder_mask(x0, y0, 0.5 * D, h))
    sim.set_fringe(x_start=Lx - 3.5 * D, sigma_max=15.0, U_inf=U_inf, x_inlet_ctrl=1.5 * D)

    # Uniform inflow + small localized asymmetric kick to trigger shedding early
    sim.u[:, :] = U_inf
    sim.v[:, :] = 0.08 * np.exp(-((sim.Xv - (x0 + D)) ** 2 + (sim.Yv - y0) ** 2) / (0.8 * D) ** 2)

    # Downstream wake velocity probe at (x0 + 3D, y0)
    ix_p = int(np.argmin(np.abs(sim.Xv[:, 0] - (x0 + 3.0 * D))))
    iy_p = int(np.argmin(np.abs(sim.Yv[0, :] - y0)))

    n_steps = int(round(T_final / dt))
    t_hist = np.zeros(n_steps)
    v_hist = np.zeros(n_steps)

    print(f"Running Re={Re:.0f} cylinder benchmark ({Nx}x{Ny}, {n_steps} steps)...")
    t0 = time.perf_counter()

    for n in range(n_steps):
        sim.step()
        t_hist[n] = (n + 1) * dt
        v_hist[n] = sim.v[ix_p, iy_p]

    elapsed = time.perf_counter() - t0
    U_in_actual = float(np.mean(sim.u[sim.ix_in, :]))

    # Extract Strouhal number via zero-padded FFT over stationary shedding window
    mask = t_hist >= T_sample_start
    sig = v_hist[mask] - np.mean(v_hist[mask])
    window = np.hanning(len(sig))
    nfft = 8 * len(sig)
    freqs = np.fft.rfftfreq(nfft, d=dt)
    spec = np.abs(np.fft.rfft(sig * window, n=nfft))

    valid = freqs > 0.05
    f_shed = freqs[valid][np.argmax(spec[valid])]
    St_num = f_shed * D / U_in_actual
    St_ref = 0.165  # Williamson (1989) / Henderson (1995) Re=100 benchmark
    rel_err = abs(St_num - St_ref) / St_ref * 100.0

    print(f"Done in {elapsed:.1f} s | U_in = {U_in_actual:.4f}")
    print(f"Shedding Frequency f = {f_shed:.4f} Hz")
    print(f"Computed Strouhal St = {St_num:.4f} (Benchmark: {St_ref:.3f}, Error: {rel_err:.2f}%)")

    # Plot vorticity field + probe time trace
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.5), gridspec_kw={"height_ratios": [1.8, 1]})

    omega = sim.vorticity()
    cf = axs[0].contourf(
        sim.Xu, sim.Yv, omega, levels=np.linspace(-4.0, 4.0, 41), cmap="RdBu_r", extend="both"
    )
    cyl = plt.Circle((x0, y0), 0.5 * D, color="black")
    axs[0].add_patch(cyl)
    axs[0].axvline(Lx - 3.5 * D, color="k", ls="--", alpha=0.6, label="Fringe Start")
    axs[0].set_aspect("equal")
    axs[0].set_xlim(0, Lx)
    axs[0].set_ylim(0, Ly)
    axs[0].set_title(f"Cylinder Wake Vorticity at Re={Re:.0f} (St = {St_num:.4f}, Err = {rel_err:.2f}%)")
    axs[0].set_ylabel("y / D")
    plt.colorbar(cf, ax=axs[0], label=r"$\omega D / U_\infty$")

    axs[1].plot(t_hist, v_hist, "b-", lw=1.2)
    axs[1].axvline(T_sample_start, color="r", ls="--", label="FFT Window Start")
    axs[1].set_xlabel(r"Convective Time ($t U_\infty / D$)")
    axs[1].set_ylabel(r"Probe $v / U_\infty$")
    axs[1].grid(True, alpha=0.4)
    axs[1].legend()

    plt.tight_layout()
    plt.savefig("cylinder_strouhal_validation.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    run_cylinder_benchmark()