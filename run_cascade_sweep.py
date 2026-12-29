import time
import numpy as np
import matplotlib.pyplot as plt
from solver import StaggeredNavierStokes2D, naca4_cascade_mask


def compute_denton_losses(sim, ix_in, ix_out):
    """
    Control-volume mixed-out stagnation pressure loss decomposition (Denton 1993):
      zeta_total   = (P0_in_bar  - P0_mixed) / q_in
      zeta_profile = (P0_in_bar  - P0_out_bar) / q_in
      zeta_mix     = (P0_out_bar - P0_mixed) / q_in
    """
    u_c, v_c, p_c = sim.cell_centered_fields()

    # Inlet plane
    u_in, v_in, p_in = u_c[ix_in, :], v_c[ix_in, :], p_c[ix_in, :]
    P0_in = p_in + 0.5 * (u_in**2 + v_in**2)
    u_in_bar = np.mean(u_in)
    P0_in_bar = np.mean(u_in * P0_in) / u_in_bar
    q_in = 0.5 * (u_in_bar**2 + np.mean(v_in) ** 2)

    # Downstream wake traverse plane
    u_out, v_out, p_out = u_c[ix_out, :], v_c[ix_out, :], p_c[ix_out, :]
    P0_out = p_out + 0.5 * (u_out**2 + v_out**2)
    u_out_bar = np.mean(u_out)
    P0_out_bar = np.mean(u_out * P0_out) / u_out_bar

    # Conservation of mass, y-momentum, x-momentum to uniform mixed-out state
    u_m = u_out_bar
    v_m = np.mean(u_out * v_out) / u_m
    p_m = np.mean(p_out + u_out**2) - u_m**2
    P0_m = p_m + 0.5 * (u_m**2 + v_m**2)

    zeta_total = (P0_in_bar - P0_m) / q_in
    zeta_profile = (P0_in_bar - P0_out_bar) / q_in
    zeta_mix = (P0_out_bar - P0_m) / q_in
    turning_deg = np.degrees(np.arctan2(v_m, u_m))

    return zeta_total, zeta_profile, zeta_mix, turning_deg


def run_cascade_sweep():
    c = 1.0
    U_inf = 1.0
    Re = 100.0
    nu = U_inf * c / Re

    # Fixed grid spacing h = c/30 across all pitch ratios (eliminates mesh bias)
    h = c / 30.0
    Lx = 10.0 * c
    Nx = int(round(Lx / h))
    dt = 0.005
    T_final = 30.0
    T_avg_start = 22.0

    # NACA 4415 blade parameters
    stagger_deg = 20.0
    x_blade = 3.5 * c
    x_in_plane = 1.5 * c
    x_out_plane = x_blade + 1.0 * c  # 0.5c downstream of trailing edge
    x_fringe = 7.0 * c

    pitch_ratios = [0.8, 1.0, 1.2, 1.5, 1.8]
    results = []
    snapshots = {}

    print(f"{'s/c':<6} | {'zeta_mix':<10} | {'zeta_prof':<10} | {'zeta_tot':<10} | {'Turn (deg)':<10} | {'Time (s)'}")
    print("-" * 70)

    n_steps = int(round(T_final / dt))
    n_avg_start = int(round(T_avg_start / dt))

    for sc in pitch_ratios:
        Ly = sc * c
        Ny = int(round(Ly / h))
        t0 = time.perf_counter()

        sim = StaggeredNavierStokes2D(Nx, Ny, Lx, Ly, nu=nu, dt=dt, eta=1e-4)
        mask_fn = naca4_cascade_mask(
            x_center=x_blade,
            y_center=0.5 * Ly,
            chord=c,
            stagger_deg=stagger_deg,
            m=0.04,
            p_loc=0.40,
            t_thick=0.15,
            h=h,
        )
        sim.set_solid_mask(mask_fn)
        sim.set_fringe(x_start=x_fringe, sigma_max=18.0, U_inf=U_inf, x_inlet_ctrl=x_in_plane)

        sim.u[:, :] = U_inf
        sim.v[:, :] = 0.0

        ix_in = int(np.argmin(np.abs(sim.Xp[:, 0] - x_in_plane)))
        ix_out = int(np.argmin(np.abs(sim.Xp[:, 0] - x_out_plane)))

        zt_acc, zp_acc, zm_acc, turn_acc = [], [], [], []
        for n in range(n_steps):
            sim.step()
            if n >= n_avg_start and (n % 20 == 0):
                zt, zp, zm, turn = compute_denton_losses(sim, ix_in, ix_out)
                zt_acc.append(zt)
                zp_acc.append(zp)
                zm_acc.append(zm)
                turn_acc.append(turn)

        zt_mean = float(np.mean(zt_acc))
        zp_mean = float(np.mean(zp_acc))
        zm_mean = float(np.mean(zm_acc))
        turn_mean = float(np.mean(turn_acc))
        elapsed = time.perf_counter() - t0

        results.append((sc, zm_mean, zp_mean, zt_mean, turn_mean))
        print(f"{sc:<6.2f} | {zm_mean:<10.4f} | {zp_mean:<10.4f} | {zt_mean:<10.4f} | {turn_mean:<10.2f} | {elapsed:.1f}")

        if sc in (0.8, 1.5):
            # Tile 2 passages vertically for clean cascade visualization
            omega = sim.vorticity()
            chi = mask_fn(sim.Xp, sim.Yp)
            snapshots[sc] = (sim.Xp, sim.Yp, omega, chi, Ly)

    # Summarize percentage changes
    sc_vals = np.array([r[0] for r in results])
    zm_vals = np.array([r[1] for r in results])
    zp_vals = np.array([r[2] for r in results])
    zt_vals = np.array([r[3] for r in results])

    mix_drop_pct = (zm_vals[0] - zm_vals[-1]) / zm_vals[0] * 100.0
    tot_drop_pct = (zt_vals[0] - zt_vals[-1]) / zt_vals[0] * 100.0
    print("-" * 70)
    print(f"Wake Mixing Loss Reduction (s/c={sc_vals[0]} -> {sc_vals[-1]}): {mix_drop_pct:.1f}%")
    print(f"Total Stagnation Loss Reduction (s/c={sc_vals[0]} -> {sc_vals[-1]}): {tot_drop_pct:.1f}%")

    # Plot Loss Curve + Two-Passage Cascade Vorticity Comparison
    fig = plt.figure(figsize=(12, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.2])

    ax_loss = fig.add_subplot(gs[0, :])
    ax_loss.plot(sc_vals, zt_vals, "ko-", lw=2, label=r"Total Mixed-Out Loss ($\zeta_{\mathrm{total}}$)")
    ax_loss.plot(sc_vals, zp_vals, "bs--", lw=1.8, label=r"Profile / BL Loss ($\zeta_{\mathrm{profile}}$)")
    ax_loss.plot(sc_vals, zm_vals, "r^-", lw=2, label=r"Wake Mixing Loss ($\zeta_{\mathrm{mix}}$)")
    ax_loss.set_xlabel("Pitch-to-Chord Ratio ($s/c$)")
    ax_loss.set_ylabel(r"Loss Coefficient ($\Delta P_0 / \frac{1}{2}\rho U_\infty^2$)")
    ax_loss.set_title(f"NACA 4415 Idealized Cascade Loss Decomposition (Re={Re:.0f}, Stagger={stagger_deg}°)")
    ax_loss.grid(True, alpha=0.4)
    ax_loss.legend()

    for idx, sc_key in enumerate([0.8, 1.5]):
        ax = fig.add_subplot(gs[1, idx])
        Xp, Yp, omega, chi, Ly = snapshots[sc_key]
        # Stack 2 periodic passages vertically
        Xp2 = np.concatenate([Xp, Xp], axis=1)
        Yp2 = np.concatenate([Yp, Yp + Ly], axis=1)
        om2 = np.concatenate([omega, omega], axis=1)
        chi2 = np.concatenate([chi, chi], axis=1)

        cf = ax.contourf(Xp2, Yp2, om2, levels=np.linspace(-8, 8, 41), cmap="RdBu_r", extend="both")
        ax.contourf(Xp2, Yp2, chi2, levels=[0.5, 1.5], colors=["black"])
        ax.axvline(x_in_plane, color="g", ls=":", lw=1.2, label="Inlet Plane")
        ax.axvline(x_out_plane, color="m", ls="--", lw=1.2, label="Traverse Plane")
        ax.set_xlim(0.5, x_fringe)
        ax.set_ylim(0, 2.0 * Ly)
        ax.set_aspect("equal")
        ax.set_title(f"Two-Passage Vorticity Field (s/c = {sc_key})")
        ax.set_xlabel("x / c")
        ax.set_ylabel("y / c")
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig("cascade_pitch_sweep.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    run_cascade_sweep()