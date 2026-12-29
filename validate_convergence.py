import numpy as np
import matplotlib.pyplot as plt
from solver import StaggeredNavierStokes2D


def run_taylor_green():
    L = 2.0 * np.pi
    nu = 0.05
    T_final = 0.2
    N_list = [16, 32, 64, 128]
    errors = []

    print(f"{'N':<6} | {'Max Error (u)':<15} | {'Observed Order'}")
    print("-" * 42)

    for N in N_list:
        h = L / N
        n_steps = int(np.ceil(T_final / (0.1 * h)))
        dt = T_final / n_steps

        sim = StaggeredNavierStokes2D(N, N, L, L, nu=nu, dt=dt)
        sim.u = -np.cos(sim.Xu) * np.sin(sim.Yu)
        sim.v = np.sin(sim.Xv) * np.cos(sim.Yv)
        sim.p = -0.25 * (np.cos(2.0 * sim.Xp) + np.cos(2.0 * sim.Yp))

        for _ in range(n_steps):
            sim.step()

        u_exact = -np.cos(sim.Xu) * np.sin(sim.Yu) * np.exp(-2.0 * nu * T_final)
        err = np.max(np.abs(sim.u - u_exact))
        errors.append(err)

        if len(errors) == 1:
            print(f"{N:<6} | {err:<15.5e} | -")
        else:
            order = np.log(errors[-2] / errors[-1]) / np.log(2.0)
            print(f"{N:<6} | {err:<15.5e} | {order:.4f}")

    # Log-log convergence plot
    plt.figure(figsize=(6.5, 5))
    plt.loglog(N_list, errors, "bo-", lw=2, ms=7, label="MAC-FFT Solver Error")
    ref = [errors[0] * (N_list[0] / n) ** 2 for n in N_list]
    plt.loglog(N_list, ref, "r--", lw=2, label="2nd-Order Slope ($N^{-2}$)")
    plt.xlabel("Grid Resolution ($N$)")
    plt.ylabel(r"Max Norm Error ($\|u - u_{\mathrm{exact}}\|_\infty$)")
    plt.title("Taylor-Green Vortex Spatial Convergence")
    plt.xticks(N_list, [str(n) for n in N_list])
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("taylor_green_convergence.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    run_taylor_green()