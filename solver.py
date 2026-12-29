import numpy as np


class StaggeredNavierStokes2D:
    """
    2nd-order 2D incompressible Navier-Stokes solver on a staggered MAC grid.
    - Advection: 2nd-order conservative finite volume with Adams-Bashforth (AB2)
    - Diffusion: 2nd-order Crank-Nicolson solved spectrally via 2D FFT (IMEX)
    - Pressure: Incremental pressure-correction Poisson solve via 2D FFT
    - Solid walls: Implicit Brinkman volume penalization
    - Inflow/Outflow: Smooth periodic fringe zone with inlet mass-flux lock
    """

    def __init__(self, Nx, Ny, Lx, Ly, nu, dt, eta=1e-4):
        self.Nx, self.Ny = Nx, Ny
        self.Lx, self.Ly = Lx, Ly
        self.dx = Lx / Nx
        self.dy = Ly / Ny
        self.nu = nu
        self.dt = dt
        self.eta = eta

        # Staggered grid coordinates
        # p at cell centers: ((i+0.5)*dx, (j+0.5)*dy)
        # u at left faces:   (i*dx,       (j+0.5)*dy)
        # v at bottom faces: ((i+0.5)*dx, j*dy)
        x_u = np.arange(Nx) * self.dx
        y_u = (np.arange(Ny) + 0.5) * self.dy
        self.Xu, self.Yu = np.meshgrid(x_u, y_u, indexing="ij")

        x_v = (np.arange(Nx) + 0.5) * self.dx
        y_v = np.arange(Ny) * self.dy
        self.Xv, self.Yv = np.meshgrid(x_v, y_v, indexing="ij")

        x_p = (np.arange(Nx) + 0.5) * self.dx
        y_p = (np.arange(Ny) + 0.5) * self.dy
        self.Xp, self.Yp = np.meshgrid(x_p, y_p, indexing="ij")

        # Discrete Laplacian eigenvalues for exact 2D FFT inversion
        kx = np.arange(Nx)
        ky = np.arange(Ny)
        lam_x = (2.0 * np.cos(2.0 * np.pi * kx / Nx) - 2.0) / (self.dx**2)
        lam_y = (2.0 * np.cos(2.0 * np.pi * ky / Ny) - 2.0) / (self.dy**2)
        self.Lambda = lam_x[:, None] + lam_y[None, :]

        self.inv_Lambda = np.zeros_like(self.Lambda)
        mask = self.Lambda != 0.0
        self.inv_Lambda[mask] = 1.0 / self.Lambda[mask]

        # Crank-Nicolson diffusion denominator: (I - 0.5*dt*nu*Delta_h)
        self.cn_denom = 1.0 - 0.5 * self.dt * self.nu * self.Lambda

        # Fields
        self.u = np.zeros((Nx, Ny))
        self.v = np.zeros((Nx, Ny))
        self.p = np.zeros((Nx, Ny))

        # Previous advection terms for AB2
        self.Nu_prev = None
        self.Nv_prev = None

        # Penalization masks (solid = 1, fluid = 0)
        self.chi_u = np.zeros((Nx, Ny))
        self.chi_v = np.zeros((Nx, Ny))

        # Fringe zone forcing (for inflow/outflow problems)
        self.sigma_u = np.zeros((Nx, Ny))
        self.sigma_v = np.zeros((Nx, Ny))
        self.use_fringe = False
        self.U_inf = 1.0
        self.u_fringe = 1.0
        self.ix_in = 0

    def set_solid_mask(self, mask_fn):
        """Evaluate solid mask function chi(X, Y) in [0, 1] at u and v faces."""
        self.chi_u = mask_fn(self.Xu, self.Yu)
        self.chi_v = mask_fn(self.Xv, self.Yv)

    def set_fringe(self, x_start, sigma_max=15.0, U_inf=1.0, x_inlet_ctrl=1.0):
        """Configure C1-smooth raised-cosine fringe zone on [x_start, Lx]."""
        self.use_fringe = True
        self.U_inf = U_inf
        self.u_fringe = U_inf
        self.ix_in = int(np.argmin(np.abs(self.Xp[:, 0] - x_inlet_ctrl)))

        Lf = self.Lx - x_start
        for X, attr in [(self.Xu, "sigma_u"), (self.Xv, "sigma_v")]:
            s = (X - x_start) / Lf
            sig = np.where(
                (s >= 0.0) & (s <= 1.0),
                0.5 * sigma_max * (1.0 - np.cos(2.0 * np.pi * s)),
                0.0,
            )
            setattr(self, attr, sig)

    def _laplacian(self, f):
        return (
            (np.roll(f, -1, axis=0) - 2.0 * f + np.roll(f, 1, axis=0)) / (self.dx**2)
            + (np.roll(f, -1, axis=1) - 2.0 * f + np.roll(f, 1, axis=1)) / (self.dy**2)
        )

    def _advection(self, u, v):
        # Cell-center velocities
        u_c = 0.5 * (u + np.roll(u, -1, axis=0))
        v_c = 0.5 * (v + np.roll(v, -1, axis=1))

        # Cell-corner velocities
        u_corner = 0.5 * (u + np.roll(u, 1, axis=1))
        v_corner = 0.5 * (v + np.roll(v, 1, axis=0))
        uv_corner = u_corner * v_corner

        duu_dx = (u_c**2 - np.roll(u_c, 1, axis=0) ** 2) / self.dx
        duv_dy = (np.roll(uv_corner, -1, axis=1) - uv_corner) / self.dy

        duv_dx = (np.roll(uv_corner, -1, axis=0) - uv_corner) / self.dx
        dvv_dy = (v_c**2 - np.roll(v_c, 1, axis=1) ** 2) / self.dy

        return -(duu_dx + duv_dy), -(duv_dx + dvv_dy)

    def step(self):
        dt = self.dt
        Nu, Nv = self._advection(self.u, self.v)

        # AB2 advection (Euler on step 0)
        if self.Nu_prev is None:
            adv_u, adv_v = Nu, Nv
        else:
            adv_u = 1.5 * Nu - 0.5 * self.Nu_prev
            adv_v = 1.5 * Nv - 0.5 * self.Nv_prev
        self.Nu_prev, self.Nv_prev = Nu, Nv

        # Pressure gradient at faces
        dp_dx = (self.p - np.roll(self.p, 1, axis=0)) / self.dx
        dp_dy = (self.p - np.roll(self.p, 1, axis=1)) / self.dy

        # Crank-Nicolson diffusion RHS
        rhs_u = self.u + dt * (adv_u + 0.5 * self.nu * self._laplacian(self.u) - dp_dx)
        rhs_v = self.v + dt * (adv_v + 0.5 * self.nu * self._laplacian(self.v) - dp_dy)

        # Implicit diffusion solve via 2D FFT
        u_star = np.real(np.fft.ifft2(np.fft.fft2(rhs_u) / self.cn_denom))
        v_star = np.real(np.fft.ifft2(np.fft.fft2(rhs_v) / self.cn_denom))

        # Implicit Brinkman penalization + fringe forcing
        if self.use_fringe or np.any(self.chi_u > 0.0):
            denom_u = 1.0 + dt * (self.chi_u / self.eta + self.sigma_u)
            denom_v = 1.0 + dt * (self.chi_v / self.eta + self.sigma_v)
            u_star = (u_star + dt * self.sigma_u * self.u_fringe) / denom_u
            v_star = v_star / denom_v

        # Pressure correction Poisson solve: Delta_h (delta_p) = (1/dt) div(u_star)
        div = (
            (np.roll(u_star, -1, axis=0) - u_star) / self.dx
            + (np.roll(v_star, -1, axis=1) - v_star) / self.dy
        )
        dp_hat = np.fft.fft2(div / dt) * self.inv_Lambda
        dp_hat[0, 0] = 0.0
        delta_p = np.real(np.fft.ifft2(dp_hat))

        # Project velocity onto divergence-free space
        self.u = u_star - dt * (delta_p - np.roll(delta_p, 1, axis=0)) / self.dx
        self.v = v_star - dt * (delta_p - np.roll(delta_p, 1, axis=1)) / self.dy
        self.p = self.p + delta_p
        self.p -= np.mean(self.p)

        # Gentle integral feedback in fringe to lock physical inlet velocity to U_inf
        if self.use_fringe:
            u_in_meas = float(np.mean(self.u[self.ix_in, :]))
            self.u_fringe = float(
                np.clip(self.u_fringe + 1.0 * dt * (self.U_inf - u_in_meas), 0.7, 1.8)
            )

    def vorticity(self):
        """2nd-order vorticity omega = dv/dx - du/dy at cell corners."""
        dv_dx = (self.v - np.roll(self.v, 1, axis=0)) / self.dx
        du_dy = (self.u - np.roll(self.u, 1, axis=1)) / self.dy
        return dv_dx - du_dy

    def cell_centered_fields(self):
        """Interpolate (u, v) to cell centers (Xp, Yp) for post-processing."""
        u_c = 0.5 * (self.u + np.roll(self.u, -1, axis=0))
        v_c = 0.5 * (self.v + np.roll(self.v, -1, axis=1))
        return u_c, v_c, self.p


# ==========================================
# Geometry Masks (Smoothed Brinkman SDFs)
# ==========================================
def cylinder_mask(x0, y0, radius, h):
    def mask_fn(X, Y):
        r = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2)
        sdf = r - radius
        return 0.5 * (1.0 - np.tanh(sdf / (0.5 * h)))
    return mask_fn


def naca4_cascade_mask(x_center, y_center, chord, stagger_deg, m, p_loc, t_thick, h):
    """
    Smooth Brinkman mask for a NACA 4-digit cambered airfoil centered at (x_center, y_center).
    Example: NACA 4415 -> m=0.04, p_loc=0.40, t_thick=0.15
    """
    gamma = np.radians(stagger_deg)
    cg, sg = np.cos(gamma), np.sin(gamma)

    def mask_fn(X, Y):
        dx_r = (X - x_center) * cg + (Y - y_center) * sg
        dy_r = -(X - x_center) * sg + (Y - y_center) * cg

        xi = dx_r / chord + 0.5
        eta_n = dy_r / chord
        xi_c = np.clip(xi, 0.0, 1.0)

        # Closed trailing-edge NACA thickness distribution
        yt = 5.0 * t_thick * (
            0.2969 * np.sqrt(xi_c)
            - 0.1260 * xi_c
            - 0.3516 * xi_c**2
            + 0.2843 * xi_c**3
            - 0.1036 * xi_c**4
        )

        # Camber line
        if m > 0.0 and p_loc > 0.0:
            yc = np.where(
                xi_c < p_loc,
                (m / p_loc**2) * (2.0 * p_loc * xi_c - xi_c**2),
                (m / (1.0 - p_loc) ** 2) * ((1.0 - 2.0 * p_loc) + 2.0 * p_loc * xi_c - xi_c**2),
            )
        else:
            yc = np.zeros_like(xi_c)

        d_n = np.abs(eta_n - yc) - yt
        d_x = np.maximum(-xi, xi - 1.0)
        sdf = chord * np.maximum(d_n, d_x)
        return 0.5 * (1.0 - np.tanh(sdf / (0.5 * h)))

    return mask_fn