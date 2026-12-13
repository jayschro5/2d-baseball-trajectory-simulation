# Dr. Keith Regner; Montana State University; EMEC 303 - Dynamics of Mechanical Systems  
#
# Final Project - Group 16 (Jayson Schroeder, Andrew Cardon)
# Controlled test: every 2026 T-Mobile Park home run is simulated twice with
# RK4 - once in T-Mobile Park conditions (sea level) and once in Coors Field
# conditions (~5,200 ft). The batted balls are identical, so any change in
# distance is caused only by the environment (air density, viscosity, gravity).
#
# Units: exit velocity [mph], launch angle [deg], distance [ft].
#
# Assumptions: 2-D, drag only (no spin/lift, no wind), launch height = plate_z,
# Cd = f(Re) from rough-sphere data, trajectories are trimmed at ground contact.
#
#%% RK4 method for solving a system of ODEs
def RK4_ODE(the_function,x,ya):

    import numpy as np

    y = np.zeros((len(ya),len(x)))

    h = x[1] - x[0]

    y[:,0] = ya

    # step though x and calculate y_i+1 based on yi and dydx_i
    for i in range(0,len(x)-1):
        k1 = the_function(x[i],y[:,i])                       # calc k1
        k2 = the_function(x[i] + (h/2),y[:,i] + (k1*h/2))    # calc k2
        k3 = the_function(x[i] + (h/2),y[:,i] + (k2*h/2))    # calc k3
        k4 = the_function(x[i] + h,y[:,i] + (k3*h))          # calc k4
        phi = (1/6)*(k1 + (2*k2) + (2*k3) + k4)              # calc avg slope
        y[:,i+1] = y[:,i] + phi*h                            # predict yi+1

    return y

#%% code to run standalone
if __name__ == "__main__":

    from pathlib import Path
    import time
    start_time = time.perf_counter() # Record the Clock time after "run file"
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.cm import ScalarMappable

    src_dir = Path(__file__).resolve().parent
    figures_dir = src_dir.parent / "figures"
    figures_dir.mkdir(exist_ok=True)
    display_dpi = 100
    export_dpi = 600

    # import baseball data [3]
    data_homeruns = pd.read_csv(src_dir / "tmobile_data.csv")
    data_homeruns = data_homeruns.dropna(
        subset=["launch_angle", "launch_speed", "hit_distance_sc", "plate_z"]
    )

    launch_angles   = data_homeruns["launch_angle"].to_numpy()      # [deg]
    exit_velocities = data_homeruns["launch_speed"].to_numpy()      # [mph]
    savant_dist     = data_homeruns["hit_distance_sc"].to_numpy()   # [ft]
    launch_heights  = data_homeruns["plate_z"].to_numpy()           # [ft]

    # import rough-sphere Cd vs. Re data [2]
    data_plot = pd.read_csv(src_dir / "rough_sphere_cd.csv")
    data_plot.columns = data_plot.columns.str.strip()
    data_plot = data_plot.sort_values("Re")

    Re_plot = data_plot["Re"].to_numpy()
    Cd_plot = data_plot["Cd"].to_numpy()

    # ball parameters (same at both parks) [1]
    m   = 0.009956                  # ball mass [slug] (5.125 oz)
    D   = 0.242050                  # ball diameter [ft] (9.125 in)
    A   = 0.046017                  # frontal area [ft^2]

    # air properties [2, Table C.1] and local gravity for each park
    parks = {
        "T-Mobile Park": {"elev": 0, "rho": 2.377e-3, "mu": 3.737e-7, "g": 32.174},
        "Coors Field": {"elev": 5200, "rho": 2.036e-3, "mu": 3.633e-7, "g": 32.158},
    }

    print("\n--- Parameters ---")
    print(f"baseball mass                  : {m:.6f} slug")
    print(f"baseball diameter              : {D:.6f} ft")
    print(f"baseball area                  : {A:.6f} ft^2")
    print("drag coefficient               : Variable, Cd=f(Re)")
    for name, p in parks.items():
        print(f"{name:<15} air            : rho = {p['rho']:.6f} slug/ft^3, "
              f"mu = {p['mu']:.4e} lb*s/ft^2, g = {p['g']} ft/s^2 ({p['elev']} ft)")
    print("\nProgram running... Please wait...")

    # build independent variable vector where solution is to be determined
    b = 8                          # final integration time [s]
    t = np.linspace(0, b, 801)      # dt = 0.01 s

    # solve every home run for one park's air properties and gravity
    def solve_all(rho, mu, g):

        # y' or f(x,y) for diff eqns of form dy/dx = f(x,y),  y = [x, y, v_x, v_y]
        def the_function(x,y):
            dydx = np.zeros(len(y))
            V = np.sqrt(y[2]**2 + y[3]**2)  # Velocity = sqrt(u**2 + v**2)

            Re = rho*V*D/mu # Re number changes w/ velocity
            Cd = np.interp(Re, Re_plot, Cd_plot)

            # RHS of ODEs
            dydx[0] = y[2]                              # dx/dt = v_x
            dydx[1] = y[3]                              # dy/dt = v_y
            dydx[2] = -(rho*Cd*A/(2*m))*V*y[2]          # dv_x/dt
            dydx[3] = -g - (rho*Cd*A/(2*m))*V*y[3]      # dv_y/dt

            return dydx

        rk4_dist = np.zeros(len(data_homeruns))
        paths = []
        flight_re = []

        for j in range(len(data_homeruns)):
            V0 = exit_velocities[j] * 5280/3600         # 1 mph = 1.4667 ft/s
            th = np.radians(launch_angles[j])           # degrees to radians

            ya = np.array([0, launch_heights[j],
                           V0*np.cos(th), V0*np.sin(th)])

            Y = RK4_ODE(the_function,t,ya)
            x = Y[0,:]
            y = Y[1,:]

            # determine the first point at or below ground level
            landing = np.flatnonzero(y <= 0)
            if landing.size == 0:
                raise ValueError(f"Home run {j + 1} has not landed by {b} seconds.")
            i = landing[0]
            flight_re.extend(rho*np.hypot(Y[2,:i], Y[3,:i])*D/mu)

            # linearly interpolate to determine landing distance
            x_land = x[i-1] + y[i-1]/(y[i-1] - y[i])*(x[i] - x[i-1])

            rk4_dist[j] = x_land
            paths.append((np.append(x[:i], x_land), np.append(y[:i], 0)))

        return rk4_dist, paths, np.array(flight_re)

    # run the same T-Mobile home runs in both parks' air
    for name, p in parks.items():
        p["dist"], p["paths"], p["flight_re"] = solve_all(p["rho"], p["mu"], p["g"])
        p["Re"] = p["rho"]*exit_velocities.mean()*5280/3600*D/p["mu"]
        p["pct_err"] = (p["dist"] - savant_dist)/savant_dist*100

    sea = parks["T-Mobile Park"]
    col = parks["Coors Field"]
    gain = col["dist"] - sea["dist"]             # extra carry for each HR [ft]

    #%% common style for all three figures
    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 15,
                         "axes.labelsize": 13, "legend.fontsize": 10})
    cmap = plt.get_cmap("RdBu_r")
    norm = TwoSlopeNorm(vmin=exit_velocities.min(),
                        vcenter=exit_velocities.mean(),
                        vmax=exit_velocities.max())
    blue = cmap(0.15)
    red = cmap(0.85)

    # Figure 1: original T-Mobile trajectories, colored by exit velocity
    fig1, ax1 = plt.subplots(figsize=(11, 6.5), dpi=display_dpi)
    for j in np.argsort(exit_velocities):
        ax1.plot(*sea["paths"][j], linewidth=1.1, alpha=0.85,
                 color=cmap(norm(exit_velocities[j])))
    ax1.set_title(f"RK4 Trajectories of All {len(data_homeruns)} Home Runs\n"
                  "T-Mobile Park, 2026 Regular Season")
    ax1.set_xlabel("Horizontal Distance x [ft]")
    ax1.set_ylabel("Height y [ft]")
    ax1.set_xlim(left=0)
    ax1.set_ylim(bottom=0)
    cbar = fig1.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax1,
                        orientation="horizontal", pad=0.15,
                        fraction=0.05, aspect=40)
    cbar.set_label("Initial Exit Velocity [mph]")
    cbar.outline.set_visible(False)

    # Figure 2: drag curve, flight ranges, and representative launch points
    fig2, ax2 = plt.subplots(figsize=(11, 6.5), dpi=display_dpi)

    ax2.semilogx(
        Re_plot, Cd_plot,
        color="#DDDDDD",
        linewidth=2,
        label=r"Rough sphere, $\varepsilon/D = 1.25 \times 10^{-2}$")

    # Shade the Reynolds-number range throughout the modeled flights.
    ax2.axvspan(
        sea["flight_re"].min(),
        sea["flight_re"].max(),
        color=blue,
        alpha=0.15,
        label="T-Mobile Park flight Re range")

    # Calculate Re and Cd at the mean initial exit velocity.
    Re0 = sea["Re"]
    Cd0 = np.interp(Re0, Re_plot, Cd_plot)

    ax2.plot(
        Re0, Cd0,
        marker="o",
        linestyle="none",
        color=blue,
        markersize=8,
        label=f"T-Mobile Park: $C_D$ = {Cd0:.4f} at mean exit velocity")

    ax2.set_title(
        "Rough-Sphere Drag Curve Digitized from Munson et al.\n"
        r"$C_D$ obtained by linear interpolation at $Re = \rho V D/\mu$"
        )
    ax2.set_xlabel(r"Reynolds Number, $Re = \rho V D/\mu$")
    ax2.set_ylabel(r"Drag Coefficient $C_D$")
    ax2.legend(loc="lower right", frameon=False)

    # Figure 3: landing-distance distributions for the same T-Mobile hits
    fig3, ax3 = plt.subplots(figsize=(11, 6.5), dpi=display_dpi)
    distances = np.concatenate((sea["dist"], col["dist"]))
    bins = np.arange(np.floor(distances.min()/10)*10,
                     np.ceil(distances.max()/10)*10 + 10, 10)
    for name, p, color in [("T-Mobile", sea, blue), ("Coors", col, red)]:
        ax3.hist(p["dist"], bins=bins, color=color, alpha=0.65,
                 edgecolor="#101010",
                 label=f"{name} conditions: mean {p['dist'].mean():.1f} ft")
        ax3.axvline(p["dist"].mean(), color=color, linewidth=2.5,
                    linestyle="--")
    ax3.set_title(f"Coors Field Conditions Add {gain.mean():.1f} ft on Average")
    ax3.set_xlabel("RK4 Landing Distance [ft]")
    ax3.set_ylabel("Number of Home Runs")
    ax3.legend(loc="upper right", frameon=False)

    # Apply identical backgrounds, borders, and grids; save all three figures.
    figures = [(fig1, ax1, "01_TMobile_trajectories.png"),
               (fig2, ax2, "02_Cd_vs_Re.png"),
               (fig3, ax3, "03_HRs_SeaLevel_vs_Denver.png")]
    for fig, ax, filename in figures:
        fig.set_facecolor("#101010")
        ax.set_facecolor("#101010")

        if ax is ax2:
            ax.grid(True, which="major", axis="both", alpha=0.25)
            ax.grid(True, which="minor", axis="x", alpha=0.12)
        else:
            ax.grid(True, axis="y", alpha=0.15)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#999999")
        ax.spines["bottom"].set_color("#999999")
        fig.tight_layout()
        fig.savefig(figures_dir / filename, dpi=export_dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())

    elapsed_time = time.perf_counter() - start_time
    print("\n--- Results ---")
    print(f"Program runtime                : {elapsed_time:.2f} seconds")
    print(f"Home runs analyzed             : {len(data_homeruns)} (T-Mobile Park batted balls)")
    print(f"Savant projected distance      : {savant_dist.mean():.1f} ft")

    # T-Mobile model accuracy.
    distance_diff = sea["dist"] - savant_dist

    print("\n--- T-Mobile Park conditions ---")
    print(f"Re at mean exit velocity       : {sea['Re']:.3e}")
    print(f"Cd at that Re                  : {np.interp(sea['Re'], Re_plot, Cd_plot):.4f}")
    print(f"RK4 calculated distance        : {sea['dist'].mean():.1f} ft")
    print(f"Minimum signed difference      : {distance_diff.min():+.1f} ft")
    print(f"Maximum signed difference      : {distance_diff.max():+.1f} ft")
    print(f"AVERAGE SIGNED PERCENT ERROR   : {sea['pct_err'].mean():+.2f}%")

    # Combined Coors conditions and additional-carry results.
    print("\n--- Same Home Runs Under Coors Field Conditions ---")
    print(f"Home runs simulated            : {len(data_homeruns)}")
    print(f"Modeled elevation              : {col['elev']:,} ft")
    print(f"Re at mean exit velocity       : {col['Re']:.3e}")
    print(f"Cd at that Re                  : {np.interp(col['Re'], Re_plot, Cd_plot):.4f}")
    print(f"Coors mean distance            : {col['dist'].mean():.1f} ft")
    print(f"Minimum additional carry       : {gain.min():+.1f} ft")
    print(f"Maximum additional carry       : {gain.max():+.1f} ft")
    print(f"Average additional carry       : {gain.mean():+.1f} ft")
    print(f"Average individual carry gain  : {(gain/sea['dist']).mean()*100:+.1f}%")

    print(f"\nPlots saved in {figures_dir}")
    print("If using VS code, close all three plot windows to return to the terminal...\n")
    plt.show()
