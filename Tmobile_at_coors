# EMEC 303 Final Project - Group 16 (Jayson Schroeder, Andrew Cardon)
# Controlled test: every 2026 T-Mobile Park home run is simulated twice with
# RK4 - once in T-Mobile Park conditions (sea level) and once in Coors Field
# conditions (~5,200 ft). The batted balls are identical, so any change in
# distance is caused only by the environment (air density, viscosity, gravity).
#
# Units (BG system): exit velocity [mph], launch angle [deg], distance [ft].
#
# Assumptions: 2-D, drag only (no spin/lift, no wind), launch height = plate_z,
# Cd = f(Re) from rough-sphere data, integration stops when the ball reaches y = 0.
#
# SOURCES
# [1] MLB Official Baseball Rules, Rule 3.01 "The Ball": 5 to 5-1/4 oz,
#     9 to 9-1/4 in circumference.
#     https://www.mlb.com/official-information/umpires/official-rules
# [2] Gerhart, A. L., Hochstein, J. I., & Gerhart, P. M. (2021). Munson,
#     Young and Okiishi's Fundamentals of Fluid Mechanics (9th ed.). Wiley.
#     - Drag coefficient vs. Reynolds number for a rough sphere.
#       Empirical data digitized and stored in rough_sphere_cd.csv.
#       Cd determined by linear interpolation as a function of Re.
#     - Table C.1, U.S. Standard Atmosphere (BG units):
#         0 ft:    rho = 2.377e-3 slug/ft^3, mu = 3.737e-7 lb*s/ft^2
#         5000 ft: rho = 2.048e-3 slug/ft^3, mu = 3.637e-7 lb*s/ft^2
#         6000 ft: rho = 1.987e-3 slug/ft^3, mu = 3.616e-7 lb*s/ft^2
#       Coors Field (~5200 ft) values linearly interpolated from 5000-6000 ft.
# [3] Baseball Savant Statcast search, home runs at SEA and COL, 2026 regular season.
#     https://baseballsavant.mlb.com/statcast_search
#%% RK4 method for solving a system of ODEs
def RK4_ODE(the_function,x,ya):

    # import modules/toolboxes
    import numpy as np

    # initialize the solution vector
    y = np.zeros((len(ya),len(x)))

    # get step size
    h = x[1] - x[0]

    # add ya to the first column of y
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

    # import modules/toolboxes
    import os
    import time
    start_time = time.perf_counter() # Record the Clock time after "run file"
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # look for the CSV files in the same folder as this .py file
    folder = os.path.dirname(os.path.abspath(__file__))

    # import baseball data [3]
    data_homeruns = pd.read_csv(os.path.join(folder, "tmobile_data.csv"))
    data_homeruns = data_homeruns.dropna(
        subset=["launch_angle", "launch_speed", "hit_distance_sc", "plate_z"]
    )

    launch_angles   = data_homeruns["launch_angle"].to_numpy()      # [deg]
    exit_velocities = data_homeruns["launch_speed"].to_numpy()      # [mph]
    savant_dist     = data_homeruns["hit_distance_sc"].to_numpy()   # [ft]
    launch_heights  = data_homeruns["plate_z"].to_numpy()           # [ft]

    # import rough-sphere Cd vs. Re data [2]
    data_plot = pd.read_csv(os.path.join(folder, "rough_sphere_cd.csv"))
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
        "T-Mobile Park": {"elev": 0,    "rho": 2.377e-3, "mu": 3.737e-7, "g": 32.174, "color": "#4FA3E0"},
        "Coors Field":   {"elev": 5200, "rho": 2.036e-3, "mu": 3.633e-7, "g": 32.158, "color": "#E0524F"},
    }

    #print model parameters
    print("=================== PARAMETERS =======================")
    print(f"baseball mass                  : {m:.6f} slug")
    print(f"baseball diameter              : {D:.6f} ft")
    print(f"baseball area                  : {A:.6f} ft^2")
    print("drag coefficient               : Variable, Cd=f(Re)")
    for name, p in parks.items():
        print(f"{name:<15} air            : rho = {p['rho']:.6f} slug/ft^3, "
              f"mu = {p['mu']:.4e} lb*s/ft^2, g = {p['g']} ft/s^2 ({p['elev']} ft)")

    # build independent variable vector where solution is to be determined
    a = 0                          # start time [s]
    b = 8                          # end time [s] (every HR lands before this)
    N = 801                        # number of time points (dt = 0.01 s)
    t = np.linspace(a,b,N)

    # solve every home run for one park's air properties and gravity
    def solve_all(rho, mu, g):

        # y' or f(x,y) for diff eqns of form dy/dx = f(x,y),  y = [x, y, v_x, v_y]
        def the_function(x,y):
            dydx = np.zeros(len(y))
            V = np.sqrt(y[2]**2 + y[3]**2)  # Velocity = sqrt(u**2 + v**2)

            Re = rho*V*D/mu                 # Reynolds number changes with the air
            Cd = np.interp(Re, Re_plot, Cd_plot)

            # RHS of ODEs
            dydx[0] = y[2]                              # dx/dt = v_x
            dydx[1] = y[3]                              # dy/dt = v_y
            dydx[2] = -(rho*Cd*A/(2*m))*V*y[2]          # dv_x/dt
            dydx[3] = -g - (rho*Cd*A/(2*m))*V*y[3]      # dv_y/dt

            return dydx

        rk4_dist = np.zeros(len(data_homeruns))
        paths = []

        for j in range(len(data_homeruns)):
            V0 = exit_velocities[j] * 5280/3600         # 1 mph = 1.4667 ft/s
            th = np.radians(launch_angles[j])           # degrees to radians

            # setting the initial conditions for each home run
            ya = np.array([
                0,
                launch_heights[j],
                V0*np.cos(th),
                V0*np.sin(th)
            ])

            # call RK4 ODE general solver function
            Y = RK4_ODE(the_function,t,ya)
            x = Y[0,:]
            y = Y[1,:]

            # determine the first point at or below ground level
            i = np.where(y <= 0)[0][0]

            # linearly interpolate to determine landing distance
            x_land = x[i-1] + y[i-1]/(y[i-1] - y[i])*(x[i] - x[i-1])

            # store landing distance and trajectory ending at ground level
            rk4_dist[j] = x_land
            paths.append((np.append(x[:i], x_land), np.append(y[:i], 0)))

        return rk4_dist, paths

    # run the same T-Mobile home runs in both parks' air
    for name, p in parks.items():
        p["dist"], p["paths"] = solve_all(p["rho"], p["mu"], p["g"])
        p["Re"] = p["rho"]*exit_velocities.mean()*5280/3600*D/p["mu"]
        p["pct_err"] = (p["dist"] - savant_dist)/savant_dist*100

    sea = parks["T-Mobile Park"]
    col = parks["Coors Field"]
    gain = col["dist"] - sea["dist"]             # extra carry for each HR [ft]

    # Record the Clock time after computation and find the elapsed time
    elapsed_time = time.perf_counter() - start_time

    print("\n=================== RESULTS ==========================")
    print(f"Program runtime                : {elapsed_time:.2f} seconds")
    print(f"Home runs analyzed             : {len(data_homeruns)} (T-Mobile Park batted balls)")
    print(f"Savant projected distance      : {savant_dist.mean():.1f} ft")
    for name, p in parks.items():
        print(f"\n--- {name} air ---")
        print(f"Re at mean exit velocity       : {p['Re']:.3e}")
        print(f"Cd at that Re                  : {np.interp(p['Re'], Re_plot, Cd_plot):.4f}")
        print(f"RK4 calculated distance        : {p['dist'].mean():.1f} ft")
        print(f"AVERAGE SIGNED PERCENT ERROR   : {p['pct_err'].mean():+.2f}%")
    print("\n--- Effect of Coors Field air ---")
    print(f"Average extra carry            : {gain.mean():+.1f} ft ({(gain/sea['dist']).mean()*100:+.1f}%)")
    print(f"Extra carry range              : {gain.min():+.1f} ft to {gain.max():+.1f} ft")

    #%% real-world check: actual 2026 Coors Field home runs in Coors Field air [3]
    data_coors = pd.read_csv(os.path.join(folder, "coors_data.csv"))
    data_coors = data_coors.dropna(
        subset=["launch_angle", "launch_speed", "hit_distance_sc", "plate_z"]
    )
    savant_coors = data_coors["hit_distance_sc"].to_numpy()             # [ft]

    # reuse solve_all by temporarily swapping in the Coors batted balls
    saved = (exit_velocities, launch_angles, launch_heights, data_homeruns)
    exit_velocities = data_coors["launch_speed"].to_numpy()            # [mph]
    launch_angles   = data_coors["launch_angle"].to_numpy()            # [deg]
    launch_heights  = data_coors["plate_z"].to_numpy()                 # [ft]
    data_homeruns   = data_coors
    coors_dist, _ = solve_all(col["rho"], col["mu"], col["g"])
    exit_velocities, launch_angles, launch_heights, data_homeruns = saved

    coors_err = (coors_dist - savant_coors)/savant_coors*100

    print("\n--- Real Coors Field home runs (Coors Field air) ---")
    print(f"Home runs analyzed             : {len(data_coors)}")
    print(f"Savant projected distance      : {savant_coors.mean():.1f} ft")
    print(f"RK4 calculated distance        : {coors_dist.mean():.1f} ft")
    print(f"AVERAGE SIGNED PERCENT ERROR   : {coors_err.mean():+.2f}%")
    print("\n--- Real-world park gap (Coors - T-Mobile) ---")
    print(f"Statcast (actual)              : {savant_coors.mean() - savant_dist.mean():+.1f} ft")
    print(f"RK4 model                      : {coors_dist.mean() - sea['dist'].mean():+.1f} ft")
    print(f"Air alone (controlled test)    : {gain.mean():+.1f} ft")

    #%% analytical check: with no air (rho = 0) RK4 must match the exact
    #    vacuum projectile range from a launch height y0:
    #    R = (V0*cos(th)/g) * (V0*sin(th) + sqrt((V0*sin(th))**2 + 2*g*y0))
    g0 = parks["T-Mobile Park"]["g"]
    vac_rk4, _ = solve_all(0.0, parks["T-Mobile Park"]["mu"], g0)
    V0s = exit_velocities*5280/3600
    ths = np.radians(launch_angles)
    vac_exact = (V0s*np.cos(ths)/g0)*(V0s*np.sin(ths)
                 + np.sqrt((V0s*np.sin(ths))**2 + 2*g0*launch_heights))
    vac_err = np.abs(vac_rk4 - vac_exact)

    print("\n--- Analytical check (no air, rho = 0) ---")
    print(f"Mean exact vacuum range        : {vac_exact.mean():.2f} ft")
    print(f"Mean RK4 vacuum range          : {vac_rk4.mean():.2f} ft")
    print(f"Max |RK4 - exact|              : {vac_err.max():.2e} ft")
    print(f"Drag shortens the average HR by: {vac_exact.mean() - sea['dist'].mean():.1f} ft")

    #%% visualize the results

    # define figure style
    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 22, "axes.labelsize": 20,
                         "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 17})  # poster-size text
    bg = "#101010"

    def style_axes(fig, ax):
        fig.set_facecolor(bg)
        ax.set_facecolor(bg)
        ax.grid(True, axis="y", alpha=0.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#999999")
        ax.spines["bottom"].set_color("#999999")

    # Figure 1: the same home runs in both airs, overlaid
    fig1, ax1 = plt.subplots(figsize=(11, 6.5), dpi=100)
    style_axes(fig1, ax1)
    for name, p in parks.items():
        for j, (xp, yp) in enumerate(p["paths"]):
            ax1.plot(xp, yp, linewidth=0.9, alpha=0.45, color=p["color"],
                     label=f"{name} air (mean {p['dist'].mean():.1f} ft)" if j == 0 else None)
    ax1.set_xlabel("Horizontal Distance x [ft]")
    ax1.set_ylabel("Height y [ft]")
    ax1.set_title(f"Same {len(data_homeruns)} Home Runs: Sea-Level vs. Coors Field Air")
    ax1.set_xlim(left=0)
    ax1.set_ylim(bottom=0)
    leg = ax1.legend(loc="upper right", frameon=False)
    for line in leg.get_lines():
        line.set_alpha(1); line.set_linewidth(3)
    fig1.tight_layout()
    fig1.savefig(os.path.join(folder, "TMobile_HRs_SeaLevel_vs_Coors_trajectories.png"),
                 dpi=600, facecolor=fig1.get_facecolor())

    # Figure 2: distribution of landing distances in both airs
    fig2, ax2 = plt.subplots(figsize=(11, 6.5), dpi=100)
    style_axes(fig2, ax2)
    bins = np.arange(250, 471, 10)
    for name, p in parks.items():
        ax2.hist(p["dist"], bins=bins, alpha=0.6, color=p["color"], edgecolor=bg,
                 label=f"{name.split()[0]} air: mean {p['dist'].mean():.1f} ft")
        ax2.axvline(p["dist"].mean(), color=p["color"], linewidth=2.5, linestyle="--")
    ax2.set_xlabel("RK4 Landing Distance [ft]")
    ax2.set_ylabel("Number of Home Runs")
    ax2.set_title(f"Coors Field Air Adds {gain.mean():.1f} ft on Average")
    ax2.legend(frameon=False)
    fig2.tight_layout()
    fig2.savefig(os.path.join(folder, "TMobile_HRs_SeaLevel_vs_Coors_distances.png"),
                 dpi=600, facecolor=fig2.get_facecolor())

    # Figure 3: extra carry for each home run vs. its sea-level distance
    fig3, ax3 = plt.subplots(figsize=(11, 6.5), dpi=100)
    style_axes(fig3, ax3)
    sc = ax3.scatter(sea["dist"], gain, c=exit_velocities, cmap="RdBu_r",
                     s=28, edgecolors="none")
    ax3.axhline(gain.mean(), color="#DDDDDD", linewidth=1.5, linestyle="--")
    ax3.text(sea["dist"].min(), gain.mean() + 0.4, f"mean {gain.mean():+.1f} ft",
             color="#DDDDDD")
    cbar = fig3.colorbar(sc, ax=ax3, orientation="horizontal", pad=0.15,
                         fraction=0.05, aspect=40)
    cbar.set_label("Initial Exit Velocity [mph]")
    cbar.outline.set_visible(False)
    ax3.set_xlabel("Distance in T-Mobile Park Air [ft]")
    ax3.set_ylabel("Extra Carry in Coors Field Air [ft]")
    ax3.set_title("Extra Carry per Home Run in Coors Field Air")
    fig3.tight_layout()
    fig3.savefig(os.path.join(folder, "TMobile_HRs_extra_carry_at_Coors.png"),
                 dpi=600, facecolor=fig3.get_facecolor())

    plt.show()
    
    8
