# EMEC 303 Final Project
# RK4 solution of 2-D projectile motion with aerodynamic drag for every
# home run hit at T-Mobile Park during the 2026 MLB regular season.
#
# Units (BG system): exit velocity [mph], launch angle [deg], distance [ft].
# Inside the ODE, mph is converted to ft/s so it matches g = 32.174 ft/s^2.
#
# Assumptions: 2-D, drag only (no spin/lift, no wind), launch height 3 ft,
# integration stops when the ball reaches y = 0.
#
# SOURCES
# [1] MLB Official Baseball Rules, Rule 3.01 "The Ball": 5 to 5-1/4 oz,
#     9 to 9-1/4 in circumference.
#     https://www.mlb.com/official-information/umpires/official-rules
# [2] Gerhart, A. L., Hochstein, J. I., & Gerhart, P. M. (2021). Munson,
#     Young and Okiishi's Fundamentals of Fluid Mechanics (9th ed.). Wiley.
#     - Drag coefficient vs. Reynolds number for a rough sphere.
#       Empirical data digitized and stored in rough_sphere_Cd.csv.
#       Cd determined by linear interpolation as a function of Re.
#     - Table C.1, U.S. Standard Atmosphere (BG units), altitude 0 ft:
#       rho = 2.377e-3 slug/ft^3, mu = 3.737e-7 lb*s/ft^2
# [3] Baseball Savant Statcast search, home runs at SEA, 2026 regular season.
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
    import time
    start_time = time.perf_counter() # Record the Clock time after "run file"
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.cm import ScalarMappable

    # import baseball data [3]
    data_homeruns = pd.read_csv("tmobile_data.csv")
    data_homeruns = data_homeruns.dropna(
        subset=["launch_angle", "launch_speed", "hit_distance_sc", "plate_z"]
    )

    launch_angles   = data_homeruns["launch_angle"].to_numpy()      # [deg]
    exit_velocities = data_homeruns["launch_speed"].to_numpy()      # [mph]
    savant_dist     = data_homeruns["hit_distance_sc"].to_numpy()   # [ft]
    launch_heights = data_homeruns["plate_z"].to_numpy()            # [ft]
    
    data_plot = pd.read_csv("rough_sphere_Cd.csv")      
    data_plot = data_plot.sort_values("Re")

    Re_plot = data_plot["Re"].to_numpy()
    Cd_plot = data_plot["Cd"].to_numpy()

    # parameters
    g   = 32.174                    # gravity [ft/s^2]
    rho = 2.377e-3                  # air density [slug/ft^3]        
    mu  = 3.737e-7                  # air viscosity [lb*s/ft^2]        
    m   = 0.009956                  # ball mass [slug] (5.125 oz)    
    D   = 0.242050                  # ball diameter [ft] (9.125 in)  
    A   = 0.046017                  # frontal area [ft^2]

    #print model parameters
    print("=================== PARAMETERS =======================")
    print(f"baseball mass                  : {m:.6f} slug")
    print(f"baseball diameter              : {D:.6f} ft")
    print(f"baseball area                  : {A:.6f} ft^2")
    print(f"air density                    : {rho:.6f} slug/ft^3")
    print("drag coefficient               : Variable, Cd=f(Re)")

    # build independent variable vector where solution is to be determined
    a = 0                          # start time [s]
    b = 8                          # end time [s] (every HR lands before this)
    N = 8001                        # number of time points (dt = 0.01 s)
    t = np.linspace(a,b,N)

    # y' or f(x,y) for diff eqns of form dy/dx = f(x,y),  y = [x, y, v_x, v_y]
    def the_function(x,y):
        import numpy as np
        dydx = np.zeros(len(y))
        V = np.sqrt(y[2]**2 + y[3]**2)  # Velocity = sqrt(u**2 + v**2)

        Re = rho*V*D/mu
        Cd = np.interp(Re, Re_plot, Cd_plot)

        # RHS of ODEs
        dydx[0] = y[2]                              # dx/dt = v_x
        dydx[1] = y[3]                              # dy/dt = v_y
        dydx[2] = -(rho*Cd*A/(2*m))*V*y[2]          # dv_x/dt
        dydx[3] = -g - (rho*Cd*A/(2*m))*V*y[3]      # dv_y/dt

        return dydx

    # solve every home run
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
        
        # store calculated landing distance
        rk4_dist[j] = x_land
        
        # store projectile trajectory ending at ground level
        paths.append((np.append(x[:i], x_land), np.append(y[:i], 0)))

    # error analysis: signed percent error vs. Statcast projected distance
    pct_err = (rk4_dist - savant_dist)/savant_dist*100

    #%% visualize the result - all trajectories colored by exit velocity

    # define figure style
    plt.style.use("dark_background")

    # define color gradient
    cmap = plt.get_cmap("RdBu_r")

    # normalize color gradient based on initial exit velocity
    norm = TwoSlopeNorm(
        vmin=exit_velocities.min(),
        vcenter=exit_velocities.mean(),
        vmax=exit_velocities.max()
    )

    # initialize figure
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=100)

    # define background colors
    fig.set_facecolor("#101010")
    ax.set_facecolor("#101010")

    # plot all home run trajectories
    for j in np.argsort(exit_velocities):
        ax.plot(*paths[j],
                linewidth= 1.1,
                alpha=0.85,
                color=cmap(norm(exit_velocities[j])))

    # define horizontal colorbar
    cbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
        orientation="horizontal",
        pad=0.15,
        fraction=0.05,
        aspect=40
    )

    cbar.set_label("Initial Exit Velocity [mph]")
    cbar.outline.set_visible(False)

    # label axes
    ax.set_xlabel("Horizontal Distance x [ft]")
    ax.set_ylabel("Height y [ft]")

    # define title
    ax.set_title(
        f"RK4 Trajectories of All {len(data_homeruns)} Home Runs "
        f"at T-Mobile Park, 2026 Regular Season\n"
        f"(drag only, $C_D = f(Re)$, "
        f"$\\rho$ = {rho} slug/ft$^3$)"
    )

    # define plot limits
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    # configure grid
    ax.grid(True, axis="y", alpha=0.15)

    # configure axis borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")

    # display and save figure
    fig.tight_layout()
    fig.savefig("HR_trajectories_TMobilePark_2026.png",
                dpi=600,
                facecolor=fig.get_facecolor())
    
    # Record the Clock time after computation and find the elapsed time
    elapsed_time = time.perf_counter() - start_time
    
    print("\n=================== RESULTS ==========================")
    print(f"Program runtime                : {elapsed_time:.2f} seconds")
    print(f"Home runs analyzed             : {len(data_homeruns)}")
    print(f"Savant projected distance      : {savant_dist.mean():.1f} ft")
    print(f"RK4 calculated distance        : {rk4_dist.mean():.1f} ft")
    print(f"Signed % error range           : {pct_err.min():+.2f}% to {pct_err.max():+.2f}%")
    print(f"AVERAGE SIGNED PERCENT ERROR   : {pct_err.mean():+.2f}%")

    plt.show()
