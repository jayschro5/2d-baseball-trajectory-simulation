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
#     - Drag coefficient vs. Reynolds number, smooth sphere (Ch. 9 figure):
#       Cd ~ 0.4 for 1e3 < Re < 3e5
#     - Table C.1, U.S. Standard Atmosphere (BG units), altitude 0 ft:
#       rho = 2.377e-3 slug/ft^3, mu = 3.737e-7 lb*s/ft^2
# [3] Baseball Savant Statcast search, home runs at SEA, 2026 regular season.
#     https://baseballsavant.mlb.com/statcast_search
# [4] Mariners colors: navy #0C2C56, Northwest Green #005C5C, silver #C4CED4.
#     https://teamcolorcodes.com/seattle-mariners-color-codes/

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
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable

    # import baseball data [3]
    data = pd.read_csv("savant_data.csv")
    data = data.dropna(subset=["launch_angle", "launch_speed", "hit_distance_sc"])

    launch_angles   = data["launch_angle"].to_numpy()      # [deg]
    exit_velocities = data["launch_speed"].to_numpy()      # [mph]
    savant_dist     = data["hit_distance_sc"].to_numpy()   # [ft]

    # parameters
    g   = 32.174                    # gravity [ft/s^2]
    rho = 2.377e-3                  # air density [slug/ft^3]        [2, Table C.1]
    mu  = 3.737e-7                  # air viscosity [lb*s/ft^2]      [2, Table C.1]
    Cd  = 0.3447                    # smooth-sphere drag coeff [-]   [2, Ch. 9]
    m   = (5.125/16)/g              # ball mass [slug] (5.125 oz)    [1]
    D   = (9.125/np.pi)/12          # ball diameter [ft] (9.125 in)  [1]
    A   = np.pi*D**2/4              # frontal area [ft^2]
    mph_to_fps = 5280/3600          # 1 mph = 1.4667 ft/s

    #print model parameters
    print("=================== PARAMETERS ========================")
    print(f"Mean baseball mass                : {m:.5f} slug")
    print(f"Mean baseball diameter            : {D*12:.3f} in")
    print(f"Mean baseball area                : {A:.5f} ft^2")
    print(f"Mean air density                  : {rho:.6f} slug/ft^3")
    print(f"Mean drag coefficient             : {Cd:.4f}")

    # build independent variable vector where solution is to be determined
    a = 0                           # start time [s]
    b = 8                           # end time [s] (every HR lands before this)
    N = 8001                        # number of time points (dt = 0.001 s)
    t = np.linspace(a,b,N)

    # y' or f(x,y) for diff eqns of form dy/dx = f(x,y),  y = [x, y, u, v]
    def the_function(x,y):
        import numpy as np
        dydx = np.zeros(len(y))
        V = np.sqrt(y[2]**2 + y[3]**2)  # Velocity = sqrt(u**2 + v**2)

        # RHS of ODEs
        dydx[0] = y[2]                              # dx/dt = u
        dydx[1] = y[3]                              # dy/dt = v
        dydx[2] = -0.5*rho*A*Cd*y[2]*V/m            # du/dt
        dydx[3] = (-0.5*rho*A*Cd*y[3]*V - m*g)/m    # dv/dt

        return dydx

    # solve every home run
    rk4_dist = np.zeros(len(data))
    paths = []
    for j in range(len(data)):
        V0 = exit_velocities[j]*mph_to_fps          # [ft/s]
        th = np.radians(launch_angles[j])
        ya = np.array([0, 3, V0*np.cos(th), V0*np.sin(th)])   # launch from 3 ft

        # call RK4 ODE general solver function
        Y = RK4_ODE(the_function,t,ya)
        x = Y[0,:]
        y = Y[1,:]

        # landing point: first step below y = 0, linear interpolation to y = 0
        i = np.argmax(y[1:] < 0) + 1
        x_land = x[i-1] + y[i-1]/(y[i-1] - y[i])*(x[i] - x[i-1])
        rk4_dist[j] = x_land
        paths.append((np.append(x[:i], x_land), np.append(y[:i], 0)))

    # error analysis: signed percent error vs. Statcast projected distance
    pct_err = (rk4_dist - savant_dist)/savant_dist*100
    print("\n=================== RESULTS ==========================")
    print(f"Home runs analyzed                : {len(data)}")
    print(f"Mean Savant projected distance    : {savant_dist.mean():.1f} ft")
    print(f"Mean RK4 calculated distance      : {rk4_dist.mean():.1f} ft")
    print(f"Signed % error range              : {pct_err.min():+.2f} % to {pct_err.max():+.2f} %")
    print(f"AVERAGE SIGNED PERCENT ERROR      : {pct_err.mean():+.2f} %")

    #%% visualize the result - all trajectories colored by exit velocity [4]
    mariners = LinearSegmentedColormap.from_list(
        "mariners", ["#C4CED4", "#005C5C", "#0C2C56"])   # silver -> green -> navy
    norm = Normalize(vmin=exit_velocities.min(), vmax=exit_velocities.max())

    fig, ax = plt.subplots(figsize=(11,5.5), dpi=150)
    for j in np.argsort(exit_velocities):           # fastest drawn on top
        ax.plot(*paths[j], '-', lw=1.1, alpha=0.85,
                color=mariners(norm(exit_velocities[j])))

    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=mariners), ax=ax, pad=0.02)
    cbar.set_label("Exit Velocity [mph]")
    ax.set_xlabel("Horizontal distance x [ft]")
    ax.set_ylabel("Height y [ft]")
    ax.set_title(f"RK4 Trajectories of All {len(data)} Home Runs at T-Mobile Park, 2026 Regular Season\n"
                 f"(drag only, $C_D$ = {Cd}, $\\rho$ = {rho} slug/ft$^3$, launch height 3 ft)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("HR_trajectories_TMobilePark_2026.png", dpi=300)
    plt.show()
