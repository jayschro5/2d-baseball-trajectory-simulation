# EMEC 303 Final Project - Group 16 (Jayson Schroeder, Andrew Cardon)
# RK4 solution of 2-D projectile motion with aerodynamic drag for every
# home run hit at T-Mobile Park (Seattle) and Coors Field (Denver) during
# the 2026 MLB regular season, to compare how air density affects carry.
#
# Units (BG system): exit velocity [mph], launch angle [deg], distance [ft].
# Inside the ODE, mph is converted to ft/s so it matches g = 32.174 ft/s^2.
#
# Assumptions: 2-D, drag only (no spin/lift, no wind), launch height 3 ft,
# same Cd at both parks, integration stops when the ball reaches y = 0.
#
# SOURCES
# [1] MLB Official Baseball Rules, Rule 3.01 "The Ball": 5 to 5-1/4 oz,
#     9 to 9-1/4 in circumference.
#     https://www.mlb.com/official-information/umpires/official-rules
# [2] Gerhart, A. L., Hochstein, J. I., & Gerhart, P. M. (2021). Munson,
#     Young and Okiishi's Fundamentals of Fluid Mechanics (9th ed.). Wiley.
#     - Drag coefficient vs. Reynolds number, sphere (Ch. 9 figure)
#     - Table C.1, U.S. Standard Atmosphere (BG units):
#         0 ft:    rho = 2.377e-3 slug/ft^3, mu = 3.737e-7 lb*s/ft^2
#         5000 ft: rho = 2.048e-3 slug/ft^3, mu = 3.637e-7 lb*s/ft^2
#         6000 ft: rho = 1.987e-3 slug/ft^3, mu = 3.616e-7 lb*s/ft^2
#       Coors Field (~5200 ft) values linearly interpolated from 5000-6000 ft.
# [3] Baseball Savant Statcast search, home runs at SEA and COL, 2026 season.
#     https://baseballsavant.mlb.com/statcast_search
# [4] Team colors: Mariners navy #0C2C56 / green #005C5C,
#     Rockies purple #33006F. https://teamcolorcodes.com/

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
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # always look for the CSV files in the same folder as this .py file
    folder = os.path.dirname(os.path.abspath(__file__))

    # ball and physical parameters (same at both parks)
    g   = 32.174                    # gravity [ft/s^2]
    Cd  = 0.3447                    # drag coefficient [-]           [2, Ch. 9]
    m   = (5.125/16)/g              # ball mass [slug] (5.125 oz)    [1]
    D   = (9.125/np.pi)/12          # ball diameter [ft] (9.125 in)  [1]
    A   = np.pi*D**2/4              # frontal area [ft^2]
    mph_to_fps = 5280/3600          # 1 mph = 1.4667 ft/s

    # park-specific parameters [2, Table C.1], [3], [4]
    parks = [
        {"name": "T-Mobile Park", "csv": "savant_data.csv",
         "elev": 0,    "rho": 2.377e-3, "mu": 3.737e-7, "color": "#005C5C"},
        {"name": "Coors Field",   "csv": "coors_data.csv",
         "elev": 5200, "rho": 2.036e-3, "mu": 3.633e-7, "color": "#33006F"},
    ]

    # time vector for RK4
    t = np.linspace(0, 8, 801)      # 0 to 8 s, dt = 0.01 s (results identical to dt = 0.001 s)

    # ODE right-hand side, y = [x, y, u, v]; rho is passed in so each park
    # can use its own air density
    def make_function(rho):
        def the_function(x,y):
            dydx = np.zeros(len(y))
            V = np.sqrt(y[2]**2 + y[3]**2)          # speed = sqrt(u^2 + v^2)
            dydx[0] = y[2]                              # dx/dt = u
            dydx[1] = y[3]                              # dy/dt = v
            dydx[2] = -0.5*rho*A*Cd*y[2]*V/m            # du/dt
            dydx[3] = (-0.5*rho*A*Cd*y[3]*V - m*g)/m    # dv/dt
            return dydx
        return the_function

    # run RK4 for a list of home runs at a given air density
    def simulate(exit_velocities, launch_angles, rho):
        f = make_function(rho)
        dist = np.zeros(len(exit_velocities))
        paths = []
        for j in range(len(exit_velocities)):
            V0 = exit_velocities[j]*mph_to_fps          # [ft/s]
            th = np.radians(launch_angles[j])
            ya = np.array([0, 3, V0*np.cos(th), V0*np.sin(th)])   # launch from 3 ft
            Y = RK4_ODE(f, t, ya)
            x = Y[0,:]
            y = Y[1,:]
            # landing point: first step below y = 0, interpolate to y = 0
            i = np.argmax(y[1:] < 0) + 1
            x_land = x[i-1] + y[i-1]/(y[i-1] - y[i])*(x[i] - x[i-1])
            dist[j] = x_land
            paths.append((np.append(x[:i], x_land), np.append(y[:i], 0)))
        return dist, paths

    # save a figure; if Windows/OneDrive has the file locked (e.g. it's open
    # in an image viewer), print a warning instead of crashing
    def save_fig(fig, name):
        try:
            fig.savefig(os.path.join(folder, name), dpi=300)
            print(f"Saved {name}")
        except OSError:
            print(f"*** Could not save {name} - close it if it's open, then re-run ***")

    print("=================== BALL PARAMETERS ===================")
    print(f"Baseball mass                     : {m:.5f} slug")
    print(f"Baseball diameter                 : {D*12:.3f} in")
    print(f"Baseball frontal area             : {A:.5f} ft^2")
    print(f"Drag coefficient                  : {Cd:.4f}")

    # solve every home run at every park that has a data file
    results = []
    for park in parks:
        path = os.path.join(folder, park["csv"])
        if not os.path.exists(path):
            print(f"\n*** {park['csv']} not found - skipping {park['name']} ***")
            continue

        data = pd.read_csv(path)
        data = data.dropna(subset=["launch_angle", "launch_speed", "hit_distance_sc"])
        ev   = data["launch_speed"].to_numpy()       # [mph]
        la   = data["launch_angle"].to_numpy()       # [deg]
        sav  = data["hit_distance_sc"].to_numpy()    # [ft]

        # Reynolds number at this park's mean exit velocity
        Re = park["rho"]*ev.mean()*mph_to_fps*D/park["mu"]

        dist, paths = simulate(ev, la, park["rho"])
        pct_err = (dist - sav)/sav*100

        park.update(ev=ev, la=la, sav=sav, dist=dist, paths=paths,
                    pct_err=pct_err, Re=Re)
        results.append(park)

        print(f"\n=================== {park['name'].upper()} ===================")
        print(f"Elevation / air density           : {park['elev']} ft / {park['rho']:.6f} slug/ft^3")
        print(f"Reynolds number (mean exit vel.)  : {Re:.3e}")
        print(f"Home runs analyzed                : {len(ev)}")
        print(f"Mean exit velocity / launch angle : {ev.mean():.1f} mph / {la.mean():.1f} deg")
        print(f"Mean Savant projected distance    : {sav.mean():.1f} ft")
        print(f"Mean RK4 calculated distance      : {dist.mean():.1f} ft")
        print(f"Signed % error range              : {pct_err.min():+.2f} % to {pct_err.max():+.2f} %")
        print(f"AVERAGE SIGNED PERCENT ERROR      : {pct_err.mean():+.2f} %")

    #%% compare the two parks
    if len(results) == 2:
        sea, col = results

        print("\n=================== PARK COMPARISON ===================")
        print(f"Mean RK4 distance, Coors - T-Mobile    : {col['dist'].mean() - sea['dist'].mean():+.1f} ft")
        print(f"Mean Savant distance, Coors - T-Mobile : {col['sav'].mean() - sea['sav'].mean():+.1f} ft")

        # controlled test: the SAME T-Mobile home runs re-flown in Denver air,
        # so the only thing that changes is air density
        dist_den, _ = simulate(sea["ev"], sea["la"], col["rho"])
        gain = dist_den - sea["dist"]
        print("\nControlled test (same T-Mobile HRs, Coors air density):")
        print(f"  Mean distance in Seattle air     : {sea['dist'].mean():.1f} ft")
        print(f"  Mean distance in Denver air      : {dist_den.mean():.1f} ft")
        print(f"  Average extra carry from altitude: {gain.mean():+.1f} ft ({(gain/sea['dist']).mean()*100:+.1f} %)")

        # Figure 1: trajectories at both parks, same axes
        fig, axs = plt.subplots(1, 2, figsize=(14,5.5), dpi=150, sharey=True)
        for ax, park in zip(axs, results):
            for xp, yp in park["paths"]:
                ax.plot(xp, yp, '-', lw=0.8, alpha=0.5, color=park["color"])
            ax.set_title(f"{park['name']} ({len(park['ev'])} HRs, "
                         f"$\\rho$ = {park['rho']:.3e} slug/ft$^3$)", fontsize=13)
            ax.set_xlabel("Horizontal distance x [ft]", fontsize=12)
            ax.set_xlim(0, 500)
            ax.set_ylim(bottom=0)
            ax.grid(True, alpha=0.3)
        axs[0].set_ylabel("Height y [ft]", fontsize=12)
        fig.suptitle(f"RK4 Home Run Trajectories, 2026 Regular Season (drag only, $C_D$ = {Cd})",
                     fontsize=14)
        fig.tight_layout()
        save_fig(fig, "HR_trajectories_both_parks.png")

        # Figure 2: distribution of calculated distances at each park
        fig2, ax2 = plt.subplots(figsize=(10,5.5), dpi=150)
        bins = np.arange(250, 501, 10)
        for park in results:
            ax2.hist(park["dist"], bins=bins, alpha=0.55, color=park["color"],
                     edgecolor="white", label=f"{park['name']} (mean {park['dist'].mean():.1f} ft)")
            ax2.axvline(park["dist"].mean(), color=park["color"], lw=2.5, ls="--")
        ax2.set_xlabel("RK4 calculated home run distance [ft]", fontsize=12)
        ax2.set_ylabel("Number of home runs", fontsize=12)
        ax2.set_title("Calculated Home Run Distance: T-Mobile Park vs. Coors Field", fontsize=14)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        fig2.tight_layout()
        save_fig(fig2, "HR_distance_comparison.png")

    plt.show()
