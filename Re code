# EMEC 303 Final Project - Group 16 (Jayson Schroeder, Andrew Cardon)
# Plots the rough-sphere drag coefficient vs. Reynolds number curve used in
# the RK4 home run model, and marks the range of Re a home run passes
# through in T-Mobile Park air and in Coors Field air.
#
# SOURCES
# [1] Gerhart, A. L., Hochstein, J. I., & Gerhart, P. M. (2021). Munson,
#     Young and Okiishi's Fundamentals of Fluid Mechanics (9th ed.). Wiley.
#     - Drag coefficient vs. Reynolds number for a rough sphere.
#       Empirical data digitized and stored in rough_sphere_cd.csv.
#     - Table C.1, U.S. Standard Atmosphere (BG units).

#%% code to run standalone
if __name__ == "__main__":

    # import modules/toolboxes
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # look for the CSV file in the same folder as this .py file
    folder = os.path.dirname(os.path.abspath(__file__))

    # import digitized rough-sphere Cd vs. Re data [1]
    data_plot = pd.read_csv(os.path.join(folder, "rough_sphere_cd.csv"))
    data_plot.columns = data_plot.columns.str.strip()
    data_plot = data_plot.sort_values("Re")
    Re_plot = data_plot["Re"].to_numpy()
    Cd_plot = data_plot["Cd"].to_numpy()

    # parameters
    D = 0.242050                    # ball diameter [ft]
    mph_to_fps = 5280/3600          # 1 mph = 1.4667 ft/s
    V_low  = 60                     # approx. slowest speed during a HR flight [mph]
    V_high = 116                    # fastest 2026 T-Mobile HR exit velocity [mph]
    V_mean = 104.2                  # mean 2026 T-Mobile HR exit velocity [mph]

    # air properties for each park [1, Table C.1]
    parks = {
        "T-Mobile Park air": {"rho": 2.377e-3, "mu": 3.737e-7, "color": "#4FA3E0"},
        "Coors Field air":   {"rho": 2.036e-3, "mu": 3.633e-7, "color": "#E0524F"},
    }

    # Reynolds number, Re = rho*V*D/mu
    def reynolds(p, V_mph):
        return p["rho"]*V_mph*mph_to_fps*D/p["mu"]

    # define figure style
    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 22, "axes.labelsize": 20,
                         "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 17})  # poster-size text
    bg = "#101010"
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=100)
    fig.set_facecolor(bg)
    ax.set_facecolor(bg)

    # plot the Cd vs. Re curve (log x-axis)
    ax.semilogx(Re_plot, Cd_plot, color="#DDDDDD", linewidth=2.5,
                label="Rough sphere (Munson)")

    # shade the Re range of a home run flight and mark the mean launch point
    for name, p in parks.items():
        ax.axvspan(reynolds(p, V_low), reynolds(p, V_high), color=p["color"], alpha=0.18)
        Re0 = reynolds(p, V_mean)
        Cd0 = np.interp(Re0, Re_plot, Cd_plot)
        ax.plot(Re0, Cd0, "o", markersize=11, color=p["color"],
                label=f"{name.split()[0]} launch: $C_D$ = {Cd0:.3f}")

    # labels and formatting
    ax.set_xlabel("Reynolds Number, Re = ρVD/μ")
    ax.set_ylabel("Drag Coefficient $C_D$")
    ax.set_title("Rough-Sphere $C_D$ vs. Re (shaded: home run flight range)")
    ax.grid(True, which="both", alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.legend(frameon=False, loc="lower right", fontsize=18)

    # display and save figure
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "Cd_vs_Re_rough_sphere.png"),
                dpi=600, facecolor=fig.get_facecolor())
    plt.show()
