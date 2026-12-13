# 2D baseball trajectory simulation; Dr. Keith Regner; Montana State University; EMEC 303 - Dynamics of Mechanical Systems 

How much farther would the same home runs travel under Denver air conditions? Across 194 home runs hit at T-Mobile Park during the 2026 regular season, the model predicted **23.1 ft of additional carry on average** under Coors Field conditions.

Jayson Schroeder and Andrew Cardon · Montana State University · EMEC 303 final project

![Distribution of simulated landing distances for the same 194 hits under Seattle and Denver conditions](docs/emec303_FinalProject_Poster.png)

## Results

| Distance measure | Mean |
| --- | ---: |
| Baseball Savant projected distance at T-Mobile Park | 390.7 ft |
| Simulated distance under T-Mobile Park conditions | 349.3 ft |
| Simulated distance under Coors Field conditions | 372.4 ft |

The simulated gain ranged from **15.3 to 33.5 ft**. Averaging the percentage gain for each hit gave **6.6%**.

The Seattle simulation fell 41.4 ft short of the Savant mean. The mean signed percentage error across individual hits was −10.37%. The Denver result is a prediction for the same Seattle hits. The comparison does not measure actual home runs hit in Denver.

## How the model works

1. Read exit velocity and launch angle from [Baseball Savant](https://baseballsavant.mlb.com/statcast_search). Use pitch height at the plate (`plate_z`) as an estimate of launch height.
2. Hold those initial conditions fixed for each hit. Change air density, dynamic viscosity and gravitational acceleration between sea level and 5,200 ft.
3. Integrate horizontal and vertical motion with fourth-order Runge–Kutta (RK4) at a 0.01 s time step. At each RK4 stage, compute the Reynolds number and interpolate the drag coefficient from a digitized rough-sphere curve.
4. Interpolate between the two points bracketing ground contact to estimate landing distance.

The model includes gravity and drag in two dimensions. It omits wind and spin-induced lift. A rough sphere approximates the aerodynamics of a seamed baseball.

[View the trajectories](figures/01_TMobile_trajectories.png) · [View the drag curve](figures/02_Cd_vs_Re.png) · [View T-mobile and Coors Comparison](figures/03_HRs_SeaLevel_vs_Denver.png)

## Run the simulation

The script was developed in Spyder and run in VS Code on macOS with Python 3.14. Both editors use the same Python file. You can also run it directly from a terminal.

### 1. Get the project

```bash
git clone https://github.com/jayschro5/2d-baseball-trajectory-simulation.git
cd 2d-baseball-trajectory-simulation
```

### 2. Create an environment and install dependencies

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/2026_T-mobile_HomeRuns.py
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/2026_T-mobile_HomeRuns.py
```

### 3. Run again from an editor

- **VS Code** — Open the repository folder, select the project's `.venv` with **Python: Select Interpreter**, then open the script and choose **Run Python File in Terminal**.
- **Spyder** — Open `src/2026_T-mobile_HomeRuns.py` and choose **Run file** (F5). Use a Spyder console with NumPy, pandas and Matplotlib installed. If you connect Spyder to `.venv`, install the compatible version of `spyder-kernels` requested by Spyder.

Run the entire saved file so Python can locate both CSVs beside it in `src/`. The script prints summary statistics and saves three 600 DPI PNGs in `figures/`. Each run replaces the three generated images. If plots open in separate windows, close them to return to the terminal.
