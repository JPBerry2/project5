# Lorenz Attractor Simulation and Visualization
This project simulates the **Lorenz system**, a set of three nonlinear differential equations that model chaotic behavior in dynamical systems such as atmospheric convection. The script numerically integrates the Lorenz equations and generates both 3D attractor plots and time-series graphs for different values of the parameter **r**.

---
## Overview

The Lorenz system is defined by the following equations:

```
dx/dt = s(y − x)
dy/dt = rx − y − xz
dz/dt = xy − bz
```
This program:

* Simulates the Lorenz system using **Euler's method**
* Runs the simulation for multiple values of **r**
* Produces:

  * A 3D trajectory plot of the attractor
  * Separate time-series plots for x, y, and z

---

## Features

* Numerical integration of the Lorenz differential equations
* Visualization of chaotic attractor behavior
* Parameter comparison across multiple **r values**
* Generates multiple matplotlib windows showing:

  * 3D attractor shape
  * x(t), y(t), and z(t) graphs

---

## Requirements

Install the required Python libraries before running:

```bash
pip install numpy matplotlib
```

---

## How to Run

1. Save the script as:

```
lorenz_simulation.py
```

2. Run the program:

```bash
python lorenz_simulation.py
```

3. The program will open multiple windows displaying:

   * A 3D Lorenz attractor for each r value
   * Three separate time-series plots (x, y, z) for each simulation

---

## Simulation Parameters

These values can be modified in the script:

```python
dt = 0.01          # Time step
num_steps = 10000 # Simulation length
r_values = [10, 15, 22, 28]
```

Default Lorenz constants:

```python
s = 10
b = 2.667
```

---

## Output

For each value of **r**, the program generates:

* **3D Plot**

  * Displays the trajectory of the Lorenz attractor in phase space

* **X vs Time Plot**

  * Shows how the x-coordinate evolves

* **Y vs Time Plot**

  * Shows how the y-coordinate evolves

* **Z vs Time Plot**

  * Shows how the z-coordinate evolves

All plots are displayed simultaneously when execution finishes.

---

## Example Behavior

Different values of **r** produce different system dynamics:

| r value | Behavior                |
| ------- | ----------------------- |
| 10      | Stable fixed point      |
| 15      | Transition behavior     |
| 22      | Oscillatory regime      |
| 28      | Fully chaotic attractor |

## File Structure
project-folder/
│
├── lorenz_simulation.py
└── README.md
```
## Educational Purpose

This project is useful for:

* Studying chaos theory
* Understanding sensitivity to initial conditions
* Visualizing nonlinear dynamical systems
* Physics, mathematics, and engineering coursework
---
## License

This project is open-source and free to use for educational and research purposes.


