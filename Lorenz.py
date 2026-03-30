import numpy as np
import matplotlib.pyplot as plt


def lorenz(x, y, z, s=10, r=28, b=2.667):
    x_dot = s * (y - x)
    y_dot = r * x - y - x * z
    z_dot = x * y - b * z
    return x_dot, y_dot, z_dot


dt = 0.01
num_steps = 10000
# The 4 different r values you requested
r_values = [10, 15, 22, 28]

for r in r_values:
    xs = np.empty(num_steps + 1)
    ys = np.empty(num_steps + 1)
    zs = np.empty(num_steps + 1)

    # Initial values
    xs[0], ys[0], zs[0] = (0., 1., 1.05)

    # Calculation loop
    for i in range(num_steps):
        x_dot, y_dot, z_dot = lorenz(xs[i], ys[i], zs[i], r=r)
        xs[i + 1] = xs[i] + (x_dot * dt)
        ys[i + 1] = ys[i] + (y_dot * dt)
        zs[i + 1] = zs[i] + (z_dot * dt)

    # --- 1. Create the 3D Plot for this R value ---
    fig_3d = plt.figure()
    ax_3d = fig_3d.add_subplot(111, projection='3d')
    ax_3d.plot(xs, ys, zs, lw=0.5, color='purple')
    ax_3d.set_title(f"3D Lorenz Attractor (r={r})")

    # --- 2. Create the X graph (Separate Window) ---
    plt.figure()
    plt.plot(xs, color='r')
    plt.title(f"X vs Time (r={r})")
    plt.xlabel("Steps")

    # --- 3. Create the Y graph (Separate Window) ---
    plt.figure()
    plt.plot(ys, color='g')
    plt.title(f"Y vs Time (r={r})")
    plt.xlabel("Steps")

    # --- 4. Create the Z graph (Separate Window) ---
    plt.figure()
    plt.plot(zs, color='b')
    plt.title(f"Z vs Time (r={r})")
    plt.xlabel("Steps")

# This will pop up all windows at once
plt.show()