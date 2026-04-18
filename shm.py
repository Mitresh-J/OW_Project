import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D

# Time
t = np.linspace(0, 20, 1000)

# Parameters
Ax, Ay, Az = 1, 0.8, 1.2
omega0_x, omega0_y, omega0_z = 1, 1.5, 2
gamma = 1

# Check regime (based on x-axis, but same gamma applies)
def is_underdamped(gamma, omega0):
    return gamma < omega0

# General damped solution
def damped_solution(t, A, gamma, omega0, phi=0):
    if gamma < omega0:  # Underdamped
        wd = np.sqrt(omega0**2 - gamma**2)
        return A * np.exp(-gamma*t) * np.cos(wd*t + phi)

    elif np.isclose(gamma, omega0):  # Critical
        return A * (1 + t) * np.exp(-gamma*t)

    else:  # Overdamped
        r1 = -gamma + np.sqrt(gamma**2 - omega0**2)
        r2 = -gamma - np.sqrt(gamma**2 - omega0**2)
        return A * (np.exp(r1*t) + np.exp(r2*t)) / 2

# Generate motion
x = damped_solution(t, Ax, gamma, omega0_x)
y = damped_solution(t, Ay, gamma, omega0_y)
z = damped_solution(t, Az, gamma, omega0_z)

# Envelopes (only valid for underdamped)
env_x = Ax * np.exp(-gamma * t)
env_y = Ay * np.exp(-gamma * t)
env_z = Az * np.exp(-gamma * t)

# Figure
fig = plt.figure(figsize=(16, 6))

# 3D plot
ax3d = fig.add_subplot(1, 2, 1, projection='3d')
ax3d.set_title("3D Damped SHM (All Regimes)")

traj_line, = ax3d.plot([], [], [], lw=1)
point3d, = ax3d.plot([], [], [], 'ro')

# Time plots
axs = [fig.add_subplot(3, 2, 2),
       fig.add_subplot(3, 2, 4),
       fig.add_subplot(3, 2, 6)]

titles = ["X(t)", "Y(t)", "Z(t)"]
data = [x, y, z]
envs = [env_x, env_y, env_z]
omega0s = [omega0_x, omega0_y, omega0_z]

lines, points = [], []
env_lines_pos, env_lines_neg = [], []

for i in range(3):
    axs[i].set_xlim(0, 20)
    axs[i].set_title(titles[i])

    line, = axs[i].plot([], [])
    point, = axs[i].plot([], [], 'ro')

    env_p, = axs[i].plot([], [], '--')
    env_n, = axs[i].plot([], [], '--')

    lines.append(line)
    points.append(point)
    env_lines_pos.append(env_p)
    env_lines_neg.append(env_n)

# Scaling trackers
current_limits = [1.0, 1.0, 1.0]

def update(frame):
    # 3D trajectory
    traj_line.set_data(x[:frame], y[:frame])
    traj_line.set_3d_properties(z[:frame])
    point3d.set_data([x[frame]], [y[frame]])
    point3d.set_3d_properties([z[frame]])

    max_vals = []

    for i in range(3):
        data_i = data[i]
        env_i = envs[i]
        omega0 = omega0s[i]

        lines[i].set_data(t[:frame], data_i[:frame])
        points[i].set_data([t[frame]], [data_i[frame]])

        # Only show envelope if underdamped
        if is_underdamped(gamma, omega0):
            env_lines_pos[i].set_data(t[:frame], env_i[:frame])
            env_lines_neg[i].set_data(t[:frame], -env_i[:frame])
        else:
            env_lines_pos[i].set_data([], [])
            env_lines_neg[i].set_data([], [])

        max_vals.append(np.max(np.abs(data_i[:frame+1])))

    # Smooth scaling
    margin = 0.2
    for i in range(3):
        target = max_vals[i] + margin
        current_limits[i] = max(current_limits[i]*0.98, target)
        axs[i].set_ylim([-current_limits[i], current_limits[i]])

    # 3D scaling
    max_xyz = max(current_limits)
    ax3d.set_xlim([-max_xyz, max_xyz])
    ax3d.set_ylim([-max_xyz, max_xyz])
    ax3d.set_zlim([-max_xyz, max_xyz])

    return ([traj_line, point3d] +
            lines + points +
            env_lines_pos + env_lines_neg)

ani = FuncAnimation(fig, update, frames=len(t), interval=10)

plt.tight_layout()
plt.show()