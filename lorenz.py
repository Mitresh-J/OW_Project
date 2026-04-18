import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation

# Lorenz parameters (classic chaotic values)
sigma = 10
rho = 28
beta = 8/3

# Time settings
dt = 0.01
steps = 5000

# Two nearly identical initial conditions (weather analogy)
state1 = np.array([1.0, 1.0, 1.0])
state2 = np.array([1.0001, 1.0, 1.0]) 

# Store trajectories
traj1 = np.zeros((steps, 3))
traj2 = np.zeros((steps, 3))

# Lorenz function
def lorenz(state):
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return np.array([dx, dy, dz])

# Numerical integration (Euler method)
for i in range(steps):
    traj1[i] = state1
    traj2[i] = state2
    
    state1 = state1 + lorenz(state1) * dt
    state2 = state2 + lorenz(state2) * dt

# Plot setup
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

line1, = ax.plot([], [], [], lw=1, label="Weather State A")
line2, = ax.plot([], [], [], lw=1, linestyle='dashed', label="Weather State B")

ax.set_xlim((-20, 20))
ax.set_ylim((-30, 30))
ax.set_zlim((0, 50))
ax.set_title("Lorenz Attractor (Weather Chaos Simulation)")
ax.legend()

# Animation function
def update(frame):
    line1.set_data(traj1[:frame, 0], traj1[:frame, 1])
    line1.set_3d_properties(traj1[:frame, 2])
    
    line2.set_data(traj2[:frame, 0], traj2[:frame, 1])
    line2.set_3d_properties(traj2[:frame, 2])
    
    return line1, line2

ani = FuncAnimation(fig, update, frames=steps, interval=10)

plt.show()