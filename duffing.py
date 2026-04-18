import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# Simulation parameters

dt = 0.01
t = np.arange(0, 200, dt)

# Duffing parameters
delta = 0.2
alpha = -1
beta = 2
gamma = 0.3
omega = 1.2


# Arrays

x = np.zeros_like(t)
v = np.zeros_like(t)

# Initial conditions
x[0] = 0.001
v[0] = 0.0


# RK4 Integration

def f(x, v, t):
    dxdt = v
    dvdt = -delta*v - alpha*x - beta*x**3 + gamma*np.cos(omega*t)
    return dxdt, dvdt

for i in range(len(t)-1):
    k1x, k1v = f(x[i], v[i], t[i])
    
    k2x, k2v = f(x[i] + 0.5*dt*k1x, v[i] + 0.5*dt*k1v, t[i] + 0.5*dt)
    k3x, k3v = f(x[i] + 0.5*dt*k2x, v[i] + 0.5*dt*k2v, t[i] + 0.5*dt)
    k4x, k4v = f(x[i] + dt*k3x, v[i] + dt*k3v, t[i] + dt)

    x[i+1] = x[i] + (dt/6)*(k1x + 2*k2x + 2*k3x + k4x)
    v[i+1] = v[i] + (dt/6)*(k1v + 2*k2v + 2*k3v + k4v)


# Potential Energy

x_pot = np.linspace(-2, 2, 500)
V = 0.5 * alpha * x_pot**2 + 0.25 * beta * x_pot**4


# Plot setup

fig, axs = plt.subplots(1, 3, figsize=(16, 5))

# Labels
axs[0].set_title("x(t)")
axs[0].set_xlabel("Time")
axs[0].set_ylabel("x")
axs[1].set_title("Phase Space (x vs v)")
axs[1].set_xlabel("x")
axs[1].set_ylabel("v")
axs[2].set_title("Potential Energy V(x)")
axs[2].set_xlabel("x")
axs[2].set_ylabel("V(x)")
axs[2].plot(x_pot, V)


# Lines

line_t_old, = axs[0].plot([], [], lw=1)
line_t_new, = axs[0].plot([], [], lw=2)

line_p_old, = axs[1].plot([], [], lw=0.8)
line_p_new, = axs[1].plot([], [], lw=1.5)

# Moving point in potential
point_pot, = axs[2].plot([], [], 'ro')


# Animation settings

step = 5
window = 300

def update(frame):
    i = frame * step
    if i >= len(t):
        i = len(t) - 1

    # x(t)
    line_t_old.set_data(t[:i], x[:i])
    start = max(0, i - window)
    line_t_new.set_data(t[start:i], x[start:i])

    # Phase space
    line_p_old.set_data(x[:i], v[:i])
    line_p_new.set_data(x[start:i], v[start:i])

    # Potential motion
    current_x = x[i]
    current_V = 0.5 * alpha * current_x**2 + 0.25 * beta * current_x**4
    point_pot.set_data([current_x], [current_V])

    # Autoscale
    axs[0].relim()
    axs[0].autoscale_view()

    axs[1].relim()
    axs[1].autoscale_view()

    return (line_t_old, line_t_new,
            line_p_old, line_p_new,
            point_pot)

ani = FuncAnimation(fig, update, frames=len(t)//step, interval=1)

plt.tight_layout()
plt.show()