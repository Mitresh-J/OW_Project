import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# Parameters

dt = 0.01
t = np.arange(0, 100, dt)

g = 9.8
L = 1.0
b = 0.5
A = 1.2
omega_d = 2/3


# Arrays

theta = np.zeros_like(t)
omega = np.zeros_like(t)

theta[0] = 0.5
omega[0] = 0.0


# RK4 Integration

def f(theta, omega, t):
    dtheta = omega
    domega = -b*omega - (g/L)*np.sin(theta) + A*np.cos(omega_d*t)
    return dtheta, domega

for i in range(len(t)-1):
    k1t, k1w = f(theta[i], omega[i], t[i])
    k2t, k2w = f(theta[i] + 0.5*dt*k1t, omega[i] + 0.5*dt*k1w, t[i] + 0.5*dt)
    k3t, k3w = f(theta[i] + 0.5*dt*k2t, omega[i] + 0.5*dt*k2w, t[i] + 0.5*dt)
    k4t, k4w = f(theta[i] + dt*k3t, omega[i] + dt*k3w, t[i] + dt)

    theta[i+1] = theta[i] + (dt/6)*(k1t + 2*k2t + 2*k3t + k4t)
    omega[i+1] = omega[i] + (dt/6)*(k1w + 2*k2w + 2*k3w + k4w)


# Potential curve

theta_pot = np.linspace(-2*np.pi, 2*np.pi, 500)
V = -(g/L) * np.cos(theta_pot)


# Figure setup

fig, axs = plt.subplots(1, 3, figsize=(16, 5))

# Pendulum
axs[0].set_title("Driven Pendulum")
axs[0].set_xlim(-1.2, 1.2)
axs[0].set_ylim(-1.2, 1.2)
axs[0].set_aspect('equal')

rod_line, = axs[0].plot([], [], lw=2)
bob, = axs[0].plot([], [], 'o', markersize=10)

# Phase space
axs[1].set_title("Phase Space (θ vs ω)")
axs[1].set_xlabel("θ")
axs[1].set_ylabel("ω")

phase_line, = axs[1].plot([], [], lw=1)
phase_highlight, = axs[1].plot([], [], lw=2)

# Potential
axs[2].set_title("Potential Energy V(θ)")
axs[2].set_xlabel("θ")
axs[2].set_ylabel("V(θ)")
axs[2].plot(theta_pot, V)

point_pot, = axs[2].plot([], [], 'ro')


# Animation settings

step = 5
window = 300

def update(frame):
    i = frame * step
    if i >= len(t):
        i = len(t) - 1

    # Pendulum position
    x = L * np.sin(theta[i])
    y = -L * np.cos(theta[i])

    rod_line.set_data([0, x], [0, y])
    bob.set_data([x], [y])

    # Phase space
    phase_line.set_data(theta[:i], omega[:i])

    start = max(0, i - window)
    phase_highlight.set_data(theta[start:i], omega[start:i])

    axs[1].relim()
    axs[1].autoscale_view()

    # Potential motion
    th = theta[i]
    V_now = -(g/L) * np.cos(th)
    point_pot.set_data([th], [V_now])

    return rod_line, bob, phase_line, phase_highlight, point_pot

ani = FuncAnimation(fig, update, frames=len(t)//step, interval=1)

plt.tight_layout()
plt.show()