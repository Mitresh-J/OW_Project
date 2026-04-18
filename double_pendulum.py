import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# Parameters
g = 9.8
L1 = L2 = 1.0
m1 = m2 = 1.0

dt = 0.01
t = np.arange(0, 30, dt)

# Arrays (two systems)
theta1_a = np.zeros_like(t)
theta2_a = np.zeros_like(t)
omega1_a = np.zeros_like(t)
omega2_a = np.zeros_like(t)

theta1_b = np.zeros_like(t)
theta2_b = np.zeros_like(t)
omega1_b = np.zeros_like(t)
omega2_b = np.zeros_like(t)

# Initial conditions
theta1_a[0] = np.pi / 2
theta2_a[0] = np.pi / 2

theta1_b[0] = np.pi / 2 + 1e-5
theta2_b[0] = np.pi / 2

# Equations
def derivatives(t1, t2, w1, w2):
    delta = t2 - t1

    denom1 = (m1 + m2)*L1 - m2*L1*np.cos(delta)**2
    denom2 = (L2/L1)*denom1

    dw1 = (
        m2*L1*w1**2*np.sin(delta)*np.cos(delta)
        + m2*g*np.sin(t2)*np.cos(delta)
        + m2*L2*w2**2*np.sin(delta)
        - (m1 + m2)*g*np.sin(t1)
    ) / denom1

    dw2 = (
        -m2*L2*w2**2*np.sin(delta)*np.cos(delta)
        + (m1 + m2)*(g*np.sin(t1)*np.cos(delta)
        - L1*w1**2*np.sin(delta)
        - g*np.sin(t2))
    ) / denom2

    return dw1, dw2

# RK4 step
def step(theta1, theta2, omega1, omega2, i):
    k1w1, k1w2 = derivatives(theta1[i], theta2[i], omega1[i], omega2[i])
    k1t1, k1t2 = omega1[i], omega2[i]

    k2w1, k2w2 = derivatives(
        theta1[i]+0.5*dt*k1t1, theta2[i]+0.5*dt*k1t2,
        omega1[i]+0.5*dt*k1w1, omega2[i]+0.5*dt*k1w2)
    k2t1, k2t2 = omega1[i]+0.5*dt*k1w1, omega2[i]+0.5*dt*k1w2

    k3w1, k3w2 = derivatives(
        theta1[i]+0.5*dt*k2t1, theta2[i]+0.5*dt*k2t2,
        omega1[i]+0.5*dt*k2w1, omega2[i]+0.5*dt*k2w2)
    k3t1, k3t2 = omega1[i]+0.5*dt*k2w1, omega2[i]+0.5*dt*k2w2

    k4w1, k4w2 = derivatives(
        theta1[i]+dt*k3t1, theta2[i]+dt*k3t2,
        omega1[i]+dt*k3w1, omega2[i]+dt*k3w2)
    k4t1, k4t2 = omega1[i]+dt*k3w1, omega2[i]+dt*k3w2

    theta1[i+1] = theta1[i] + (dt/6)*(k1t1+2*k2t1+2*k3t1+k4t1)
    theta2[i+1] = theta2[i] + (dt/6)*(k1t2+2*k2t2+2*k3t2+k4t2)
    omega1[i+1] = omega1[i] + (dt/6)*(k1w1+2*k2w1+2*k3w1+k4w1)
    omega2[i+1] = omega2[i] + (dt/6)*(k1w2+2*k2w2+2*k3w2+k4w2)

# Integrate
for i in range(len(t)-1):
    step(theta1_a, theta2_a, omega1_a, omega2_a, i)
    step(theta1_b, theta2_b, omega1_b, omega2_b, i)


# Cartesian coords

def get_xy(theta1, theta2):
    x1 = L1*np.sin(theta1)
    y1 = -L1*np.cos(theta1)
    x2 = x1 + L2*np.sin(theta2)
    y2 = y1 - L2*np.cos(theta2)
    return x1, y1, x2, y2

x1a, y1a, x2a, y2a = get_xy(theta1_a, theta2_a)
x1b, y1b, x2b, y2b = get_xy(theta1_b, theta2_b)


# Plot

fig, ax = plt.subplots(figsize=(6,6))

ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-2.2, 2.2)
ax.set_aspect('equal')
ax.set_title("Chaos in Double Pendulums")

line_a, = ax.plot([], [], lw=2)
line_b, = ax.plot([], [], lw=2)

trail_a, = ax.plot([], [], lw=1)
trail_b, = ax.plot([], [], lw=1)


# Animation

step_anim = 3
trail_len = 400

def update(frame):
    i = frame * step_anim
    if i >= len(t):
        i = len(t) - 1

    # Pendulums
    line_a.set_data([0, x1a[i], x2a[i]], [0, y1a[i], y2a[i]])
    line_b.set_data([0, x1b[i], x2b[i]], [0, y1b[i], y2b[i]])

    # Trails
    start = max(0, i - trail_len)
    trail_a.set_data(x2a[start:i], y2a[start:i])
    trail_b.set_data(x2b[start:i], y2b[start:i])

    return line_a, line_b, trail_a, trail_b

ani = FuncAnimation(fig, update, frames=len(t)//step_anim, interval=20)

plt.show()