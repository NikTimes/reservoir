import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def lorenz(t, u, sigma=10, rho=28, beta=8/3):
    x, y, z = u
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return [dx, dy, dz]


def generate_attractor(N_trajectories, timesteps, steps=1000):

    T = timesteps
    t_eval = np.linspace(0, T, steps)
    trajectories = []
    initial_conditions = []

    for _ in range(N_trajectories):
        u0 = np.random.uniform(0, 1, size=3) 
        sol = solve_ivp(lorenz, (0, T), u0, t_eval=t_eval, method='RK45')
        trajectories.append(sol.y.T)
        initial_conditions.append(u0)

    initial_conditions = np.array(initial_conditions)
    trajectories       = np.array(trajectories)
    initial_conditions = initial_conditions[:, None, :]   

    return np.concatenate([initial_conditions, trajectories], axis=1)

