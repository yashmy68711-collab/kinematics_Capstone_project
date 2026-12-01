"""
Lab 5: State-Space Modeling and LQR Control Design
Robotic single-joint position control

Dependencies:
    pip install numpy scipy matplotlib

Run:
    python lqr_capstone.py

The model is illustrative. Replace J, b, and k with identified/measured
values if your instructor requires a specific physical robotic joint.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_continuous_are, eigvals
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------
# 1. Plant model
# J * theta_ddot + b * theta_dot + k * theta = torque
# States: x1 = theta, x2 = theta_dot
# ---------------------------------------------------------------------
J = 0.01       # equivalent rotational inertia (kg.m^2)
b = 0.1        # viscous damping (N.m.s/rad)
k = 1.0        # linearized restoring stiffness (N.m/rad)

A = np.array([
    [0.0, 1.0],
    [-k / J, -b / J]
])

B = np.array([
    [0.0],
    [1.0 / J]
])

C = np.array([[1.0, 0.0]])
D = np.array([[0.0]])

# Desired joint angle
reference = 0.2  # radians
x_reference = np.array([reference, 0.0])

# Feedforward torque balances the restoring stiffness at the target angle
u_reference = k * reference


# ---------------------------------------------------------------------
# 2. Controllability test
# ---------------------------------------------------------------------
controllability_matrix = np.hstack((B, A @ B))
controllability_rank = np.linalg.matrix_rank(controllability_matrix)

print("\n========== SYSTEM MODEL ==========")
print("A matrix:\n", A)
print("B matrix:\n", B)
print("C matrix:\n", C)
print("D matrix:\n", D)

print("\n========== CONTROLLABILITY ==========")
print("Controllability matrix:\n", controllability_matrix)
print("Rank:", controllability_rank)

if controllability_rank == A.shape[0]:
    print("Result: The system is completely controllable.")
else:
    print("Result: The system is NOT completely controllable.")


# ---------------------------------------------------------------------
# 3. LQR controller design
# Minimize integral(x.T Q x + u.T R u) dt
# ---------------------------------------------------------------------
Q = np.diag([100.0, 10.0])
R = np.array([[1.0]])

P = solve_continuous_are(A, B, Q, R)
K_lqr = np.linalg.solve(R, B.T @ P)

A_closed_loop = A - B @ K_lqr
closed_loop_eigenvalues = eigvals(A_closed_loop)

print("\n========== LQR DESIGN ==========")
print("Q matrix:\n", Q)
print("R matrix:\n", R)
print("Riccati solution P:\n", P)
print("LQR gain K:\n", K_lqr)
print("Closed-loop eigenvalues:", closed_loop_eigenvalues)

if np.all(np.real(closed_loop_eigenvalues) < 0):
    print("Result: Closed-loop system is asymptotically stable.")
else:
    print("Result: Closed-loop system is NOT asymptotically stable.")


# ---------------------------------------------------------------------
# 4. Simulation settings
# ---------------------------------------------------------------------
simulation_time = np.linspace(0.0, 3.0, 1201)


# ---------------------------------------------------------------------
# 5. LQR simulation
# u = u_reference - K(x - x_reference)
# ---------------------------------------------------------------------
def lqr_dynamics(time, state):
    torque = u_reference - float(
        (K_lqr @ (state - x_reference)).item()
    )
    return A @ state + B[:, 0] * torque


lqr_solution = solve_ivp(
    lqr_dynamics,
    [simulation_time[0], simulation_time[-1]],
    [0.0, 0.0],
    t_eval=simulation_time,
    rtol=1e-9,
    atol=1e-11
)

if not lqr_solution.success:
    raise RuntimeError("LQR simulation failed: " + lqr_solution.message)

theta_lqr = lqr_solution.y[0]
omega_lqr = lqr_solution.y[1]

torque_lqr = np.array([
    u_reference - float(
        (K_lqr @ (lqr_solution.y[:, i] - x_reference)).item()
    )
    for i in range(len(simulation_time))
])


# ---------------------------------------------------------------------
# 6. PID baseline simulation
# u = Kp*error + Ki*integral(error) - Kd*angular_velocity
# ---------------------------------------------------------------------
Kp = 20.0
Ki = 5.0
Kd = 2.0


def pid_dynamics(time, state):
    theta, omega, integral_error = state
    error = reference - theta

    torque = Kp * error + Ki * integral_error - Kd * omega
    acceleration = (-k * theta - b * omega + torque) / J

    return [omega, acceleration, error]


pid_solution = solve_ivp(
    pid_dynamics,
    [simulation_time[0], simulation_time[-1]],
    [0.0, 0.0, 0.0],
    t_eval=simulation_time,
    rtol=1e-9,
    atol=1e-11
)

if not pid_solution.success:
    raise RuntimeError("PID simulation failed: " + pid_solution.message)

theta_pid = pid_solution.y[0]
omega_pid = pid_solution.y[1]
integral_error_pid = pid_solution.y[2]

torque_pid = (
    Kp * (reference - theta_pid)
    + Ki * integral_error_pid
    - Kd * omega_pid
)


# ---------------------------------------------------------------------
# 7. Performance metrics
# ---------------------------------------------------------------------
def calculate_metrics(theta, torque):
    error = reference - theta

    overshoot = max(
        0.0,
        (np.max(theta) - reference) / abs(reference) * 100.0
    )

    tolerance = 0.02 * abs(reference)
    outside_tolerance = np.where(np.abs(error) > tolerance)[0]

    if len(outside_tolerance) == 0:
        settling_time = 0.0
    elif outside_tolerance[-1] + 1 < len(simulation_time):
        settling_time = simulation_time[outside_tolerance[-1] + 1]
    else:
        settling_time = simulation_time[-1]

    integral_absolute_error = np.trapezoid(
        np.abs(error), simulation_time
    )

    integrated_squared_torque = np.trapezoid(
        torque ** 2, simulation_time
    )

    peak_torque = np.max(np.abs(torque))

    return {
        "Overshoot (%)": overshoot,
        "2% settling time (s)": settling_time,
        "Integral absolute error (rad.s)": integral_absolute_error,
        "Integrated squared torque (N^2.m^2.s)": integrated_squared_torque,
        "Peak absolute torque (N.m)": peak_torque
    }


lqr_metrics = calculate_metrics(theta_lqr, torque_lqr)
pid_metrics = calculate_metrics(theta_pid, torque_pid)

print("\n========== PERFORMANCE COMPARISON ==========")
print(f"{'Metric':45s} {'LQR':>14s} {'PID':>14s}")
for metric_name in lqr_metrics:
    print(
        f"{metric_name:45s} "
        f"{lqr_metrics[metric_name]:14.5f} "
        f"{pid_metrics[metric_name]:14.5f}"
    )


# ---------------------------------------------------------------------
# 8. Plot joint-angle response
# ---------------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(
    simulation_time,
    np.full_like(simulation_time, reference),
    "--",
    label="Reference (0.2 rad)"
)
plt.plot(simulation_time, theta_lqr, label="LQR")
plt.plot(simulation_time, theta_pid, label="PID baseline")
plt.xlabel("Time (s)")
plt.ylabel("Joint angle (rad)")
plt.title("Closed-loop Joint Position Response")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("lqr_pid_response.png", dpi=180)


# ---------------------------------------------------------------------
# 9. Plot control effort
# ---------------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(simulation_time, torque_lqr, label="LQR")
plt.plot(simulation_time, torque_pid, label="PID baseline")
plt.xlabel("Time (s)")
plt.ylabel("Control torque (N.m)")
plt.title("Control Effort Comparison")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("lqr_pid_control_effort.png", dpi=180)


# ---------------------------------------------------------------------
# 10. Plot closed-loop eigenvalues
# ---------------------------------------------------------------------
plt.figure(figsize=(6, 5))
plt.scatter(
    np.real(closed_loop_eigenvalues),
    np.imag(closed_loop_eigenvalues),
    marker="x",
    s=100,
    label="LQR closed-loop poles"
)
plt.axhline(0.0, color="black", linewidth=0.8)
plt.axvline(0.0, color="black", linewidth=0.8)
plt.xlabel("Real part")
plt.ylabel("Imaginary part")
plt.title("LQR Closed-loop Eigenvalues")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("lqr_eigenvalues.png", dpi=180)

print("\nPlots saved:")
print("1. lqr_pid_response.png")
print("2. lqr_pid_control_effort.png")
print("3. lqr_eigenvalues.png")

plt.show()
