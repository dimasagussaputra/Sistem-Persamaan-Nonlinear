import math, time
import numpy as np

# --- Fungsi sistem (f1,f2) ---
def f(x, y):
    return np.array([x*x + x*y - 10.0, y + 3.0*x*y*y - 57.0], dtype=float)

# --- Fungsi iterasi g1/g2 ---
def g1B(x, y):  # sesuai NIMx=2
    return (-y - math.sqrt(y*y + 40.0)) / 2.0

def g2A(x, y):
    disc = 1.0 + 684.0 * x
    if disc < 0 or abs(x) < 1e-14:
        return y
    return (-1.0 + math.sqrt(disc)) / (6.0 * x)

# --- Jacobi ---
def fixed_point_jacobi(g1, g2, x0, y0, tol=1e-6, maxit=200):
    x, y = x0, y0
    history = [(x, y)]
    t0 = time.time()
    for k in range(1, maxit+1):
        x_new = g1(x, y)
        y_new = g2(x, y)
        history.append((x_new, y_new))
        if max(abs(x_new - x), abs(y_new - y)) < tol:
            return True, k, (x_new, y_new), history, time.time() - t0
        x, y = x_new, y_new
    return False, None, (x, y), history, time.time() - t0

# --- Seidel ---
def fixed_point_seidel(g1, g2, x0, y0, tol=1e-6, maxit=200):
    x, y = x0, y0
    history = [(x, y)]
    t0 = time.time()
    for k in range(1, maxit+1):
        x_new = g1(x, y)
        y_new = g2(x_new, y)
        history.append((x_new, y_new))
        if max(abs(x_new - x), abs(y_new - y)) < tol:
            return True, k, (x_new, y_new), history, time.time() - t0
        x, y = x_new, y_new
    return False, None, (x, y), history, time.time() - t0

# --- Newton-Raphson ---
def newton_system(x0, y0, tol=1e-6, maxit=50):
    x, y = x0, y0
    history = [(x, y)]
    t0 = time.time()
    for k in range(1, maxit+1):
        F = f(x, y)
        J = np.array([[2*x + y, x], [3*y*y, 1 + 6*x*y]], dtype=float)
        delta = np.linalg.solve(J, F)
        x_new, y_new = np.array([x, y]) - delta
        history.append((x_new, y_new))
        if max(abs(x_new - x), abs(y_new - y)) < tol:
            return True, k, (x_new, y_new), history, time.time() - t0
        x, y = x_new, y_new
    return False, None, (x, y), history, time.time() - t0

# --- Broyden (Secant) ---
def broyden_method(x0, y0, tol=1e-6, maxit=200):
    x = np.array([x0, y0], dtype=float)
    B = np.eye(2)
    Fx = f(*x)
    history = [(x[0], x[1])]
    t0 = time.time()
    for k in range(1, maxit+1):
        s = np.linalg.solve(B, -Fx)
        x_new = x + s
        Fx_new = f(*x_new)
        ydiff = Fx_new - Fx
        denom = float(s.dot(s))
        if abs(denom) < 1e-15:
            return False, None, (x_new[0], x_new[1]), history, time.time() - t0
        B = B + np.outer((ydiff - B.dot(s)), s) / denom
        history.append((x_new[0], x_new[1]))
        if max(abs(x_new[0] - x[0]), abs(x_new[1] - x[1])) < tol:
            return True, k, (x_new[0], x_new[1]), history, time.time() - t0
        x, Fx = x_new, Fx_new
    return False, None, (x[0], x[1]), history, time.time() - t0

if __name__ == "__main__":
    x0, y0 = 1.5, 3.5
    tol = 1e-6

    ok_j, it_j, sol_j, hist_j, t_j = fixed_point_jacobi(g1B, g2A, x0, y0, tol)
    ok_s, it_s, sol_s, hist_s, t_s = fixed_point_seidel(g1B, g2A, x0, y0, tol)
    ok_n, it_n, sol_n, hist_n, t_n = newton_system(x0, y0, tol)
    ok_b, it_b, sol_b, hist_b, t_b = broyden_method(x0, y0, tol)

print("Jacobi:", (float(sol_j[0]), float(sol_j[1])), "iterasi:", it_j)
print("Seidel:", (float(sol_s[0]), float(sol_s[1])), "iterasi:", it_s)
print("Newton:", (float(sol_n[0]), float(sol_n[1])), "iterasi:", it_n) 
print("Broyden:", (float(sol_b[0]), float(sol_b[1])), "iterasi:", it_b)