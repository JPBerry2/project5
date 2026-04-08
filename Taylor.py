"""
============================================================
CST-305 Benchmark Project 6
Numeric Computations with Taylor Series and Polynomials
------------------------------------------------------------
Programmers : [Your Name(s)]
Course      : CST-305 Principles of Modeling and Simulation
Semester    : Spring 2026
Packages    : numpy, matplotlib, scipy, sympy
------------------------------------------------------------
Parts:
  1a - Taylor series for y'' - 2x*y' + x^2*y = 0
       ICs: y(0)=1, y'(0)=-1  |  evaluate at x=3.5, n<=4
  1b - 2nd-order Taylor polynomial for y'' - (x-2)*y' + 2*y = 0
       ICs: y(3)=6, y'(3)=1   |  expand near x=3
  2  - Power series for (x^2+4)*y'' + y = x about x=0
       Check ordinary point, derive recurrence, solve to n=5
  3  - Computer performance ODE model
       dP/dt = r*P*(1 - P/K) - D*P
============================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.integrate import solve_ivp
import sympy as sp
import warnings
warnings.filterwarnings('ignore')

# ── Global plot style ──────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor':   '#f8f8f8',
    'axes.grid':        True,
    'grid.alpha':       0.35,
    'grid.linestyle':   '--',
    'font.family':      'DejaVu Sans',
    'font.size':        11,
    'axes.titlesize':   12,
    'axes.titleweight': 'bold',
    'axes.labelsize':   11,
    'legend.fontsize':  9,
    'legend.framealpha': 0.85,
    'lines.linewidth':  2,
})

COLORS = {
    'numerical': '#1a1a2e',   # near-black
    'T1': '#e74c3c',
    'T2': '#e67e22',
    'T3': '#2ecc71',
    'T4': '#3498db',
    'poly':  '#e74c3c',
    'error': '#c0392b',
    'equil': '#27ae60',
    's1': '#2ecc71',
    's2': '#3498db',
    's3': '#e74c3c',
    's4': '#9b59b6',
}


# ============================================================
#  PART 1(a)
#  ODE  : y'' - 2x*y' + x^2*y = 0
#  ICs  : y(0) = 1,  y'(0) = -1
#  Goal : Taylor polynomial T_4(x), evaluate at x = 3.5
# ============================================================

def part1a():
    """
    Derive Taylor coefficients via the recurrence:
        (k+2)(k+1)*c_{k+2} = 2k*c_k - c_{k-2}

    Obtained by substituting y = sum c_n*x^n into the ODE and
    matching coefficients of x^k on both sides.
    """

    print("=" * 60)
    print("PART 1(a):  y'' - 2x*y' + x^2*y = 0")
    print("           ICs: y(0)=1,  y'(0)=-1")
    print("=" * 60)

    # ── Coefficient computation ────────────────────────────
    c = [0.0] * 6
    c[0] =  1.0   # y(0)
    c[1] = -1.0   # y'(0)

    def recurrence_1a(k):
        """
        Recurrence derived from the ODE y'' = 2x*y' - x^2*y:
          coeff of x^k in y''   : (k+2)(k+1)*c_{k+2}
          coeff of x^k in 2x*y' : 2k*c_k
          coeff of x^k in x^2*y : c_{k-2}  (zero if k < 2)
        => (k+2)(k+1)*c_{k+2} = 2k*c_k - c_{k-2}
        """
        term_yp  = 2 * k * c[k]
        term_y   = c[k - 2] if k >= 2 else 0.0
        return (term_yp - term_y) / ((k + 2) * (k + 1))

    for k in range(4):
        c[k + 2] = recurrence_1a(k)

    print("\nTaylor coefficients  (y = Σ c_n * x^n):")
    for n in range(5):
        print(f"  c_{n} = {c[n]:+.8f}")

    # ── Evaluate T_4 at x = 3.5 ───────────────────────────
    x_star = 3.5
    T4_val = sum(c[n] * x_star**n for n in range(5))
    print(f"\nT_4(3.5) = {T4_val:.6f}")

    # ── Numerical ODE solution (RK45 reference) ───────────
    def ode_1a(t, yv):
        y, yp = yv
        ypp = 2*t*yp - t**2 * y
        return [yp, ypp]

    x_span  = (0.0, 4.0)
    x_dense = np.linspace(0.0, 4.0, 600)
    sol = solve_ivp(ode_1a, x_span, [c[0], c[1]],
                    t_eval=x_dense, rtol=1e-10, atol=1e-12)

    x_num = sol.t
    y_num = sol.y[0]

    # ── Taylor approximations T_1 … T_4 ──────────────────
    orders = [1, 2, 3, 4]
    color_map = [COLORS['T1'], COLORS['T2'], COLORS['T3'], COLORS['T4']]

    def taylor_1a(x_arr, n_max):
        return np.array([sum(c[i] * x**i for i in range(n_max + 1))
                         for x in x_arr])

    # ── Error on [0, 3.5] ─────────────────────────────────
    x_err  = np.linspace(0.0, 3.5, 400)
    sol_e  = solve_ivp(ode_1a, (0.0, 3.5), [c[0], c[1]],
                       t_eval=x_err, rtol=1e-10, atol=1e-12)
    y_ref  = sol_e.y[0]

    # ── Plotting ──────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        r"Part 1(a):  $y'' - 2x\,y' + x^2 y = 0$"
        "\n"
        r"ICs: $y(0)=1,\; y'(0)=-1$  |  Taylor series up to $n \leq 4$",
        fontsize=12, fontweight='bold'
    )

    # Left: approximations vs numerical
    ax1.plot(x_num, y_num, color=COLORS['numerical'], lw=2.5,
             label='Numerical (RK45)', zorder=5)
    for order, col in zip(orders, color_map):
        ax1.plot(x_num, taylor_1a(x_num, order), '--', color=col,
                 lw=1.6, label=f'$T_{order}(x)$')
    ax1.axvline(x=x_star, color='purple', ls=':', lw=1.5,
                alpha=0.8, label=f'$x = {x_star}$')
    ax1.scatter([x_star], [T4_val], color='purple', s=70,
                zorder=6, label=f'$T_4({x_star}) = {T4_val:.2f}$')
    ax1.set_xlim(0, 4)
    ax1.set_ylim(-30, 5)
    ax1.set_xlabel('$x$')
    ax1.set_ylabel('$y$')
    ax1.set_title('Taylor Polynomial Approximations vs Numerical Solution')
    ax1.legend(loc='upper right')

    # Right: convergence error (semi-log)
    for order, col in zip(orders, color_map):
        y_tay = taylor_1a(x_err, order)
        err   = np.abs(y_tay - y_ref) + 1e-16
        ax2.semilogy(x_err, err, color=col, lw=1.6,
                     label=f'$|T_{order}(x) - y(x)|$')
    ax2.set_xlim(0, 3.5)
    ax2.set_xlabel('$x$')
    ax2.set_ylabel('Absolute error  (log scale)')
    ax2.set_title('Convergence: |Taylor − Numerical|')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('part1a_taylor.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Numerical y(3.5) for reference
    idx = np.argmin(np.abs(x_num - x_star))
    print(f"Numerical y(3.5) ≈ {y_num[idx]:.6f}")
    print("\nConvergence note:")
    print("  p(x)=2x and q(x)=x^2 are entire  =>  R = ∞.")
    print("  Practical error is large at x=3.5 because only 5 terms are kept.\n")

    return c


# ============================================================
#  PART 1(b)
#  ODE  : y'' - (x-2)*y' + 2*y = 0
#  ICs  : y(3) = 6,  y'(3) = 1
#  Goal : 2nd-order Taylor polynomial T_2(x) near x = 3
# ============================================================

def part1b():
    """
    Evaluate y''(3) directly from the ODE, then build
        T_2(x) = y(3) + y'(3)(x-3) + y''(3)/2! * (x-3)^2
    """

    print("=" * 60)
    print("PART 1(b):  y'' - (x-2)*y' + 2*y = 0")
    print("           ICs: y(3)=6,  y'(3)=1")
    print("=" * 60)

    a   = 3.0
    y0  = 6.0
    yp0 = 1.0

    # y'' = (x-2)*y' - 2*y  =>  y''(3) = (3-2)*1 - 2*6
    ypp0 = (a - 2.0) * yp0 - 2.0 * y0
    print(f"\ny''(3) = (3-2)·{yp0} - 2·{y0} = {ypp0}")

    print(f"\nT_2(x) = {y0} + {yp0}·(x-3) + ({ypp0}/2)·(x-3)²")
    print(f"       = {y0} + (x-3) - {abs(ypp0)/2}·(x-3)²")

    # ── T_2 polynomial ────────────────────────────────────
    def T2(x):
        h = x - a
        return y0 + yp0*h + (ypp0 / 2.0)*h**2

    # ── Numerical solution (forward & backward from x=3) ──
    def ode_1b(t, yv):
        y, yp = yv
        return [yp, (t - 2.0)*yp - 2.0*y]

    sol_fwd = solve_ivp(ode_1b, (a, 5.0),  [y0, yp0],
                        t_eval=np.linspace(a, 5.0, 400),
                        rtol=1e-10, atol=1e-12)
    sol_bwd = solve_ivp(ode_1b, (a, 1.0),  [y0, yp0],
                        t_eval=np.linspace(a, 1.0, 400),
                        rtol=1e-10, atol=1e-12)

    x_num = np.concatenate([sol_bwd.t[::-1], sol_fwd.t[1:]])
    y_num = np.concatenate([sol_bwd.y[0][::-1], sol_fwd.y[0][1:]])

    x_poly = np.linspace(1.0, 5.0, 500)
    y_poly = T2(x_poly)

    # ── Error on [2, 4] ───────────────────────────────────
    sol_ef = solve_ivp(ode_1b, (a, 4.0), [y0, yp0],
                       t_eval=np.linspace(a, 4.0, 400),
                       rtol=1e-10, atol=1e-12)
    sol_eb = solve_ivp(ode_1b, (a, 2.0), [y0, yp0],
                       t_eval=np.linspace(a, 2.0, 400),
                       rtol=1e-10, atol=1e-12)
    x_err = np.concatenate([sol_eb.t[::-1], sol_ef.t[1:]])
    y_err = np.concatenate([sol_eb.y[0][::-1], sol_ef.y[0][1:]])

    # ── Plotting ──────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        r"Part 1(b):  $y'' - (x-2)\,y' + 2y = 0$"
        "\n"
        r"ICs: $y(3)=6,\; y'(3)=1$  |  2nd-order Taylor polynomial near $x=3$",
        fontsize=12, fontweight='bold'
    )

    # Left: T_2 vs numerical
    ax1.plot(x_num,  y_num,  color=COLORS['numerical'], lw=2.5,
             label='Numerical (RK45)')
    ax1.plot(x_poly, y_poly, '--', color=COLORS['poly'], lw=2,
             label=r'$T_2(x) = 6 + (x-3) - 5.5(x-3)^2$')
    ax1.scatter([a], [y0], color='royalblue', s=80, zorder=6,
                label=f'Expansion point  $(3,\\ {y0})$')
    ax1.set_xlim(1.0, 5.0)
    ax1.set_xlabel('$x$')
    ax1.set_ylabel('$y$')
    ax1.set_title('2nd-Order Taylor Polynomial vs Numerical Solution')
    ax1.legend()

    # Right: convergence error
    ax2.semilogy(x_err, np.abs(T2(x_err) - y_err) + 1e-16,
                 color=COLORS['error'], lw=2,
                 label=r'$|T_2(x) - y(x)|$')
    ax2.axvline(x=a, color='royalblue', ls=':', lw=1.5,
                label='$x=3$  (expansion point)')
    ax2.set_xlabel('$x$')
    ax2.set_ylabel('Absolute error  (log scale)')
    ax2.set_title(r'Convergence of $T_2(x)$')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('part1b_taylor.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("\nConvergence note:")
    print("  p(x) = -(x-2) and q(x) = 2 are polynomials  =>  R = ∞.")
    print("  Error grows as O((x-3)^3) away from the expansion point.\n")


# ============================================================
#  PART 2
#  ODE  : (x^2 + 4)*y'' + y = x
#  Goal : Check x=0 ordinary point, derive recurrence,
#         compute general solution to n=5, plot vs numerical
# ============================================================

def part2():
    """
    Standard form: y'' + Q(x)*y = R(x)
      Q(x) = 1/(x^2+4) analytic at x=0  =>  ordinary point

    Power series y = Σ c_n x^n substituted in gives:
      4(k+2)(k+1)*c_{k+2} + [k(k-1)+1]*c_k = [1 if k=1 else 0]
    =>
      c_{k+2} = ( [1 if k=1 else 0] - (k^2-k+1)*c_k ) / (4(k+2)(k+1))
    """

    print("=" * 60)
    print("PART 2:  (x^2+4)*y'' + y = x")
    print("         Ordinary-point check, recurrence, general solution")
    print("=" * 60)

    # ── Ordinary-point check ──────────────────────────────
    print("\nStandard form: y'' + [1/(x^2+4)]*y = x/(x^2+4)")
    print("  P(x) = 0             analytic everywhere ✓")
    print("  Q(x) = 1/(x^2+4)    Q(0) = 1/4,  analytic at x=0 ✓")
    print("=> x = 0 is an ORDINARY POINT\n")

    # ── Symbolic recurrence (SymPy) ───────────────────────
    c0, c1 = sp.Symbol('c0'), sp.Symbol('c1')
    c_sym  = {0: c0, 1: c1}

    def recurrence_p2(k, cd):
        ck  = cd.get(k, sp.Integer(0))
        rhs = sp.Integer(1) if k == 1 else sp.Integer(0)
        return sp.Rational(1, 4*(k+2)*(k+1)) * (rhs - (k**2 - k + 1)*ck)

    print("Recurrence:  c_{k+2} = ([1 if k=1] - (k²-k+1)·c_k) / (4(k+2)(k+1))\n")
    print("Coefficients:")
    for k in range(5):
        val = sp.simplify(recurrence_p2(k, c_sym))
        c_sym[k + 2] = val
        print(f"  c_{k+2} = {val}")

    # General solution
    x_s   = sp.Symbol('x')
    y_gen = sp.expand(sum(c_sym[i] * x_s**i for i in range(6)))
    y_gen = sp.collect(y_gen, [c0, c1])
    print(f"\nGeneral solution (to x^5):\n  y(x) = {y_gen}")

    # Two independent solutions
    y1_sym = sp.expand(sum(c_sym[i].subs(c1, 0).subs(c0, 1) * x_s**i
                           for i in range(6)))
    y2_sym = sp.expand(sum(c_sym[i].subs(c0, 0).subs(c1, 1) * x_s**i
                           for i in range(6)))
    print(f"\n  y1(x) = {y1_sym}   [c0=1, c1=0]")
    print(f"  y2(x) = {y2_sym}   [c0=0, c1=1]")

    # ── Numerical coefficients for plotting ───────────────
    def make_numeric_cv(c0v, c1v):
        cv = {0: float(c0v), 1: float(c1v)}
        for k in range(5):
            cv[k+2] = float(c_sym[k+2].subs(c0, c0v).subs(c1, c1v))
        return cv

    def eval_series(x_arr, cv):
        return np.array([sum(cv[i] * x**i for i in range(6))
                         for x in x_arr])

    # ── Numerical ODE solution ────────────────────────────
    def ode_p2(t, yv):
        y, yp = yv
        return [yp, (t - y) / (t**2 + 4)]

    x_plot = np.linspace(-3.0, 3.0, 500)

    # c0=1, c1=0
    cv_10 = make_numeric_cv(1, 0)
    y_s10 = eval_series(x_plot, cv_10)
    sol10 = solve_ivp(ode_p2, (-3.0, 3.0), [cv_10[0], cv_10[1]],
                      t_eval=x_plot, rtol=1e-10, atol=1e-12)

    # c0=0, c1=1
    cv_01 = make_numeric_cv(0, 1)
    y_s01 = eval_series(x_plot, cv_01)
    sol01 = solve_ivp(ode_p2, (-3.0, 3.0), [cv_01[0], cv_01[1]],
                      t_eval=x_plot, rtol=1e-10, atol=1e-12)

    # ── Plotting ──────────────────────────────────────────
    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35)
    fig.suptitle(
        r"Part 2:  $(x^2+4)\,y'' + y = x$  —  Power Series Solution about $x=0$",
        fontsize=13, fontweight='bold'
    )

    # ── Plot A: y1 series vs numerical ───────────────────
    axA = fig.add_subplot(gs[0, 0])
    axA.plot(x_plot, sol10.y[0], color=COLORS['numerical'], lw=2.5,
             label='Numerical $y_1$ (RK45)')
    axA.plot(x_plot, y_s10, '--', color=COLORS['T4'], lw=2,
             label='Power series $y_1$ ($n\\leq5$)')
    axA.axvspan(-2, 2, alpha=0.08, color='green',
                label='Convergence region $|x|<2$')
    axA.axvline(-2, color='green', ls=':', lw=1)
    axA.axvline( 2, color='green', ls=':', lw=1)
    axA.set_xlim(-3, 3);  axA.set_ylim(-3, 3)
    axA.set_xlabel('$x$');  axA.set_ylabel('$y$')
    axA.set_title(r'Independent solution $y_1$  ($c_0=1,\;c_1=0$)')
    axA.legend()

    # ── Plot B: y2 series vs numerical ───────────────────
    axB = fig.add_subplot(gs[0, 1])
    axB.plot(x_plot, sol01.y[0], color=COLORS['numerical'], lw=2.5,
             label='Numerical $y_2$ (RK45)')
    axB.plot(x_plot, y_s01, '--', color=COLORS['T3'], lw=2,
             label='Power series $y_2$ ($n\\leq5$)')
    axB.axvspan(-2, 2, alpha=0.08, color='green',
                label='Convergence region $|x|<2$')
    axB.axvline(-2, color='green', ls=':', lw=1)
    axB.axvline( 2, color='green', ls=':', lw=1)
    axB.set_xlim(-3, 3);  axB.set_ylim(-3, 3)
    axB.set_xlabel('$x$');  axB.set_ylabel('$y$')
    axB.set_title(r'Independent solution $y_2$  ($c_0=0,\;c_1=1$)')
    axB.legend()

    # ── Plot C: error for y1 ──────────────────────────────
    axC = fig.add_subplot(gs[1, 0])
    err1 = np.abs(y_s10 - sol10.y[0]) + 1e-16
    axC.semilogy(x_plot, err1, color=COLORS['error'], lw=2,
                 label=r'$|$series $-$ numerical$|$')
    axC.axvline(-2, color='green', ls=':', lw=1.5, label='$x = \\pm2$  (R boundary)')
    axC.axvline( 2, color='green', ls=':', lw=1.5)
    axC.set_xlim(-3, 3)
    axC.set_xlabel('$x$');  axC.set_ylabel('Absolute error  (log scale)')
    axC.set_title(r'Convergence error — $y_1$')
    axC.legend()

    # ── Plot D: error for y2 ──────────────────────────────
    axD = fig.add_subplot(gs[1, 1])
    err2 = np.abs(y_s01 - sol01.y[0]) + 1e-16
    axD.semilogy(x_plot, err2, color=COLORS['T3'], lw=2,
                 label=r'$|$series $-$ numerical$|$')
    axD.axvline(-2, color='green', ls=':', lw=1.5, label='$x = \\pm2$  (R boundary)')
    axD.axvline( 2, color='green', ls=':', lw=1.5)
    axD.set_xlim(-3, 3)
    axD.set_xlabel('$x$');  axD.set_ylabel('Absolute error  (log scale)')
    axD.set_title(r'Convergence error — $y_2$')
    axD.legend()

    plt.savefig('part2_power_series.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("\nConvergence note:")
    print("  Singularities of Q(x)=1/(x^2+4) are at x=±2i  =>  R = 2.")
    print("  Series converges for |x| < 2; diverges for |x| ≥ 2.\n")


# ============================================================
#  PART 3
#  Model : dP/dt = r*P*(1 - P/K) - D*P
#          P(t)  = normalised system performance  (0 – 1)
#          r     = intrinsic throughput growth rate
#          K     = hardware capacity ceiling
#          D     = degradation coefficient (thermal, contention)
#  Equilibrium: P* = K*(1 - D/r)
# ============================================================

def part3():
    """
    Logistic ODE with decay models how system throughput ramps
    up under increasing workload and then saturates due to
    thermal throttling and memory/I-O contention.
    """

    print("=" * 60)
    print("PART 3:  Computer Performance Model")
    print("         dP/dt = r·P·(1 - P/K) - D·P")
    print("=" * 60)

    # ── Nominal parameters ────────────────────────────────
    r  = 0.8    # throughput growth rate
    K  = 1.0    # max normalised capacity  (100 %)
    D  = 0.15   # degradation rate
    P0 = 0.05   # initial performance (5 % load)

    equil = K * (1.0 - D / r)
    print(f"\nParameters:  r={r},  K={K},  D={D},  P(0)={P0}")
    print(f"Equilibrium  P* = K(1 - D/r) = {equil:.4f}  ({equil*100:.2f} %)")

    # ── ODE and numerical solution ─────────────────────────
    def perf_ode(t, Pv, rr=r, KK=K, DD=D):
        P = Pv[0]
        return [rr * P * (1.0 - P / KK) - DD * P]

    t_span = (0.0, 30.0)
    t_eval = np.linspace(0.0, 30.0, 600)
    sol    = solve_ivp(perf_ode, t_span, [P0], t_eval=t_eval,
                       rtol=1e-10, atol=1e-12)
    t_arr  = sol.t
    P_arr  = sol.y[0]

    # ── Taylor expansion of P(t) about t=0 (order 3) ─────
    # Using the ODE to differentiate:
    #   P'   = r*P*(1-P/K) - D*P
    #   P''  = (r*(1-2P/K) - D) * P'
    #   P''' = (-2r/K)*(P')^2 + (r*(1-2P/K) - D)*P''
    P_0   = P0
    Pp_0  = r*P_0*(1.0 - P_0/K) - D*P_0
    Ppp_0 = (r*(1.0 - 2*P_0/K) - D) * Pp_0
    f0    = r*(1.0 - 2*P_0/K) - D
    Pppp_0 = (-2*r/K) * Pp_0**2 + f0 * Ppp_0

    def T3(t):
        return (P_0
                + Pp_0 * t
                + (Ppp_0 / 2.0) * t**2
                + (Pppp_0 / 6.0) * t**3)

    print(f"\nTaylor T_3(t) about t=0:")
    print(f"  P (0) = {P_0:.6f}")
    print(f"  P'(0) = {Pp_0:.6f}")
    print(f"  P''(0)= {Ppp_0:.6f}")
    print(f"  P'''  = {Pppp_0:.6f}")
    t_coeff = [P_0, Pp_0, Ppp_0/2, Pppp_0/6]
    signs  = ['+' if v >= 0 else '-' for v in t_coeff]
    print(f"\n  T_3(t) = {t_coeff[0]:.4f} {signs[1]} {abs(t_coeff[1]):.4f}t"
          f" {signs[2]} {abs(t_coeff[2]):.4f}t² {signs[3]} {abs(t_coeff[3]):.4f}t³")

    idx5 = np.argmin(np.abs(t_arr - 5.0))
    print(f"\nAt t=5:  Numerical P(5) = {P_arr[idx5]*100:.2f} %"
          f"   |   T_3(5) = {T3(5.0)*100:.2f} %")

    # ── Scenarios ─────────────────────────────────────────
    scenarios = [
        ('Low degradation  (D=0.05)',   r, K, 0.05,  COLORS['s1']),
        ('Nominal          (D=0.15)',   r, K, 0.15,  COLORS['s2']),
        ('High degradation (D=0.35)',   r, K, 0.35,  COLORS['s3']),
        ('Under-powered    (r=0.40)',   0.4, K, D,   COLORS['s4']),
    ]

    # ── Plotting ──────────────────────────────────────────
    fig = plt.figure(figsize=(16, 11))
    gs  = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.33)
    fig.suptitle(
        r"Part 3:  Computer Performance Model"
        "\n"
        r"$\dfrac{dP}{dt} = r\,P\!\left(1 - \dfrac{P}{K}\right) - D\,P$"
        f"        Parameters:  r={r},  K={K},  D={D},  P(0)={P0}",
        fontsize=12, fontweight='bold'
    )

    # ── Panel A: Numerical vs Taylor ──────────────────────
    axA = fig.add_subplot(gs[0, 0])
    axA.plot(t_arr,  P_arr * 100,  color=COLORS['numerical'], lw=2.5,
             label='Numerical ODE (RK45)')
    t_early = np.linspace(0, 10, 300)
    axA.plot(t_early, T3(t_early) * 100, '--', color=COLORS['poly'], lw=2,
             label=r'Taylor $T_3(t)$')
    axA.axhline(equil * 100, color=COLORS['equil'], ls=':', lw=1.8,
                label=f'Equilibrium $P^*$ = {equil*100:.1f} %')
    axA.set_xlim(0, 30);  axA.set_ylim(0, 105)
    axA.set_xlabel('Time  (arbitrary units)')
    axA.set_ylabel('Performance  (%)')
    axA.set_title('Performance Trajectory  (nominal parameters)')
    axA.legend()

    # ── Panel B: Scenario comparison ──────────────────────
    axB = fig.add_subplot(gs[0, 1])
    for label, rr, KK, DD, col in scenarios:
        s = solve_ivp(
            lambda t, Pv: [rr*Pv[0]*(1-Pv[0]/KK) - DD*Pv[0]],
            (0, 30), [P0], t_eval=t_eval, rtol=1e-10, atol=1e-12
        )
        p_eq = KK * (1 - DD / rr) * 100
        axB.plot(s.t, s.y[0] * 100, color=col, lw=2,
                 label=f'{label}  (P*={p_eq:.0f} %)')
    axB.set_xlim(0, 30);  axB.set_ylim(0, 105)
    axB.set_xlabel('Time')
    axB.set_ylabel('Performance  (%)')
    axB.set_title('Scenario Analysis  (varying r and D)')
    axB.legend(fontsize=8.5)

    # ── Panel C: Phase portrait ───────────────────────────
    axC = fig.add_subplot(gs[1, 0])
    P_vals  = np.linspace(0.0, 1.15, 400)
    dP_vals = r * P_vals * (1 - P_vals / K) - D * P_vals
    axC.plot(P_vals * 100, dP_vals * 100,
             color=COLORS['T4'], lw=2.5)
    axC.fill_between(P_vals * 100, 0, dP_vals * 100,
                     where=(dP_vals > 0), alpha=0.12,
                     color=COLORS['equil'], label='dP/dt > 0  (growing)')
    axC.fill_between(P_vals * 100, 0, dP_vals * 100,
                     where=(dP_vals < 0), alpha=0.12,
                     color=COLORS['error'], label='dP/dt < 0  (decaying)')
    axC.axhline(0, color='black', lw=0.8)
    axC.axvline(equil * 100, color=COLORS['equil'], ls='--', lw=1.8,
                label=f'$P^*$ = {equil*100:.1f} %')
    axC.scatter([equil * 100], [0], color=COLORS['equil'], s=70, zorder=5)
    axC.set_xlabel('Performance  P (%)')
    axC.set_ylabel('Rate of change  dP/dt')
    axC.set_title('Phase Portrait')
    axC.legend(fontsize=8.5)

    # ── Panel D: Taylor error ─────────────────────────────
    axD = fig.add_subplot(gs[1, 1])
    t_conv  = np.linspace(0, 20, 400)
    sol_c   = solve_ivp(perf_ode, (0, 20), [P0], t_eval=t_conv,
                        rtol=1e-10, atol=1e-12)
    err_p3  = np.abs(T3(t_conv) - sol_c.y[0]) + 1e-16
    axD.semilogy(t_conv, err_p3, color=COLORS['error'], lw=2,
                 label=r'$|T_3(t) - P(t)|$')
    axD.set_xlim(0, 20)
    axD.set_xlabel('$t$')
    axD.set_ylabel('Absolute error  (log scale)')
    axD.set_title(r'Taylor $T_3(t)$ Approximation Error')
    axD.legend()

    plt.savefig('part3_performance.png', dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\nEquilibrium analysis:")
    print(f"  r/D = {r/D:.2f}  >  2  =>  stable equilibrium above 50 %")
    print(f"  P*  = {equil*100:.2f} %\n")


# ============================================================
#  MAIN
# ============================================================

if __name__ == '__main__':
    print()
    print("=" * 60)
    print("  CST-305 Project 6 — Taylor Series & Polynomials")
    print("=" * 60)
    print()

    part1a()
    part1b()
    part2()
    part3()

    print("=" * 60)
    print("  Done.  Plots saved:")
    print("    part1a_taylor.png")
    print("    part1b_taylor.png")
    print("    part2_power_series.png")
    print("    part3_performance.png")
    print("=" * 60)