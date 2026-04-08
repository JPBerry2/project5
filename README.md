9. README: Installation and Execution Guide
Prerequisites
•	Python 3.6 or higher
•	pip package manager
•	Git (optional, for cloning from GitHub)

Installation
Step 1: Clone the Repository
git clone https://github.com/[your-repo]/cst305-project6.git
cd cst305-project6

Step 2: Install Dependencies
pip install numpy scipy sympy matplotlib

Running the Program
Run All Parts
python cst305_project6.py

The program will:
1.	Print all Taylor coefficients, recurrence formulas, and numeric results to the console
2.	Generate four plot files in the working directory:

Output File	Contents
part1a_taylor.png	Taylor approximations T_1 through T_4 vs numerical solution + convergence error plot
part1b_taylor.png	T_2 polynomial vs numerical solution + error analysis
part2_power_series.png	5-term power series vs numerical ODE + convergence error
part3_performance.png	4-panel: performance trajectory, scenario analysis, phase portrait, Taylor error

Expected Output
CST-305 Project 6: Taylor Series & Numeric Computation
PART 1(a): y'' - 2x*y' + x^2*y = 0
  c_0 = 1.0, c_1 = -1.0, c_2 = 0.0, c_3 = -0.3333, c_4 = -0.0833
  T_4(3.5) = -29.2969
PART 1(b): T_2(x) = 6 + (x-3) - 5.5*(x-3)^2
PART 2: x=0 is ORDINARY. R = 2. Recurrence computed to n=5.
PART 3: P* = 81.25%. P(5) ~ 50.93%. Plots saved.



