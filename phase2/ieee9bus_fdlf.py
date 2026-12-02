"""
IEEE / WSCC 9-bus, 3-machine system - Fast Decoupled Load Flow (FDLF) in PyPSA.

Uses the same WSCC 9-bus parameters as ieee9bus.py (100 MVA base, 230 kV HV):
  * Bus base voltages : Bus1 16.5 kV, Bus2 18 kV, Bus3 13.8 kV, Bus4-9 230 kV
  * Gen1 @ Bus1 : Swing, V = 1.040 pu
    Gen2 @ Bus2 : PV,    V = 1.025 pu, P = 163 MW
    Gen3 @ Bus3 : PV,    V = 1.025 pu, P =  85 MW
  * Load A 125 MW + j50 MVAr @ Bus5
    Load B  90 MW + j30 MVAr @ Bus6
    Load C 100 MW + j35 MVAr @ Bus8
  * Transformers TF 4-1, TF 7-2, TF 9-3 (phase shift = -30 deg)
  * Lines: L4-5, L4-6, L5-7, L6-9, L7-8, L8-9

Method: Stott-Alsac XB Fast Decoupled Load Flow (sequential 1P-1Q updates)
  * B'  : built from 1/X only (R = 0, shunts and phase shifts omitted)
  * B'' : built from -Im(Y) with R, line charging, taps, shunts (phase shifts omitted)
  * Both B' and B'' are factorized once via sparse LU and reused every iteration.
"""
import logging
import time
import warnings
import numpy as np
import pandas as pd
import pypsa
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

logging.getLogger("pypsa").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.float_format", "{:.4f}".format)
pd.set_option("display.width", 140)

# ------------------------------------------------------------------ settings
LOAD_MODEL = "constant_z"   # "constant_z" (matches ieee9bus.py) or "constant_p"
PHASE_SHIFT_DEG = -30.0     # transformer shift: 230 kV side leads gen side by 30 deg
S_BASE = 100.0              # MVA
V_HV = 230.0                # kV
Z_BASE = V_HV**2 / S_BASE   # ohm
TOL = 1e-6                  # mismatch tolerance (pu)
MAX_ITER = 100

# ------------------------------------------------------------------ data
BUS_KV = {1: 16.5, 2: 18.0, 3: 13.8}                     # others 230 kV
V_SET  = {1: 1.040, 2: 1.025, 3: 1.025}                  # gen buses (pu)
LOADS  = [("Load A", 5, 125.0, 50.0),
          ("Load B", 6,  90.0, 30.0),
          ("Load C", 8, 100.0, 35.0)]                    # name, bus, MW, MVAr
GENS   = [("G1", 1, "Slack", 0.0),                       # P of slack is computed
          ("G2", 2, "PV", 163.0),
          ("G3", 3, "PV",  85.0)]
# name, from (gen bus), to (230 kV bus), X pu on 100 MVA, MVA rating
TRAFOS = [("TF 4-1", 1, 4, 0.0576, 247.5),
          ("TF 7-2", 2, 7, 0.0625, 192.0),
          ("TF 9-3", 3, 9, 0.0586, 128.0)]
# name, bus0, bus1, R pu, X pu, B pu (total charging), length km
LINES  = [("L4-5", 4, 5, 0.0100, 0.0850, 0.176,  50),
          ("L4-6", 4, 6, 0.0170, 0.0920, 0.158,  50),
          ("L5-7", 5, 7, 0.0320, 0.1610, 0.306, 100),
          ("L6-9", 6, 9, 0.0390, 0.1700, 0.358, 100),
          ("L7-8", 7, 8, 0.0085, 0.0720, 0.149,  50),
          ("L8-9", 8, 9, 0.0119, 0.1008, 0.209, 100)]


def build_network():
    n = pypsa.Network()

    for i in range(1, 10):
        n.add("Bus", f"Bus {i}", v_nom=BUS_KV.get(i, V_HV),
              v_mag_pu_set=V_SET.get(i, 1.0))

    for name, bus, p, q in LOADS:
        if LOAD_MODEL == "constant_p":
            n.add("Load", name, bus=f"Bus {bus}", p_set=p, q_set=q)
        else:  # constant impedance, rated P, Q at 1.0 pu
            n.add("ShuntImpedance", name, bus=f"Bus {bus}",
                  g=p / V_HV**2, b=-q / V_HV**2)

    for name, bus, ctrl, p in GENS:
        n.add("Generator", name, bus=f"Bus {bus}", control=ctrl, p_set=p)

    for name, b0, b1, x, s in TRAFOS:
        n.add("Transformer", name, bus0=f"Bus {b0}", bus1=f"Bus {b1}",
              x=x * s / S_BASE, r=0.0, s_nom=s, phase_shift=PHASE_SHIFT_DEG)

    for name, b0, b1, r, x, b, km in LINES:
        n.add("Line", name, bus0=f"Bus {b0}", bus1=f"Bus {b1}",
              r=r * Z_BASE, x=x * Z_BASE, b=b / Z_BASE, length=km)

    return n


def build_matrices(n):
    """Build Y_bus (pu), B' (pu), and B'' (pu) on S_BASE from the PyPSA network."""
    buses = list(n.buses.index)
    idx = {b: i for i, b in enumerate(buses)}
    nb = len(buses)

    Y = np.zeros((nb, nb), dtype=complex)
    Bp = np.zeros((nb, nb), dtype=float)
    Bpp = np.zeros((nb, nb), dtype=float)

    # Transmission lines
    for _, row in n.lines.iterrows():
        i, j = idx[row.bus0], idx[row.bus1]
        v_nom = n.buses.loc[row.bus0, "v_nom"]
        z_base = v_nom**2 / S_BASE

        r_pu = row.r / z_base
        x_pu = row.x / z_base
        b_pu = row.b * z_base

        y_s = 1.0 / complex(r_pu, x_pu)
        y_sh = 1j * b_pu / 2.0

        Y[i, i] += y_s + y_sh
        Y[j, j] += y_s + y_sh
        Y[i, j] -= y_s
        Y[j, i] -= y_s

        # B': series reactance only (R = 0, shunt omitted)
        b_p = 1.0 / x_pu
        Bp[i, i] += b_p
        Bp[j, j] += b_p
        Bp[i, j] -= b_p
        Bp[j, i] -= b_p

        # B'': -Im(Y) with R and line charging retained
        b_pp = -y_s.imag
        Bpp[i, i] += b_pp - b_pu / 2.0
        Bpp[j, j] += b_pp - b_pu / 2.0
        Bpp[i, j] -= b_pp
        Bpp[j, i] -= b_pp

    # Transformers (tap_side = 0, PyPSA convention)
    for _, row in n.transformers.iterrows():
        i, j = idx[row.bus0], idx[row.bus1]
        r_pu = row.r * S_BASE / row.s_nom
        x_pu = row.x * S_BASE / row.s_nom
        tau = row.tap_ratio if row.tap_ratio != 0 else 1.0
        phi = np.radians(row.phase_shift)

        y_t = 1.0 / complex(r_pu, x_pu)
        a = tau * np.exp(1j * phi)

        Y[i, i] += y_t / (tau**2)
        Y[j, j] += y_t
        Y[i, j] -= y_t / np.conj(a)
        Y[j, i] -= y_t / a

        # B': neglect R, off-nominal tap, and phase shift
        b_p = 1.0 / x_pu
        Bp[i, i] += b_p
        Bp[j, j] += b_p
        Bp[i, j] -= b_p
        Bp[j, i] -= b_p

        # B'': retain R and tap ratio, neglect phase shift
        b_pp = -y_t.imag
        Bpp[i, i] += b_pp / (tau**2)
        Bpp[j, j] += b_pp
        Bpp[i, j] -= b_pp / tau
        Bpp[j, i] -= b_pp / tau

    # Shunt impedances (constant-Z loads)
    for _, row in n.shunt_impedances.iterrows():
        i = idx[row.bus]
        v_nom = n.buses.loc[row.bus, "v_nom"]
        z_base = v_nom**2 / S_BASE
        g_pu = row.g * z_base
        b_pu = row.b * z_base

        Y[i, i] += complex(g_pu, b_pu)
        Bpp[i, i] -= b_pu

    return Y, Bp, Bpp, idx


def run_fdlf(n, tol=TOL, max_iter=MAX_ITER):
    """Run Stott-Alsac XB Fast Decoupled Load Flow on the PyPSA network."""
    t0 = time.perf_counter()
    Y, Bp, Bpp, idx = build_matrices(n)
    nb = len(n.buses)

    # Identify Slack, PV, and PQ bus indices
    slack_idx = [idx[row.bus] for _, row in n.generators.iterrows() if row.control == "Slack"]
    pv_idx = [idx[row.bus] for _, row in n.generators.iterrows() if row.control == "PV"]
    non_slack = sorted(set(range(nb)) - set(slack_idx))
    pq_idx = sorted(set(range(nb)) - set(slack_idx) - set(pv_idx))

    # Specified net bus injections (pu)
    P_spec = np.zeros(nb)
    Q_spec = np.zeros(nb)
    for _, row in n.generators.iterrows():
        if row.control != "Slack":
            P_spec[idx[row.bus]] += row.p_set / S_BASE
    for _, row in n.loads.iterrows():
        P_spec[idx[row.bus]] -= row.p_set / S_BASE
        Q_spec[idx[row.bus]] -= row.q_set / S_BASE

    # Flat start (with PV & Slack voltage magnitudes fixed to setpoints)
    V = np.ones(nb)
    for b_name, i in idx.items():
        if i in slack_idx or i in pv_idx:
            V[i] = n.buses.loc[b_name, "v_mag_pu_set"]
    theta = np.zeros(nb)

    # Factorize constant B' and B'' matrices once
    lu_Bp = splu(csc_matrix(Bp[np.ix_(non_slack, non_slack)]))
    lu_Bpp = splu(csc_matrix(Bpp[np.ix_(pq_idx, pq_idx)]))

    history = []
    converged = False
    it = 0

    Vc = V * np.exp(1j * theta)
    S_calc = Vc * np.conj(Y @ Vc)
    dP = P_spec[non_slack] - S_calc.real[non_slack]
    dQ = Q_spec[pq_idx] - S_calc.imag[pq_idx]
    err = max(np.max(np.abs(dP)), np.max(np.abs(dQ)))
    history.append((0, err * S_BASE))

    for it in range(1, max_iter + 1):
        # 1. P-theta half-iteration
        d_theta = lu_Bp.solve(dP / V[non_slack])
        theta[non_slack] += d_theta

        # 2. Recompute Q mismatch with updated angles, then Q-V half-iteration
        Vc = V * np.exp(1j * theta)
        S_calc = Vc * np.conj(Y @ Vc)
        dQ = Q_spec[pq_idx] - S_calc.imag[pq_idx]

        d_V = lu_Bpp.solve(dQ / V[pq_idx])
        V[pq_idx] += d_V

        # 3. Evaluate convergence
        Vc = V * np.exp(1j * theta)
        S_calc = Vc * np.conj(Y @ Vc)
        dP = P_spec[non_slack] - S_calc.real[non_slack]
        dQ = Q_spec[pq_idx] - S_calc.imag[pq_idx]
        err = max(np.max(np.abs(dP)), np.max(np.abs(dQ)))
        history.append((it, err * S_BASE))

        if err < tol:
            converged = True
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print("\n" + "=" * 70)
    print("  IEEE 9-BUS FAST DECOUPLED LOAD FLOW (FDLF) CONVERGENCE REPORT")
    print("=" * 70)
    print("Numerical Method       : Fast Decoupled Load Flow (Stott-Alsac XB Method)")
    print("Mathematical Model     : Decoupled AC Balance (dP/V = B' dTheta, dQ/V = B'' dV)")
    print("Linear System Solver   : scipy.sparse.linalg.splu (Constant LU Factorization)")
    print(f"Mismatch Tolerance     : {tol:.2e} pu")
    print(f"Convergence Status     : {'CONVERGED' if converged else 'FAILED'}")
    print(f"Convergence Iteration  : Iteration {it} (solution obtained)")
    print(f"Final Mismatch Error   : {err:.4e} pu")
    print(f"Execution Time         : {elapsed_ms:.3f} ms")
    print("\n--- FDLF Iteration Progress ---")
    for step, mismatch in history:
        tag = f"  <-- Solved & CONVERGED at iteration {step}" if (converged and step == it) else ""
        print(f"  Iteration {step:2d} : Max Mismatch = {mismatch:12.6f} MVA{tag}")
    print("=" * 70 + "\n")

    return converged, V, theta, S_calc, idx


def n_kv(idx_names):
    return pd.Series({f"Bus {i}": BUS_KV.get(i, V_HV) for i in range(1, 10)}).reindex(idx_names)


def summarize(n, V, theta, S_calc, idx):
    buses = n.buses.index
    Vc = V * np.exp(1j * theta)
    r = {}

    r["V"] = pd.Series(V, index=buses)
    r["ang"] = pd.Series(np.degrees(theta), index=buses)

    # Loads (actual consumption at solved voltage)
    if LOAD_MODEL == "constant_p":
        r["LP"] = n.loads["p_set"].copy()
        r["LQ"] = n.loads["q_set"].copy()
    else:
        lp, lq = {}, {}
        for name, row in n.shunt_impedances.iterrows():
            v_kv = V[idx[row.bus]] * n.buses.loc[row.bus, "v_nom"]
            lp[name] = row.g * v_kv**2
            lq[name] = -row.b * v_kv**2
        r["LP"] = pd.Series(lp, name="P_MW")
        r["LQ"] = pd.Series(lq, name="Q_MVAr")

    # Generators
    gp, gq = {}, {}
    for name, row in n.generators.iterrows():
        i = idx[row.bus]
        s_bus = S_calc[i] * S_BASE
        load_p = n.loads.loc[n.loads.bus == row.bus, "p_set"].sum() if not n.loads.empty else 0.0
        load_q = n.loads.loc[n.loads.bus == row.bus, "q_set"].sum() if not n.loads.empty else 0.0
        gp[name] = s_bus.real + load_p
        gq[name] = s_bus.imag + load_q
    r["GP"] = pd.Series(gp)
    r["GQ"] = pd.Series(gq)

    # Lines
    line_rows = {}
    for name, row in n.lines.iterrows():
        i, j = idx[row.bus0], idx[row.bus1]
        v_nom = n.buses.loc[row.bus0, "v_nom"]
        z_base = v_nom**2 / S_BASE
        y_s = 1.0 / complex(row.r / z_base, row.x / z_base)
        y_sh = 1j * (row.b * z_base) / 2.0

        i0 = (y_s + y_sh) * Vc[i] - y_s * Vc[j]
        i1 = -y_s * Vc[i] + (y_s + y_sh) * Vc[j]
        s0 = Vc[i] * np.conj(i0) * S_BASE
        s1 = Vc[j] * np.conj(i1) * S_BASE
        line_rows[name] = {
            "P0_MW": s0.real, "Q0_MVAr": s0.imag,
            "P1_MW": s1.real, "Q1_MVAr": s1.imag,
            "S0_MVA": abs(s0), "Ploss_MW": s0.real + s1.real,
        }
    r["lines"] = pd.DataFrame.from_dict(line_rows, orient="index")

    # Transformers
    trafo_rows = {}
    for name, row in n.transformers.iterrows():
        i, j = idx[row.bus0], idx[row.bus1]
        r_pu = row.r * S_BASE / row.s_nom
        x_pu = row.x * S_BASE / row.s_nom
        tau = row.tap_ratio if row.tap_ratio != 0 else 1.0
        phi = np.radians(row.phase_shift)
        y_t = 1.0 / complex(r_pu, x_pu)
        a = tau * np.exp(1j * phi)

        i0 = (y_t / (tau**2)) * Vc[i] - (y_t / np.conj(a)) * Vc[j]
        i1 = -(y_t / a) * Vc[i] + y_t * Vc[j]
        s0 = Vc[i] * np.conj(i0) * S_BASE
        s1 = Vc[j] * np.conj(i1) * S_BASE
        trafo_rows[name] = {
            "P0_MW": s0.real, "Q0_MVAr": s0.imag,
            "P1_MW": s1.real, "Q1_MVAr": s1.imag,
            "S0_MVA": abs(s0), "Ploss_MW": s0.real + s1.real,
        }
    r["trafos"] = pd.DataFrame.from_dict(trafo_rows, orient="index")
    r["Ploss"] = r["lines"].Ploss_MW.sum() + r["trafos"].Ploss_MW.sum()
    return r


def report(r):
    print("\n" + "=" * 64 + f"\nIEEE 9-BUS FDLF RESULTS  (loads: {LOAD_MODEL})\n" + "=" * 64)
    print("\n--- Bus voltages ---")
    print(pd.DataFrame({
        "V_pu": r["V"],
        "V_kV": r["V"] * n_kv(r["V"].index),
        "Angle_deg": r["ang"],
    }))
    print("\n--- Generators ---")
    print(pd.DataFrame({"P_MW": r["GP"], "Q_MVAr": r["GQ"]}))
    print("\n--- Loads (actual consumption at solved voltage) ---")
    print(pd.DataFrame({"P_MW": r["LP"], "Q_MVAr": r["LQ"]}))
    print("\n--- Lines (P0/Q0 sending end, P1/Q1 receiving end) ---")
    print(r["lines"])
    print("\n--- Transformers (bus0 = generator side) ---")
    print(r["trafos"])

    PG, PL = r["GP"].sum(), r["LP"].sum()
    print("\n--- Power balance ---")
    print(f"Total generation  P_G    = {PG:.4f} MW")
    print(f"Total load        P_L    = {PL:.4f} MW")
    print(f"Branch losses     P_loss = {r['Ploss']:.4f} MW  (lines + transformers)")
    print(f"Check P_G - P_L - P_loss = {PG - PL - r['Ploss']:.2e} MW")

    QG, QL = r["GQ"].sum(), r["LQ"].sum()
    Qbr = (r["lines"].Q0_MVAr + r["lines"].Q1_MVAr).sum() \
        + (r["trafos"].Q0_MVAr + r["trafos"].Q1_MVAr).sum()
    print(f"Reactive: Q_G = {QG:.4f}, Q_L = {QL:.4f}, branch net = {Qbr:.4f} MVAr, "
          f"check Q_G - Q_L - Q_branch = {QG - QL - Qbr:.2e}")


if __name__ == "__main__":
    net = build_network()
    ok, V, theta, S_calc, idx = run_fdlf(net)
    if ok:
        report(summarize(net, V, theta, S_calc, idx))