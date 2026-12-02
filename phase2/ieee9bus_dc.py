"""
IEEE / WSCC 9-bus, 3-machine system - DC load flow (Linear Power Flow) in PyPSA.

Data matches ieee9bus.py (100 MVA base, 230 kV transmission):
  * Bus base voltages : Bus1 16.5 kV, Bus2 18 kV, Bus3 13.8 kV, Bus4-9 230 kV
  * Gen1 @ Bus1 : Slack
    Gen2 @ Bus2 : PV, P = 163 MW
    Gen3 @ Bus3 : PV, P =  85 MW
  * Load A 125 MW @ Bus5, Load B 90 MW @ Bus6, Load C 100 MW @ Bus8
  * Transformers TF 4-1, TF 7-2, TF 9-3 (phase shift = -30 deg)
  * Lines: L4-5, L4-6, L5-7, L6-9, L7-8, L8-9
"""
import logging
import time
import warnings
import numpy as np
import pandas as pd
import pypsa

logging.getLogger("pypsa").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.float_format", "{:.4f}".format)
pd.set_option("display.width", 140)

# ------------------------------------------------------------------ settings
PHASE_SHIFT_DEG = -30.0     # transformer shift: 230 kV side leads gen side by 30 deg
S_BASE = 100.0              # MVA
V_HV = 230.0                # kV
Z_BASE = V_HV**2 / S_BASE   # ohm

# ------------------------------------------------------------------ data
BUS_KV = {1: 16.5, 2: 18.0, 3: 13.8}                     # others 230 kV
LOADS  = [("Load A", 5, 125.0),
          ("Load B", 6,  90.0),
          ("Load C", 8, 100.0)]                          # name, bus, MW
GENS   = [("G1", 1, "Slack", 0.0),                       # P of slack is computed
          ("G2", 2, "PV", 163.0),
          ("G3", 3, "PV",  85.0)]
# name, from (gen bus), to (230 kV bus), X pu on 100 MVA, MVA rating
TRAFOS = [("TF 4-1", 1, 4, 0.0576, 247.5),
          ("TF 7-2", 2, 7, 0.0625, 192.0),
          ("TF 9-3", 3, 9, 0.0586, 128.0)]
# name, bus0, bus1, X pu, length km (R and B are ignored in DC load flow)
LINES  = [("L4-5", 4, 5, 0.0850,  50),
          ("L4-6", 4, 6, 0.0920,  50),
          ("L5-7", 5, 7, 0.1610, 100),
          ("L6-9", 6, 9, 0.1700, 100),
          ("L7-8", 7, 8, 0.0720,  50),
          ("L8-9", 8, 9, 0.1008, 100)]


def build_network():
    n = pypsa.Network()

    for i in range(1, 10):
        n.add("Bus", f"Bus {i}", v_nom=BUS_KV.get(i, V_HV))

    for name, bus, p in LOADS:
        n.add("Load", name, bus=f"Bus {bus}", p_set=p)

    for name, bus, ctrl, p in GENS:
        n.add("Generator", name, bus=f"Bus {bus}", control=ctrl, p_set=p)

    for name, b0, b1, x, s in TRAFOS:
        # PyPSA takes transformer x on the transformer's own s_nom
        n.add("Transformer", name, bus0=f"Bus {b0}", bus1=f"Bus {b1}",
              x=x * s / S_BASE, r=0.0, s_nom=s, phase_shift=PHASE_SHIFT_DEG)

    for name, b0, b1, x, km in LINES:
        n.add("Line", name, bus0=f"Bus {b0}", bus1=f"Bus {b1}",
              r=0.0, x=x * Z_BASE, b=0.0, length=km)

    return n


def run_lpf(n):
    t0 = time.perf_counter()
    n.lpf()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    snap = n.snapshots[0]
    ok = bool(np.isfinite(n.buses_t.v_ang.loc[snap]).all())

    print("\n" + "=" * 70)
    print("  IEEE 9-BUS DC POWER FLOW NUMERICAL METHOD & SOLVER DETAILS")
    print("=" * 70)
    print("Numerical Method       : Direct Linear DC Power Flow (n.lpf)")
    print("Mathematical Model     : Linearized Nodal Active Power Balance (P = B * theta)")
    print("Linear System Solver   : scipy.sparse.linalg.spsolve (SuperLU)")
    print("Iterations             : 1 direct linear solve (non-iterative)")
    print("DC Assumptions         : |V| = 1.0 pu, R = 0, B = 0, Q neglected")
    print(f"Solution Status        : {'SOLVED' if ok else 'FAILED'}")
    print(f"Execution Time         : {elapsed_ms:.3f} ms")
    print("=" * 70 + "\n")
    return ok


def n_kv(idx):
    return pd.Series({f"Bus {i}": BUS_KV.get(i, V_HV) for i in range(1, 10)}).reindex(idx)


def summarize(n):
    snap = n.snapshots[0]
    r = {}
    r["V"]   = pd.Series(1.0, index=n.buses.index)
    r["ang"] = np.degrees(n.buses_t.v_ang.loc[snap])
    r["GP"]  = n.generators_t.p.loc[snap]
    r["LP"]  = n.loads_t.p.loc[snap] if not n.loads_t.p.empty else n.loads["p_set"]

    def branch(comp):
        t = getattr(n, comp + "_t")
        df = pd.DataFrame({
            "P0_MW": t.p0.loc[snap],
            "P1_MW": t.p1.loc[snap],
        })
        df["Ploss_MW"] = df.P0_MW + df.P1_MW
        return df

    r["lines"], r["trafos"] = branch("lines"), branch("transformers")
    r["Ploss"] = r["lines"].Ploss_MW.sum() + r["trafos"].Ploss_MW.sum()
    return r


def report(r):
    print("\n" + "=" * 64 + "\nIEEE 9-BUS DC LOAD FLOW RESULTS\n" + "=" * 64)
    print("\n--- Bus voltages & angles ---")
    print(pd.DataFrame({
        "V_pu": r["V"],
        "V_kV": r["V"] * n_kv(r["V"].index),
        "Angle_deg": r["ang"],
    }))
    print("\n--- Generators ---")
    print(pd.DataFrame({"P_MW": r["GP"]}))
    print("\n--- Loads ---")
    print(pd.DataFrame({"P_MW": r["LP"]}))
    print("\n--- Lines (P0 sending end, P1 receiving end) ---")
    print(r["lines"])
    print("\n--- Transformers (bus0 = generator side) ---")
    print(r["trafos"])

    PG, PL = r["GP"].sum(), r["LP"].sum()
    print("\n--- Active power balance ---")
    print(f"Total generation  P_G    = {PG:.4f} MW")
    print(f"Total load        P_L    = {PL:.4f} MW")
    print(f"Branch losses     P_loss = {r['Ploss']:.4f} MW")
    print(f"Check P_G - P_L - P_loss = {PG - PL - r['Ploss']:.2e} MW")


if __name__ == "__main__":
    net = build_network()
    if run_lpf(net):
        report(summarize(net))