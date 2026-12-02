"""
IEEE / WSCC 9-bus, 3-machine system - DC load flow (Linear Power Flow) in PyPSA.

Uses the same WSCC 9-bus parameters as ieee9bus.py:
  * Bus base voltages : Bus1 16.5 kV, Bus2 18 kV, Bus3 13.8 kV, Bus4-9 230 kV
  * Gen1 @ Bus1 : Slack
    Gen2 @ Bus2 : PV, P = 163 MW
    Gen3 @ Bus3 : PV, P =  85 MW
  * Load A 125 MW @ Bus5, Load B 90 MW @ Bus6, Load C 100 MW @ Bus8
  * Transformers TF 4-1, TF 7-2, TF 9-3 (phase shift = -30 deg)
  * Lines: L4-5, L4-6, L5-7, L6-9, L7-8, L8-9

DC Power Flow assumptions (implemented by PyPSA's n.lpf()):
  * Flat voltage profile : |V_i| = 1.0 pu at every bus
  * Lossless branches    : line/transformer resistance R = 0, shunt B = 0
  * Small-angle linear   : sin(theta_i - theta_j) ≈ theta_i - theta_j
  * Reactive power (Q)   : decoupled and neglected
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
V_SET  = {1: 1.040, 2: 1.025, 3: 1.025}                  # used only for AC comparison
LOADS  = [("Load A", 5, 125.0, 50.0),
          ("Load B", 6,  90.0, 30.0),
          ("Load C", 8, 100.0, 35.0)]                    # name, bus, MW, MVAr
GENS   = [("G1", 1, "Slack", 0.0),                       # P of slack is computed
          ("G2", 2, "PV", 163.0),
          ("G3", 3, "PV",  85.0)]
# name, from (gen bus), to (230 kV bus), X pu on 100 MVA, MVA rating (standard)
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


def build_network(include_q_and_vset=False):
    n = pypsa.Network()
    for i in range(1, 10):
        v_set = V_SET.get(i, 1.0) if include_q_and_vset else 1.0
        n.add("Bus", f"Bus {i}", v_nom=BUS_KV.get(i, V_HV), v_mag_pu_set=v_set)

    # DC load flow requires constant-P Load components (ShuntImpedance is ignored by n.lpf())
    for name, bus, p, q in LOADS:
        n.add("Load", name, bus=f"Bus {bus}",
              p_set=p, q_set=q if include_q_and_vset else 0.0)

    for name, bus, ctrl, p in GENS:
        n.add("Generator", name, bus=f"Bus {bus}", control=ctrl, p_set=p)

    for name, b0, b1, x, s in TRAFOS:
        # PyPSA takes transformer x on the transformer's own s_nom
        n.add("Transformer", name, bus0=f"Bus {b0}", bus1=f"Bus {b1}",
              x=x * s / S_BASE, r=0.0, s_nom=s, phase_shift=PHASE_SHIFT_DEG)

    for name, b0, b1, r, x, b, km in LINES:
        # r and b are passed for network completeness; n.lpf() uses only x
        n.add("Line", name, bus0=f"Bus {b0}", bus1=f"Bus {b1}",
              r=r * Z_BASE, x=x * Z_BASE, b=b / Z_BASE, length=km)

    return n


def run_lpf(n, label):
    t0 = time.perf_counter()
    n.lpf()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    snap = n.snapshots[0]
    ok = bool(np.isfinite(n.buses_t.v_ang.loc[snap]).all())

    print("\n" + "=" * 70)
    print(f"  [{label}] DC POWER FLOW NUMERICAL METHOD & SOLVER DETAILS")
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

    if not n.buses_t.v_mag_pu.empty and snap in n.buses_t.v_mag_pu.index:
        r["V"] = n.buses_t.v_mag_pu.loc[snap]
    else:
        r["V"] = pd.Series(1.0, index=n.buses.index)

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


def report(r, title):
    print("\n" + "=" * 64 + f"\n{title}\n" + "=" * 64)
    print("\n--- Bus voltages (flat |V| = 1.0 pu in DC load flow) ---")
    print(pd.DataFrame({
        "V_pu": r["V"],
        "V_kV": r["V"] * n_kv(r["V"].index),
        "Angle_deg": r["ang"],
    }))
    print("\n--- Generators (active power only) ---")
    print(pd.DataFrame({"P_MW": r["GP"]}))
    print("\n--- Loads (constant-P active power) ---")
    print(pd.DataFrame({"P_MW": r["LP"]}))
    print("\n--- Lines (P0 sending end, P1 receiving end) ---")
    print(r["lines"])
    print("\n--- Transformers (bus0 = generator side) ---")
    print(r["trafos"])

    PG, PL = r["GP"].sum(), r["LP"].sum()
    print("\n--- Active power balance ---")
    print(f"Total generation  P_G    = {PG:.4f} MW")
    print(f"Total load        P_L    = {PL:.4f} MW")
    print(f"Branch losses     P_loss = {r['Ploss']:.4f} MW  (0.0 by DC assumption)")
    print(f"Check P_G - P_L - P_loss = {PG - PL - r['Ploss']:.2e} MW")


# =================================================================== BASE CASE
base = build_network(include_q_and_vset=False)
ok = run_lpf(base, "Base case")
rb = summarize(base)
report(rb, "DC LOAD FLOW - BASE CASE")

# ====================================================== DC vs AC COMPARISON
ac_ref = build_network(include_q_and_vset=True)
ac_ref.pf()
ra = summarize(ac_ref)

print("\n" + "=" * 64 + "\nCOMPARISON: DC LOAD FLOW vs FULL AC LOAD FLOW (constant-P)\n" + "=" * 64)
ang_cmp = pd.DataFrame({
    "Ang_DC_deg": rb["ang"],
    "Ang_AC_deg": ra["ang"],
    "Error_deg":  rb["ang"] - ra["ang"],
})
print("\n--- Bus angles ---")
print(ang_cmp)

gen_cmp = pd.DataFrame({
    "P_DC_MW": rb["GP"],
    "P_AC_MW": ra["GP"],
    "Diff_MW": rb["GP"] - ra["GP"],
})
print("\n--- Generators ---")
print(gen_cmp)

line_cmp = pd.DataFrame({
    "P0_DC_MW": rb["lines"].P0_MW,
    "P0_AC_MW": ra["lines"].P0_MW,
    "Error_MW": rb["lines"].P0_MW - ra["lines"].P0_MW,
})
print("\n--- Line active power flows ---")
print(line_cmp)
print(f"\nMax |Angle Error| = {ang_cmp['Error_deg'].abs().max():.4f} deg")
print(f"Max |Flow Error|  = {line_cmp['Error_MW'].abs().max():.4f} MW")
print(f"AC branch losses neglected by DC = {ra['Ploss']:.4f} MW")

# ============================================================ N-1: LINE 4-5 OUT
cont = build_network(include_q_and_vset=False)
cont.remove("Line", "L4-5")
ok_c = run_lpf(cont, "N-1, line 4-5 removed")

if ok_c:
    rc = summarize(cont)
    report(rc, "DC CONTINGENCY: LINE 4-5 REMOVED")
    print("\n" + "=" * 64 + "\nDC BASE vs N-1\n" + "=" * 64)
    print("\n--- Bus angle shift ---")
    print(pd.DataFrame({
        "Ang_base_deg": rb["ang"],
        "Ang_N-1_deg":  rc["ang"],
        "dAng_deg":     rc["ang"] - rb["ang"],
    }))
    print("\n--- Line active power redistribution ---")
    print(pd.DataFrame({
        "P0_base_MW": rb["lines"].P0_MW,
        "P0_N-1_MW":  rc["lines"].P0_MW,
        "dP0_MW":     rc["lines"].P0_MW - rb["lines"].P0_MW,
    }))
else:
    print("N-1 DC load flow failed - check for islanding.")