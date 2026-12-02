"""
IEEE / WSCC 9-bus, 3-machine system - N-1 Contingency Analysis & Ranking in PyPSA.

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

Severity Ranking Indices (Wood & Wollenberg quadratic performance indices, n = 1):
  * PI_V     = 0.5 * sum_i ((|V_i| - V_nom) / dV_lim)^2   over PQ buses (Bus 4-9)
  * PI_S     = 0.5 * sum_l (S_l / S_max_l)^2              over in-service lines
  * PI_Total = PI_V + PI_S
"""
import logging
import warnings
import numpy as np
import pandas as pd
import pypsa

logging.getLogger("pypsa").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.float_format", "{:.4f}".format)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

# ------------------------------------------------------------------ settings
LOAD_MODEL = "constant_z"   # "constant_z" (matches ieee9bus.py) or "constant_p"
PHASE_SHIFT_DEG = -30.0     # transformer shift: 230 kV side leads gen side by 30 deg
S_BASE = 100.0              # MVA
V_HV = 230.0                # kV
Z_BASE = V_HV**2 / S_BASE   # ohm

# Security limits for contingency ranking
V_MIN = 0.95                # pu (lower voltage limit)
V_MAX = 1.05                # pu (upper voltage limit)
V_NOM_PU = 1.00             # pu (nominal target for PI_V)
DV_LIM = (V_MAX - V_MIN) / 2.0
LINE_S_NOM = 100.0          # MVA thermal rating per 230 kV line (adjustable)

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

PQ_BUSES = [f"Bus {i}" for i in range(4, 10)]


def build_network():
    n = pypsa.Network()

    for i in range(1, 10):
        n.add("Bus", f"Bus {i}", v_nom=BUS_KV.get(i, V_HV),
              v_mag_pu_set=V_SET.get(i, 1.0))

    for name, bus, p, q in LOADS:
        if LOAD_MODEL == "constant_p":
            n.add("Load", name, bus=f"Bus {bus}", p_set=p, q_set=q)
        else:
            n.add("ShuntImpedance", name, bus=f"Bus {bus}",
                  g=p / V_HV**2, b=-q / V_HV**2)

    for name, bus, ctrl, p in GENS:
        n.add("Generator", name, bus=f"Bus {bus}", control=ctrl, p_set=p)

    for name, b0, b1, x, s in TRAFOS:
        n.add("Transformer", name, bus0=f"Bus {b0}", bus1=f"Bus {b1}",
              x=x * s / S_BASE, r=0.0, s_nom=s, phase_shift=PHASE_SHIFT_DEG)

    for name, b0, b1, r, x, b, km in LINES:
        n.add("Line", name, bus0=f"Bus {b0}", bus1=f"Bus {b1}",
              r=r * Z_BASE, x=x * Z_BASE, b=b / Z_BASE,
              s_nom=LINE_S_NOM, length=km)

    return n


def solve_case(n):
    """Run AC Newton-Raphson power flow and extract voltages, angles, and line loadings."""
    info = n.pf()
    ok = bool(info.converged.all().all())
    if not ok:
        return None

    snap = n.snapshots[0]
    V = n.buses_t.v_mag_pu.loc[snap]
    ang = np.degrees(n.buses_t.v_ang.loc[snap])

    p0 = n.lines_t.p0.loc[snap]
    q0 = n.lines_t.q0.loc[snap]
    p1 = n.lines_t.p1.loc[snap]
    q1 = n.lines_t.q1.loc[snap]

    # Use maximum apparent power across sending and receiving ends for thermal loading
    s_mva = np.maximum(np.hypot(p0, q0), np.hypot(p1, q1))
    s_nom = n.lines["s_nom"]
    load_pct = 100.0 * s_mva / s_nom
    ploss_mw = (p0 + p1).sum() + (n.transformers_t.p0.loc[snap] + n.transformers_t.p1.loc[snap]).sum()

    # Performance Indices (quadratic, n = 1)
    v_pq = V.loc[PQ_BUSES]
    pi_v = float(0.5 * np.sum(((v_pq - V_NOM_PU) / DV_LIM) ** 2))
    pi_s = float(0.5 * np.sum((s_mva / s_nom) ** 2))
    pi_total = pi_v + pi_s

    v_viol = int(((v_pq < V_MIN) | (v_pq > V_MAX)).sum())
    l_viol = int((load_pct > 100.0).sum())

    return {
        "V": V,
        "ang": ang,
        "S_MVA": s_mva,
        "Load_pct": load_pct,
        "Ploss_MW": float(ploss_mw),
        "PI_V": pi_v,
        "PI_S": pi_s,
        "PI_Total": pi_total,
        "V_Viol": v_viol,
        "L_Viol": l_viol,
        "n_iter": int(info.n_iter.max().max()),
    }


def run_contingency_analysis():
    # -------------------------------------------------------------- Base case
    base_net = build_network()
    base = solve_case(base_net)
    if base is None:
        raise RuntimeError("Base case AC power flow did not converge.")

    all_buses = list(base_net.buses.index)
    all_lines = list(base_net.lines.index)

    # ------------------------------------------------------ N-1 line outages
    results = {}
    records = []

    for line_name in all_lines:
        cont_net = build_network()
        cont_net.remove("Line", line_name)
        res = solve_case(cont_net)
        results[line_name] = res

        if res is None:
            records.append({
                "Outage": line_name,
                "Converged": False,
                "PI_V": np.inf,
                "PI_S": np.inf,
                "PI_Total": np.inf,
                "Min_V_pu": np.nan,
                "Worst_V_Bus": "-",
                "Max_|dV|_pu": np.nan,
                "Max_|dAng|_deg": np.nan,
                "Max_Load_%": np.nan,
                "Worst_Line": "-",
                "V_Viol": -1,
                "L_Viol": -1,
                "dPloss_MW": np.nan,
            })
        else:
            dv = res["V"] - base["V"]
            dang = res["ang"] - base["ang"]
            records.append({
                "Outage": line_name,
                "Converged": True,
                "PI_V": res["PI_V"],
                "PI_S": res["PI_S"],
                "PI_Total": res["PI_Total"],
                "Min_V_pu": float(res["V"].min()),
                "Worst_V_Bus": str(res["V"].idxmin()),
                "Max_|dV|_pu": float(dv.abs().max()),
                "Max_|dAng|_deg": float(dang.abs().max()),
                "Max_Load_%": float(res["Load_pct"].max()),
                "Worst_Line": str(res["Load_pct"].idxmax()),
                "V_Viol": res["V_Viol"],
                "L_Viol": res["L_Viol"],
                "dPloss_MW": res["Ploss_MW"] - base["Ploss_MW"],
            })

    # Rank contingencies: non-convergent first, then descending by PI_Total
    ranking = pd.DataFrame(records).sort_values(
        by=["Converged", "PI_Total"], ascending=[True, False]
    ).reset_index(drop=True)
    ranking.insert(0, "Rank", range(1, len(ranking) + 1))

    # ------------------------------------------------------- Print Base Case
    print("=" * 100)
    print(f"  IEEE 9-BUS N-1 CONTINGENCY ANALYSIS & RANKING  (loads: {LOAD_MODEL}, S_nom: {LINE_S_NOM:.0f} MVA)")
    print("=" * 100)
    print(f"Base Case : PI_V = {base['PI_V']:.4f}, PI_S = {base['PI_S']:.4f}, "
          f"PI_Total = {base['PI_Total']:.4f} | "
          f"Min V = {base['V'].min():.4f} pu ({base['V'].idxmin()}) | "
          f"Max Line Load = {base['Load_pct'].max():.2f}% ({base['Load_pct'].idxmax()}) | "
          f"Losses = {base['Ploss_MW']:.4f} MW")

    # --------------------------------------------- 1. Contingency Ranking Table
    print("\n" + "=" * 100)
    print("  1. CONTINGENCY SEVERITY RANKING (Ranked by Composite Index PI_Total = PI_V + PI_S)")
    print("=" * 100)
    print(ranking.to_string(index=False))

    # ---------------------------------- 2. Comparative Tables Across Outages
    ordered_outages = list(ranking["Outage"])

    v_delta = pd.DataFrame({"Base_V_pu": base["V"]}, index=all_buses)
    ang_delta = pd.DataFrame({"Base_Ang_deg": base["ang"]}, index=all_buses)
    load_delta = pd.DataFrame({"Base_Load_%": base["Load_pct"]}, index=all_lines)

    for line_name in ordered_outages:
        res = results[line_name]
        if res is not None:
            v_delta[f"dV_{line_name}"] = res["V"] - base["V"]
            ang_delta[f"dAng_{line_name}"] = res["ang"] - base["ang"]
            load_delta[f"dLoad%_{line_name}"] = (
                res["Load_pct"].reindex(all_lines) - base["Load_pct"]
            )
        else:
            v_delta[f"dV_{line_name}"] = np.nan
            ang_delta[f"dAng_{line_name}"] = np.nan
            load_delta[f"dLoad%_{line_name}"] = np.nan

    print("\n" + "=" * 100)
    print("  2A. CHANGE IN BUS VOLTAGE MAGNITUDES (Delta V in pu = V_N-1 - V_base)")
    print("=" * 100)
    print(v_delta.to_string())

    print("\n" + "=" * 100)
    print("  2B. CHANGE IN BUS VOLTAGE ANGLES (Delta Angle in deg = Ang_N-1 - Ang_base)")
    print("=" * 100)
    print(ang_delta.to_string())

    print("\n" + "=" * 100)
    print("  2C. CHANGE IN LINE LOADING (Delta Loading % = Load%_N-1 - Load%_base; NaN = Outaged Line)")
    print("=" * 100)
    print(load_delta.to_string())

    # ----------------------------------------- 3. Most Critical Contingency
    crit_row = ranking.iloc[0]
    crit_line = crit_row["Outage"]
    crit_res = results[crit_line]

    print("\n" + "=" * 100)
    print(f"  3. MOST CRITICAL CONTINGENCY IDENTIFIED: OUTAGE OF LINE {crit_line} (RANK 1)")
    print("=" * 100)

    if crit_res is None:
        print(f"Outage of {crit_line} caused AC power flow DIVERGENCE (voltage collapse / unsolvable).")
    else:
        print(f"Severity Indices       : PI_V = {crit_res['PI_V']:.4f}, "
              f"PI_S = {crit_res['PI_S']:.4f}, PI_Total = {crit_res['PI_Total']:.4f}")
        print(f"Lowest Bus Voltage     : {crit_row['Min_V_pu']:.4f} pu at {crit_row['Worst_V_Bus']} "
              f"(limit: [{V_MIN:.2f}, {V_MAX:.2f}] pu, violations: {crit_row['V_Viol']})")
        print(f"Max Voltage Mag Shift  : {crit_row['Max_|dV|_pu']:.4f} pu")
        print(f"Max Voltage Angle Shift: {crit_row['Max_|dAng|_deg']:.4f} deg")
        print(f"Highest Line Loading   : {crit_row['Max_Load_%']:.2f}% on {crit_row['Worst_Line']} "
              f"(thermal limit: 100%, violations: {crit_row['L_Viol']})")
        print(f"Active Power Losses    : Base = {base['Ploss_MW']:.4f} MW -> "
              f"N-1 = {crit_res['Ploss_MW']:.4f} MW ({crit_row['dPloss_MW']:+.4f} MW)")

        print(f"\n--- Bus Voltage & Angle Comparison: Base vs {crit_line} Outage ---")
        bus_cmp = pd.DataFrame({
            "V_base_pu": base["V"],
            "V_crit_pu": crit_res["V"],
            "dV_pu": crit_res["V"] - base["V"],
            "Ang_base_deg": base["ang"],
            "Ang_crit_deg": crit_res["ang"],
            "dAng_deg": crit_res["ang"] - base["ang"],
        })
        print(bus_cmp.to_string())

        print(f"\n--- Line Loading Comparison: Base vs {crit_line} Outage ---")
        line_cmp = pd.DataFrame({
            "S_base_MVA": base["S_MVA"],
            "S_crit_MVA": crit_res["S_MVA"].reindex(all_lines),
            "Load_base_%": base["Load_pct"],
            "Load_crit_%": crit_res["Load_pct"].reindex(all_lines),
            "dLoad_%": crit_res["Load_pct"].reindex(all_lines) - base["Load_pct"],
        })
        print(line_cmp.to_string())


if __name__ == "__main__":
    run_contingency_analysis()