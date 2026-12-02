"""
IEEE / WSCC 9-bus, 3-machine system - Single Line-to-Ground (LG) Fault Analysis in PyPSA.

Uses the same WSCC 9-bus parameters as ieee9bus.py (100 MVA base, 230 kV HV):
  * Bus base voltages : Bus1 16.5 kV, Bus2 18 kV, Bus3 13.8 kV, Bus4-9 230 kV
  * Gen1 @ Bus1 : Swing, V = 1.040 pu
    Gen2 @ Bus2 : PV,    V = 1.025 pu, P = 163 MW
    Gen3 @ Bus3 : PV,    V = 1.025 pu, P =  85 MW
  * Load A 125 MW + j50 MVAr @ Bus5
    Load B  90 MW + j30 MVAr @ Bus6
    Load C 100 MW + j35 MVAr @ Bus8
  * Transformers TF 4-1, TF 7-2, TF 9-3 (Delta on LV gen side, Grounded-Wye on 230 kV HV side,
    phase shift = -30 deg in positive sequence, +30 deg in negative sequence)
  * Lines: L4-5, L4-6, L5-7, L6-9, L7-8, L8-9

Method (Symmetrical Components for Phase-A-to-Ground LG Fault at bus k with impedance Z_f):
  1. Solve pre-fault AC power flow in PyPSA (n.pf()) for V_i(0-) and generator EMFs E'_g.
  2. Build positive-, negative-, and zero-sequence networks (Y1, Y2, Y0) and invert -> Z1, Z2, Z0.
  3. Series interconnection of sequence networks at fault bus k:
       I_a0 = I_a1 = I_a2 = V_k(0-) / (Z1_kk + Z2_kk + Z0_kk + 3 * Z_f)
       I_fault (Phase A)  = 3 * I_a0   (I_b = I_c = 0 at the fault point)
  4. Post-fault sequence bus voltages and phase (a, b, c) voltages via Fortescue transform A.
"""
import logging
import warnings
import numpy as np
import pandas as pd
import pypsa

logging.getLogger("pypsa").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.float_format", "{:.4f}".format)
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 25)

# ------------------------------------------------------------------ settings
LOAD_MODEL = "constant_z"        # "constant_z" (matches ieee9bus.py) or "constant_p"
LOAD_GROUNDED_ZERO_SEQ = False   # False: distribution loads ungrounded in zero-sequence (typical)
PHASE_SHIFT_DEG = -30.0          # transformer shift: 230 kV side leads gen side by 30 deg (+seq)
S_BASE = 100.0                   # MVA
V_HV = 230.0                     # kV
Z_BASE = V_HV**2 / S_BASE        # ohm

Z_FAULT_PU = 0.0 + 0.0j          # Fault impedance Z_f in pu (0 = bolted LG fault)
DETAILED_FAULT_BUS = "Bus 5"     # Bus for full phase-voltage, generator & branch impact report

# ------------------------------------------------------------------ data
BUS_KV = {1: 16.5, 2: 18.0, 3: 13.8}                     # others 230 kV
V_SET  = {1: 1.040, 2: 1.025, 3: 1.025}                  # gen buses (pu)
LOADS  = [("Load A", 5, 125.0, 50.0),
          ("Load B", 6,  90.0, 30.0),
          ("Load C", 8, 100.0, 35.0)]                    # name, bus, MW, MVAr
GENS   = [("G1", 1, "Slack", 0.0),
          ("G2", 2, "PV", 163.0),
          ("G3", 3, "PV",  85.0)]

# Generator sequence reactances (pu on 100 MVA base; solidly grounded Yg generators, Z_ng = 0)
# X1 = Anderson-Fouad WSCC 9-bus X'_d; X2 = X1; X0 ≈ 0.5 * X1 (edit if lab sheet specifies others)
GEN_X1_PU = {"G1": 0.0608, "G2": 0.1198, "G3": 0.1813}
GEN_X2_PU = {"G1": 0.0608, "G2": 0.1198, "G3": 0.1813}
GEN_X0_PU = {"G1": 0.0304, "G2": 0.0599, "G3": 0.0907}

# Standard overhead 230 kV line zero-sequence multipliers relative to positive sequence
LINE_R0_MULT = 3.0
LINE_X0_MULT = 3.0
LINE_B0_MULT = 0.6

# name, from (LV gen bus, Delta), to (230 kV HV bus, Grounded-Wye), X pu on 100 MVA, MVA rating
TRAFOS = [("TF 4-1", 1, 4, 0.0576, 247.5),
          ("TF 7-2", 2, 7, 0.0625, 192.0),
          ("TF 9-3", 3, 9, 0.0586, 128.0)]
# name, bus0, bus1, R1 pu, X1 pu, B1 pu (total charging), length km
LINES  = [("L4-5", 4, 5, 0.0100, 0.0850, 0.176,  50),
          ("L4-6", 4, 6, 0.0170, 0.0920, 0.158,  50),
          ("L5-7", 5, 7, 0.0320, 0.1610, 0.306, 100),
          ("L6-9", 6, 9, 0.0390, 0.1700, 0.358, 100),
          ("L7-8", 7, 8, 0.0085, 0.0720, 0.149,  50),
          ("L8-9", 8, 9, 0.0119, 0.1008, 0.209, 100)]

# Symmetrical component operator a = 1 ∠ 120 deg
ALPHA = np.exp(1j * 2.0 * np.pi / 3.0)


def seq_to_abc(x0, x1, x2):
    """Transform (0, 1, 2) symmetrical components to (a, b, c) phase quantities."""
    xa = x0 + x1 + x2
    xb = x0 + (ALPHA**2) * x1 + ALPHA * x2
    xc = x0 + ALPHA * x1 + (ALPHA**2) * x2
    return xa, xb, xc


def i_base_ka(v_nom_kv):
    return S_BASE / (np.sqrt(3.0) * v_nom_kv)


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
              r=r * Z_BASE, x=x * Z_BASE, b=b / Z_BASE, length=km)

    return n


def build_sequence_ybus(n, V_pre, idx):
    """Build positive (Y1), negative (Y2), and zero-sequence (Y0) bus admittance matrices (pu)."""
    nb = len(n.buses)
    Y1 = np.zeros((nb, nb), dtype=complex)
    Y2 = np.zeros((nb, nb), dtype=complex)
    Y0 = np.zeros((nb, nb), dtype=complex)

    # 1. Transmission lines
    for _, row in n.lines.iterrows():
        i, j = idx[row.bus0], idx[row.bus1]
        v_nom = n.buses.loc[row.bus0, "v_nom"]
        z_base = v_nom**2 / S_BASE

        r1 = row.r / z_base
        x1 = row.x / z_base
        b1 = row.b * z_base
        y_s1 = 1.0 / complex(r1, x1)
        y_sh1 = 1j * b1 / 2.0

        for Y in (Y1, Y2):
            Y[i, i] += y_s1 + y_sh1
            Y[j, j] += y_s1 + y_sh1
            Y[i, j] -= y_s1
            Y[j, i] -= y_s1

        y_s0 = 1.0 / complex(r1 * LINE_R0_MULT, x1 * LINE_X0_MULT)
        y_sh0 = 1j * (b1 * LINE_B0_MULT) / 2.0
        Y0[i, i] += y_s0 + y_sh0
        Y0[j, j] += y_s0 + y_sh0
        Y0[i, j] -= y_s0
        Y0[j, i] -= y_s0

    # 2. Transformers: bus0 = LV Delta (gen side), bus1 = HV Grounded-Wye (230 kV side)
    for _, row in n.transformers.iterrows():
        i, j = idx[row.bus0], idx[row.bus1]
        r_pu = row.r * S_BASE / row.s_nom
        x_pu = row.x * S_BASE / row.s_nom
        tau = row.tap_ratio if row.tap_ratio != 0 else 1.0
        phi = np.radians(row.phase_shift)
        y_t = 1.0 / complex(r_pu, x_pu)

        # Positive sequence (+phi)
        a1 = tau * np.exp(1j * phi)
        Y1[i, i] += y_t / (tau**2)
        Y1[j, j] += y_t
        Y1[i, j] -= y_t / np.conj(a1)
        Y1[j, i] -= y_t / a1

        # Negative sequence (-phi: opposite phase shift through Delta-Wye transformer)
        a2 = tau * np.exp(-1j * phi)
        Y2[i, i] += y_t / (tau**2)
        Y2[j, j] += y_t
        Y2[i, j] -= y_t / np.conj(a2)
        Y2[j, i] -= y_t / a2

        # Zero sequence: Delta (bus0) blocks zero-seq transfer; Grounded-Wye (bus1) grounds HV bus
        Y0[j, j] += y_t

    # 3. Pre-fault loads as shunt admittances
    for _, row in n.shunt_impedances.iterrows():
        i = idx[row.bus]
        z_base = n.buses.loc[row.bus, "v_nom"] ** 2 / S_BASE
        y_l = complex(row.g * z_base, row.b * z_base)
        Y1[i, i] += y_l
        Y2[i, i] += y_l
        if LOAD_GROUNDED_ZERO_SEQ:
            Y0[i, i] += y_l

    for _, row in n.loads.iterrows():
        i = idx[row.bus]
        s_load_pu = complex(row.p_set, row.q_set) / S_BASE
        y_l = np.conj(s_load_pu) / (abs(V_pre[i]) ** 2)
        Y1[i, i] += y_l
        Y2[i, i] += y_l
        if LOAD_GROUNDED_ZERO_SEQ:
            Y0[i, i] += y_l

    # 4. Generator sequence admittances (solidly grounded Yg generators)
    for name, row in n.generators.iterrows():
        i = idx[row.bus]
        Y1[i, i] += 1.0 / (1j * GEN_X1_PU[name])
        Y2[i, i] += 1.0 / (1j * GEN_X2_PU[name])
        Y0[i, i] += 1.0 / (1j * GEN_X0_PU[name])

    return Y1, Y2, Y0


def analyze_lg_fault(n, V_pre, Z1, Z2, Z0, E_gen, idx, fault_bus):
    """Solve Phase-A-to-Ground LG fault at fault_bus using symmetrical components."""
    k = idx[fault_bus]
    z_total = Z1[k, k] + Z2[k, k] + Z0[k, k] + 3.0 * Z_FAULT_PU
    I_a0 = V_pre[k] / z_total
    I_a1 = I_a0
    I_a2 = I_a0
    I_f_pu = 3.0 * I_a0

    # Post-fault sequence bus voltages
    V1 = V_pre - Z1[:, k] * I_a1
    V2 = -Z2[:, k] * I_a2
    V0 = -Z0[:, k] * I_a0
    Va, Vb, Vc = seq_to_abc(V0, V1, V2)

    # Generator fault currents (sequence -> abc)
    gen_rows = {}
    for name, row in n.generators.iterrows():
        g_idx = idx[row.bus]
        v_kv = n.buses.loc[row.bus, "v_nom"]
        ib = i_base_ka(v_kv)

        ig1 = (E_gen[name] - V1[g_idx]) / (1j * GEN_X1_PU[name])
        ig2 = -V2[g_idx] / (1j * GEN_X2_PU[name])
        ig0 = -V0[g_idx] / (1j * GEN_X0_PU[name])
        iga, igb, igc = seq_to_abc(ig0, ig1, ig2)

        gen_rows[name] = {
            "Bus": row.bus,
            "V_kV": v_kv,
            "Ia_pu": abs(iga), "Ib_pu": abs(igb), "Ic_pu": abs(igc),
            "Ia_kA": abs(iga) * ib, "Ib_kA": abs(igb) * ib, "Ic_kA": abs(igc) * ib,
            "I0_pu": abs(ig0),
            "I_abc": (iga, igb, igc),
        }

    # Transmission line fault currents (sending end bus0 and receiving end bus1)
    line_rows = {}
    for name, row in n.lines.iterrows():
        i, j = idx[row.bus0], idx[row.bus1]
        v_kv = n.buses.loc[row.bus0, "v_nom"]
        z_base = v_kv**2 / S_BASE
        ib = i_base_ka(v_kv)

        r1, x1, b1 = row.r / z_base, row.x / z_base, row.b * z_base
        y_s1 = 1.0 / complex(r1, x1)
        y_sh1 = 1j * b1 / 2.0
        y_s0 = 1.0 / complex(r1 * LINE_R0_MULT, x1 * LINE_X0_MULT)
        y_sh0 = 1j * (b1 * LINE_B0_MULT) / 2.0

        i0_1 = (y_s1 + y_sh1) * V1[i] - y_s1 * V1[j]
        i1_1 = -y_s1 * V1[i] + (y_s1 + y_sh1) * V1[j]
        i0_2 = (y_s1 + y_sh1) * V2[i] - y_s1 * V2[j]
        i1_2 = -y_s1 * V2[i] + (y_s1 + y_sh1) * V2[j]
        i0_0 = (y_s0 + y_sh0) * V0[i] - y_s0 * V0[j]
        i1_0 = -y_s0 * V0[i] + (y_s0 + y_sh0) * V0[j]

        i0_abc = seq_to_abc(i0_0, i0_1, i0_2)
        i1_abc = seq_to_abc(i1_0, i1_1, i1_2)

        line_rows[name] = {
            "From": row.bus0, "To": row.bus1,
            "I0a_pu": abs(i0_abc[0]), "I0b_pu": abs(i0_abc[1]), "I0c_pu": abs(i0_abc[2]),
            "I0a_kA": abs(i0_abc[0]) * ib, "I0b_kA": abs(i0_abc[1]) * ib, "I0c_kA": abs(i0_abc[2]) * ib,
            "I1a_kA": abs(i1_abc[0]) * ib,
            "I0_abc": i0_abc, "I1_abc": i1_abc,
        }

    # Transformer fault currents (bus0 = LV Delta, bus1 = HV Grounded-Wye)
    trafo_rows = {}
    for name, row in n.transformers.iterrows():
        i, j = idx[row.bus0], idx[row.bus1]
        v0_kv = n.buses.loc[row.bus0, "v_nom"]
        v1_kv = n.buses.loc[row.bus1, "v_nom"]
        r_pu = row.r * S_BASE / row.s_nom
        x_pu = row.x * S_BASE / row.s_nom
        tau = row.tap_ratio if row.tap_ratio != 0 else 1.0
        phi = np.radians(row.phase_shift)
        y_t = 1.0 / complex(r_pu, x_pu)

        a1 = tau * np.exp(1j * phi)
        a2 = tau * np.exp(-1j * phi)

        i0_1 = (y_t / (tau**2)) * V1[i] - (y_t / np.conj(a1)) * V1[j]
        i1_1 = -(y_t / a1) * V1[i] + y_t * V1[j]
        i0_2 = (y_t / (tau**2)) * V2[i] - (y_t / np.conj(a2)) * V2[j]
        i1_2 = -(y_t / a2) * V2[i] + y_t * V2[j]
        i0_0 = 0.0 + 0.0j      # Delta LV side blocks zero-sequence line current
        i1_0 = y_t * V0[j]     # Grounded-Wye HV neutral path to ground

        i0_abc = seq_to_abc(i0_0, i0_1, i0_2)
        i1_abc = seq_to_abc(i1_0, i1_1, i1_2)
        ib0, ib1 = i_base_ka(v0_kv), i_base_ka(v1_kv)

        trafo_rows[name] = {
            "LV_Bus": row.bus0, "HV_Bus": row.bus1,
            "LV_Ia_kA": abs(i0_abc[0]) * ib0,
            "LV_Ib_kA": abs(i0_abc[1]) * ib0,
            "LV_Ic_kA": abs(i0_abc[2]) * ib0,
            "HV_Ia_kA": abs(i1_abc[0]) * ib1,
            "HV_Ib_kA": abs(i1_abc[1]) * ib1,
            "HV_Ic_kA": abs(i1_abc[2]) * ib1,
            "HV_In_kA": abs(3.0 * i1_0) * ib1,
            "I0_abc": i0_abc, "I1_abc": i1_abc,
        }

    return I_a0, I_f_pu, (V0, V1, V2), (Va, Vb, Vc), gen_rows, line_rows, trafo_rows


def run_lg_fault_study():
    # 1. Pre-fault AC power flow
    n = build_network()
    pf_info = n.pf()
    if not bool(pf_info.converged.all().all()):
        raise RuntimeError("Pre-fault AC power flow failed to converge.")

    snap = n.snapshots[0]
    buses = list(n.buses.index)
    idx = {b: i for i, b in enumerate(buses)}

    v_mag = n.buses_t.v_mag_pu.loc[snap].reindex(buses).values
    v_ang = n.buses_t.v_ang.loc[snap].reindex(buses).values
    V_pre = v_mag * np.exp(1j * v_ang)

    # Pre-fault generator internal EMFs E'_g = V_g(0-) + j*X1 * I_g(0-)
    E_gen = {}
    for name, row in n.generators.iterrows():
        g_idx = idx[row.bus]
        s_g_pu = complex(n.generators_t.p.loc[snap, name],
                         n.generators_t.q.loc[snap, name]) / S_BASE
        i_g_pre = np.conj(s_g_pu / V_pre[g_idx])
        E_gen[name] = V_pre[g_idx] + (1j * GEN_X1_PU[name]) * i_g_pre

    # 2. Sequence Y_bus and Z_bus matrices
    Y1, Y2, Y0 = build_sequence_ybus(n, V_pre, idx)
    Z1 = np.linalg.inv(Y1)
    Z2 = np.linalg.inv(Y2)
    Z0 = np.linalg.inv(Y0)

    print("=" * 110)
    print("  IEEE 9-BUS SINGLE LINE-TO-GROUND (LG, PHASE A-G) FAULT ANALYSIS")
    print("=" * 110)
    print("Method          : Symmetrical Components (Z1, Z2, Z0 Series Interconnection; Pre-fault AC PF via n.pf())")
    print(f"System Base     : {S_BASE:.1f} MVA | Load Model: {LOAD_MODEL} | Z_f = {Z_FAULT_PU} pu | "
          f"Load Zero-Seq Grounded: {LOAD_GROUNDED_ZERO_SEQ}")
    print(f"Transformers    : Delta (LV gen side) - Grounded-Wye (230 kV HV side) | "
          f"Line Zero-Seq: R0={LINE_R0_MULT}R1, X0={LINE_X0_MULT}X1, B0={LINE_B0_MULT}B1")
    print("Gen X0 (pu)     : " + ", ".join(f"{g}={x:.4f}" for g, x in GEN_X0_PU.items()))

    # 3. Scan LG fault across all 9 buses
    summary_records = []
    for b in buses:
        k = idx[b]
        v_kv = n.buses.loc[b, "v_nom"]
        I_a0, I_f_pu, _, (Va, Vb, Vc), _, _, _ = analyze_lg_fault(
            n, V_pre, Z1, Z2, Z0, E_gen, idx, b
        )
        i_f_ka = abs(I_f_pu) * i_base_ka(v_kv)
        vb_f, vc_f = abs(Vb[k]), abs(Vc[k])

        # Maximum healthy-phase voltage across the entire system (detects temporary overvoltage)
        all_healthy = np.concatenate([np.delete(np.abs(Va), k), np.abs(Vb), np.abs(Vc)])

        summary_records.append({
            "Fault_Bus": b,
            "V_nom_kV": v_kv,
            "|Z1_kk|": abs(Z1[k, k]),
            "|Z2_kk|": abs(Z2[k, k]),
            "|Z0_kk|": abs(Z0[k, k]),
            "Ia0_pu": abs(I_a0),
            "If_pu": abs(I_f_pu),
            "If_ang_deg": np.degrees(np.angle(I_f_pu)),
            "If_kA": i_f_ka,
            "Vb_flt_pu": vb_f,
            "Vc_flt_pu": vc_f,
            "Max_Sys_V_pu": float(np.max(all_healthy)),
        })

    summary_df = pd.DataFrame(summary_records)

    print("\n" + "=" * 110)
    print("  1. LG FAULT CURRENT & HEALTHY-PHASE VOLTAGE SUMMARY (ALL BUSES)")
    print("=" * 110)
    print(summary_df.to_string(index=False))

    max_pu_row = summary_df.loc[summary_df["If_pu"].idxmax()]
    max_ka_row = summary_df.loc[summary_df["If_kA"].idxmax()]
    hv_df = summary_df[summary_df["V_nom_kV"] == V_HV]
    max_hv_row = hv_df.loc[hv_df["If_kA"].idxmax()]
    max_ov_row = summary_df.loc[summary_df["Max_Sys_V_pu"].idxmax()]

    print("\n--- LG Fault Severity Highlights ---")
    print(f"Highest Fault Current (pu)    : {max_pu_row['Fault_Bus']} "
          f"({max_pu_row['If_pu']:.4f} pu, {max_pu_row['If_kA']:.4f} kA)")
    print(f"Highest Fault Current (kA)    : {max_ka_row['Fault_Bus']} "
          f"({max_ka_row['If_kA']:.4f} kA at {max_ka_row['V_nom_kV']:.1f} kV)")
    print(f"Highest 230 kV Bus Fault (kA) : {max_hv_row['Fault_Bus']} "
          f"({max_hv_row['If_kA']:.4f} kA, {max_hv_row['If_pu']:.4f} pu)")
    print(f"Highest Healthy Overvoltage   : {max_ov_row['Max_Sys_V_pu']:.4f} pu "
          f"(during LG fault at {max_ov_row['Fault_Bus']})")

    # 4. Detailed impact analysis at DETAILED_FAULT_BUS
    I_a0, I_f_pu, (V0, V1, V2), (Va, Vb, Vc), gen_rows, line_rows, trafo_rows = analyze_lg_fault(
        n, V_pre, Z1, Z2, Z0, E_gen, idx, DETAILED_FAULT_BUS
    )
    f_kv = n.buses.loc[DETAILED_FAULT_BUS, "v_nom"]
    ib_f = i_base_ka(f_kv)

    print("\n" + "=" * 110)
    print(f"  2. DETAILED SYSTEM IMPACT: BOLTED LG (PHASE A-G) FAULT AT {DETAILED_FAULT_BUS} ({f_kv:.1f} kV)")
    print("=" * 110)
    print(f"Sequence Currents (Ia0 = Ia1 = Ia2) : {abs(I_a0):.4f} pu ∠ {np.degrees(np.angle(I_a0)):.2f} deg "
          f"= {abs(I_a0) * ib_f:.4f} kA")
    print(f"Total Phase-A Fault Current (3*Ia0) : {abs(I_f_pu):.4f} pu ∠ {np.degrees(np.angle(I_f_pu)):.2f} deg "
          f"= {abs(I_f_pu) * ib_f:.4f} kA")

    # 4A. Bus sequence & phase voltage profile
    volt_df = pd.DataFrame({
        "V_pre_pu": np.abs(V_pre),
        "|V0|_pu": np.abs(V0),
        "|V1|_pu": np.abs(V1),
        "|V2|_pu": np.abs(V2),
        "|Va|_pu": np.abs(Va),
        "AngA_deg": np.degrees(np.angle(Va)),
        "|Vb|_pu": np.abs(Vb),
        "AngB_deg": np.degrees(np.angle(Vb)),
        "|Vc|_pu": np.abs(Vc),
        "AngC_deg": np.degrees(np.angle(Vc)),
    }, index=buses)
    print("\n--- 2A. Post-Fault Bus Sequence & Phase Voltages (pu, deg) ---")
    print(volt_df.to_string())

    # 4B. Generator phase fault currents
    gen_df = pd.DataFrame({
        name: {k: v for k, v in d.items() if k != "I_abc"}
        for name, d in gen_rows.items()
    }).T
    print("\n--- 2B. Generator Phase Fault Currents (LV Side) ---")
    print(gen_df.to_string())

    # 4C. Transmission line phase fault currents
    line_df = pd.DataFrame({
        name: {k: v for k, v in d.items() if not k.endswith("_abc")}
        for name, d in line_rows.items()
    }).T
    print("\n--- 2C. Transmission Line Phase Fault Currents (230 kV) ---")
    print(line_df.to_string())

    # 4D. Transformer phase & neutral currents
    trafo_df = pd.DataFrame({
        name: {k: v for k, v in d.items() if not k.endswith("_abc")}
        for name, d in trafo_rows.items()
    }).T
    print("\n--- 2D. Transformer Phase Currents & HV Grounded-Wye Neutral Current (3*I0) ---")
    print(trafo_df.to_string())

    # 4E. 3-Phase KCL verification at DETAILED_FAULT_BUS
    k_idx = idx[DETAILED_FAULT_BUS]
    i_in = np.zeros(3, dtype=complex)

    for d in gen_rows.values():
        if d["Bus"] == DETAILED_FAULT_BUS:
            i_in += np.array(d["I_abc"])
    for d in line_rows.values():
        if d["From"] == DETAILED_FAULT_BUS:
            i_in -= np.array(d["I0_abc"])
        if d["To"] == DETAILED_FAULT_BUS:
            i_in -= np.array(d["I1_abc"])
    for d in trafo_rows.values():
        if d["LV_Bus"] == DETAILED_FAULT_BUS:
            i_in -= np.array(d["I0_abc"])
        if d["HV_Bus"] == DETAILED_FAULT_BUS:
            i_in -= np.array(d["I1_abc"])

    # Subtract load shunt current leaving faulted bus
    y_load_k = 0.0 + 0.0j
    for _, row in n.shunt_impedances.iterrows():
        if row.bus == DETAILED_FAULT_BUS:
            z_base = n.buses.loc[row.bus, "v_nom"] ** 2 / S_BASE
            y_load_k += complex(row.g * z_base, row.b * z_base)
    for _, row in n.loads.iterrows():
        if row.bus == DETAILED_FAULT_BUS:
            y_load_k += np.conj(complex(row.p_set, row.q_set) / S_BASE) / (abs(V_pre[k_idx]) ** 2)

    if y_load_k != 0.0:
        il0 = (y_load_k if LOAD_GROUNDED_ZERO_SEQ else 0.0) * V0[k_idx]
        il1 = y_load_k * V1[k_idx]
        il2 = y_load_k * V2[k_idx]
        i_in -= np.array(seq_to_abc(il0, il1, il2))

    expected = np.array([I_f_pu, 0.0 + 0.0j, 0.0 + 0.0j])
    err_abc = np.abs(i_in - expected)
    print(f"\n3-Phase KCL check at {DETAILED_FAULT_BUS}: "
          f"|err_a| = {err_abc[0]:.2e}, |err_b| = {err_abc[1]:.2e}, |err_c| = {err_abc[2]:.2e} pu")


if __name__ == "__main__":
    run_lg_fault_study()