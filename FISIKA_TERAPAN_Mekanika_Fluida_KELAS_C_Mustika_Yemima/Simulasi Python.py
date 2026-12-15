#!/usr/bin/env python3
"""Model numerik sprinkler reaksi dua lengan.

Model tereduksi berbasis Bernoulli, kontinuitas, fluks momentum sudut,
dan dinamika rotasi. Semua parameter SI.

Kebutuhan: Python 3.9+ dan matplotlib hanya untuk membuat grafik PNG.
Tanpa SciPy. Integrasi ODE menggunakan Runge-Kutta orde 4 (RK4).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

OUT = Path(__file__).resolve().parent / "hasil_simulasi"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------
# Parameter dasar. Nilai berlabel ASUMSI bukan data hasil pengukuran.
# ---------------------------------------------------------------------
PARAM: Dict[str, float] = {
    "rho": 998.2,          # kg/m^3, air sekitar 20 degC (pendekatan)
    "n": 2,                # jumlah nozzle identik
    "d": 2.8e-3,           # m, ASUMSI geometri nozzle virtual
    "R": 0.15,             # m, ASUMSI radius lengan
    "beta_deg": 15.0,      # deg, ASUMSI sudut dari arah tangensial ke belakang
    "Cd": 0.90,            # koefisien debit, ASUMSI awal
    "Cv": 0.95,            # koefisien kecepatan, ASUMSI awal
    "I": 0.010,            # kg m^2, ASUMSI momen inersia total
    "b": 0.060,            # N m s/rad, ASUMSI redaman rotasi ekuivalen
    "omega0": 0.0,         # rad/s, kepala sprinkler mulai diam
    "dt": 0.001,           # s, langkah waktu RK4
    "t_end": 3.0,          # s, durasi simulasi
}


def hydrodynamic_state(pressure_kpa: float, d_m: float, p: Dict[str, float]) -> Dict[str, float]:
    """Menghitung karakteristik aliran dan parameter torsi dari P dan d."""
    if pressure_kpa <= 0 or d_m <= 0:
        raise ValueError("Tekanan dan diameter nozzle harus lebih besar dari nol.")

    rho = p["rho"]
    n = int(p["n"])
    area = math.pi * d_m**2 / 4.0
    delta_p = pressure_kpa * 1000.0  # kPa -> Pa

    # Bernoulli ideal: v_ideal = sqrt(2 DeltaP / rho)
    v_ideal = math.sqrt(2.0 * delta_p / rho)
    # Koefisien kecepatan mengoreksi kecepatan jet aktual.
    v_jet = p["Cv"] * v_ideal
    # Koefisien debit mengoreksi debit aktual tiap nozzle.
    q_total = n * p["Cd"] * area * v_ideal
    mdot = rho * q_total

    beta = math.radians(p["beta_deg"])
    R = p["R"]
    # Torsi reaksi saat omega = 0.
    torque_start = mdot * R * v_jet * math.cos(beta)
    # Koefisien yang mengalikan omega pada persamaan ODE.
    rotational_damping = mdot * R**2 + p["b"]

    omega_ss = torque_start / rotational_damping
    tau = p["I"] / rotational_damping

    return {
        "pressure_kpa": pressure_kpa,
        "delta_p_pa": delta_p,
        "diameter_mm": d_m * 1000.0,
        "area_m2": area,
        "v_ideal_m_s": v_ideal,
        "v_jet_m_s": v_jet,
        "q_m3_s": q_total,
        "q_m3_h": q_total * 3600.0,
        "mdot_kg_s": mdot,
        "torque_start_nm": torque_start,
        "omega_ss_rad_s": omega_ss,
        "omega_ss_rpm": omega_ss * 60.0 / (2.0 * math.pi),
        "tau_s": tau,
        "rotational_damping": rotational_damping,
    }


def rhs(omega: float, state: Dict[str, float], p: Dict[str, float]) -> float:
    """d(omega)/dt dari neraca momentum sudut dan dinamika rotasi."""
    beta = math.radians(p["beta_deg"])
    R = p["R"]
    mdot = state["mdot_kg_s"]
    vj = state["v_jet_m_s"]
    # T_jet = mdot*R*(vj*cos(beta) - R*omega); T_b = b*omega.
    torque_jet = mdot * R * (vj * math.cos(beta) - R * omega)
    torque_bearing = p["b"] * omega
    return (torque_jet - torque_bearing) / p["I"]


def rk4(pressure_kpa: float, d_m: float, p: Dict[str, float]) -> Tuple[List[float], List[float]]:
    """Mengintegrasikan omega(t) dengan metode RK4 klasik."""
    state = hydrodynamic_state(pressure_kpa, d_m, p)
    dt = p["dt"]
    steps = int(round(p["t_end"] / dt))
    t_values = [0.0]
    omega_values = [p["omega0"]]
    omega = p["omega0"]

    for k in range(steps):
        t = k * dt
        k1 = rhs(omega, state, p)
        k2 = rhs(omega + 0.5 * dt * k1, state, p)
        k3 = rhs(omega + 0.5 * dt * k2, state, p)
        k4 = rhs(omega + dt * k3, state, p)
        omega += (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        t_values.append(t + dt)
        omega_values.append(omega)

    return t_values, omega_values


def analytic_solution(t: float, state: Dict[str, float], p: Dict[str, float]) -> float:
    """Solusi analitik untuk tekanan konstan, b konstan, dan omega awal umum."""
    omega_ss = state["omega_ss_rad_s"]
    tau = state["tau_s"]
    return omega_ss + (p["omega0"] - omega_ss) * math.exp(-t / tau)


def write_csv(path: Path, header: List[str], rows: List[List[float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def run_pressure_sweep() -> None:
    pressures = [70.0, 140.0, 210.0]  # kPa; rentang acuan whirling sprinkler
    d = PARAM["d"]
    sweep_rows = []
    transient_columns = []
    common_t = None

    for pressure in pressures:
        state = hydrodynamic_state(pressure, d, PARAM)
        t, omega = rk4(pressure, d, PARAM)
        common_t = t
        rpm = [w * 60.0 / (2.0 * math.pi) for w in omega]
        transient_columns.append((pressure, rpm))
        sweep_rows.append([
            pressure, state["v_jet_m_s"], state["q_m3_s"], state["q_m3_h"],
            state["mdot_kg_s"], state["torque_start_nm"],
            state["omega_ss_rad_s"], state["omega_ss_rpm"], state["tau_s"]
        ])

    write_csv(
        OUT / "pressure_sweep.csv",
        ["pressure_kPa", "jet_velocity_m_s", "flow_m3_s", "flow_m3_h",
         "mass_flow_kg_s", "initial_reaction_torque_Nm", "omega_ss_rad_s",
         "omega_ss_rpm", "time_constant_s"],
        sweep_rows,
    )

    transient_rows = []
    assert common_t is not None
    for i, t in enumerate(common_t):
        transient_rows.append([t] + [col[1][i] for col in transient_columns])
    write_csv(
        OUT / "transient_pressure.csv",
        ["time_s"] + [f"omega_{int(p)}kPa_rpm" for p in pressures],
        transient_rows,
    )


def run_diameter_sweep() -> None:
    diameters_mm = [2.4, 2.8, 3.2]  # mm; skenario geometri virtual
    pressure = 140.0               # kPa; dijaga tetap
    sweep_rows = []
    transient_columns = []
    common_t = None

    for d_mm in diameters_mm:
        state = hydrodynamic_state(pressure, d_mm / 1000.0, PARAM)
        t, omega = rk4(pressure, d_mm / 1000.0, PARAM)
        common_t = t
        rpm = [w * 60.0 / (2.0 * math.pi) for w in omega]
        transient_columns.append((d_mm, rpm))
        sweep_rows.append([
            d_mm, pressure, state["v_jet_m_s"], state["q_m3_s"],
            state["q_m3_h"], state["mdot_kg_s"], state["torque_start_nm"],
            state["omega_ss_rad_s"], state["omega_ss_rpm"], state["tau_s"]
        ])

    write_csv(
        OUT / "diameter_sweep.csv",
        ["diameter_mm", "pressure_kPa", "jet_velocity_m_s", "flow_m3_s",
         "flow_m3_h", "mass_flow_kg_s", "initial_reaction_torque_Nm",
         "omega_ss_rad_s", "omega_ss_rpm", "time_constant_s"],
        sweep_rows,
    )

    transient_rows = []
    assert common_t is not None
    for i, t in enumerate(common_t):
        transient_rows.append([t] + [col[1][i] for col in transient_columns])
    write_csv(
        OUT / "transient_diameter.csv",
        ["time_s"] + [f"omega_d{d_mm:.1f}mm_rpm" for d_mm in diameters_mm],
        transient_rows,
    )


def run_verification() -> float:
    pressure = 140.0
    t, omega_num = rk4(pressure, PARAM["d"], PARAM)
    state = hydrodynamic_state(pressure, PARAM["d"], PARAM)
    errors = [abs(w - analytic_solution(tt, state, PARAM)) for tt, w in zip(t, omega_num)]
    max_err = max(errors)
    write_csv(
        OUT / "verification.csv",
        ["time_s", "omega_RK4_rad_s", "omega_analytic_rad_s", "absolute_error_rad_s"],
        [[tt, wn, analytic_solution(tt, state, PARAM), err]
         for tt, wn, err in zip(t, omega_num, errors)],
    )
    return max_err


def make_plots() -> None:
    if plt is None:
        print("matplotlib tidak tersedia; CSV tetap berhasil dibuat.")
        return

    # Plot 1: omega terhadap waktu untuk variasi tekanan.
    with (OUT / "transient_pressure.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    time = [float(r["time_s"]) for r in rows]
    plt.figure()
    for key in ["omega_70kPa_rpm", "omega_140kPa_rpm", "omega_210kPa_rpm"]:
        plt.plot(time, [float(r[key]) for r in rows], label=key.replace("omega_", "").replace("_rpm", ""))
    plt.xlabel("Waktu (s)")
    plt.ylabel("Kecepatan sudut (rpm)")
    plt.title("Respons putaran terhadap variasi tekanan")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "grafik_respons_tekanan.png", dpi=180)
    plt.close()

    # Plot 2: keadaan tunak terhadap tekanan.
    with (OUT / "pressure_sweep.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    x = [float(r["pressure_kPa"]) for r in rows]
    y = [float(r["omega_ss_rpm"]) for r in rows]
    plt.figure()
    plt.plot(x, y, marker="o")
    plt.xlabel("Tekanan masuk (kPa)")
    plt.ylabel("Kecepatan sudut keadaan tunak (rpm)")
    plt.title("Pengaruh tekanan masuk")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT / "grafik_tekanan_vs_rpm.png", dpi=180)
    plt.close()

    # Plot 3: debit total terhadap tekanan (fokus karakteristik fluida).
    flow = [float(r["flow_m3_h"]) for r in rows]
    plt.figure()
    plt.plot(x, flow, marker="o")
    plt.xlabel("Tekanan masuk (kPa)")
    plt.ylabel("Debit total (m³/jam)")
    plt.title("Pengaruh tekanan terhadap debit air")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT / "grafik_tekanan_vs_debit.png", dpi=180)
    plt.close()

    # Plot 4: torsi reaksi awal terhadap tekanan.
    torque = [float(r["initial_reaction_torque_Nm"]) for r in rows]
    plt.figure()
    plt.plot(x, torque, marker="o")
    plt.xlabel("Tekanan masuk (kPa)")
    plt.ylabel("Torsi reaksi awal (N·m)")
    plt.title("Pengaruh tekanan terhadap torsi reaksi awal")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT / "grafik_tekanan_vs_torsi.png", dpi=180)
    plt.close()

    # Plot 5: keadaan tunak terhadap diameter nozzle.
    with (OUT / "diameter_sweep.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    x = [float(r["diameter_mm"]) for r in rows]
    y = [float(r["omega_ss_rpm"]) for r in rows]
    plt.figure()
    plt.plot(x, y, marker="o")
    plt.xlabel("Diameter nozzle (mm)")
    plt.ylabel("Kecepatan sudut keadaan tunak (rpm)")
    plt.title("Pengaruh diameter nozzle")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT / "grafik_diameter_vs_rpm.png", dpi=180)
    plt.close()


def main() -> None:
    run_pressure_sweep()
    run_diameter_sweep()
    max_error = run_verification()
    make_plots()

    base = hydrodynamic_state(140.0, PARAM["d"], PARAM)
    print("=== HASIL BASELINE ===")
    print(f"Tekanan masuk       : {140.0:.1f} kPa")
    print(f"Diameter nozzle     : {PARAM['d']*1000:.2f} mm")
    print(f"Kecepatan jet       : {base['v_jet_m_s']:.4f} m/s")
    print(f"Debit total         : {base['q_m3_h']:.4f} m^3/jam")
    print(f"Laju massa          : {base['mdot_kg_s']:.5f} kg/s")
    print(f"Torsi reaksi awal   : {base['torque_start_nm']:.5f} N m")
    print(f"Kecepatan tunak     : {base['omega_ss_rpm']:.3f} rpm")
    print(f"Konstanta waktu     : {base['tau_s']:.4f} s")
    print(f"Galat maksimum RK4  : {max_error:.3e} rad/s")
    print(f"Keluaran disimpan di: {OUT}")


if __name__ == "__main__":
    main()
