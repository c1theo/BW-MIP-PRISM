#!/usr/bin/env python3
"""Independent Zero-Trust OP-16 Verification Suite for BW-MIP-PRISM on Official ZIB MIPLIB 2017.

Verifies:
  1. All 45/45 official ZIB MIPLIB 2017 .mps.gz SHA-256 hashes & exact clean-room MPS parsing.
  2. 8 hostile negative controls against verify_miplib.py (integrality, row, bound, obj spoof,
     NaN, length mismatch, RANGES row breach, and exact Berthold Primal Integral analytics).
  3. Live native C++20 compiler zero-warning check (-Wall -Wextra -Werror) & live execution on seymour.
  4. Independent disk replay of ALL persisted results/certs/*.mip.json certificates against raw
     unscaled .mps.gz files (<= 1e-6 linear/bound/integrality tolerance, <= 1e-5 objective parity).
  5. Strict report/code hygiene (0 em dashes U+2014, 0 secret/IP/legacy leaks, JSON-report parity).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from run_miplib_benchmark import write_cpp_binary
from verify_miplib import (
    compute_primal_integral,
    parse_mps,
    sha256_file,
    verify_mip_solution,
)

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "official_data"
RES_DIR = BASE / "results"
EXE = BASE / ("bw_mip_prism.exe" if os.name == "nt" else "bw_mip_prism")


def test_01_official_manifest_45_mps_sha256() -> None:
    man_path = DATA_DIR / "manifest_miplib2017_sha256.json"
    assert man_path.exists(), "Missing manifest_miplib2017_sha256.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    insts = man["instances"]
    assert len(insts) == 45, f"Expected 45 official MIPLIB 2017 instances, got {len(insts)}"
    names = set()
    for it in insts:
        nm = it["name"]
        assert nm not in names, f"Duplicate instance {nm}"
        names.add(nm)
        p = DATA_DIR / it["file"].replace("\\", "/")
        assert p.exists(), f"Missing .mps.gz file: {p}"
        assert sha256_file(p) == it["sha256"], f"SHA-256 mismatch on {nm}"
        assert p.stat().st_size == it["bytes"], f"Byte size mismatch on {nm}"


def test_02_verifier_eight_hostile_negative_controls() -> None:
    # Build synthetic MPS with MIN, RANGES, integer & continuous vars to test all 8 negative controls!
    mps_txt = "\n".join([
        "NAME          HOSTILE_TEST",
        "ROWS",
        " N  OBJ",
        " L  R1",
        " G  R2",
        " E  R3",
        "COLUMNS",
        "    M0001     'MARKER'                 'INTORG'",
        "    X1        OBJ       3.0   R1       1.0",
        "    X1        R2        1.0   R3       1.0",
        "    M0002     'MARKER'                 'INTEND'",
        "    X2        OBJ       2.0   R1       1.0",
        "    X2        R2        1.0   R3      -1.0",
        "RHS",
        "    RHS1      R1        5.0   R2       2.0",
        "    RHS1      R3        1.0",
        "RANGES",
        "    RNG1      R1        2.0",
        "BOUNDS",
        " UP BND1      X1        3.0",
        " LO BND1      X2        0.0",
        " UP BND1      X2        4.0",
        "ENDATA",
        "",
    ])
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "hostile.mps"
        mp.write_text(mps_txt, encoding="utf-8")
        inst = parse_mps(mp)

        # Valid feasible solution: X1=2, X2=1 => R1=3 in [3,5], R2=3>=2, R3=1==1, OBJ=8.0
        good = np.array([2.0, 1.0])
        ok = verify_mip_solution(inst, good, claimed_obj=8.0)
        assert ok["ok"], f"Valid solution rejected: {ok}"

        # Control 1: Integrality breach (X1 = 2.01)
        c1 = verify_mip_solution(inst, [2.01, 1.01])
        assert not c1["ok"] and c1["max_int_viol"] > 1e-3

        # Control 2: Linear inequality breach (X1=3, X2=2 -> R1=5 ok, wait X1=4, X2=3 -> R1=7 > 5)
        c2 = verify_mip_solution(inst, [3.0, 2.5])
        assert not c2["ok"]

        # Control 3: Variable bound breach (X1=4 > ub=3)
        c3 = verify_mip_solution(inst, [4.0, 3.0])
        assert not c3["ok"] and c3["max_bnd_viol"] > 0.5

        # Control 4: Claimed objective spoofing (exact=8.0, claimed=7.0)
        c4 = verify_mip_solution(inst, good, claimed_obj=7.0)
        assert not c4["ok"] and "Objective drift" in str(c4["reason"])

        # Control 5: NaN injection
        c5 = verify_mip_solution(inst, [float("nan"), 1.0])
        assert not c5["ok"] and "Non-finite" in str(c5["reason"])

        # Control 6: Vector length mismatch
        c6 = verify_mip_solution(inst, [2.0, 1.0, 0.0])
        assert not c6["ok"] and "Length mismatch" in str(c6["reason"])

        # Control 7: RANGES lower-bound breach (R1 has L rhs=5 and range=2 => [3, 5]; X1=1, X2=0 gives R1=1 < 3!)
        c7 = verify_mip_solution(inst, [1.0, 0.0])
        assert not c7["ok"] and c7["max_row_viol"] >= 1.99

        # Control 8: Exact analytical Berthold Primal Integral checks
        pi_inf, ttff_inf, gap_inf = compute_primal_integral([], 100.0, 30.0, 1)
        assert abs(pi_inf - 30.0) < 1e-12 and abs(ttff_inf - 30.0) < 1e-12 and abs(gap_inf - 1.0) < 1e-12
        pi_opt, ttff_opt, gap_opt = compute_primal_integral([(0.0, 100.0)], 100.0, 30.0, 1)
        assert abs(pi_opt) < 1e-12 and abs(ttff_opt) < 1e-12 and abs(gap_opt) < 1e-12
        # Step function: infeasible [0, 10) gap=1.0, then obj=200 vs opt=100 -> gap=100/200=0.5 on [10, 30] -> PI = 10 + 10 = 20.0
        pi_step, ttff_step, gap_step = compute_primal_integral([(10.0, 200.0)], 100.0, 30.0, 1)
        assert abs(pi_step - 20.0) < 1e-9 and abs(ttff_step - 10.0) < 1e-9 and abs(gap_step - 0.5) < 1e-9


def test_03_live_cpp20_compile_check_and_seymour_smoke() -> None:
    # Strict syntax & warning check with -Wall -Wextra -Werror
    res = subprocess.run(
        ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(BASE / "bw_mip_prism.cpp")],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert res.returncode == 0, f"C++20 compiler warning/error:\n{res.stderr}"
    assert EXE.exists(), f"Compiled binary missing: {EXE}"

    # Live execution on official seymour.mps.gz
    inst = parse_mps(DATA_DIR / "mps" / "seymour.mps.gz")
    with tempfile.TemporaryDirectory() as td:
        bin_in = Path(td) / "seymour.bin"
        out_j = Path(td) / "out.json"
        x_lp = np.full(inst.n_vars, 0.5, dtype=np.float64)
        rc_lp = np.abs(inst.c)
        write_cpp_binary(inst, x_lp, rc_lp, bin_in)
        subprocess.check_call(
            [str(EXE), "--bin-in", str(bin_in), "--time", "1.2", "--early-exit", "0.2",
             "--threads", "4", "--seed", "20261226", "--out-json", str(out_j)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        cdata = json.loads(out_j.read_text(encoding="utf-8"))
        assert cdata["steps"] > 0
        assert cdata["feasible"] is True, "bw_mip_prism failed to find feasible seymour solution in 1.2s"
        chk = verify_mip_solution(inst, cdata["x"], claimed_obj=cdata["obj"])
        assert chk["ok"], f"Live C++20 seymour solution failed exact verification: {chk}"
        assert chk["max_row_viol"] <= 1e-6 and chk["max_int_viol"] <= 1e-6


def test_04_independent_disk_certificate_replay() -> None:
    sum_path = RES_DIR / "miplib_prism_summary.json"
    assert sum_path.exists(), "Missing results/miplib_prism_summary.json"
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    assert summary["n_instances"] == 45
    assert len(summary["instances"]) == 45

    man = json.loads((DATA_DIR / "manifest_miplib2017_sha256.json").read_text(encoding="utf-8"))
    file_by_name = {it["name"]: it["file"].replace("\\", "/") for it in man["instances"]}

    verified_certs = 0
    for rec in summary["instances"]:
        nm = rec["name"]
        p_arm = rec["arms"]["prism"]
        if not p_arm["feasible"]:
            continue
        cert_rel = rec["cert_file"]
        assert cert_rel, f"Feasible PRISM instance {nm} missing cert_file!"
        cert_path = BASE / cert_rel
        assert cert_path.exists(), f"Missing certificate on disk: {cert_path}"
        assert sha256_file(cert_path) == rec["cert_sha256"], f"Certificate SHA mismatch on {nm}"

        cert = json.loads(cert_path.read_text(encoding="utf-8"))
        inst = parse_mps(DATA_DIR / file_by_name[nm])
        x = np.zeros(inst.n_vars, dtype=np.float64)
        for k_str, val in cert["x_nonzero"].items():
            x[int(k_str)] = float(val)
        chk = verify_mip_solution(inst, x, claimed_obj=cert["obj"])
        assert chk["ok"], f"Disk certificate replay FAILED for {nm}: {chk}"
        assert abs(float(chk["exact_obj"]) - float(p_arm["obj"])) <= 1e-5 * max(1.0, abs(float(p_arm["obj"])))
        verified_certs += 1

    assert verified_certs == summary["arm_summary"]["prism"]["feasible_count"]
    assert verified_certs >= 30, f"Unexpectedly low verified certificate count: {verified_certs}"


def test_05_report_hygiene_zero_em_dashes_zero_leaks() -> None:
    report_path = BASE / "MIPLIB_2017_PRISM_REPORT.md"
    png_path = RES_DIR / "miplib_prism_dashboard.png"
    assert report_path.exists() and png_path.exists()
    assert png_path.stat().st_size > 50_000

    forbidden = [
        "\u2014",
        "persa-colab",
        "gpu-a100-hm",
        "/tmp/swarm-",
        "sk-",
        "ghp_",
        "AIza",
    ]
    files_to_scan = [
        BASE / "bw_mip_prism.cpp",
        BASE / "verify_miplib.py",
        BASE / "fetch_miplib2017.py",
        BASE / "run_miplib_benchmark.py",
        BASE / "generate_miplib_report_and_plots.py",
        BASE / "test_miplib_op16.py",
        report_path,
        RES_DIR / "miplib_prism_summary.json",
    ]
    for fp in files_to_scan:
        txt = fp.read_text(encoding="utf-8")
        for bad in forbidden:
            if fp.name == "test_miplib_op16.py" and bad != "\u2014":
                continue
            assert bad not in txt, f"Forbidden token {bad!r} found in {fp.name}"

    # Check verbatim headline JSON parity in report
    summary = json.loads((RES_DIR / "miplib_prism_summary.json").read_text(encoding="utf-8"))
    rep = report_path.read_text(encoding="utf-8")
    for arm in ("prism", "highs", "scip", "cbc"):
        m = summary["arm_summary"][arm]
        assert f"{m['pi_mean']:.4f}" in rep, f"Missing pi_mean for {arm} in report"
        assert f"{m['pi_sgm_1s']:.4f}" in rep, f"Missing pi_sgm_1s for {arm} in report"
        assert f"{m['feasible_count']}/45" in rep, f"Missing feasible_count for {arm} in report"
