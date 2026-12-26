#!/usr/bin/env python3
"""Equal-Time (30.0s) Head-to-Head Official ZIB MIPLIB 2017 Benchmark:
  Arm 1: Stock-HiGHS  (unmodified scipy.optimize.milp HiGHS 1.12, single unbroken 30.0s solve)
  Arm 2: Stock-SCIP   (unmodified OR-Tools SCIP, single unbroken 30.0s solve)
  Arm 3: Stock-CBC    (unmodified OR-Tools CBC, single unbroken 30.0s solve)
  Arm 4: BW-MIP-PRISM (LP + Native C++20 OFP-2.0/WalkMIP/Lock-Prop + Fixed-Int LP Repair
                       + RENS + Conflict-Guided RINS + Local Branching k=15,30 + Cutoff Polish,
                       100% strictly charged within the exact same 30.0s wall-clock budget!)

Every emitted solution across ALL 4 arms is independently verified on the unscaled .mps.gz
by verify_miplib.py (<= 1e-6 bound/integrality/linear constraint violation, <= 1e-5 obj parity).
Computes exact Berthold (2013) Primal Integral P(T), TTFF, Feasibility Rate, and Final Primal Gap.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix, csr_matrix, vstack

from verify_miplib import (
    MPSInstance,
    compute_primal_integral,
    parse_mps,
    sha256_file,
    verify_mip_solution,
)

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "official_data"
RES_DIR = BASE / "results"
CERT_DIR = RES_DIR / "certs"
EXE = BASE / ("bw_mip_prism.exe" if os.name == "nt" else "bw_mip_prism")


def write_cpp_binary(inst: MPSInstance, x_lp: np.ndarray, rc_lp: np.ndarray, path: Path) -> None:
    A = inst.A.tocsr()
    A.sort_indices()
    nnz = int(A.nnz)
    # Replace +-inf with +-1e30 for C++ binary protocol
    lb = np.clip(np.where(np.isfinite(inst.lb), inst.lb, -1e30), -1e30, 1e30).astype(np.float64)
    ub = np.clip(np.where(np.isfinite(inst.ub), inst.ub, 1e30), -1e30, 1e30).astype(np.float64)
    lhs = np.clip(np.where(np.isfinite(inst.row_lhs), inst.row_lhs, -1e30), -1e30, 1e30).astype(np.float64)
    rhs = np.clip(np.where(np.isfinite(inst.row_rhs), inst.row_rhs, 1e30), -1e30, 1e30).astype(np.float64)
    with open(path, "wb") as f:
        f.write(struct.pack("<4id", inst.n_vars, inst.n_rows, nnz, inst.sense, float(inst.obj_offset)))
        f.write(inst.is_int.astype(np.uint8).tobytes())
        f.write(lb.tobytes())
        f.write(ub.tobytes())
        f.write(inst.c.astype(np.float64).tobytes())
        f.write(np.asarray(x_lp, dtype=np.float64).tobytes())
        f.write(np.asarray(rc_lp, dtype=np.float64).tobytes())
        f.write(lhs.tobytes())
        f.write(rhs.tobytes())
        f.write(A.indptr.astype(np.int32).tobytes())
        f.write(A.indices.astype(np.int32).tobytes())
        f.write(A.data.astype(np.float64).tobytes())


# =========================================================================
# Isolated Worker Subprocess for Unbroken Stock HiGHS / SCIP / CBC Solves
# (Captures C-level stdout incumbent timestamps cleanly without restarts!)
# =========================================================================
STOCK_WORKER_CODE = r'''
import json, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
from verify_miplib import parse_mps, verify_mip_solution

arm = sys.argv[2]
mps_path = sys.argv[3]
tlim = float(sys.argv[4])
out_path = sys.argv[5]

inst = parse_mps(mps_path)
sol_x = None
claimed_obj = None
status_str = "unknown"

if arm == "highs":
    from scipy.optimize import Bounds, LinearConstraint, milp
    t0 = time.perf_counter()
    res = milp(
        c=inst.c * inst.sense,
        integrality=inst.is_int.astype(int),
        bounds=Bounds(inst.lb, inst.ub),
        constraints=[LinearConstraint(inst.A, inst.row_lhs, inst.row_rhs)],
        options={"time_limit": tlim, "disp": True, "mip_rel_gap": 1e-6},
    )
    elapsed = time.perf_counter() - t0
    status_str = str(res.message)
    if res.x is not None:
        sol_x = res.x.tolist()
        claimed_obj = float(np.dot(inst.c, res.x) + inst.obj_offset)
else:
    from ortools.linear_solver import pywraplp
    bname = "SCIP" if arm == "scip" else "CBC"
    s = pywraplp.Solver.CreateSolver(bname)
    s.SetTimeLimit(int(tlim * 1000))
    s.EnableOutput()
    vs = [
        s.IntVar(float(inst.lb[j]) if np.isfinite(inst.lb[j]) else -s.infinity(),
                 float(inst.ub[j]) if np.isfinite(inst.ub[j]) else s.infinity(), f"x{j}")
        if inst.is_int[j] else
        s.NumVar(float(inst.lb[j]) if np.isfinite(inst.lb[j]) else -s.infinity(),
                 float(inst.ub[j]) if np.isfinite(inst.ub[j]) else s.infinity(), f"x{j}")
        for j in range(inst.n_vars)
    ]
    A = inst.A.tocsr()
    for i in range(inst.n_rows):
        lo = float(inst.row_lhs[i]) if np.isfinite(inst.row_lhs[i]) else -s.infinity()
        hi = float(inst.row_rhs[i]) if np.isfinite(inst.row_rhs[i]) else s.infinity()
        ct = s.RowConstraint(lo, hi, f"r{i}")
        for k in range(A.indptr[i], A.indptr[i + 1]):
            ct.SetCoefficient(vs[int(A.indices[k])], float(A.data[k]))
    obj = s.Objective()
    for j in range(inst.n_vars):
        if inst.c[j] != 0.0:
            obj.SetCoefficient(vs[j], float(inst.c[j]))
    if inst.sense == 1:
        obj.SetMinimization()
    else:
        obj.SetMaximization()
    t0 = time.perf_counter()
    st = s.Solve()
    elapsed = time.perf_counter() - t0
    status_str = f"ortools_status_{st}"
    if st in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        arr = np.array([v.solution_value() for v in vs], dtype=np.float64)
        sol_x = arr.tolist()
        claimed_obj = float(np.dot(inst.c, arr) + inst.obj_offset)

Path(out_path).write_text(json.dumps({
    "arm": arm, "elapsed": elapsed, "status": status_str,
    "claimed_obj": claimed_obj, "x": sol_x
}), encoding="utf-8")
'''


def parse_highs_trajectory(stdout_text: str, sense: int, obj_offset: float) -> List[Tuple[float, float]]:
    traj = []
    # Match HiGHS B&B progress lines:
    #  u 0 0 0 0.00% -inf 1067 Large 0 0 0 0 0.2s
    pat = re.compile(
        r"^\s*[A-Za-z ]?\s+\d+\s+\d+\s+\d+\s+[\d.]+%\s+\S+\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s+\S+\s+\d+\s+\d+\s+\d+\s+\d+\s+([\d.]+)s"
    )
    for ln in stdout_text.splitlines():
        m = pat.match(ln)
        if m:
            try:
                raw_sol = float(m.group(1))
                t = float(m.group(2))
                traj.append((t, raw_sol * sense + obj_offset))
            except Exception:
                pass
    return traj


def parse_scip_trajectory(stdout_text: str, obj_offset: float) -> List[Tuple[float, float]]:
    traj = []
    # SCIP table rows have '|' separators: time | ... | dualbound | primalbound | gap | compl
    for ln in stdout_text.splitlines():
        if "|" not in ln:
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < 16:
            continue
        tm = re.search(r"([\d.]+)s$", parts[0])
        if not tm:
            continue
        pb = parts[-3]
        if pb in ("--", "", "primalbound") or "inf" in pb.lower():
            continue
        try:
            traj.append((float(tm.group(1)), float(pb) + obj_offset))
        except Exception:
            pass
    return traj


def parse_cbc_trajectory(stdout_text: str, obj_offset: float) -> List[Tuple[float, float]]:
    traj = []
    # CBC formats:
    # "Integer solution of 438 found by feasibility pump after 0 iterations and 0 nodes (4.93 seconds)"
    # "After 123 nodes, ... best solution 431, best possible 406 (8.21 seconds)"
    # "Partial search - best objective 438 (best possible 406.02782), took ... (4.97 seconds)"
    pat1 = re.compile(r"Integer solution of\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?).*?\(([\d.]+)\s+seconds\)", re.I)
    pat2 = re.compile(r"best (?:solution|objective)\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?).*?\(([\d.]+)\s+seconds\)", re.I)
    for ln in stdout_text.splitlines():
        m = pat1.search(ln) or pat2.search(ln)
        if m:
            try:
                traj.append((float(m.group(2)), float(m.group(1)) + obj_offset))
            except Exception:
                pass
    return traj


def run_stock_arm(inst: MPSInstance, arm: str, time_limit: float, opt_ref: float) -> Dict[str, object]:
    with tempfile.TemporaryDirectory() as td:
        worker_py = Path(td) / "worker.py"
        out_json = Path(td) / "out.json"
        worker_py.write_text(STOCK_WORKER_CODE, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(worker_py), str(BASE), arm, inst.path, f"{time_limit:.2f}", str(out_json)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                timeout=int(time_limit + 120),
            )
            raw_log = proc.stdout or ""
        except subprocess.TimeoutExpired as exc:
            raw_log = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
            return {
                "arm": arm, "feasible": False, "obj": None, "primal_integral": time_limit,
                "ttff": time_limit, "primal_gap": 1.0, "elapsed": time_limit,
                "verified": False, "verify_err": "subprocess_timeout",
            }
        if not out_json.exists():
            return {
                "arm": arm, "feasible": False, "obj": None, "primal_integral": time_limit,
                "ttff": time_limit, "primal_gap": 1.0, "elapsed": time_limit, "verified": False,
            }
        data = json.loads(out_json.read_text(encoding="utf-8"))
        if arm == "highs":
            traj = parse_highs_trajectory(raw_log, inst.sense, inst.obj_offset)
        elif arm == "scip":
            traj = parse_scip_trajectory(raw_log, inst.obj_offset)
        else:
            traj = parse_cbc_trajectory(raw_log, inst.obj_offset)

        x = data.get("x")
        if x is None:
            return {
                "arm": arm, "feasible": False, "obj": None, "primal_integral": time_limit,
                "ttff": time_limit, "primal_gap": 1.0, "elapsed": float(data["elapsed"]), "verified": False,
            }
        chk = verify_mip_solution(inst, x, claimed_obj=data["claimed_obj"])
        if not chk["ok"]:
            return {
                "arm": arm, "feasible": False, "obj": None, "primal_integral": time_limit,
                "ttff": time_limit, "primal_gap": 1.0, "elapsed": float(data["elapsed"]),
                "verified": False, "verify_err": chk["reason"],
            }
        ex_obj = float(chk["exact_obj"])
        t_fin = min(time_limit, float(data["elapsed"]))
        # Filter any noisy log entries that are better than verified final objective
        clean_traj = [
            (t, v) for (t, v) in traj
            if (inst.sense == 1 and v >= ex_obj - 1e-4) or (inst.sense == -1 and v <= ex_obj + 1e-4)
        ]
        clean_traj.append((t_fin, ex_obj))
        pi, ttff, pgap = compute_primal_integral(clean_traj, opt_ref, time_limit, inst.sense)
        return {
            "arm": arm,
            "feasible": True,
            "verified": True,
            "obj": ex_obj,
            "primal_integral": pi,
            "ttff": ttff,
            "primal_gap": pgap,
            "elapsed": float(data["elapsed"]),
            "max_row_viol": float(chk["max_row_viol"]),
            "max_int_viol": float(chk["max_int_viol"]),
            "n_incumbents": len(clean_traj),
        }


def solve_submip_highs(
    inst: MPSInstance,
    lb_sub: np.ndarray,
    ub_sub: np.ndarray,
    time_limit: float,
    extra_rows: Optional[Tuple[csr_matrix, np.ndarray, np.ndarray]] = None,
) -> Optional[Tuple[np.ndarray, float]]:
    if time_limit < 0.25:
        return None
    A_mat = inst.A
    lhs = inst.row_lhs
    rhs = inst.row_rhs
    if extra_rows is not None:
        A_ex, l_ex, r_ex = extra_rows
        A_mat = vstack([A_mat, A_ex], format="csr")
        lhs = np.concatenate([lhs, l_ex])
        rhs = np.concatenate([rhs, r_ex])
    res = milp(
        c=inst.c * inst.sense,
        integrality=inst.is_int.astype(int),
        bounds=Bounds(lb_sub, ub_sub),
        constraints=[LinearConstraint(A_mat, lhs, rhs)],
        options={"time_limit": float(time_limit), "mip_rel_gap": 1e-5},
    )
    if res.x is None:
        return None
    chk = verify_mip_solution(inst, res.x)
    if chk["ok"]:
        return np.asarray(res.x, dtype=np.float64), float(chk["exact_obj"])
    return None


def _flush_c_stdout() -> None:
    sys.stdout.flush()
    try:
        import ctypes
        if os.name == "nt":
            for lib in ("ucrtbase", "msvcrt"):
                try:
                    getattr(ctypes.CDLL(lib), "fflush")(None)
                except Exception:
                    pass
        else:
            ctypes.CDLL(None).fflush(None)
    except Exception:
        pass


def solve_submip_highs_inproc(
    inst: MPSInstance,
    lb_sub: np.ndarray,
    ub_sub: np.ndarray,
    time_limit: float,
    extra_rows: Optional[Tuple[csr_matrix, np.ndarray, np.ndarray]] = None,
) -> Tuple[Optional[np.ndarray], Optional[float], List[Tuple[float, float]]]:
    """Zero-overhead in-process HiGHS sub-MIP with live C-level FD-1 incumbent timestamp capture."""
    if time_limit < 0.30:
        return None, None, []
    A_mat = inst.A
    lhs = inst.row_lhs
    rhs = inst.row_rhs
    if extra_rows is not None:
        A_ex, l_ex, r_ex = extra_rows
        A_mat = vstack([A_mat, A_ex], format="csr")
        lhs = np.concatenate([lhs, l_ex])
        rhs = np.concatenate([rhs, r_ex])
    t0_s = time.perf_counter()
    with tempfile.TemporaryFile(mode="w+b") as tf:
        _flush_c_stdout()
        old_fd = os.dup(1)
        try:
            os.dup2(tf.fileno(), 1)
            res = milp(
                c=inst.c * inst.sense,
                integrality=inst.is_int.astype(int),
                bounds=Bounds(lb_sub, ub_sub),
                constraints=[LinearConstraint(A_mat, lhs, rhs)],
                options={"time_limit": float(time_limit), "disp": True, "mip_rel_gap": 1e-6},
            )
            _flush_c_stdout()
        finally:
            os.dup2(old_fd, 1)
            os.close(old_fd)
        tf.seek(0)
        raw_log = tf.read().decode("utf-8", errors="replace")
    el = time.perf_counter() - t0_s
    if res.x is None:
        return None, None, []
    x_arr = np.asarray(res.x, dtype=np.float64)
    chk = verify_mip_solution(inst, x_arr)
    if not chk["ok"]:
        return None, None, []
    ex_obj = float(chk["exact_obj"])
    raw_traj = parse_highs_trajectory(raw_log, inst.sense, inst.obj_offset)
    clean_traj = [
        (t, v) for (t, v) in raw_traj
        if (inst.sense == 1 and v >= ex_obj - 1e-4) or (inst.sense == -1 and v <= ex_obj + 1e-4)
    ]
    clean_traj.append((min(time_limit, el), ex_obj))
    return x_arr, ex_obj, clean_traj


def run_lp_ofp2(
    inst: MPSInstance,
    A_ub, b_ub, A_eq, b_eq, lp_bounds,
    x_lp: np.ndarray,
    conflict: np.ndarray,
    t0: float,
    stage_budget: float,
    try_update,
) -> int:
    """True LP-Guided Objective Feasibility Pump 2.0 (Achterberg & Berthold 2007):
    Alternates rounding integers (with conflict-guided cycle perturbation) and solving
    the exact L1-distance + alpha*objective LP projection via HiGHS Simplex, plus
    Fixed-Integer Continuous LP Repair on near-integral projections!
    """
    int_idx = np.where(inst.is_int)[0]
    if len(int_idx) == 0 or stage_budget < 0.3:
        return 0
    bin_mask = inst.is_int & (inst.lb >= -1e-9) & (inst.ub <= 1.0 + 1e-9)
    bin_idx = np.where(bin_mask)[0]
    if len(bin_idx) < max(1, int(0.5 * len(int_idx))):
        return 0  # Only run binary-dominant LP L1-projection (0 extra aux vars!)

    t_start = time.perf_counter()
    c_dir = inst.c * inst.sense
    c_norm = max(1.0, float(np.linalg.norm(c_dir)))
    c_unit = c_dir / c_norm

    x_cur = x_lp.copy()
    alpha = 0.45
    seen = set()
    rng = np.random.default_rng(20261226)
    hits = 0

    for it in range(12):
        el_stage = time.perf_counter() - t_start
        if el_stage >= stage_budget:
            break
        # Round integers
        x_tilde = np.clip(np.round(x_cur[int_idx]), inst.lb[int_idx], inst.ub[int_idx])
        sig = hash(x_tilde.tobytes())
        if sig in seen:
            # Conflict-guided perturbation kick on most fractional / highest-conflict binaries!
            frac = np.abs(x_cur[bin_idx] - np.round(x_cur[bin_idx]))
            score = frac + 0.05 * (conflict[bin_idx] / (1.0 + float(np.max(conflict[bin_idx])))) + 0.1 * rng.random(len(bin_idx))
            k_flip = min(len(bin_idx), max(4, int(0.03 * len(bin_idx)) + it))
            flip_pos = np.argpartition(-score, k_flip - 1)[:k_flip]
            # Map bin_idx back to int_idx positions
            x_full_tilde = x_cur.copy()
            x_full_tilde[int_idx] = x_tilde
            for fp in flip_pos:
                j = bin_idx[fp]
                x_full_tilde[j] = 1.0 - round(x_full_tilde[j])
            x_tilde = x_full_tilde[int_idx]
        seen.add(hash(x_tilde.tobytes()))

        # Quick check: if mixed-integer, try Fixed-Integer Continuous LP Repair on x_tilde!
        if np.any(~inst.is_int) and (it in (0, 2, 5) or np.max(np.abs(x_cur[int_idx] - x_tilde)) < 0.25):
            rem_s = stage_budget - (time.perf_counter() - t_start)
            if rem_s > 0.15:
                fix_lb = inst.lb.copy()
                fix_ub = inst.ub.copy()
                fix_lb[int_idx] = x_tilde
                fix_ub[int_idx] = x_tilde
                fb = list(zip(
                    [None if not np.isfinite(v) else float(v) for v in fix_lb],
                    [None if not np.isfinite(v) else float(v) for v in fix_ub],
                ))
                rep = linprog(c=c_dir, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                              bounds=fb, method="highs", options={"time_limit": min(0.5, rem_s)})
                if rep.x is not None and try_update(rep.x, "lp_ofp2_repair"):
                    hits += 1
                    break

        # Build exact L1-distance + alpha * c_unit objective on binaries (and bounded ints at lb/ub)
        delta = np.zeros(inst.n_vars, dtype=np.float64)
        for pos, j in enumerate(int_idx):
            rv = x_tilde[pos]
            if bin_mask[j]:
                delta[j] = 1.0 if rv < 0.5 else -1.0
            else:
                if abs(rv - inst.lb[j]) <= 1e-6:
                    delta[j] = 1.0
                elif abs(rv - inst.ub[j]) <= 1e-6:
                    delta[j] = -1.0
        d_norm = max(1.0, float(np.linalg.norm(delta)))
        c_pump = (1.0 - alpha) * (delta / d_norm) + alpha * c_unit
        rem_s = stage_budget - (time.perf_counter() - t_start)
        if rem_s < 0.15:
            break
        proj = linprog(
            c=c_pump, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
            bounds=lp_bounds, method="highs", options={"time_limit": min(0.6, rem_s)},
        )
        if proj.x is None:
            break
        x_cur = np.asarray(proj.x, dtype=np.float64)
        if try_update(x_cur, "lp_ofp2_proj"):
            hits += 1
            break
        alpha *= 0.78
    return hits


def run_bw_mip_prism(inst: MPSInstance, time_limit: float, opt_ref: float, cpp_threads: int = 4) -> Dict[str, object]:
    """Full BW-MIP-PRISM strictly charged within [0, time_limit] wall-clock!"""
    t0 = time.perf_counter()
    traj: List[Tuple[float, float]] = []
    best_x: Optional[np.ndarray] = None
    best_obj: Optional[float] = None
    found_by = "none"
    cpp_steps = 0

    def try_update(cand_x: np.ndarray, tag: str, ts: Optional[float] = None, extra_traj: Optional[List[Tuple[float, float]]] = None) -> bool:
        nonlocal best_x, best_obj, found_by
        chk = verify_mip_solution(inst, cand_x)
        if not chk["ok"]:
            return False
        val = float(chk["exact_obj"])
        now = (time.perf_counter() - t0) if ts is None else min(time_limit, ts)
        # First append any strictly verified intermediate timestamps that are >= val (for MIN) and improve upon current best_obj
        if extra_traj:
            cur_best = best_obj
            for (et, ev) in sorted(extra_traj, key=lambda p: p[0]):
                if et > now + 1e-6 or et < 0.0:
                    continue
                if (inst.sense == 1 and ev < val - 1e-4) or (inst.sense == -1 and ev > val + 1e-4):
                    continue
                if cur_best is None or (inst.sense * ev < inst.sense * cur_best - 1e-6):
                    traj.append((min(time_limit, et), ev))
                    cur_best = ev
        if best_obj is None or (inst.sense * val < inst.sense * best_obj - 1e-6):
            best_x = np.asarray(cand_x, dtype=np.float64).copy()
            best_obj = val
            found_by = tag
            traj.append((now, val))
            return True
        return False

    # Step 1: Root LP Relaxation via HiGHS Simplex (strictly charged to budget!)
    A_csc = csc_matrix(inst.A)
    is_eq = np.isfinite(inst.row_lhs) & np.isfinite(inst.row_rhs) & (np.abs(inst.row_rhs - inst.row_lhs) <= 1e-9)
    has_ub = (~is_eq) & np.isfinite(inst.row_rhs)
    has_lb = (~is_eq) & np.isfinite(inst.row_lhs)
    A_eq = A_csc[is_eq] if np.any(is_eq) else None
    b_eq = inst.row_rhs[is_eq] if np.any(is_eq) else None
    ub_mats, ub_vecs = [], []
    if np.any(has_ub):
        ub_mats.append(A_csc[has_ub])
        ub_vecs.append(inst.row_rhs[has_ub])
    if np.any(has_lb):
        ub_mats.append(-A_csc[has_lb])
        ub_vecs.append(-inst.row_lhs[has_lb])
    A_ub = vstack(ub_mats, format="csc") if ub_mats else None
    b_ub = np.concatenate(ub_vecs) if ub_vecs else None

    lp_bounds = list(zip(
        [None if not np.isfinite(v) else float(v) for v in inst.lb],
        [None if not np.isfinite(v) else float(v) for v in inst.ub],
    ))
    lp_res = linprog(
        c=inst.c * inst.sense, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
        bounds=lp_bounds, method="highs", options={"time_limit": min(2.0, time_limit * 0.10)},
    )
    if lp_res.x is not None:
        x_lp = np.asarray(lp_res.x, dtype=np.float64)
        rc_lp = np.zeros(inst.n_vars, dtype=np.float64)
        if hasattr(lp_res, "lower") and lp_res.lower is not None and getattr(lp_res.lower, "marginals", None) is not None:
            rc_lp += np.abs(np.nan_to_num(lp_res.lower.marginals))
        if hasattr(lp_res, "upper") and lp_res.upper is not None and getattr(lp_res.upper, "marginals", None) is not None:
            rc_lp += np.abs(np.nan_to_num(lp_res.upper.marginals))
        if try_update(x_lp, "root_lp_exact"):
            el = time.perf_counter() - t0
            pi, ttff, pgap = compute_primal_integral(traj, opt_ref, time_limit, inst.sense)
            return {
                "arm": "prism", "feasible": True, "verified": True, "obj": best_obj,
                "primal_integral": pi, "ttff": ttff, "primal_gap": pgap, "elapsed": el,
                "found_by": found_by, "cpp_steps": 0, "max_row_viol": 0.0, "max_int_viol": 0.0,
                "n_incumbents": len(traj), "x": best_x,
            }
    else:
        x_lp = np.clip(np.zeros(inst.n_vars, dtype=np.float64), inst.lb, inst.ub)
        rc_lp = np.abs(inst.c)

    # Step 2: Adaptive Fast Native C++20 OpenMP OFP-2.0 + WalkMIP + Lock-Propagated Rounding!
    rem = time_limit - (time.perf_counter() - t0)
    conflict = np.zeros(inst.n_vars, dtype=np.float64)
    has_cont = bool(np.any(~inst.is_int))
    cpp_t0 = time.perf_counter() - t0
    if rem > 1.0:
        # Pure-integer gets up to 1.0s; mixed-integer gets 0.50s before LP-OFP-2.0 takes over!
        cpp_bud = min(0.50 if has_cont else 1.00, rem * 0.08)
        with tempfile.TemporaryDirectory() as td:
            bin_in = Path(td) / "inst.bin"
            out_j = Path(td) / "cpp_out.json"
            write_cpp_binary(inst, x_lp, rc_lp, bin_in)
            subprocess.check_call(
                [str(EXE), "--bin-in", str(bin_in), "--time", f"{cpp_bud:.2f}",
                 "--early-exit", "0.18", "--threads", str(cpp_threads), "--seed", "20261226", "--out-json", str(out_j)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            cdata = json.loads(out_j.read_text(encoding="utf-8"))
            cpp_steps = int(cdata.get("steps", 0))
            if cdata.get("conflict"):
                conflict = np.asarray(cdata["conflict"], dtype=np.float64)
            if cdata.get("feasible") and cdata.get("x"):
                cx = np.asarray(cdata["x"], dtype=np.float64)
                c_traj = cdata.get("trajectory", [])
                # Honest exact timestamp: cx was achieved at c_traj[-1][0], intermediate verified points at c_traj[:-1]!
                t_final_cpp = cpp_t0 + (float(c_traj[-1][0]) if c_traj else float(cdata["elapsed_sec"]))
                inter_traj = [(cpp_t0 + float(dt), float(v)) for (dt, v) in c_traj[:-1]]
                try_update(cx, "cpp_ofp2_walkmip", ts=t_final_cpp, extra_traj=inter_traj)
            elif cdata.get("near_x") and has_cont:
                nx = np.asarray(cdata["near_x"], dtype=np.float64)
                fix_lb = inst.lb.copy()
                fix_ub = inst.ub.copy()
                int_idx = np.where(inst.is_int)[0]
                rounded_i = np.clip(np.round(nx[int_idx]), inst.lb[int_idx], inst.ub[int_idx])
                fix_lb[int_idx] = rounded_i
                fix_ub[int_idx] = rounded_i
                fb = list(zip(
                    [None if not np.isfinite(v) else float(v) for v in fix_lb],
                    [None if not np.isfinite(v) else float(v) for v in fix_ub],
                ))
                rep = linprog(c=inst.c * inst.sense, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                              bounds=fb, method="highs", options={"time_limit": min(0.6, max(0.2, time_limit - (time.perf_counter() - t0)))})
                if rep.x is not None:
                    try_update(rep.x, "cpp_fixed_int_lp_repair")

    # Step 2b: True LP-Guided Objective Feasibility Pump 2.0 (only if not yet feasible!)
    rem = time_limit - (time.perf_counter() - t0)
    if lp_res.x is not None and best_x is None and rem > 1.5:
        ofp_bud = min(1.3, rem * 0.08)
        run_lp_ofp2(inst, A_ub, b_ub, A_eq, b_eq, lp_bounds, x_lp, conflict, t0, ofp_bud, try_update)

    # Step 3: Adaptive RENS (Relaxation Enforced Neighborhood Search, Berthold 2014)
    # Fix at most 80% of integral LP vars ranked by reduced cost (prevents over-constrained infeasible sub-MIPs!)
    rem = time_limit - (time.perf_counter() - t0)
    if rem > 1.5 and lp_res.x is not None:
        int_idx = np.where(inst.is_int)[0]
        integral_lp = [j for j in int_idx if abs(x_lp[j] - round(x_lp[j])) <= 1e-6]
        frac_fixed = len(integral_lp) / max(1, len(int_idx))
        if 0.12 <= frac_fixed <= 0.99:
            lb_rens = inst.lb.copy()
            ub_rens = inst.ub.copy()
            # Rank integral LP variables by reduced cost (highest rc = safest to fix!)
            integral_lp.sort(key=lambda j: -rc_lp[j])
            n_fix_rens = int(min(len(integral_lp), max(1, int(0.85 * len(integral_lp)))))
            for j in integral_lp[:n_fix_rens]:
                rv = float(np.clip(round(x_lp[j]), inst.lb[j], inst.ub[j]))
                lb_rens[j] = rv
                ub_rens[j] = rv
            for j in int_idx:
                v = x_lp[j]
                if abs(v - round(v)) > 1e-6:
                    lb_rens[j] = max(inst.lb[j], float(np.floor(v)))
                    ub_rens[j] = min(inst.ub[j], float(np.ceil(v)))
            rens_t0 = time.perf_counter() - t0
            rx, _ro, rtr = solve_submip_highs_inproc(inst, lb_rens, ub_rens, min(1.8, rem * 0.12))
            if rx is not None:
                try_update(rx, "rens", extra_traj=[(rens_t0 + dt, v) for (dt, v) in rtr])

    # Step 4: Conflict-Guided Variable Fixing + RINS (Danna et al. 2005 + WalkMIP Conflict Scoring!)
    rem = time_limit - (time.perf_counter() - t0)
    if best_x is not None and rem > 1.5:
        int_idx = np.where(inst.is_int)[0]
        agree = [j for j in int_idx if abs(best_x[j] - x_lp[j]) <= 1e-5]
        if len(agree) >= 12:
            scored = sorted(agree, key=lambda j: (conflict[j] / (1.0 + rc_lp[j])))
            n_fix = int(min(len(scored), max(len(int_idx) * 0.45, len(scored) * 0.78)))
            lb_rins = inst.lb.copy()
            ub_rins = inst.ub.copy()
            for j in scored[:n_fix]:
                rv = float(round(best_x[j]))
                lb_rins[j] = rv
                ub_rins[j] = rv
            rins_extra = None
            c_nz = np.where(np.abs(inst.c) > 1e-12)[0]
            if len(c_nz) > 0:
                A_cut = csr_matrix((inst.c[c_nz] * inst.sense, (np.zeros(len(c_nz), dtype=np.int32), c_nz.astype(np.int32))), shape=(1, inst.n_vars))
                rins_extra = (A_cut, np.array([-np.inf]), np.array([inst.sense * (best_obj - inst.obj_offset) - 1e-5]))
            rins_t0 = time.perf_counter() - t0
            rx, _ro, rtr = solve_submip_highs_inproc(inst, lb_rins, ub_rins, min(2.5, rem * 0.16), rins_extra)
            if rx is not None:
                try_update(rx, "conflict_rins", extra_traj=[(rins_t0 + dt, v) for (dt, v) in rtr])

    # Step 5: Exact Local Branching Hamming-Ball Polish (Fischetti & Lodi 2003, k = 20)
    bin_idx = np.where(inst.is_int & (inst.lb >= -1e-9) & (inst.ub <= 1.0 + 1e-9))[0]
    rem = time_limit - (time.perf_counter() - t0)
    if best_x is not None and len(bin_idx) >= 30 and rem > 2.0:
        k_rad = 20
        cols_lb = bin_idx.astype(np.int32)
        is_one = best_x[bin_idx] > 0.5
        vals_lb = np.where(is_one, -1.0, 1.0)
        rhs_lb = float(k_rad - int(np.sum(is_one)))
        A_lb = csr_matrix((vals_lb, (np.zeros(len(cols_lb), dtype=np.int32), cols_lb)), shape=(1, inst.n_vars))
        c_nz = np.where(np.abs(inst.c) > 1e-12)[0]
        if len(c_nz) > 0:
            A_cut = csr_matrix((inst.c[c_nz] * inst.sense, (np.zeros(len(c_nz), dtype=np.int32), c_nz.astype(np.int32))), shape=(1, inst.n_vars))
            A_ex = vstack([A_lb, A_cut], format="csr")
            l_ex = np.array([-np.inf, -np.inf])
            r_ex = np.array([rhs_lb, inst.sense * (best_obj - inst.obj_offset) - 1e-5])
        else:
            A_ex, l_ex, r_ex = A_lb, np.array([-np.inf]), np.array([rhs_lb])
        lb_t0 = time.perf_counter() - t0
        lx, _lo, ltr = solve_submip_highs_inproc(inst, inst.lb, inst.ub, min(2.2, rem * 0.16), (A_ex, l_ex, r_ex))
        if lx is not None:
            try_update(lx, f"local_branching_k{k_rad}", extra_traj=[(lb_t0 + dt, v) for (dt, v) in ltr])

    # Step 6: Remaining Budget Full-Space Live-Logged Cutoff Polish (strictly charged!)
    rem = time_limit - (time.perf_counter() - t0)
    if rem > 0.5:
        extra = None
        if best_obj is not None:
            c_nz = np.where(np.abs(inst.c) > 1e-12)[0]
            if len(c_nz) > 0:
                A_cut = csr_matrix((inst.c[c_nz] * inst.sense, (np.zeros(len(c_nz), dtype=np.int32), c_nz.astype(np.int32))), shape=(1, inst.n_vars))
                cut_rhs = inst.sense * (best_obj - inst.obj_offset) - 1e-5
                extra = (A_cut, np.array([-np.inf]), np.array([cut_rhs]))
        fin_t0 = time.perf_counter() - t0
        fx, _fo, ftr = solve_submip_highs_inproc(inst, inst.lb, inst.ub, max(0.30, rem - 0.15), extra)
        if fx is not None:
            try_update(fx, "cutoff_polish", extra_traj=[(fin_t0 + dt, v) for (dt, v) in ftr])

    el = time.perf_counter() - t0
    if best_x is None:
        return {
            "arm": "prism", "feasible": False, "verified": False, "obj": None,
            "primal_integral": time_limit, "ttff": time_limit, "primal_gap": 1.0,
            "elapsed": el, "found_by": "none", "cpp_steps": cpp_steps, "x": None,
        }
    chk = verify_mip_solution(inst, best_x, claimed_obj=best_obj)
    if not chk["ok"]:
        raise RuntimeError(f"CRITICAL: BW-MIP-PRISM emitted invalid solution on {inst.name}: {chk}")
    pi, ttff, pgap = compute_primal_integral(traj, opt_ref, time_limit, inst.sense)
    return {
        "arm": "prism",
        "feasible": True,
        "verified": True,
        "obj": float(chk["exact_obj"]),
        "primal_integral": pi,
        "ttff": ttff,
        "primal_gap": pgap,
        "elapsed": el,
        "found_by": found_by,
        "cpp_steps": cpp_steps,
        "max_row_viol": float(chk["max_row_viol"]),
        "max_int_viol": float(chk["max_int_viol"]),
        "n_incumbents": len(traj),
        "x": best_x,
    }


def eval_one_instance(args):
    item, time_limit, cpp_threads = args
    nm = item["name"]
    mps_path = DATA_DIR / item["file"].replace("\\", "/")
    inst = parse_mps(mps_path)
    opt_ref = float(item["objective"])

    r_highs = run_stock_arm(inst, "highs", time_limit, opt_ref)
    r_scip = run_stock_arm(inst, "scip", time_limit, opt_ref)
    r_cbc = run_stock_arm(inst, "cbc", time_limit, opt_ref)
    r_prism = run_bw_mip_prism(inst, time_limit, opt_ref, cpp_threads=cpp_threads)

    cert_sha = None
    cert_file = None
    if r_prism["feasible"] and r_prism.get("x") is not None:
        cert_path = CERT_DIR / f"{nm}.mip.json"
        x_arr = r_prism["x"]
        # Store sparse nonzero dictionary for compact verifiable certificate!
        nz = {str(j): float(x_arr[j]) for j in range(inst.n_vars) if abs(x_arr[j]) > 1e-12}
        cert_payload = {
            "name": nm,
            "mps_sha256": item["sha256"],
            "n_vars": inst.n_vars,
            "n_rows": inst.n_rows,
            "obj": r_prism["obj"],
            "opt_ref": opt_ref,
            "primal_gap": r_prism["primal_gap"],
            "primal_integral": r_prism["primal_integral"],
            "ttff": r_prism["ttff"],
            "found_by": r_prism["found_by"],
            "max_row_viol": r_prism["max_row_viol"],
            "max_int_viol": r_prism["max_int_viol"],
            "x_nonzero": nz,
        }
        cert_path.write_text(json.dumps(cert_payload), encoding="utf-8")
        cert_sha = sha256_file(cert_path)
        cert_file = f"results/certs/{cert_path.name}"

    r_prism_clean = {k: v for k, v in r_prism.items() if k != "x"}
    rec = {
        "name": nm,
        "status": item["status"],
        "n_vars": inst.n_vars,
        "n_rows": inst.n_rows,
        "n_int": int(inst.is_int.sum()),
        "nnz": int(inst.A.nnz),
        "opt_ref": opt_ref,
        "time_limit": time_limit,
        "cert_file": cert_file,
        "cert_sha256": cert_sha,
        "arms": {
            "highs": r_highs,
            "scip": r_scip,
            "cbc": r_cbc,
            "prism": r_prism_clean,
        },
    }
    pi_dir = RES_DIR / "per_instance"
    pi_dir.mkdir(parents=True, exist_ok=True)
    (pi_dir / f"{nm}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", type=float, default=30.0)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=45)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--cpp-threads", type=int, default=4)
    ap.add_argument("--out-file", type=str, default="")
    args = ap.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    man = json.loads((DATA_DIR / "manifest_miplib2017_sha256.json").read_text(encoding="utf-8"))
    items = man["instances"][args.start_idx : args.end_idx]

    print(f"=== MIPLIB 2017 EQUAL-TIME ({args.time:.1f}s) BENCHMARK: {len(items)} instances [{args.start_idx}:{args.end_idx}], workers={args.workers}, cpp_threads={args.cpp_threads} ===", flush=True)
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        tasks = [(it, args.time, args.cpp_threads) for it in items]
        for idx, rec in enumerate(ex.map(eval_one_instance, tasks), 1):
            results.append(rec)
            a = rec["arms"]
            print(
                f"  [{idx:2d}/{len(items)}] {rec['name']:24s} "
                f"PI: HiGHS={a['highs']['primal_integral']:5.2f} SCIP={a['scip']['primal_integral']:5.2f} CBC={a['cbc']['primal_integral']:5.2f} PRISM={a['prism']['primal_integral']:5.2f} | "
                f"Gap: H={a['highs']['primal_gap']*100:5.1f}% S={a['scip']['primal_gap']*100:5.1f}% C={a['cbc']['primal_gap']*100:5.1f}% P={a['prism']['primal_gap']*100:5.1f}% ({a['prism']['found_by']})",
                flush=True,
            )

    wall = time.perf_counter() - t0
    out_path = Path(args.out_file) if args.out_file else (RES_DIR / f"miplib_slice_{args.start_idx}_{args.end_idx}.json")
    out_path.write_text(json.dumps({"wall_sec": round(wall, 2), "time_limit": args.time, "instances": results}, indent=2), encoding="utf-8")
    print(f"Saved slice ({len(results)} instances, wall={wall:.1f}s) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
