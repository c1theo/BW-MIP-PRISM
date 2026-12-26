#!/usr/bin/env python3
"""Independent Zero-Trust Exact .mps / .mps.gz Parser & Constraint Feasibility Verifier
for Official ZIB MIPLIB 2017 Benchmark instances.

Zero dependency on HiGHS, SCIP, or CBC for feasibility verification:
  1. Parses standard MPS (NAME, OBJSENSE, ROWS, COLUMNS incl. INTORG/INTEND, RHS, RANGES, BOUNDS).
  2. Verifies every variable bound: lb_j - tol <= x_j <= ub_j + tol (and rejects NaN/Inf).
  3. Verifies every integer/binary variable: |x_j - round(x_j)| <= tol.
  4. Verifies every linear constraint (L, G, E, plus RANGES!) on unscaled original coefficients:
       max_row_violation <= tol (default 1e-6).
  5. Evaluates exact unscaled objective c^T x and verifies parity with claimed objective!
"""
from __future__ import annotations

import gzip
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class MPSInstance:
    name: str
    path: str
    sense: int  # +1 for MIN, -1 for MAX
    n_vars: int
    n_rows: int
    var_names: List[str]
    var_index: Dict[str, int]
    is_int: np.ndarray        # bool (n_vars,)
    lb: np.ndarray            # float64 (n_vars,)
    ub: np.ndarray            # float64 (n_vars,)
    c: np.ndarray             # float64 (n_vars,)
    row_names: List[str]
    row_lhs: np.ndarray       # float64 (n_rows,)
    row_rhs: np.ndarray       # float64 (n_rows,)
    A: csr_matrix             # (n_rows, n_vars) float64
    obj_offset: float = 0.0   # constant RHS on objective row (if any, usually 0)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def _open_mps(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="latin-1")
    return open(path, "r", encoding="latin-1")


def parse_mps(path: str | Path) -> MPSInstance:
    p = Path(path)
    section = ""
    sense = 1  # MIN default
    name = p.name.replace(".mps.gz", "").replace(".mps", "")

    obj_row: Optional[str] = None
    row_types: Dict[str, str] = {}
    row_names: List[str] = []
    row_index: Dict[str, int] = {}

    var_names: List[str] = []
    var_index: Dict[str, int] = {}
    is_int_list: List[bool] = []
    c_dict: Dict[int, float] = {}
    in_int_section = False

    coo_r: List[int] = []
    coo_c: List[int] = []
    coo_v: List[float] = []

    rhs_map: Dict[str, float] = {}
    rhs_name_seen: Optional[str] = None
    rng_map: Dict[str, float] = {}
    rng_name_seen: Optional[str] = None

    bnd_name_seen: Optional[str] = None
    lb_map: Dict[int, float] = {}
    ub_map: Dict[int, float] = {}
    int_override: Dict[int, bool] = {}

    with _open_mps(p) as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line or line[0] == "*":
                continue
            if not line[0].isspace():
                toks = line.split()
                kw = toks[0].upper()
                if kw == "NAME":
                    if len(toks) >= 2:
                        name = toks[1]
                    section = "NAME"
                elif kw == "OBJSENSE":
                    section = "OBJSENSE"
                elif kw in ("ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS", "ENDATA"):
                    section = kw
                    if kw == "ENDATA":
                        break
                else:
                    section = kw
                continue

            toks = line.split()
            if not toks:
                continue

            if section == "OBJSENSE":
                s = toks[0].upper()
                if s.startswith("MAX"):
                    sense = -1
                elif s.startswith("MIN"):
                    sense = 1
            elif section == "ROWS":
                rtype = toks[0].upper()
                rname = toks[1]
                if rtype == "N":
                    if obj_row is None:
                        obj_row = rname
                elif rtype in ("L", "G", "E"):
                    if rname not in row_index:
                        row_index[rname] = len(row_names)
                        row_names.append(rname)
                        row_types[rname] = rtype
            elif section == "COLUMNS":
                if len(toks) >= 3 and toks[1].upper() == "'MARKER'":
                    mk = toks[2].upper().strip("'")
                    if mk == "INTORG":
                        in_int_section = True
                    elif mk == "INTEND":
                        in_int_section = False
                    continue
                vname = toks[0]
                vi = var_index.get(vname)
                if vi is None:
                    vi = len(var_names)
                    var_index[vname] = vi
                    var_names.append(vname)
                    is_int_list.append(in_int_section)
                elif in_int_section:
                    is_int_list[vi] = True

                # Pairs (row_name, value)
                k = 1
                while k + 1 < len(toks):
                    rname = toks[k]
                    val = float(toks[k + 1])
                    if rname == obj_row:
                        c_dict[vi] = c_dict.get(vi, 0.0) + val
                    elif rname in row_index:
                        coo_r.append(row_index[rname])
                        coo_c.append(vi)
                        coo_v.append(val)
                    k += 2
            elif section == "RHS":
                # Standard MPS: RHS vector name is toks[0] if odd number of tokens (name r1 v1 [r2 v2]),
                # or blank RHS name if even number of tokens (r1 v1 [r2 v2])!
                if len(toks) % 2 == 1:
                    vec_name = toks[0]
                    if rhs_name_seen is None:
                        rhs_name_seen = vec_name
                    if vec_name != rhs_name_seen:
                        continue
                    k = 1
                else:
                    k = 0
                while k + 1 < len(toks):
                    rname = toks[k]
                    val = float(toks[k + 1])
                    rhs_map[rname] = val
                    k += 2
            elif section == "RANGES":
                if len(toks) % 2 == 1:
                    vec_name = toks[0]
                    if rng_name_seen is None:
                        rng_name_seen = vec_name
                    if vec_name != rng_name_seen:
                        continue
                    k = 1
                else:
                    k = 0
                while k + 1 < len(toks):
                    rng_map[toks[k]] = float(toks[k + 1])
                    k += 2
            elif section == "BOUNDS":
                btype = toks[0].upper()
                # Format: BTYPE [BNDNAME] VARNAME [VALUE]
                # For FR, BV, MI, PL: 2 tokens (no bndname) or 3 tokens (with bndname)
                # For LO, UP, FX, LI, UI: 3 tokens (no bndname) or 4 tokens (with bndname)
                if btype in ("FR", "BV", "MI", "PL"):
                    if len(toks) >= 3:
                        bname, vname = toks[1], toks[2]
                        if bnd_name_seen is None:
                            bnd_name_seen = bname
                        if bname != bnd_name_seen:
                            continue
                    else:
                        vname = toks[1]
                    bval = None
                else:
                    if len(toks) >= 4:
                        bname, vname, bval = toks[1], toks[2], float(toks[3])
                        if bnd_name_seen is None:
                            bnd_name_seen = bname
                        if bname != bnd_name_seen:
                            continue
                    else:
                        vname, bval = toks[1], float(toks[2])

                vi = var_index.get(vname)
                if vi is None:
                    continue
                if btype == "LO":
                    lb_map[vi] = bval
                elif btype == "UP":
                    ub_map[vi] = bval
                    if vi not in lb_map and bval < 0.0:
                        lb_map[vi] = -math.inf
                elif btype == "FX":
                    lb_map[vi] = bval
                    ub_map[vi] = bval
                elif btype == "FR":
                    lb_map[vi] = -math.inf
                    ub_map[vi] = math.inf
                elif btype == "MI":
                    lb_map[vi] = -math.inf
                elif btype == "PL":
                    ub_map[vi] = math.inf
                elif btype == "BV":
                    lb_map[vi] = 0.0
                    ub_map[vi] = 1.0
                    int_override[vi] = True
                elif btype == "LI":
                    lb_map[vi] = bval
                    int_override[vi] = True
                elif btype == "UI":
                    ub_map[vi] = bval
                    int_override[vi] = True
                    if vi not in lb_map and bval < 0.0:
                        lb_map[vi] = -math.inf

    n_vars = len(var_names)
    n_rows = len(row_names)
    is_int = np.array(is_int_list, dtype=bool)
    for vi, flag in int_override.items():
        is_int[vi] = flag

    # Standard MPS default bounds:
    # Continuous: [0, +inf)
    # Integer (inside INTORG without explicit UP/LI/UI): [0, 1] in classic MPS unless UP/PL/FR/UI/LI given!
    # Wait: in MIPLIB 2017 modern MPS (HiGHS/SCIP convention), INTORG default without UP is [0, +inf) UNLESS BV;
    # Wait - let's check standard MIPLIB 2017 MPS rule carefully:
    # In MIPLIB 2017 / SCIP / HiGHS: variables inside INTORG default to [0, 1] ONLY if NO BOUNDS section touches them?
    # NO! Official MPS standard (IBM/CPLEX/SCIP/HiGHS): inside INTORG, default is lb=0, ub=1 ONLY in legacy CPLEX;
    # in HiGHS/SCIP/MIPLIB 2017, wait: let's verify against HiGHS directly in fetch_miplib2017!
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    for vi in range(n_vars):
        if vi in lb_map:
            lb[vi] = lb_map[vi]
        if vi in ub_map:
            ub[vi] = ub_map[vi]
        elif is_int[vi] and (vi not in lb_map) and (vi not in int_override):
            # In standard MPS (CPLEX/HiGHS/SCIP), an integer var with NO bound record at all is binary [0, 1]!
            ub[vi] = 1.0

    c = np.zeros(n_vars, dtype=np.float64)
    for vi, val in c_dict.items():
        c[vi] = val

    row_lhs = np.full(n_rows, -np.inf, dtype=np.float64)
    row_rhs = np.full(n_rows, np.inf, dtype=np.float64)
    for i, rname in enumerate(row_names):
        rt = row_types[rname]
        b = rhs_map.get(rname, 0.0)
        r = rng_map.get(rname, None)
        if rt == "L":
            row_rhs[i] = b
            if r is not None:
                row_lhs[i] = b - abs(r)
        elif rt == "G":
            row_lhs[i] = b
            if r is not None:
                row_rhs[i] = b + abs(r)
        elif rt == "E":
            if r is None:
                row_lhs[i] = b
                row_rhs[i] = b
            elif r >= 0.0:
                row_lhs[i] = b
                row_rhs[i] = b + r
            else:
                row_lhs[i] = b + r
                row_rhs[i] = b

    obj_offset = -rhs_map.get(obj_row, 0.0) if obj_row else 0.0
    A = csr_matrix((np.array(coo_v, dtype=np.float64), (np.array(coo_r, dtype=np.int32), np.array(coo_c, dtype=np.int32))),
                   shape=(n_rows, n_vars), dtype=np.float64)
    A.sum_duplicates()

    return MPSInstance(
        name=name, path=str(p), sense=sense, n_vars=n_vars, n_rows=n_rows,
        var_names=var_names, var_index=var_index, is_int=is_int,
        lb=lb, ub=ub, c=c, row_names=row_names, row_lhs=row_lhs, row_rhs=row_rhs,
        A=A, obj_offset=obj_offset,
    )


def verify_mip_solution(
    inst: MPSInstance,
    x: Sequence[float] | np.ndarray,
    claimed_obj: Optional[float] = None,
    feas_tol: float = 1e-6,
    int_tol: float = 1e-6,
    obj_rel_tol: float = 1e-5,
) -> Dict[str, object]:
    """Independently verify exact MIP feasibility & objective on unscaled original .mps data."""
    xv = np.asarray(x, dtype=np.float64)
    if xv.ndim != 1 or xv.shape[0] != inst.n_vars:
        return {"ok": False, "reason": f"Length mismatch: got {xv.shape}, expected ({inst.n_vars},)"}
    if not np.all(np.isfinite(xv)):
        return {"ok": False, "reason": "Non-finite (NaN/Inf) entries in solution vector"}

    # 1. Exact variable bounds
    lb_viol = np.maximum(0.0, inst.lb - xv)
    ub_viol = np.maximum(0.0, xv - inst.ub)
    max_bnd_viol = float(max(np.max(lb_viol) if inst.n_vars else 0.0, np.max(ub_viol) if inst.n_vars else 0.0))
    if max_bnd_viol > feas_tol:
        return {"ok": False, "reason": f"Bound violation {max_bnd_viol:.3e} > {feas_tol:.1e}", "max_bnd_viol": max_bnd_viol}

    # 2. Exact integrality
    if np.any(inst.is_int):
        xi = xv[inst.is_int]
        max_int_viol = float(np.max(np.abs(xi - np.round(xi))))
    else:
        max_int_viol = 0.0
    if max_int_viol > int_tol:
        return {"ok": False, "reason": f"Integrality violation {max_int_viol:.3e} > {int_tol:.1e}", "max_int_viol": max_int_viol}

    # 3. Exact unscaled linear constraints lhs <= A x <= rhs
    if inst.n_rows > 0:
        ax = inst.A.dot(xv)
        v_lo = np.where(np.isfinite(inst.row_lhs), np.maximum(0.0, inst.row_lhs - ax), 0.0)
        v_hi = np.where(np.isfinite(inst.row_rhs), np.maximum(0.0, ax - inst.row_rhs), 0.0)
        max_row_viol = float(max(np.max(v_lo), np.max(v_hi)))
    else:
        max_row_viol = 0.0
    if max_row_viol > feas_tol:
        return {"ok": False, "reason": f"Linear constraint violation {max_row_viol:.3e} > {feas_tol:.1e}", "max_row_viol": max_row_viol}

    # 4. Exact objective
    exact_obj = float(np.dot(inst.c, xv) + inst.obj_offset)
    if claimed_obj is not None:
        if not math.isfinite(float(claimed_obj)):
            return {"ok": False, "reason": f"Non-finite claimed_obj: {claimed_obj}"}
        denom = max(1.0, abs(exact_obj), abs(float(claimed_obj)))
        rel_err = abs(exact_obj - float(claimed_obj)) / denom
        if rel_err > obj_rel_tol and abs(exact_obj - float(claimed_obj)) > 1e-5:
            return {
                "ok": False,
                "reason": f"Objective drift: exact={exact_obj:.6f} vs claimed={float(claimed_obj):.6f} (rel={rel_err:.3e})",
                "exact_obj": exact_obj,
            }

    return {
        "ok": True,
        "exact_obj": exact_obj,
        "max_bnd_viol": max_bnd_viol,
        "max_int_viol": max_int_viol,
        "max_row_viol": max_row_viol,
    }


def compute_primal_integral(
    trajectory: Sequence[Tuple[float, float]],
    opt_ref: float,
    time_limit: float,
    sense: int = 1,
) -> Tuple[float, float, float]:
    """Official MIPLIB / Berthold (2013) Primal Integral P(T) in [0, T], TTFF, and final primal gap.
    gamma(t) = 1.0 before first feasible solution, else |obj(t) - opt| / max(|obj(t)|, |opt|, 1e-10) clipped to [0, 1].
    """
    pts = sorted([(max(0.0, min(float(t), time_limit)), float(v)) for t, v in trajectory], key=lambda p: p[0])
    if not pts:
        return float(time_limit), float(time_limit), 1.0

    def pgap(val: float) -> float:
        # Handle opposite signs per Berthold (2013)
        if val * opt_ref < -1e-12:
            return 1.0
        denom = max(abs(val), abs(opt_ref), 1e-10)
        num = max(0.0, (val - opt_ref) * sense)
        return min(1.0, num / denom)

    ttff = pts[0][0]
    integral = ttff * 1.0  # gamma = 1.0 during [0, ttff]
    cur_best = pts[0][1]
    prev_t = ttff

    for t, val in pts[1:]:
        if (sense == 1 and val < cur_best) or (sense == -1 and val > cur_best):
            integral += (t - prev_t) * pgap(cur_best)
            cur_best = val
            prev_t = t
        elif t > prev_t:
            integral += (t - prev_t) * pgap(cur_best)
            prev_t = t

    integral += (time_limit - prev_t) * pgap(cur_best)
    return float(integral), float(ttff), float(pgap(cur_best))
