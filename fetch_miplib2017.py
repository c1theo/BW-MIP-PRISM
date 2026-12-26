#!/usr/bin/env python3
"""Fetch & SHA-256 pin 45 official ZIB MIPLIB 2017 Benchmark .mps.gz instances
directly from miplib.zib.de/tag_benchmark.html + miplib2017-v26.solu + WebData/instances/.
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import time
import urllib.request
from pathlib import Path

from verify_miplib import parse_mps, sha256_file

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "official_data"
MPS_DIR = DATA_DIR / "mps"

ZIB_BENCH_HTML = "https://miplib.zib.de/tag_benchmark.html"
ZIB_SOLU_URL = "https://miplib.zib.de/downloads/miplib2017-v26.solu"
ZIB_MPS_BASE = "https://miplib.zib.de/WebData/instances/"


def fetch_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; MIPLIB-2017-Research/1.0)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> None:
    MPS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching official ZIB MIPLIB 2017 Benchmark table: {ZIB_BENCH_HTML}", flush=True)
    html_raw = fetch_bytes(ZIB_BENCH_HTML)
    (DATA_DIR / "tag_benchmark.html").write_bytes(html_raw)
    html = html_raw.decode("utf-8", errors="ignore")

    solu_raw = fetch_bytes(ZIB_SOLU_URL)
    (DATA_DIR / "miplib2017-v26.solu").write_bytes(solu_raw)
    solu_map = {}
    for ln in solu_raw.decode("utf-8", errors="replace").splitlines():
        toks = ln.split()
        if len(toks) >= 3 and toks[0] in ("=opt=", "=best="):
            solu_map[toks[1]] = (toks[0], float(toks[2]))

    trs = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S)
    cands = []
    for tr in trs[1:]:
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        if len(cells) < 12:
            continue
        nm, status = cells[0], cells[1].lower()
        if "infeas" in status:
            continue
        try:
            n_vars = int(cells[2])
            n_bin = int(cells[3])
            n_int = int(cells[4])
            n_cont = int(cells[5])
            n_cons = int(cells[6])
            n_nnz = int(cells[7])
            obj_str = cells[10].replace("*", "").strip()
            if obj_str in ("", "Infeasible", "Unbounded", "NA"):
                continue
            obj = float(obj_str)
        except Exception:
            continue
        if n_bin + n_int < 20:
            continue
        if not (100 <= n_vars <= 12000 and 30 <= n_cons <= 8000 and n_nnz <= 55000):
            continue
        opt_tag = "=opt="
        if nm in solu_map:
            opt_tag, obj = solu_map[nm]
        cands.append({
            "name": nm,
            "status": status,
            "opt_tag": opt_tag,
            "objective": obj,
            "variables": n_vars,
            "binaries": n_bin,
            "integers": n_int,
            "continuous": n_cont,
            "constraints": n_cons,
            "nonzeros": n_nnz,
            "tags": " ".join(cells[11].split()),
        })

    cands.sort(key=lambda x: (x["nonzeros"], x["name"]))
    print(f"Eligible tractable feasible MIPLIB 2017 Benchmark candidates: {len(cands)}", flush=True)
    if len(cands) < 45:
        raise RuntimeError(f"Expected >= 45 candidates, got {len(cands)}")

    # Stratify 45 instances evenly across the entire size/complexity spectrum (including easy/hard/open!)
    idxs = [int(round(i * (len(cands) - 1) / 44.0)) for i in range(45)]
    selected = [cands[i] for i in idxs]

    def download_and_parse(item):
        nm = item["name"]
        url = f"{ZIB_MPS_BASE}{nm}.mps.gz"
        dst = MPS_DIR / f"{nm}.mps.gz"
        if not dst.exists():
            dst.write_bytes(fetch_bytes(url, timeout=60))
        inst = parse_mps(dst)
        return {
            **item,
            "url": url,
            "file": f"mps/{nm}.mps.gz",
            "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
            "parsed_vars": inst.n_vars,
            "parsed_rows": inst.n_rows,
            "parsed_int": int(inst.is_int.sum()),
            "parsed_nnz": int(inst.A.nnz),
            "sense": inst.sense,
        }

    pinned = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for idx, rec in enumerate(ex.map(download_and_parse, selected), 1):
            pinned.append(rec)
            print(f"  [{idx:2d}/45] {rec['name']:24s} ({rec['status']:4s}) vars={rec['parsed_vars']:5d} rows={rec['parsed_rows']:4d} int={rec['parsed_int']:5d} nnz={rec['parsed_nnz']:5d} obj={rec['objective']:12.3f}", flush=True)

    man = {
        "source": "Official ZIB MIPLIB 2017 Benchmark Set (https://miplib.zib.de/tag_benchmark.html)",
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bench_html_sha256": sha256_file(DATA_DIR / "tag_benchmark.html"),
        "solu_sha256": sha256_file(DATA_DIR / "miplib2017-v26.solu"),
        "n_instances": len(pinned),
        "instances": pinned,
    }
    out = DATA_DIR / "manifest_miplib2017_sha256.json"
    out.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"\nVerified & pinned {len(pinned)}/45 official ZIB MIPLIB 2017 Benchmark instances -> {out}", flush=True)


if __name__ == "__main__":
    main()
