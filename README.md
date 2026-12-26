# BW-MIP-PRISM

**Clean-Room Native C++20/OpenMP Primal MILP Engine Evaluated on Official ZIB MIPLIB 2017 (45 Instances, Equal 30.0s Wall-Clock)**

**Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))  
**License:** MIT (code) / CC-BY-4.0 (report & benchmark certificates)

---

## Headline Equal-Time (`30.0 s`) Results on 45 Official ZIB `MIPLIB 2017` Instances

All four solver arms ran under a strictly equal `30.0 s` wall-clock cap on the exact same machine per instance (`[0:15]` Intel i9-13900HX, `[15:45]` 8-vCPU High-RAM CPU). Every emitted solution was independently verified on raw unscaled `.mps.gz` files (`<= 1e-6` tolerance; realized max row violation `2.79e-9`, max integrality violation `1.55e-8`).

| Solver Arm | Feasible (/45) | Mean Primal Integral `P(30s)` [s] | Shifted GeoMean PI (`s=1s`) [s] | Median PI [s] | Mean TTFF [s] | Mean Final Gap (%) | Common-Feasible (`35/45`) Mean PI [s] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BW-MIP-PRISM** | **44/45 (97.78%)** | **7.4442** | **4.2675** | **3.7477** | **3.2385** | **15.6469%** | **4.5495** |
| Stock HiGHS 1.12 | 41/45 (91.11%) | 9.9327 | 5.0923 | 3.9415 | 5.4822 | 21.3832% | 6.5940 |
| Stock SCIP | 40/45 (88.89%) | 9.2392 | 5.1221 | 5.3040 | 3.9111 | 24.7860% | 6.0313 |
| Stock CBC | 37/45 (82.22%) | 10.3951 | 5.7477 | 6.2969 | 7.3267 | 26.1357% | 5.3668 |

- **vs Stock SCIP (Paired Two-Sided Wilcoxon, N = 45):** Primal Integral **`29W-1T-15L` (`p = 1.7637e-02`, `-1.7950 s`)**, Final Primal Gap **`27W-10T-8L` (`p = 1.6235e-03`, `-9.1392 pp`)**.
- **vs Stock CBC (Paired Two-Sided Wilcoxon, N = 45):** Primal Integral **`30W-1T-14L` (`p = 1.2411e-03`, `-2.9509 s`)**, TTFF **`28W-1T-16L` (`p = 1.5423e-02`)**, Final Gap **`28W-6T-11L` (`p = 3.0914e-03`, `-10.4888 pp`)**.
- **vs Stock HiGHS 1.12:** `-2.4886 s` (`-25.1%`) Mean PI, `-16.2%` Shifted GeoMean PI, `-5.74 pp` Mean Gap (`16W-18T-11L` Gap `p = 0.2584`; `18W-1T-26L` PI `p = 0.6150` on `<1s` trivial instances vs 2x-10x gains on hard instances including `neos-3024952-loue` where `BW-MIP-PRISM` via `cpp_ofp2_walkmip` was the ONLY feasible solver out of all 4).

![BW-MIP-PRISM MIPLIB 2017 Dashboard](results/miplib_prism_dashboard.png)

## Quick Reproduction & Independent Certificate Verification

```bash
pip install -r requirements.txt
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_mip_prism.cpp -o bw_mip_prism
python fetch_miplib2017.py               # Downloads & SHA-256 verifies all 45 official ZIB .mps.gz files
pytest -v test_miplib_op16.py            # Replays all 44/44 persisted disk certificates against raw .mps.gz!
```

See [MIPLIB_2017_PRISM_REPORT.md](MIPLIB_2017_PRISM_REPORT.md) for the complete 45-instance table, honest disclosures, and 64-hex SHA-256 artifact manifest.
