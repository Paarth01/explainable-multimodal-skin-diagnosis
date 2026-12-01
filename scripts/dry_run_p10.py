"""P10 dry runs (docs/p10_test_protocol.md §7 step 4). Every number they produce is in-sample and discarded.

  python scripts/dry_run_p10.py extraction   # (a) the test-extraction path on the first 20 validation images
  python scripts/dry_run_p10.py runner       # (b) the runner, with validation stand-ins for every test input

(a) The outputs must equal the matching rows of P9's committed validation features exactly, and the s256c224 CLS must
    pass the gate against dinov2_validation_embeddings.npy.
(b) First scripts/dry_run_test.py (unchanged P5 code) builds a stand-in P5 attempt on the validation partition in
    %TEMP%/p5_dry_run (about 30 min); then P9's committed validation features are copied in as the P10 test features
    and run_p10_test.run() runs end to end. A second attempt beside a copy of the first (without COMPLETE) then checks
    the crash rule for real. Neither step opens runs/p5_test/ or any real test file; the runner's own dry-run check
    refuses paths inside the repository and real test hashes. A record is written to %TEMP%/p10_dry_run_record.json.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from src.feature_extraction.dinov2_multiview import output_paths, sha256

P9_DIR = ROOT / "data" / "processed" / "HAM10000" / "image_features" / "p9"
DATA = ROOT / "data" / "processed" / "HAM10000"
VALIDATION_EMBEDDINGS_SHA256 = "89ee052ab74950706bd7aa7c4df4ba43a595b3076f9bc0d7279d967693454f44"  # provenance.md
P5_CODE = ["scripts/run_test.py", "scripts/dry_run_test.py", "src/evaluation/final_test.py", "src/data/dataset.py"]
N_EXTRACT = 20


def scratch(name: str) -> Path:
    base = Path(tempfile.gettempdir()) / name
    if base.exists():
        shutil.rmtree(base)  # our own scratch area from an earlier dry run
    return base


def extraction() -> None:
    import extract_p10_test_features as ex
    base = scratch("p10_dry_extract")
    index = DATA / "image_features" / "dinov2_validation_index.csv"
    src = ex.Source("test", index, sha256(index), DATA / "image_features" / "dinov2_validation_embeddings.npy",
                    VALIDATION_EMBEDDINGS_SHA256, limit=N_EXTRACT)  # validation images standing in as the test list
    manifests = ex.extract(src, base / "out", base / "progress", git_commit=None)
    for unit in ex.UNITS_TO_RUN:
        new = np.load(output_paths(base / "out", unit, "orig", "test")["features"])
        ref = np.load(output_paths(P9_DIR, unit, "orig", "validation")["features"])[:N_EXTRACT]
        if not np.array_equal(new, ref):
            sys.exit(f"DRY RUN (a) FAILED: {unit} differs from P9's committed validation features "
                     f"(max {float(np.abs(new - ref).max()):.3g})")
        print(f"{unit}: {N_EXTRACT} rows equal P9's committed validation features exactly")
    print(f"s256c224 CLS gate against dinov2_validation_embeddings.npy: {manifests['s256c224']['gate']}")
    print("DRY RUN (a) PASSED. Outputs are discarded.")


def runner() -> None:
    diff = subprocess.run(["git", "diff", "p5-approved", "--", *P5_CODE], cwd=ROOT, capture_output=True, text=True, check=True)
    if diff.stdout.strip():
        sys.exit("The P5 code differs from p5-approved; the stand-in P5 attempt would not be P5's pipeline.")
    import dry_run_test
    import run_p10_test as p10
    dry_run_test.main()  # stand-in P5 attempt on the validation partition: %TEMP%/p5_dry_run/{data,out}
    p5_base = Path(tempfile.gettempdir()) / "p5_dry_run"
    data, p5_attempt = p5_base / "data", p5_base / "out" / "attempt_1"
    fdst = data / "image_features" / "p10_test"
    fdst.mkdir()
    for unit in (p10.GATE_UNIT, p10.P9_UNIT):  # P9's committed validation features stand in for the P10 test features
        src, dst = output_paths(P9_DIR, unit, "orig", "validation"), output_paths(fdst, unit, "orig", "test")
        for kind in ("features", "index", "manifest"):
            shutil.copyfile(src[kind], dst[kind])
    m = json.loads(output_paths(fdst, p10.GATE_UNIT, "orig", "test")["manifest"].read_text(encoding="utf-8"))
    expected = {
        "test.csv": sha256(data / "test.csv"),
        "test_index": sha256(data / "image_features" / "dinov2_test_index.csv"),
        "test_embeddings": sha256(data / "image_features" / "dinov2_test_embeddings.npy"),
        "p5_lock_manifest": sha256(p5_attempt / "lock" / "lock_manifest.json"),
        "p5_results": sha256(p5_attempt / "results.json"),
        "p9_manifest": p10.REAL_EXPECTED["p9_manifest"],
        "p5_manifest": p10.REAL_EXPECTED["p5_manifest"],
    }
    cfg = lambda out: p10.Config("dry-run", data, out, p5_attempt, expected, feature_commits=m["git_commits"],
                                 feature_code_sha256=m["settings"]["code_sha256"], enforce_git=False)
    out = scratch("p10_dry_run")
    first = p10.run(cfg(out))
    # Crash rule: a second attempt beside a copy of the first (without COMPLETE) must reproduce its lock and results.
    second_out = scratch("p10_dry_run_crash_rule")
    shutil.copytree(first, second_out / "attempt_1", ignore=lambda _d, names: [n for n in names if n == "COMPLETE"])
    second = p10.run(cfg(second_out))
    log_text = (second / "log.txt").read_text(encoding="utf-8")
    result = json.loads((first / "results.json").read_text(encoding="utf-8"))
    gates = json.loads((first / "gates.json").read_text(encoding="utf-8"))
    checks = {
        "G1-G4 recorded and passed": set(gates) == {"G1", "G2", "G3", "G4"},
        "R1 passed": result["R1"]["passed"],
        "C1, decomposition, C2, recoded, per-model, member level present": all(
            k in result["secondary"] for k in ("C2", "recoded", "per_model_clean", "member_level"))
            and "decomposition" in result and "decision" in result["primary"],
        "crash rule compared M_P9.npz": "attempt_1/M_P9.npz:" in log_text and "reproduced exactly" in log_text,
        "crash rule compared M_P5_recoded.npz": "attempt_1/M_P5_recoded.npz:" in log_text,
        "crash rule compared results.json": "attempt_1/results.json reproduced exactly" in log_text,
    }
    record = Path(tempfile.gettempdir()) / "p10_dry_run_record.json"
    record.write_text(json.dumps({"first_attempt": str(first), "second_attempt": str(second), "checks": checks},
                                 indent=2), encoding="utf-8")
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}: {name}")
    if not all(checks.values()):
        sys.exit("DRY RUN (b) FAILED")
    print(f"\nDRY RUN (b) PASSED ({record}). Its numbers are meaningless (validation stand-in) and are discarded.")


if __name__ == "__main__":
    if sys.argv[1:] == ["extraction"]:
        extraction()
    elif sys.argv[1:] == ["runner"]:
        runner()
    else:
        sys.exit("usage: python scripts/dry_run_p10.py extraction|runner")
