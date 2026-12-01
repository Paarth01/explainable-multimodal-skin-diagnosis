"""P10: the one-shot second test-set evaluation (docs/p10_test_protocol.md). Takes NO command-line options.

Before any label is read:
  environment and git guard -> G1 (the P9 ensemble reproduces its stored development predictions) -> G2 (P5 lock
  integrity) -> G3 (the saved P5 ensemble reproduces P5's locked test predictions) -> G4 (the P10 test features) ->
  label-free prediction and the prediction lock.
Then: read dx -> R1 (P5's published results reproduced) -> score -> results.json -> log the verdict -> COMPLETE.
No P9 metric is printed or written before results.json. scripts/dry_run_p10.py runs this pipeline with validation
stand-ins for every test input.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import torch

from src.baselines.image_baseline import CLASSES
from src.data.dataset import DATA_DIR, load_dev, load_folds
from src.data.p9_features import with_feature_set
from src.evaluation.final_test import (B, P5_BOOT_SEED, arm_scores, bootstrap_weights, load_test_inputs,
                                       load_test_labels, paired, sha256_file)
from src.evaluation.metrics import SCALAR_METRICS, evaluate
from src.feature_extraction.dinov2_multiview import DIM, GATE_TOL, ids_sha256, output_paths
from src.models.ensemble import Ensemble
from src.training.cv import environment
from src.training.fusion_experiments import SESOI, decide
from src.training.trainer import predict_proba
from extract_p10_test_features import CODE_FILES as EXTRACTOR_CODE_FILES
from run_p8_addendum import recode  # the prototype's default recoding, as evaluated in the P8 addendum
from run_test import Tee, array_hash, check_previous_locks, check_previous_results, new_attempt_dir  # P5, unchanged

APPROVED_TAG = "p10-approved"  # after a gate failure, a reviewed fix is tagged p10-approved-fix<n> and this is updated
FEATURE_TAG = "p10-approved"  # the extraction commit G4 requires; changed only if a reviewed fix re-extracts the features
OUT_SUBDIR = "runs/p10_test"
FEATURE_SUBDIR = "data/processed/HAM10000/image_features/p10_test"
P9_ENSEMBLE = ROOT / "artifacts" / "attention_maskaug_ensemble_p9"
P5_ENSEMBLE = ROOT / "artifacts" / "attention_ensemble"
P9_OOF = ROOT / "runs" / "p9_improvement" / "F5_R4" / "attention_maskaug" / "predictions.npz"
P9_FEATURE_SET, P9_UNIT, GATE_UNIT = "F5", "s518c518", "s256c224"
EXPECTED_ENV = {"python": "3.12.7", "torch": "2.15.0+cpu", "sklearn": "1.9.1", "numpy": "2.5.5", "pandas": "3.1.1"}
THREADS, SEEDS, N_FOLDS = 4, (0, 1, 2), 5
METRICS = ("balanced_accuracy", "macro_f1")
P5_LOCK_FILES = {"M_P5": "dinov2__attention.npz", "M_P5m": "dinov2__attention_maskaug.npz"}
P5_RESULT_ARMS = {"M_P5": "dinov2/attention", "M_P5m": "dinov2/attention_maskaug"}
MEMBER_KEYS = [(k, s) for k in range(N_FOLDS) for s in SEEDS]
REAL_EXPECTED = {
    "test.csv": "c52154e4c509c3a0a55b0573716364e0f9773232fc2fe36740534d1c78c9f63f",
    "test_index": "3ab49d70308c3c3d231bab381c730e9cc6ef66dbc95a8920c37f4b3001647cff",
    "test_embeddings": "f7140031c515ff43ba8fcf13aa04f023de6f28558efd24e72b80877037034f11",
    "p5_lock_manifest": "231c7046109c79b6aeca933e899ef0d08076485b72b4de4aec58a1b435e55b96",
    "p5_results": "85ac8187aae5e3f6aa2973a4522a536834a9465f2285e91178056c3aa7968674",
    "p9_manifest": "9a55bb4d71725554016bb7d730c9a8aea1df841b5335805eddaacd3dfbe25f44",
    "p5_manifest": "c2d6e22ba6093eddc22e3e9729498c1d7da68408c565ba3dbd352d7157d14d11",
}


@dataclass
class Config:
    label: str  # "real" or "dry-run"
    data_dir: Path  # test.csv, image_features/dinov2_test_*, image_features/p10_test/
    out_root: Path
    p5_attempt: Path  # the P5 attempt whose lock and results.json are reproduced
    expected: dict  # SHA-256 per key of REAL_EXPECTED
    feature_commits: list | None  # None: [the FEATURE_TAG commit] (real run)
    feature_code_sha256: dict | None  # None: the extractor files as committed at FEATURE_TAG (real run)
    enforce_git: bool


class GateFailure(RuntimeError):
    pass


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def check_environment(enforce_venv: bool) -> dict:
    import sklearn
    got = {"python": sys.version.split()[0], "torch": torch.__version__, "sklearn": sklearn.__version__,
           "numpy": np.__version__, "pandas": pd.__version__}
    if got != EXPECTED_ENV:
        sys.exit(f"Refusing to run: environment {got} differs from P5's and the artifacts' {EXPECTED_ENV}.")
    if torch.get_num_threads() != THREADS:
        sys.exit(f"Refusing to run: {torch.get_num_threads()} torch threads, expected {THREADS}.")
    if enforce_venv and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        sys.exit("Refusing to run: use .venv/Scripts/python.exe.")
    return {**got, "torch_threads": THREADS}


def guard_git() -> str:
    """The approved commit: the tag must be an ancestor of HEAD, every later commit may touch only the P10 test
    features, the working tree must be clean outside runs/p10_test, and no completed attempt may exist in any
    commit (D3)."""
    try:
        tagged = git("rev-parse", f"{APPROVED_TAG}^{{commit}}")
    except subprocess.CalledProcessError:
        sys.exit(f"Refusing to run: tag {APPROVED_TAG!r} does not exist.")
    if subprocess.run(["git", "merge-base", "--is-ancestor", tagged, "HEAD"], cwd=ROOT).returncode != 0:
        sys.exit(f"Refusing to run: {APPROVED_TAG} is not an ancestor of HEAD.")
    changed = git("log", "--no-renames", "--format=", "--name-only", f"{tagged}..HEAD").splitlines()
    changed += git("diff", "--no-renames", "--name-only", tagged, "HEAD").splitlines()  # also catches merge commits
    outside = sorted({p for p in changed if p.strip() and not p.startswith(FEATURE_SUBDIR + "/")})
    if outside:
        sys.exit(f"Refusing to run: commits after {APPROVED_TAG} touch paths outside {FEATURE_SUBDIR}: {outside[:5]}. "
                 "Attempt folders are committed only with the results or with a fix commit and its new tag (§7).")
    if git("status", "--porcelain", "--untracked-files=all", "--", ".", f":(exclude){OUT_SUBDIR}"):
        sys.exit(f"Refusing to run: the working tree is not clean outside {OUT_SUBDIR}.")
    if git("log", "--all", "--format=%H", "--", f":(glob){OUT_SUBDIR}/*/COMPLETE"):
        sys.exit("Refusing to run: a completed P10 attempt exists in the history; the test split is not used again (D3).")
    return tagged


def blob_sha256(ref: str, path: str) -> str:
    """SHA-256 of a file's bytes as committed at `ref` (raw bytes: .gitattributes is `* -text`)."""
    return hashlib.sha256(subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True,
                                         check=True).stdout).hexdigest()


def feature_provenance(cfg: Config) -> tuple[list, dict]:
    """The extraction commit and extractor code hashes G4 requires."""
    if cfg.feature_commits is not None and cfg.feature_code_sha256 is not None:
        return cfg.feature_commits, cfg.feature_code_sha256
    return ([git("rev-parse", f"{FEATURE_TAG}^{{commit}}")],
            {f: blob_sha256(FEATURE_TAG, f) for f in EXTRACTOR_CODE_FILES})


def refuse_if_complete(out_root: Path) -> None:
    done = sorted(Path(out_root).glob("attempt_*/COMPLETE"))
    if done:
        sys.exit(f"Refusing to run: {done[0].parent.name} is complete; the test split is not used again (D3).")


def check_dry_run_isolation(cfg: Config) -> None:
    """A dry run must not touch the repository's P5 record, its data or its P10 output folder, and must not expect
    any real test file (every file read is verified against cfg.expected)."""
    root = ROOT.resolve()
    inside = [str(p) for p in (cfg.data_dir, cfg.out_root, cfg.p5_attempt) if Path(p).resolve().is_relative_to(root)]
    if inside:
        sys.exit(f"Refusing to dry-run: these paths are inside the repository: {inside}")
    real = [k for k in ("test.csv", "test_index", "test_embeddings", "p5_lock_manifest", "p5_results")
            if cfg.expected.get(k) == REAL_EXPECTED[k]]
    if real:
        sys.exit(f"Refusing to dry-run: real test hashes are expected for {real}")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise GateFailure(message)


# ------------------------------------------------------------------------------ gates before any label
def load_ensemble(path: Path, expected_manifest_sha: str, img_dim: int) -> Ensemble:
    require(sha256_file(path / "manifest.json") == expected_manifest_sha, f"{path.name}/manifest.json changed")
    ens = Ensemble(path)  # verifies every other file against the manifest
    require(sorted(ens.members) == MEMBER_KEYS, f"{path.name}: members {sorted(ens.members)}")
    require(ens.manifest["config"]["img_dim"] == img_dim, f"{path.name}: img_dim {ens.manifest['config']['img_dim']}")
    return ens


def gate_g1(p9: Ensemble) -> list:
    """Each P9 member reproduces its stored out-of-fold development predictions through the test path."""
    pipe = p9.manifest["pipeline"]
    require(pipe["feature_set"] == P9_FEATURE_SET and pipe["unit"] == P9_UNIT, f"P9 pipeline {pipe}")
    dev, _ = with_feature_set(load_dev(), P9_FEATURE_SET)
    folds = load_folds(dev)
    with np.load(P9_OOF, allow_pickle=False) as z:
        stored = {k: z[k] for k in ("seed", "fold", "image_id", "proba")}
    gate = []
    for k, s in MEMBER_KEYS:
        idx = np.flatnonzero(folds == k)
        m = (stored["seed"] == s) & (stored["fold"] == k)
        same = stored["image_id"][m].tolist() == dev.image_id[idx].astype(str).tolist()
        got = predict_proba(p9.members[(k, s)], p9.member_inputs(k, dev.x_img[idx], dev.meta.iloc[idx])).astype(np.float32)
        equal = same and got.shape == stored["proba"][m].shape and np.array_equal(got, stored["proba"][m])
        diff = float(np.abs(got - stored["proba"][m]).max()) if same and got.shape == stored["proba"][m].shape else None
        gate.append({"fold": k, "seed": s, "same_ids": same, "max_abs_diff_float32": diff, "passed": bool(equal)})
    return gate  # the caller records it, then requires every member to pass


def gate_g2(cfg: Config) -> tuple[dict, list, dict]:
    """P5 lock integrity; returns the locked arrays P10 uses and P5's image order."""
    lock = Path(cfg.p5_attempt) / "lock"
    require(sha256_file(lock / "lock_manifest.json") == cfg.expected["p5_lock_manifest"], "P5 lock manifest changed")
    manifest = json.loads((lock / "lock_manifest.json").read_text(encoding="utf-8"))
    bad = [f for f, h in manifest["files"].items() if sha256_file(lock / f) != h]
    require(not bad, f"P5 lock files changed: {bad}")
    require(sha256_file(lock / "test_image_ids.csv") == manifest["test_image_ids.csv"], "P5 test_image_ids.csv changed")
    require(sha256_file(Path(cfg.p5_attempt) / "results.json") == cfg.expected["p5_results"], "P5 results.json changed")
    keys = ["ensemble/clean"] + [f"member/clean/f{k}_s{s}" for k, s in MEMBER_KEYS]
    arrays = {}
    for name, fname in P5_LOCK_FILES.items():
        with np.load(lock / fname, allow_pickle=False) as z:
            arrays[name] = {key: z[key] for key in keys}
        mismatched = [key for key, a in arrays[name].items() if array_hash(a) != manifest["arrays"][fname][key]]
        require(not mismatched, f"P5 {fname}: arrays differ from the lock manifest: {mismatched[:3]}")
    ids = pd.read_csv(lock / "test_image_ids.csv", dtype={"image_id": str})["image_id"].tolist()
    return arrays, ids, {"lock_manifest_sha256": cfg.expected["p5_lock_manifest"], "files_checked": len(manifest["files"])}


def load_inputs(cfg: Config) -> tuple[pd.DataFrame, np.ndarray]:
    """Label-free test metadata and the committed 224-px CLS, in test.csv order, after their hashes are checked."""
    for key, rel in (("test.csv", "test.csv"), ("test_index", "image_features/dinov2_test_index.csv"),
                     ("test_embeddings", "image_features/dinov2_test_embeddings.npy")):
        require(sha256_file(Path(cfg.data_dir) / rel) == cfg.expected[key], f"{rel} does not match its expected SHA-256")
    return load_test_inputs(cfg.data_dir, "dinov2")


def gate_g3(p5: Ensemble, x224: np.ndarray, meta: pd.DataFrame, locked: dict) -> list:
    """The saved P5 ensemble reproduces P5's locked clean test predictions exactly."""
    got = p5.member_proba(x224, meta)
    gate = []
    for k, s in MEMBER_KEYS:
        want = locked[f"member/clean/f{k}_s{s}"]
        equal = got[(k, s)].dtype == want.dtype and np.array_equal(got[(k, s)], want)
        diff = float(np.abs(got[(k, s)] - want).max()) if got[(k, s)].shape == want.shape else None
        gate.append({"fold": k, "seed": s, "max_abs_diff": diff, "passed": bool(equal)})
    return gate  # the caller records it, then requires every member to pass


def require_all(gate: list, name: str) -> None:
    failed = [(g["fold"], g["seed"], g.get("max_abs_diff", g.get("max_abs_diff_float32"))) for g in gate if not g["passed"]]
    require(not failed, f"{name} failed for (fold, seed, max |diff|): {failed}")


def gate_g4(cfg: Config, ids: list, x224: np.ndarray, commits: list, code: dict) -> tuple[np.ndarray, dict]:
    """The P10 test features: files match their manifests, they were extracted at `commits` with extractor code
    `code`, their image list is the pinned test index's, and the s256c224 CLS reproduces the committed embeddings.
    Returns the 518-px features aligned to `ids`."""
    fdir = Path(cfg.data_dir) / "image_features" / "p10_test"
    index_ids = (pd.read_csv(Path(cfg.data_dir) / "image_features" / "dinov2_test_index.csv",
                             usecols=["row_index", "image_id"], dtype={"image_id": str})
                 .sort_values("row_index")["image_id"].tolist())
    require(set(index_ids) == set(ids) and len(index_ids) == len(ids), "the test index and the test metadata differ")
    feats, record = {}, {}
    for unit in (GATE_UNIT, P9_UNIT):
        paths = output_paths(fdir, unit, "orig", "test")
        m = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        require(sha256_file(paths["features"]) == m["features_sha256"], f"{unit}: features differ from the manifest")
        require(sha256_file(paths["index"]) == m["index_sha256"], f"{unit}: index differs from the manifest")
        unit_ids = pd.read_csv(paths["index"], usecols=["row_index", "image_id"], dtype={"image_id": str})["image_id"].tolist()
        require(unit_ids == index_ids and m["ids_sha256"] == ids_sha256(index_ids), f"{unit}: image list differs")
        require(m["git_commits"] == commits, f"{unit}: extracted at {m['git_commits']}, expected {commits}")
        require(m["settings"]["code_sha256"] == code, f"{unit}: extractor code differs from the approved code")
        arr = np.load(paths["features"])
        require(arr.shape == (len(ids), DIM) and np.isfinite(arr).all(), f"{unit}: shape {arr.shape} or non-finite")
        pos = {i: r for r, i in enumerate(unit_ids)}
        feats[unit] = arr[[pos[i] for i in ids]]
        record[unit] = {"manifest_gate": m.get("gate"), "features_sha256": m["features_sha256"]}
    recorded = (record[GATE_UNIT]["manifest_gate"] or {}).get("max_abs_diff_cls")
    recomputed = float(np.abs(feats[GATE_UNIT][:, :DIM // 2] - x224).max())
    require(recorded is not None and recorded <= GATE_TOL and recomputed <= GATE_TOL,
            f"CLS gate: recorded {recorded}, recomputed {recomputed} (tolerance {GATE_TOL})")
    record["cls_gate_recomputed_max_abs_diff"] = recomputed
    return feats[P9_UNIT], record


# ------------------------------------------------------------------------------ prediction lock
def ensemble_mean(member: dict) -> np.ndarray:
    return np.mean([member[key] for key in MEMBER_KEYS], axis=0)  # fixed (fold, seed) order, as P5


def predict_and_lock(attempt: Path, ids: list, meta: pd.DataFrame, x518: np.ndarray, x224: np.ndarray,
                     p9: Ensemble, p5: Ensemble) -> dict:
    lock = attempt / "lock"
    lock.mkdir()
    pd.DataFrame({"image_id": ids}).to_csv(lock / "test_image_ids.csv", index=False)
    rec = recode(meta)
    files = {"M_P9.npz": {}, "M_P5_recoded.npz": {}}
    for cond, m in (("clean", meta), ("recoded", rec)):
        member = p9.member_proba(x518, m)
        files["M_P9.npz"].update({f"member/{cond}/f{k}_s{s}": member[(k, s)] for k, s in MEMBER_KEYS})
        files["M_P9.npz"][f"ensemble/{cond}"] = ensemble_mean(member)
    member = p5.member_proba(x224, rec)
    files["M_P5_recoded.npz"].update({f"member/recoded/f{k}_s{s}": member[(k, s)] for k, s in MEMBER_KEYS})
    files["M_P5_recoded.npz"]["ensemble/recoded"] = ensemble_mean(member)
    manifest = {"test_image_ids.csv": sha256_file(lock / "test_image_ids.csv"), "files": {}, "arrays": {}}
    for fname, arrays in files.items():
        np.savez_compressed(lock / fname, **arrays)
        manifest["files"][fname] = sha256_file(lock / fname)
        manifest["arrays"][fname] = {k: array_hash(v) for k, v in arrays.items()}
    (lock / "lock_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"lock manifest SHA-256 {sha256_file(lock / 'lock_manifest.json')}")
    for line in check_previous_locks(attempt, manifest) or ["no earlier attempt locked predictions"]:
        log(f"crash-rule check: {line}")
    return files


# ------------------------------------------------------------------------------ scoring (after the lock)
def reproduce_p5(p5_clean: dict, y: np.ndarray, groups: np.ndarray, weights: np.ndarray, p5_results: dict) -> dict:
    """R1: P5's published clean balanced accuracy and macro-F1 (estimates and CIs) from its locked arrays."""
    report = {"n_images": int(len(y)) == p5_results["n_images"], "n_lesions": int(len(set(groups))) == p5_results["n_lesions"]}
    values = {}  # P5-only numbers, kept for diagnosis
    for name, arm in P5_RESULT_ARMS.items():
        s = arm_scores(p5_clean[name], y, weights)
        for metric in METRICS:
            want = p5_results["per_arm"][arm]["clean"][metric]
            got = {"estimate": float(s["point"][metric]), "ci95": np.percentile(s["boot"][metric], [2.5, 97.5]).tolist()}
            report[f"{name}/{metric}"] = got == want
            values[f"{name}/{metric}"] = {"got": got, "want": want}
    report["passed"] = all(report.values())  # booleans only
    report["values"] = values
    return report


def compare(scores: dict, a: str, b: str, primary: bool = False) -> dict:
    rows = {}
    for metric in METRICS:
        r = paired(float(scores[a]["point"][metric]), float(scores[b]["point"][metric]),
                   scores[a]["boot"][metric], scores[b]["boot"][metric])
        # one primary comparison: Holm p = p; secondary comparisons are uncorrected (None, as in P5)
        r.update(a=a, b=b, metric=metric, p_holm=r["p_value"] if primary else None)
        rows[metric] = r
    return rows


def fold_differences(y: np.ndarray, members_a: dict, members_b: dict, ensemble_diff: dict) -> dict:
    out = {}
    for metric in METRICS:
        diffs = [float(np.mean([SCALAR_METRICS[metric](y, members_a[(k, s)]) - SCALAR_METRICS[metric](y, members_b[(k, s)])
                                for s in SEEDS])) for k in range(N_FOLDS)]
        out[metric] = {"fold_level_member_differences": diffs,
                       "folds_with_same_sign_as_ensemble": int(sum(np.sign(d) == np.sign(ensemble_diff[metric]) for d in diffs))}
    return out


def primary_metrics(s: dict) -> dict:
    return {m: {"estimate": float(s["point"][m]), "ci95": np.percentile(s["boot"][m], [2.5, 97.5]).tolist()} for m in METRICS}


def describe(proba: np.ndarray, s: dict, y: np.ndarray) -> dict:
    """Secondary item 3 (closed list): BA and macro-F1 with CIs, accuracy, macro AUROC, ECE, Brier, the confusion
    matrix and per-class recall with CIs."""
    full = evaluate(y, proba)
    entry = primary_metrics(s)
    entry["ensemble_full_metrics"] = {k: full[k] for k in ("accuracy", "macro_auroc", "ece", "brier", "confusion_matrix")}
    entry["per_class_recall"] = {c: {"estimate": float(s["point"]["recall"][i]),
                                     "ci95": np.nanpercentile(s["boot"]["recall"][:, i], [2.5, 97.5]).tolist()}
                                 for i, c in enumerate(CLASSES)}
    return entry


def member_level(y: np.ndarray, members: dict) -> dict:
    vals = {m: [SCALAR_METRICS[m](y, members[key]) for key in MEMBER_KEYS] for m in METRICS}
    return {m: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for m, v in vals.items()}


def score(y: np.ndarray, groups: np.ndarray, p9_files: dict, p5_locked: dict, p5_results: dict, n_unknown: int) -> dict:
    """Everything after the labels are read. Raises GateFailure if R1 fails, before any P9 metric is computed."""
    weights = bootstrap_weights(groups)  # P5_BOOT_SEED: P5's resamples
    r1 = reproduce_p5({n: p5_locked[n]["ensemble/clean"] for n in P5_LOCK_FILES}, y, groups, weights, p5_results)
    if not r1["passed"]:
        raise GateFailure(f"R1 failed: {r1}")
    p9 = p9_files["M_P9.npz"]
    clean = {"M_P9": p9["ensemble/clean"], "M_P5": p5_locked["M_P5"]["ensemble/clean"],
             "M_P5m": p5_locked["M_P5m"]["ensemble/clean"]}
    S = {name: arm_scores(p, y, weights) for name, p in clean.items()}
    c1, c2, known = compare(S, "M_P9", "M_P5", primary=True), compare(S, "M_P9", "M_P5m"), compare(S, "M_P5m", "M_P5")
    decision = decide(c1)
    members = {"M_P9": {key: p9[f"member/clean/f{key[0]}_s{key[1]}"] for key in MEMBER_KEYS},
               **{n: {key: p5_locked[n][f"member/clean/f{key[0]}_s{key[1]}"] for key in MEMBER_KEYS} for n in P5_LOCK_FILES}}
    md = lambda rows: {m: rows[m]["mean_difference"] for m in METRICS}
    rec = {"M_P9": p9_files["M_P9.npz"]["ensemble/recoded"], "M_P5": p9_files["M_P5_recoded.npz"]["ensemble/recoded"]}
    S_rec = {name: arm_scores(p, y, weights) for name, p in rec.items()}
    return {
        "primary": {"comparison": "M_P9 - M_P5 (clean)", "decision": decision, **c1,
                    "member_level": fold_differences(y, members["M_P9"], members["M_P5"], md(c1))},
        "decomposition": {"identity": "C1 = (M_P5m - M_P5) + C2, exactly (same images and resamples)",
                          "known_from_P5__M_P5m_minus_M_P5": known, "C2__M_P9_minus_M_P5m": c2,
                          "max_abs_identity_error": max(abs(c1[m]["mean_difference"] - known[m]["mean_difference"]
                                                            - c2[m]["mean_difference"]) for m in METRICS)},
        "default_rule_D2": {"rule": "revert to M_P5 only if C1 is 'worse'; otherwise keep M_P9",
                            "outcome": "revert to M_P5" if decision == "worse" else "keep M_P9"},
        "secondary": {
            "C2": {**c2, "member_level": fold_differences(y, members["M_P9"], members["M_P5m"], md(c2))},
            "recoded": {"n_images_with_unknown_sex_or_site": n_unknown,
                        "M_P9": primary_metrics(S_rec["M_P9"]), "M_P5": primary_metrics(S_rec["M_P5"]),
                        "M_P9_minus_M_P5": compare(S_rec, "M_P9", "M_P5")},
            "per_model_clean": {name: describe(clean[name], S[name], y) for name in clean},
            "member_level": {name: member_level(y, members[name]) for name in ("M_P9", "M_P5")},
        },
        "R1": r1, "n_images": int(len(y)), "n_lesions": int(len(set(groups))), "B": B, "P5_BOOT_SEED": P5_BOOT_SEED,
        "sesoi": SESOI,
    }


# ------------------------------------------------------------------------------ driver
def run(cfg: Config) -> Path:
    torch.set_num_threads(THREADS)
    env = check_environment(enforce_venv=cfg.enforce_git)
    approved = guard_git() if cfg.enforce_git else None
    if cfg.label != "real":
        check_dry_run_isolation(cfg)
    refuse_if_complete(cfg.out_root)
    attempt = new_attempt_dir(Path(cfg.out_root))
    log_file = open(attempt / "log.txt", "a", encoding="utf-8")
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Tee(saved[0], log_file), Tee(saved[1], log_file)
    try:
        return _run(cfg, attempt, approved, env)
    except GateFailure as e:
        log(f"GATE FAILED: {e}. The run stops here; no P9 metric was computed (docs/p10_test_protocol.md §7).")
        sys.exit(1)
    except SystemExit as e:
        print(f"EXIT: {e}")
        raise
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        sys.stdout, sys.stderr = saved
        log_file.close()


def _run(cfg: Config, attempt: Path, approved: str | None, env: dict) -> Path:
    log(f"P10 {cfg.label} run in {attempt} (approved commit {approved})")
    (attempt / "environment.json").write_text(json.dumps(
        {**environment(), "pinned": env, "label": cfg.label, "approved_tag": APPROVED_TAG, "approved_commit": approved,
         "data_dir": str(cfg.data_dir), "p5_attempt": str(cfg.p5_attempt), "started": time.strftime("%Y-%m-%d %H:%M:%S")},
        indent=2), encoding="utf-8")
    gates = {}
    write_gates = lambda: (attempt / "gates.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")
    commits, code = feature_provenance(cfg)
    p9 = load_ensemble(P9_ENSEMBLE, cfg.expected["p9_manifest"], DIM)
    p5 = load_ensemble(P5_ENSEMBLE, cfg.expected["p5_manifest"], DIM // 2)
    gates["G1"] = gate_g1(p9)
    write_gates()
    require_all(gates["G1"], "G1")
    log("G1 passed: all 15 P9 members reproduce their stored development predictions")
    p5_locked, p5_ids, gates["G2"] = gate_g2(cfg)
    write_gates()
    log("G2 passed: the P5 lock and results.json are intact")
    meta, x224 = load_inputs(cfg)  # label-free
    ids = meta["image_id"].tolist()
    require(ids == p5_ids, "the test image order differs from P5's test_image_ids.csv")
    gates["G3"] = gate_g3(p5, x224, meta, p5_locked["M_P5"])
    write_gates()
    require_all(gates["G3"], "G3")
    log("G3 passed: the saved P5 ensemble reproduces P5's locked test predictions")
    x518, gates["G4"] = gate_g4(cfg, ids, x224, commits, code)
    write_gates()
    log(f"G4 passed: P10 features verified (CLS gate recomputed: {gates['G4']['cls_gate_recomputed_max_abs_diff']:.2e})")
    files = predict_and_lock(attempt, ids, meta, x518, x224, p9, p5)
    log("prediction lock written; reading labels for scoring")
    y, groups = load_test_labels(cfg.data_dir, ids)  # the only read of dx
    p5_results = json.loads((Path(cfg.p5_attempt) / "results.json").read_text(encoding="utf-8"))
    n_unknown = int(((meta["sex"].astype(str) == "unknown") | (meta["localization"].astype(str) == "unknown")).sum())
    result = score(y, groups, files, p5_locked, p5_results, n_unknown)
    log("R1 passed: P5's published results reproduced exactly")
    for line in check_previous_results(attempt, result) or ["no earlier attempt wrote results"]:
        log(f"crash-rule check: {line}")
    (attempt / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    p = result["primary"]
    log(f"C1 (M_P9 - M_P5, clean): {p['decision']}  "
        + "; ".join(f"{m} {p[m]['mean_difference']:+.4f} [{p[m]['ci95_low']:+.4f}, {p[m]['ci95_high']:+.4f}] p {p[m]['p_value']:.4f}"
                    for m in METRICS))
    log(f"rule D2: {result['default_rule_D2']['outcome']}")
    (attempt / "COMPLETE").write_text("ok\n", encoding="utf-8")
    log("P10 run complete")
    return attempt


def main() -> None:
    if len(sys.argv) > 1:
        sys.exit("run_p10_test.py takes no command-line options (docs/p10_test_protocol.md §7).")
    run(Config("real", DATA_DIR, ROOT / OUT_SUBDIR, ROOT / "runs" / "p5_test" / "attempt_1", REAL_EXPECTED,
               feature_commits=None, feature_code_sha256=None, enforce_git=True))


if __name__ == "__main__":
    main()
