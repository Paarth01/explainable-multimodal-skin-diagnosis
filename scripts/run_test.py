"""P5: the one-shot test-set evaluation (docs/p5_test_protocol.md). Takes NO command-line options.

Phase 1  rebuild the 15 CV members of every arm and pass the integrity gate (development data only)
Phase 2  verify test-file hashes, predict test WITHOUT labels, write and hash the prediction lock
Phase 3  score from the locked files (the only step that reads dx)

The real run refuses unless HEAD is the `p5-approved` tag and the whole working tree is clean.
scripts/dry_run_test.py calls run() with the validation partition substituted for the test set.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.baselines.image_baseline import CLASSES
from src.data.dataset import DATA_DIR, load_dev, load_folds
from src.evaluation.degradation import N_DRAWS, STATES
from src.evaluation.final_test import (B, P5_BOOT_SEED, P5_SEED, arm_scores, bootstrap_weights, degraded_meta,
                                       load_test_inputs, load_test_labels, member_inputs, paired, sha256_file)
from src.evaluation.metrics import SCALAR_METRICS, evaluate, holm_adjust
from src.training.cv import environment, prepare_fold
from src.training.fusion_experiments import D, HEADS, RECIPE, SESOI, decide, fit_member
from src.training.trainer import predict_proba

APPROVED_TAG = "p5-approved"
OUT_SUBDIR = "runs/p5_test"  # kept attempt folders; the only path excluded from the clean-tree check
SEEDS = (0, 1, 2)
N_FOLDS = 5
# name (relative to data_dir) -> expected SHA-256, or "manifest" (compare with the embedding manifest).
REAL_EXPECTED = {
    "test.csv": "c52154e4c509c3a0a55b0573716364e0f9773232fc2fe36740534d1c78c9f63f",
    "image_features/dinov2_test_embeddings.npy": "f7140031c515ff43ba8fcf13aa04f023de6f28558efd24e72b80877037034f11",
    "image_features/resnet50_test_embeddings.npy": "manifest",
    "image_features/efficientnet_b0_test_embeddings.npy": "manifest",
    "image_features/dinov2_test_index.csv": "3ab49d70308c3c3d231bab381c730e9cc6ef66dbc95a8920c37f4b3001647cff",
    "image_features/resnet50_test_index.csv": "3ab49d70308c3c3d231bab381c730e9cc6ef66dbc95a8920c37f4b3001647cff",
    "image_features/efficientnet_b0_test_index.csv": "3ab49d70308c3c3d231bab381c730e9cc6ef66dbc95a8920c37f4b3001647cff",
}
DEGRADED = [f"dinov2/{a}" for a in ("concat", "gated", "attention", "concat_maskaug", "gated_maskaug",
                                    "attention_maskaug", "attention_relmask", "gated_relmask")]
ARMS = {  # arm -> (backbone, saved development run directory)
    "dinov2/fusion_image": ("dinov2", "runs/p3_fusion/fusion_image"),
    "dinov2/fusion_clinical": ("dinov2", "runs/p3_fusion/fusion_clinical"),
    **{arm: ("dinov2", f"runs/p4_robustness/{arm.split('/')[1]}") for arm in DEGRADED},
    "resnet50/fusion_image": ("resnet50", "runs/p3b_backbones/resnet50/fusion_image"),
    "efficientnet_b0/fusion_image": ("efficientnet_b0", "runs/p3b_backbones/efficientnet_b0/fusion_image"),
}
J100 = [f"joint100_{s}" for s in STATES]
J50 = [f"joint50_{s}" for s in STATES]
FAMILIES = {
    "A": [(("dinov2/attention", "clean"), ("dinov2/fusion_image", "clean")),
          (("dinov2/attention", "clean"), ("dinov2/concat", "clean")),
          (("dinov2/concat", "clean"), ("dinov2/fusion_image", "clean"))],
    "B": [(("dinov2/attention", "clean"), ("resnet50/fusion_image", "clean")),
          (("dinov2/attention", "clean"), ("efficientnet_b0/fusion_image", "clean"))],
    "C": [(("dinov2/attention_relmask", c), ("dinov2/attention_maskaug", c)) for c in J100],
}
SECONDARY = (
    [(("dinov2/fusion_image", "clean"), ("resnet50/fusion_image", "clean")),
     (("dinov2/fusion_image", "clean"), ("efficientnet_b0/fusion_image", "clean")),
     (("resnet50/fusion_image", "clean"), ("efficientnet_b0/fusion_image", "clean"))]
    + [(("dinov2/gated_relmask", c), ("dinov2/gated_maskaug", c)) for c in J100]
    + [(("dinov2/attention_relmask", c), ("dinov2/attention_maskaug", c)) for c in J50]
    + [((arm, c), ("dinov2/fusion_image", "clean")) for arm in DEGRADED for c in J100]
)
PRIMARY_METRICS = ("balanced_accuracy", "macro_f1")


@dataclass
class Config:
    data_dir: Path
    out_root: Path
    expected: dict
    enforce_git: bool
    label: str  # "real" or "dry-run"


@dataclass
class Member:
    fold: int
    seed: int
    model: object
    scaler: object
    clinical: object


def log(msg: str) -> None:
    """Timestamped console line; during a run the console is teed into the attempt's log.txt."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Tee:
    """Write a stream to the console and to the attempt log (so log.txt is the full console log)."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, data):
        self.stream.write(data)
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()


def git(*args, repo: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def tree_is_clean(repo: Path = ROOT) -> bool:
    """Whole working tree clean (tracked and untracked), except the kept attempt folders under runs/p5_test."""
    return not git("status", "--porcelain", "--untracked-files=all", "--", ".", f":(exclude){OUT_SUBDIR}", repo=repo)


def guard_git() -> str:
    head = git("rev-parse", "HEAD")
    try:
        tagged = git("rev-parse", f"{APPROVED_TAG}^{{commit}}")
    except subprocess.CalledProcessError:
        sys.exit(f"Refusing to run: tag {APPROVED_TAG!r} does not exist (protocol not approved).")
    if head != tagged:
        sys.exit(f"Refusing to run: HEAD {head[:7]} is not the approved commit {tagged[:7]}.")
    if not tree_is_clean():
        sys.exit(f"Refusing to run: the working tree is not clean (outside {OUT_SUBDIR}).")
    return head


def validate_expected(expected: dict) -> None:
    """Refuse before anything starts if any expected hash is not filled in (protocol §1, step 5)."""
    bad = [n for n, v in expected.items() if v != "manifest" and not re.fullmatch(r"[0-9a-f]{64}", str(v))]
    if bad:
        sys.exit(f"Refusing to run: expected hashes not filled in: {bad}")


def new_attempt_dir(out_root: Path) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        target = out_root / f"attempt_{n}"
        try:
            target.mkdir()  # never overwrites; attempt folders are never deleted
            return target
        except FileExistsError:
            n += 1


def arm_config(arm: str) -> tuple:
    c = json.loads((ROOT / ARMS[arm][1] / "results.json").read_text())["config"]
    for key, value in {"d": D, "heads": HEADS, **RECIPE}.items():
        if c.get(key) != value:
            raise ValueError(f"{arm}: saved config {key}={c.get(key)} differs from the code ({value})")
    return c["mode"], c["reliability_mask"], c["mask_p"], c["clinical_off"]


# ------------------------------------------------------------------------------- phase 1
def build_members(cfg: Config, log) -> tuple[dict, list]:
    members, gate = {arm: [] for arm in ARMS}, []
    p_cols = [f"p_{c}" for c in CLASSES]
    for backbone in ("dinov2", "resnet50", "efficientnet_b0"):
        arms = [a for a, (b, _) in ARMS.items() if b == backbone]
        dev = load_dev(cfg.data_dir, backbone)
        folds = load_folds(dev, Path(cfg.data_dir) / "cv_folds.csv")
        saved = {a: pd.read_csv(ROOT / ARMS[a][1] / "predictions.csv") for a in arms}
        saved_p4 = {a: {(r["seed"], r["fold"]): r for r in json.loads((ROOT / ARMS[a][1] / "results.json").read_text())["runs"]}
                    for a in arms if a in DEGRADED}
        configs = {a: arm_config(a) for a in arms}
        for k in range(N_FOLDS):
            fd = prepare_fold(dev, folds, k)
            train_idx = np.flatnonzero((folds != k) & (folds != fd.inner_k))
            outer_idx = np.flatnonzero(folds == k)
            scaler = StandardScaler().fit(dev.x_img[train_idx])
            if not np.array_equal(scaler.transform(dev.x_img[train_idx]).astype(np.float32), fd.train.x_img):
                raise RuntimeError(f"{backbone} fold {k}: refitted scaler differs from prepare_fold")
            raw_meta = dev.meta.iloc[outer_idx].reset_index(drop=True)
            x_img, x_clin = member_inputs(dev.x_img[outer_idx], raw_meta, scaler, fd.clinical)
            for arm in arms:
                for seed in SEEDS:
                    model, _ = fit_member(fd, seed, *configs[arm])
                    rows = saved[arm][(saved[arm]["seed"] == seed) & (saved[arm]["fold"] == k)]
                    same_ids = rows["image_id"].astype(str).tolist() == dev.image_id[outer_idx].tolist()
                    diff = float(np.abs(rows[p_cols].to_numpy() - predict_proba(model, (x_img, x_clin))).max()) if same_ids else None
                    entry = {"arm": arm, "fold": k, "seed": seed, "same_ids": same_ids, "max_abs_diff": diff}
                    ok = same_ids and diff == 0.0
                    if arm in DEGRADED:
                        for cond, state in zip(J100, STATES):
                            xc = fd.clinical.transform(degraded_meta(raw_meta, 1.0, state)).to_numpy(np.float32)
                            m = evaluate(fd.outer.y, predict_proba(model, (x_img, xc)))
                            want = saved_p4[arm][(seed, k)]["selection"]["degradation"][cond]
                            match = all(m[s] == want[s] for s in ("balanced_accuracy", "macro_f1", "macro_auroc"))
                            entry[f"{cond}_matches_p4"] = match
                            ok = ok and match
                    entry["passed"] = bool(ok)
                    gate.append(entry)
                    members[arm].append(Member(k, seed, model, scaler, fd.clinical))
                    log(f"gate {arm} fold {k} seed {seed}: {'PASS' if ok else 'FAIL'} (max diff {diff})")
    return members, gate


# ------------------------------------------------------------------------------- phase 2
def verify_hashes(cfg: Config) -> dict:
    record = {}
    for name, expected in cfg.expected.items():
        path = Path(cfg.data_dir) / name
        if expected == "FILL_AT_APPROVAL":
            sys.exit(f"Refusing to run: expected hash for {name} not filled in (protocol §1, step 5).")
        if expected == "manifest":
            expected = json.loads(Path(str(path).replace("_embeddings.npy", "_manifest.json")).read_text())["embeddings_sha256"]
        actual = sha256_file(path)
        if actual != expected:
            sys.exit(f"Refusing to run: {name} SHA-256 {actual} != expected {expected}")
        record[name] = actual
    return record


def array_hash(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def check_previous_locks(attempt: Path, manifest: dict) -> list[str]:
    """Crash rule (§9): every probability array an earlier attempt locked, including partial
    locks without a manifest, must be reproduced exactly by this attempt."""
    report = []
    for other in sorted(p for p in attempt.parent.glob("attempt_*") if p != attempt):
        for npz in sorted((other / "lock").glob("*.npz")):
            try:
                with np.load(npz) as f:
                    previous = {k: array_hash(f[k]) for k in f.files}
            except Exception as e:  # file cut off by the crash: unreadable, so nothing was locked in it
                report.append(f"{other.name}/{npz.name}: unreadable ({type(e).__name__}), ignored")
                continue
            current = manifest["arrays"].get(npz.name, {})
            if any(current.get(k) != h for k, h in previous.items()):
                raise RuntimeError(f"{other.name}/{npz.name}: locked predictions not reproduced (crash rule violated)")
            report.append(f"{other.name}/{npz.name}: {len(previous)} arrays reproduced exactly")
    return report


def check_previous_results(attempt: Path, result: dict) -> list[str]:
    """Crash rule (§9): results written by an earlier attempt must be reproduced exactly."""
    report = []
    current = json.loads(json.dumps(result))
    for other in sorted(p for p in attempt.parent.glob("attempt_*") if p != attempt):
        path = other / "results.json"
        if path.exists():
            if json.loads(path.read_text()) != current:
                raise RuntimeError(f"{other.name}/results.json not reproduced (crash rule violated)")
            report.append(f"{other.name}/results.json reproduced exactly")
    return report


def predict_and_lock(cfg: Config, members: dict, attempt: Path, log) -> dict:
    lock_dir = attempt / "lock"
    lock_dir.mkdir()
    inputs = {b: load_test_inputs(cfg.data_dir, b) for b in ("dinov2", "resnet50", "efficientnet_b0")}
    ids = inputs["dinov2"][0]["image_id"].tolist()
    if any(inputs[b][0]["image_id"].tolist() != ids for b in inputs):
        raise RuntimeError("test image order differs between backbones")
    pd.DataFrame({"image_id": ids}).to_csv(lock_dir / "test_image_ids.csv", index=False)
    manifest = {"test_image_ids.csv": sha256_file(lock_dir / "test_image_ids.csv"), "arrays": {}, "files": {}}
    for arm, ms in members.items():
        meta, x_raw = inputs[ARMS[arm][0]]
        arrays = {}
        for m in ms:
            x_img, x_clin = member_inputs(x_raw, meta, m.scaler, m.clinical)
            arrays[f"member/clean/f{m.fold}_s{m.seed}"] = predict_proba(m.model, (x_img, x_clin))
            if arm in DEGRADED:
                for cond, state in zip(J100, STATES):
                    xc = m.clinical.transform(degraded_meta(meta, 1.0, state)).to_numpy(np.float32)
                    arrays[f"member/{cond}/f{m.fold}_s{m.seed}"] = predict_proba(m.model, (x_img, xc))
                for cond, state in zip(J50, STATES):
                    for d in range(N_DRAWS):
                        xc = m.clinical.transform(degraded_meta(meta, 0.5, state, d)).to_numpy(np.float32)
                        arrays[f"memberdraw/{cond}/d{d}/f{m.fold}_s{m.seed}"] = predict_proba(m.model, (x_img, xc))
        ensembles = {}
        for cond in ["clean"] + (J100 if arm in DEGRADED else []):
            ensembles[f"ensemble/{cond}"] = np.mean([arrays[f"member/{cond}/f{m.fold}_s{m.seed}"] for m in ms], axis=0)
        if arm in DEGRADED:
            for cond in J50:
                for d in range(N_DRAWS):
                    ensembles[f"ensemble/{cond}/d{d}"] = np.mean(
                        [arrays.pop(f"memberdraw/{cond}/d{d}/f{m.fold}_s{m.seed}") for m in ms], axis=0)
        arrays.update(ensembles)
        fname = arm.replace("/", "__") + ".npz"
        np.savez_compressed(lock_dir / fname, **arrays)
        manifest["files"][fname] = sha256_file(lock_dir / fname)
        manifest["arrays"][fname] = {k: array_hash(v) for k, v in arrays.items()}
        log(f"locked {arm}: {len(arrays)} probability arrays")
    (lock_dir / "lock_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"lock manifest SHA-256 {sha256_file(lock_dir / 'lock_manifest.json')}")
    for line in check_previous_locks(attempt, manifest) or ["no earlier attempt locked predictions"]:
        log(f"crash-rule check: {line}")
    return manifest


# ------------------------------------------------------------------------------- phase 3
def score(cfg: Config, attempt: Path, log) -> dict:
    lock_dir = attempt / "lock"
    manifest = json.loads((lock_dir / "lock_manifest.json").read_text())
    for fname, h in manifest["files"].items():
        if sha256_file(lock_dir / fname) != h:
            raise RuntimeError(f"locked file {fname} changed before scoring")
    ids = pd.read_csv(lock_dir / "test_image_ids.csv")["image_id"].astype(str).tolist()
    y, groups = load_test_labels(cfg.data_dir, ids)  # the only read of dx
    weights = bootstrap_weights(groups)
    log(f"scoring: {len(y)} images, {len(set(groups))} lesions, B={B}")
    locked = {fname: dict(np.load(lock_dir / fname)) for fname in manifest["files"]}
    probs = lambda arm: locked[arm.replace("/", "__") + ".npz"]

    cache = {}

    def scores(arm, cond):
        """Ensemble point and bootstrap scores; 50% conditions are averaged over draws within each resample."""
        if (arm, cond) not in cache:
            p = probs(arm)
            if cond.startswith("joint50"):
                per = [arm_scores(p[f"ensemble/{cond}/d{d}"], y, weights) for d in range(N_DRAWS)]
                cache[(arm, cond)] = {
                    part: {m: np.mean([s[part][m] for s in per], axis=0) for m in PRIMARY_METRICS}
                    for part in ("point", "boot")}
                cache[(arm, cond)]["draw_sd"] = {m: float(np.std([s["point"][m] for s in per], ddof=1)) for m in PRIMARY_METRICS}
            else:
                cache[(arm, cond)] = arm_scores(p[f"ensemble/{cond}"], y, weights)
        return cache[(arm, cond)]

    def member_metric(arm, cond, fold, seed, metric):
        return SCALAR_METRICS[metric](y, probs(arm)[f"member/{cond}/f{fold}_s{seed}"])

    def compare(a, b, family):
        rows = {}
        for metric in PRIMARY_METRICS:
            sa, sb = scores(*a), scores(*b)
            r = paired(float(sa["point"][metric]), float(sb["point"][metric]), sa["boot"][metric], sb["boot"][metric])
            r.update(a=f"{a[0]}@{a[1]}", b=f"{b[0]}@{b[1]}", metric=metric, family=family, p_holm=None)
            if not a[1].startswith("joint50") and not b[1].startswith("joint50"):
                fold_diffs = [float(np.mean([member_metric(a[0], a[1], k, s, metric) - member_metric(b[0], b[1], k, s, metric)
                                             for s in SEEDS])) for k in range(N_FOLDS)]
                r["fold_level_member_differences"] = fold_diffs
                r["folds_with_same_sign_as_ensemble"] = int(sum(np.sign(d) == np.sign(r["mean_difference"]) for d in fold_diffs))
            if b[0] == "dinov2/fusion_image" and b[1] == "clean" and a[1] in J100:
                r["noninferior_to_image_only"] = bool(r["ci95_low"] > -SESOI)
            rows[metric] = r
        return rows

    families = {}
    for name, pairs in FAMILIES.items():
        rows = [compare(a, b, name) for a, b in pairs]
        for metric in PRIMARY_METRICS:
            for r, p in zip(rows, holm_adjust([r[metric]["p_value"] for r in rows])):
                r[metric]["p_holm"] = p
        families[name] = [{"comparison": f"{r['balanced_accuracy']['a']} - {r['balanced_accuracy']['b']}",
                           "decision": decide(r), **r} for r in rows]
    secondary = [compare(a, b, "secondary") for a, b in SECONDARY]

    per_arm = {}
    for arm in ARMS:
        conds = ["clean"] + (J100 + J50 if arm in DEGRADED else [])
        per_arm[arm] = {}
        for cond in conds:
            s = scores(arm, cond)
            entry = {m: {"estimate": float(s["point"][m]), "ci95": np.percentile(s["boot"][m], [2.5, 97.5]).tolist()}
                     for m in PRIMARY_METRICS}
            if not cond.startswith("joint50"):
                full = evaluate(y, probs(arm)[f"ensemble/{cond}"])
                entry["ensemble_full_metrics"] = {k: full[k] for k in ("accuracy", "macro_auroc", "ece", "brier", "log_loss",
                                                                       "confusion_matrix", "per_class_auroc")}
                entry["per_class_recall"] = {c: {"estimate": float(s["point"]["recall"][i]),
                                                 "ci95": np.nanpercentile(s["boot"]["recall"][:, i], [2.5, 97.5]).tolist()}
                                             for i, c in enumerate(CLASSES)}
                member_vals = [evaluate(y, probs(arm)[f"member/{cond}/f{k}_s{sd}"]) for k in range(N_FOLDS) for sd in SEEDS]
                entry["member_level"] = {m: {"mean": float(np.mean([v[m] for v in member_vals])),
                                             "sd": float(np.std([v[m] for v in member_vals], ddof=1))}
                                         for m in ("balanced_accuracy", "macro_f1", "macro_auroc", "ece", "brier")}
            else:
                entry["draw_sd"] = s["draw_sd"]
            per_arm[arm][cond] = entry
    log("scoring complete")
    return {"families": families, "secondary": secondary, "per_arm": per_arm,
            "n_images": int(len(y)), "n_lesions": int(len(set(groups))), "B": B, "P5_BOOT_SEED": P5_BOOT_SEED,
            "P5_SEED": P5_SEED, "sesoi": SESOI}


# ------------------------------------------------------------------------------- driver
def run(cfg: Config) -> Path:
    validate_expected(cfg.expected)  # before anything else: no attempt folder for an unfinished protocol
    head = guard_git() if cfg.enforce_git else None
    attempt = new_attempt_dir(Path(cfg.out_root))
    log_file = open(attempt / "log.txt", "a", encoding="utf-8")
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Tee(saved[0], log_file), Tee(saved[1], log_file)
    try:
        return _run(cfg, attempt, head)
    except SystemExit as e:
        print(f"EXIT: {e}")
        raise
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        sys.stdout, sys.stderr = saved
        log_file.close()


def _run(cfg: Config, attempt: Path, head) -> Path:
    log(f"P5 {cfg.label} run in {attempt} (approved commit {head})")
    (attempt / "environment.json").write_text(json.dumps({**environment(), "label": cfg.label, "approved_commit": head,
                                                          "data_dir": str(cfg.data_dir),
                                                          "started": time.strftime("%Y-%m-%d %H:%M:%S")},
                                                         indent=2), encoding="utf-8")
    members, gate = build_members(cfg, log)
    (attempt / "integrity_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    failed = [g for g in gate if not g["passed"]]
    if failed:
        log(f"INTEGRITY GATE FAILED for {len(failed)} member(s); stopping before any test file is read.")
        sys.exit(1)
    log(f"integrity gate passed for all {len(gate)} members")
    hashes = verify_hashes(cfg)
    (attempt / "test_file_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    predict_and_lock(cfg, members, attempt, log)
    log("prediction lock written; reading labels for scoring")
    result = score(cfg, attempt, log)
    for line in check_previous_results(attempt, result) or ["no earlier attempt wrote results"]:
        log(f"crash-rule check: {line}")
    (attempt / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, rows in result["families"].items():
        for r in rows:
            log(f"family {name}: {r['comparison']}: {r['decision']} "
                f"(bal {r['balanced_accuracy']['mean_difference']:+.4f} [{r['balanced_accuracy']['ci95_low']:+.4f}, "
                f"{r['balanced_accuracy']['ci95_high']:+.4f}] holm {r['balanced_accuracy']['p_holm']:.4f}; "
                f"F1 {r['macro_f1']['mean_difference']:+.4f} holm {r['macro_f1']['p_holm']:.4f})")
    (attempt / "COMPLETE").write_text("ok\n", encoding="utf-8")
    log("P5 run complete")
    return attempt


def main() -> None:
    if len(sys.argv) > 1:
        sys.exit("run_test.py takes no command-line options (docs/p5_test_protocol.md §0).")
    run(Config(DATA_DIR, ROOT / OUT_SUBDIR, REAL_EXPECTED, enforce_git=True, label="real"))


if __name__ == "__main__":
    main()
