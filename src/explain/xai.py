"""Explainability for the FusionNet models (synopsis Objective 5; P6).

Image side (requires a DINOv2 forward pass from pixels):
  * EigenCAM: first principal component of DINOv2's last-layer patch tokens (16 x 16).
    It is CLASS-AGNOSTIC and BACKBONE-LEVEL: with the backbone frozen, it never sees
    the trained head, so it cannot explain a class decision.
  * Occlusion: class-specific attribution through the FULL pipeline (pixels -> DINOv2 ->
    member scaler -> FusionNet). Each 28 x 28 block (2 x 2 DINOv2 patches; 8 x 8 grid) is
    set to the ImageNet mean (0 after normalisation), and the drop in the target-class
    probability is recorded.
  * Faithfulness: deletion and insertion curves (adapted from Petsiuk et al., RISE, 2018:
    grey substrate for both curves, block level) for any block ordering, compared with a
    random ordering. With 64 blocks in 8 steps, insertion with an order equals deletion with
    the reversed order traversed backwards, so insertion AUC(O) = deletion AUC(reversed O).
Metadata side:
  * Exact grouped Shapley values over the players (image, age, sex, site), with an
    interventional background sample. All 16 coalitions are evaluated, so these are
    exact values of the quantity SHAP estimates. Efficiency: the values sum to
    f(x) - E_background f.
"""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import torch

GRID = 8  # 8 x 8 occlusion blocks: 28 x 28 px at 224 px (2 x 2 DINOv2 patches); 64-65 px at 518 px (block_edges)
DINO = {"repo": "facebook/dinov2-base", "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415"}


# ------------------------------------------------------------------ backbone
def load_dinov2():
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(DINO["repo"], revision=DINO["revision"], local_files_only=True)
    model = AutoModel.from_pretrained(DINO["repo"], revision=DINO["revision"], local_files_only=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return proc, model


def dino_tokens(model, px: torch.Tensor, batch: int = 8) -> np.ndarray:
    """(B, T, 768) last_hidden_state: token 0 is CLS, then the patch tokens (16 x 16 at 224 px, 37 x 37 at 518 px)."""
    out = []
    with torch.inference_mode():
        for i in range(0, len(px), batch):
            out.append(model(pixel_values=px[i:i + batch]).last_hidden_state.numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------ image explanations
def eigencam(patch_tokens: np.ndarray, return_r: bool = False):
    """(N, 768) patch tokens -> (g, g) map in [0, 1] from the first principal component, g = sqrt(N)
    (16 x 16 at 224 px; 37 x 37 at 518 px).

    The SVD sign is arbitrary; it is fixed so the map correlates positively with the
    token norms. DINOv2's last_hidden_state is post-LayerNorm, so the norms vary little and
    this rule is often weakly determined: ``return_r`` also returns the signed correlation
    before flipping (|r| near 0 = orientation close to arbitrary)."""
    x = patch_tokens - patch_tokens.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    proj = x @ vt[0]
    r = float(np.corrcoef(proj, np.linalg.norm(patch_tokens, axis=1))[0, 1])
    if r < 0:
        proj = -proj
    g = int(round(np.sqrt(len(proj))))
    if g * g != len(proj):
        raise ValueError(f"{len(proj)} patch tokens do not form a square grid")
    proj = proj.reshape(g, g)
    m = (proj - proj.min()) / (proj.max() - proj.min() + 1e-12)
    return (m, r) if return_r else m


def to_blocks(map16: np.ndarray) -> np.ndarray:
    """16 x 16 patch map -> 8 x 8 block map (mean over 2 x 2 patches)."""
    return map16.reshape(GRID, 2, GRID, 2).mean(axis=(1, 3))


def block_edges(size: int) -> list[int]:
    """Pixel edges of the 8 x 8 occlusion grid for a square input of `size` px (rounded half up):
    multiples of 28 at 224 px (2 x 2 DINOv2 patches); at 518 px the blocks are 64-65 px and not patch-aligned."""
    return [(i * size * 2 + GRID) // (2 * GRID) for i in range(GRID + 1)]


def occlude(px: torch.Tensor, blocks) -> torch.Tensor:
    """Copy of one normalised square image (3, S, S) with the given blocks set to 0 (the ImageNet mean)."""
    out = px.clone()
    e = block_edges(px.shape[-1])
    for b in blocks:
        r, c = divmod(int(b), GRID)
        out[:, e[r]:e[r + 1], e[c]:e[c + 1]] = 0.0
    return out


def occlusion_map(p_full: float, p_occluded: np.ndarray) -> np.ndarray:
    """Drop in target probability when each block is occluded -> (8, 8). Positive = evidence for the target."""
    return (p_full - np.asarray(p_occluded)).reshape(GRID, GRID)


def curve_images(px: torch.Tensor, order, steps: int, mode: str) -> torch.Tensor:
    """Images along a deletion (remove blocks in order) or insertion (reveal blocks in order) path.

    Returns steps + 1 images for fractions 0, 1/steps, ..., 1 of the blocks."""
    n = GRID * GRID
    imgs = []
    for s in range(steps + 1):
        k = round(s * n / steps)
        if mode == "deletion":
            imgs.append(occlude(px, order[:k]))
        else:  # insertion: start fully occluded, reveal the first k blocks of the order
            imgs.append(occlude(px, order[k:]))
    return torch.stack(imgs)


def auc(curve) -> float:
    """Area under a probability curve sampled at equally spaced fractions of [0, 1]."""
    y = np.asarray(curve, dtype=np.float64)
    return float(np.trapezoid(y, dx=1.0 / (len(y) - 1)))


# ------------------------------------------------------------------ exact grouped Shapley
def shapley_weights(n: int) -> dict:
    return {size: factorial(size) * factorial(n - size - 1) / factorial(n) for size in range(n)}


def exact_group_shapley(value, n_players: int) -> np.ndarray:
    """Exact Shapley values. ``value(frozenset_of_players) -> array (N, ...)`` for every coalition.

    Returns (n_players, N, ...). Efficiency: sum over players = value(all) - value(empty)."""
    players = range(n_players)
    v = {frozenset(s): value(frozenset(s)) for k in range(n_players + 1) for s in combinations(players, k)}
    w = shapley_weights(n_players)
    phi = []
    for i in players:
        others = [p for p in players if p != i]
        total = 0.0
        for k in range(n_players):
            for s in combinations(others, k):
                s = frozenset(s)
                total = total + w[k] * (v[s | {i}] - v[s])
        phi.append(total)
    return np.stack(phi)


def coalition_value(head_proba, x_img: np.ndarray, x_clin: np.ndarray, bg_img: np.ndarray, bg_clin: np.ndarray,
                    groups: list, chunk: int = 200000):
    """value(S) for players [image, *groups]: features of players in S come from x, the rest from each
    background row; the result is the mean over the background of the class probabilities, shape (N, 7).

    ``groups`` lists the clinical column indices of each metadata player (e.g. age, sex, site);
    together they must cover every clinical column exactly once, so that value(all players) = f(x)."""
    if sorted(c for g in groups for c in g) != list(range(x_clin.shape[1])):
        raise ValueError("groups must partition the clinical columns")
    n, m = len(x_img), len(bg_img)

    def value(s):
        img = np.repeat(x_img, m, axis=0) if 0 in s else np.tile(bg_img, (n, 1))
        clin = np.tile(bg_clin, (n, 1)).copy()
        rep = np.repeat(x_clin, m, axis=0)
        for g, cols in enumerate(groups, start=1):
            if g in s:
                clin[:, cols] = rep[:, cols]
        probs = np.concatenate([head_proba(img[i:i + chunk], clin[i:i + chunk]) for i in range(0, len(img), chunk)])
        return probs.reshape(n, m, -1).mean(1)

    return value


# ------------------------------------------------------------------ rendering (Pillow only)
def overlay(rgb224: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] heat map (any grid) over an RGB uint8 image (224 x 224 in P6) with a blue-red colour ramp."""
    from PIL import Image
    height, width = rgb224.shape[:2]
    h = np.asarray(Image.fromarray((np.clip(heat, 0, 1) * 255).astype(np.uint8)).resize((width, height), Image.BILINEAR)) / 255.0
    colour = np.stack([h, 0.2 * np.ones_like(h), 1 - h], axis=-1) * 255
    return (alpha * colour + (1 - alpha) * rgb224).astype(np.uint8)
