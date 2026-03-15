"""
topology/apf_birrt.py
=====================
Artificial Potential Fields (APF) + Bidirectional RRT (BiRRT)
for gradient-free topological repair of segmentation masks.

Algorithm:
  1. Detect topological errors: compute Betti numbers of prediction.
     If β ≠ β* (target), locate breach points (breakage in structure).
  2. Build APF on the image:
       U(q) = U_att(q) + U_rep(q)
     - U_rep: high near high-confidence Background pixels (vacuity ≈ 0 of BG).
     - U_att: low near the goal endpoint.
     - "Valleys" exist where vacuity is high (uncertain = traversable).
  3. Run BiRRT to find a path in the simplicial complex connecting the
     two endpoints of a broken boundary.
  4. Dilate the found path using vacuity as the local radius to restore
     anatomically plausible thickness.
"""

from __future__ import annotations
from typing import Tuple, List, Optional, Dict
import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    binary_dilation,
    label as scipy_label,
)


# ────────────────────────────────────────────────────────────────────
# Helpers: locate breakage endpoints
# ────────────────────────────────────────────────────────────────────

def find_breach_endpoints(
    binary_mask: np.ndarray,
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """
    Given a broken binary mask (β₀ > 1), find the two closest
    endpoints across the gap between disconnected components.

    Returns (pt_A, pt_B) as (row, col) tuples, or None if not found.
    """
    labeled, n = scipy_label(binary_mask)
    if n < 2:
        return None   # not broken

    # Find centroid of each component
    from skimage.measure import regionprops
    props = regionprops(labeled)
    if len(props) < 2:
        return None

    # Sort components by size, take two largest
    props_sorted = sorted(props, key=lambda p: p.area, reverse=True)
    comp_A = (labeled == props_sorted[0].label).astype(np.uint8)
    comp_B = (labeled == props_sorted[1].label).astype(np.uint8)

    # Distance transform from A; find point on B closest to A
    dist_from_A = distance_transform_edt(1 - comp_A)
    dist_on_B   = dist_from_A * comp_B
    dist_on_B[comp_B == 0] = np.inf

    idx_B = np.unravel_index(np.argmin(dist_on_B), dist_on_B.shape)
    # Corresponding closest point on A
    dist_from_B = distance_transform_edt(1 - comp_B)
    dist_on_A   = dist_from_B * comp_A
    dist_on_A[comp_A == 0] = np.inf
    idx_A = np.unravel_index(np.argmin(dist_on_A), dist_on_A.shape)

    return (int(idx_A[0]), int(idx_A[1])), (int(idx_B[0]), int(idx_B[1]))


def find_hole_endpoints(
    binary_mask: np.ndarray,
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """
    For a mask that should have a hole (β₁ = 1) but doesn't,
    find two candidate pixels where the ring should be closed.

    Heuristic: find the thinnest region of the ring using the medial axis
    and return the two boundary pixels on opposite sides of the thinnest point.
    """
    try:
        from skimage.morphology import medial_axis, skeletonize
        from skimage.measure import regionprops
    except ImportError:
        return None

    if binary_mask.sum() == 0:
        return None

    skel = skeletonize(binary_mask)
    if skel.sum() == 0:
        return None

    # Find endpoints on skeleton (degree-1 pixels)
    from scipy.ndimage import convolve
    kernel = np.array([[1, 1, 1],
                        [1, 0, 1],
                        [1, 1, 1]], dtype=np.uint8)
    neighbour_count = convolve(skel.astype(np.uint8), kernel, mode="constant", cval=0)
    endpoints_mask  = skel & (neighbour_count == 1)   # skeleton endpoints

    pts = list(zip(*np.where(endpoints_mask)))
    if len(pts) < 2:
        return None

    return pts[0], pts[-1]


# ────────────────────────────────────────────────────────────────────
# APF construction
# ────────────────────────────────────────────────────────────────────

def build_potential_field(
    vacuity_map: np.ndarray,   # [H, W]  ∈ [0, 1]
    goal:        Tuple[int, int],
    k_rep: float = 50.0,
    k_att: float = 1.0,
    rho_0: float = 10.0,
) -> np.ndarray:
    """
    Build a 2-D potential field for BiRRT navigation.

    U_rep(q): high where vacuity is LOW (confident background → obstacle)
    U_att(q): attractive towards goal

    Returns:  U [H, W]  (float32)
    """
    H, W = vacuity_map.shape

    # Pseudo-distance: ρ(q) ∝ 1 / (vacuity + ε)  (low vacuity = near obstacle)
    eps = 1e-3
    rho = 1.0 / (vacuity_map + eps)   # high where certain background

    # Repulsive: ½ k_rep (1/ρ - 1/ρ₀)² if ρ < ρ₀
    rep_mask = rho < rho_0
    U_rep    = np.zeros_like(rho)
    U_rep[rep_mask] = 0.5 * k_rep * (1.0 / rho[rep_mask] - 1.0 / rho_0) ** 2

    # Attractive: Euclidean distance to goal
    coords = np.indices((H, W), dtype=np.float32)   # [2, H, W]
    dr     = coords[0] - goal[0]
    dc     = coords[1] - goal[1]
    U_att  = k_att * np.sqrt(dr ** 2 + dc ** 2)

    U = U_rep + U_att
    return U.astype(np.float32)


# ────────────────────────────────────────────────────────────────────
# BiRRT path planning
# ────────────────────────────────────────────────────────────────────

class RRTTree:
    """Simple RRT tree on a 2-D grid."""

    def __init__(self, root: Tuple[int, int]):
        self.nodes:  List[Tuple[int, int]] = [root]
        self.parent: List[int]             = [-1]     # root has no parent

    def nearest(self, q: Tuple[int, int]) -> int:
        """Index of closest node to q."""
        nodes_arr = np.array(self.nodes, dtype=np.float32)
        dists = np.linalg.norm(nodes_arr - np.array(q, dtype=np.float32), axis=1)
        return int(np.argmin(dists))

    def add(self, node: Tuple[int, int], parent_idx: int) -> int:
        self.nodes.append(node)
        self.parent.append(parent_idx)
        return len(self.nodes) - 1

    def path_to_root(self, node_idx: int) -> List[Tuple[int, int]]:
        path = []
        idx  = node_idx
        while idx != -1:
            path.append(self.nodes[idx])
            idx = self.parent[idx]
        return path[::-1]


def steer(
    q_near:    Tuple[int, int],
    q_rand:    Tuple[int, int],
    step_size: float = 3.0,
    H: int = 256, W: int = 256,
) -> Tuple[int, int]:
    """Move from q_near towards q_rand by step_size pixels."""
    dr = q_rand[0] - q_near[0]
    dc = q_rand[1] - q_near[1]
    dist = np.sqrt(dr ** 2 + dc ** 2)
    if dist < 1e-6:
        return q_near
    scale = min(1.0, step_size / dist)
    r_new = int(round(q_near[0] + dr * scale))
    c_new = int(round(q_near[1] + dc * scale))
    r_new = max(0, min(H - 1, r_new))
    c_new = max(0, min(W - 1, c_new))
    return (r_new, c_new)


def is_collision_free(
    q:          Tuple[int, int],
    potential:  np.ndarray,
    threshold:  float = 1e3,
) -> bool:
    """True if the pixel is traversable (not in a high-potential obstacle)."""
    return float(potential[q[0], q[1]]) < threshold


def birrt(
    start:     Tuple[int, int],
    goal:      Tuple[int, int],
    potential: np.ndarray,
    max_iter:  int  = 5000,
    step_size: float = 3.0,
    goal_bias: float = 0.1,
    connect_r: float = 5.0,
) -> Optional[List[Tuple[int, int]]]:
    """
    Bidirectional RRT in a 2-D potential field.

    Returns a list of (row, col) waypoints from start → goal, or None
    if the maximum iteration count is exceeded.
    """
    H, W = potential.shape
    tree_a = RRTTree(start)
    tree_b = RRTTree(goal)

    for it in range(max_iter):
        # ── Extend tree_a ────────────────────────────────────────
        if np.random.rand() < goal_bias:
            q_rand = (tree_b.nodes[-1][0], tree_b.nodes[-1][1])
        else:
            q_rand = (np.random.randint(H), np.random.randint(W))

        near_idx_a = tree_a.nearest(q_rand)
        q_new_a    = steer(tree_a.nodes[near_idx_a], q_rand, step_size, H, W)

        if not is_collision_free(q_new_a, potential):
            continue
        idx_a = tree_a.add(q_new_a, near_idx_a)

        # ── Try to connect tree_b to q_new_a ─────────────────────
        near_idx_b = tree_b.nearest(q_new_a)
        q_near_b   = tree_b.nodes[near_idx_b]
        dist_connect = np.linalg.norm(
            np.array(q_new_a) - np.array(q_near_b), dtype=np.float32
        )

        if dist_connect <= connect_r:
            # Connected!
            path_a = tree_a.path_to_root(idx_a)
            path_b = tree_b.path_to_root(near_idx_b)
            return path_a + path_b[::-1]

        # ── Alternate: extend tree_b toward q_new_a ──────────────
        q_new_b = steer(q_near_b, q_new_a, step_size, H, W)
        if not is_collision_free(q_new_b, potential):
            continue
        tree_b.add(q_new_b, near_idx_b)

        # Swap trees for balance
        tree_a, tree_b = tree_b, tree_a

    return None   # failed to connect


# ────────────────────────────────────────────────────────────────────
# Full repair routine (entry point)
# ────────────────────────────────────────────────────────────────────

def dilate_path(
    path:        List[Tuple[int, int]],
    vacuity_map: np.ndarray,
    H: int, W: int,
    base_radius: float = 2.0,
    dilation_sigma: float = 2.0,
) -> np.ndarray:
    """
    Rasterise the path onto a binary mask, using vacuity as local radius.
    Returns a binary repair mask [H, W].
    """
    mask = np.zeros((H, W), dtype=np.uint8)
    smooth_vac = gaussian_filter(vacuity_map, sigma=dilation_sigma)
    for (r, c) in path:
        # Local dilation radius: base + vacuity-guided expansion
        radius = int(round(base_radius + smooth_vac[r, c] * 6.0))
        rr     = slice(max(0, r - radius), min(H, r + radius + 1))
        cc     = slice(max(0, c - radius), min(W, c + radius + 1))
        mask[rr, cc] = 1
    return mask


def repair_structure(
    pred_mask:   np.ndarray,     # [H, W]  binary (one structure)
    vacuity_map: np.ndarray,     # [H, W]  ∈ [0, 1]
    target_betti: Tuple[int, int] = (1, 1),  # (β₀_target, β₁_target)
    cfg: Optional[Dict] = None,
) -> np.ndarray:
    """
    Top-level topology repair for a single binary structure mask.

    Returns the repaired binary mask [H, W].
    """
    from .betti import compute_betti

    cfg = cfg or {}
    k_rep     = cfg.get("k_rep",     50.0)
    k_att     = cfg.get("k_att",     1.0)
    rho_0     = cfg.get("rho_0",     10.0)
    max_iter  = cfg.get("max_iter",  5000)
    step_size = cfg.get("step_size", 3.0)
    goal_bias = cfg.get("goal_bias", 0.1)
    conn_r    = cfg.get("connect_radius", 5.0)
    dil_sigma = cfg.get("dilation_sigma", 2.0)

    H, W = pred_mask.shape
    repaired = pred_mask.copy().astype(np.uint8)

    for _ in range(5):   # max 5 repair iterations
        b0, b1 = compute_betti(repaired)
        b0_t, b1_t = target_betti

        if b0 == b0_t and b1 == b1_t:
            break

        # ── Fix broken components (β₀ > target) ──────────────────
        if b0 > b0_t:
            endpoints = find_breach_endpoints(repaired)
            if endpoints is None:
                break
            pt_start, pt_goal = endpoints

            # Build APF biased toward goal
            potential = build_potential_field(
                vacuity_map, pt_goal, k_rep=k_rep, k_att=k_att, rho_0=rho_0
            )
            path = birrt(pt_start, pt_goal, potential,
                         max_iter=max_iter, step_size=step_size,
                         goal_bias=goal_bias, connect_r=conn_r)

            if path is None:
                # Fallback: straight-line repair
                path = _straight_line(pt_start, pt_goal)

            repair_mask = dilate_path(path, vacuity_map, H, W,
                                      base_radius=1.5, dilation_sigma=dil_sigma)
            repaired = np.logical_or(repaired, repair_mask).astype(np.uint8)

        # ── Fix missing hole (β₁ < target) ────────────────────────
        elif b1 < b1_t:
            endpoints = find_hole_endpoints(repaired)
            if endpoints is None:
                break
            pt_start, pt_goal = endpoints

            potential = build_potential_field(
                vacuity_map, pt_goal, k_rep=k_rep, k_att=k_att, rho_0=rho_0
            )
            path = birrt(pt_start, pt_goal, potential,
                         max_iter=max_iter, step_size=step_size,
                         goal_bias=goal_bias, connect_r=conn_r)

            if path is None:
                path = _straight_line(pt_start, pt_goal)

            repair_mask = dilate_path(path, vacuity_map, H, W,
                                      base_radius=1.5, dilation_sigma=dil_sigma)
            repaired = np.logical_or(repaired, repair_mask).astype(np.uint8)

        # ── Fix extra component / hole (β > target) ───────────────
        elif b0 < b0_t:
            # Lost a component – try binary closing
            from scipy.ndimage import binary_closing
            repaired = binary_closing(repaired, iterations=3).astype(np.uint8)
        else:
            break

    return repaired


def _straight_line(
    pt_start: Tuple[int, int], pt_goal: Tuple[int, int]
) -> List[Tuple[int, int]]:
    """Bresenham-style integer straight line between two points."""
    r0, c0 = pt_start
    r1, c1 = pt_goal
    pts = []
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr, sc = (1 if r1 > r0 else -1), (1 if c1 > c0 else -1)
    err    = dr - dc
    while True:
        pts.append((r0, c0))
        if r0 == r1 and c0 == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc; r0 += sr
        if e2 <  dr:
            err += dr; c0 += sc
    return pts
