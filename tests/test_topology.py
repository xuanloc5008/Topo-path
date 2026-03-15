"""
tests/test_topology.py
======================
Unit tests for the topology engine.
Run:  pytest tests/test_topology.py -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from topology.betti     import compute_betti, betti_error
from topology.apf_birrt import (
    find_breach_endpoints, build_potential_field, birrt, repair_structure,
)


# ────────────────────────────────────────────────────────────────────
# Betti number tests
# ────────────────────────────────────────────────────────────────────

def make_ring(H: int = 64, W: int = 64, r_outer: int = 25, r_inner: int = 15) -> np.ndarray:
    """Annulus (ring) – should have β₀=1, β₁=1."""
    Y, X  = np.ogrid[:H, :W]
    cy, cx = H // 2, W // 2
    dist   = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
    return ((dist <= r_outer) & (dist >= r_inner)).astype(np.uint8)


def make_disk(H: int = 64, W: int = 64, r: int = 20) -> np.ndarray:
    """Solid disk – β₀=1, β₁=0."""
    Y, X  = np.ogrid[:H, :W]
    cy, cx = H // 2, W // 2
    dist   = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
    return (dist <= r).astype(np.uint8)


def make_two_disks(H: int = 64, W: int = 64) -> np.ndarray:
    """Two disjoint disks – β₀=2, β₁=0."""
    d = make_disk(H, W, r=10)
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[:, :W//2] = d[:, :W//2]
    mask[:, W//2:] = d[:, W//2:]
    # Place them apart
    mask2 = np.zeros_like(mask)
    mask2[H//4:H//4+20, W//8:W//8+20]         = 1
    mask2[H//4:H//4+20, 5*W//8:5*W//8+20]    = 1
    return mask2


class TestBetti:
    def test_disk_betti(self):
        mask  = make_disk()
        b0, b1 = compute_betti(mask, use_gudhi=False)
        assert b0 == 1, f"Expected β₀=1 for disk, got {b0}"
        assert b1 == 0, f"Expected β₁=0 for disk, got {b1}"

    def test_ring_betti_skimage(self):
        mask   = make_ring()
        b0, b1 = compute_betti(mask, use_gudhi=False)
        assert b0 == 1, f"Expected β₀=1 for ring, got {b0}"
        assert b1 == 1, f"Expected β₁=1 for ring, got {b1}"

    def test_two_disks_betti(self):
        mask   = make_two_disks()
        b0, b1 = compute_betti(mask, use_gudhi=False)
        assert b0 == 2, f"Expected β₀=2 for two disks, got {b0}"

    def test_empty_mask_betti(self):
        mask   = np.zeros((64, 64), dtype=np.uint8)
        b0, b1 = compute_betti(mask, use_gudhi=False)
        assert b0 == 0
        assert b1 == 0

    def test_betti_error_perfect(self):
        mask = make_ring()
        err  = betti_error(mask, mask, use_gudhi=False)
        assert err["delta_beta"] == 0

    def test_betti_error_nonzero(self):
        mask = make_two_disks()
        gt   = make_disk()
        err  = betti_error(mask, gt, use_gudhi=False)
        assert err["delta_b0"] == 1   # two disks vs one disk


# ────────────────────────────────────────────────────────────────────
# APF + BiRRT tests
# ────────────────────────────────────────────────────────────────────

class TestAPF:
    def test_breach_endpoints_two_disks(self):
        mask = make_two_disks()
        pts  = find_breach_endpoints(mask)
        assert pts is not None, "Should find endpoints for disconnected mask"
        pt_a, pt_b = pts
        assert len(pt_a) == 2
        assert len(pt_b) == 2

    def test_breach_endpoints_single_disk(self):
        mask = make_disk()
        pts  = find_breach_endpoints(mask)
        assert pts is None, "Single component has no breach"

    def test_potential_field_shape(self):
        H, W = 64, 64
        vac  = np.random.rand(H, W).astype(np.float32)
        U    = build_potential_field(vac, goal=(32, 32))
        assert U.shape == (H, W)
        assert not np.any(np.isnan(U))

    def test_birrt_connects(self):
        H, W = 64, 64
        vac  = np.ones((H, W), dtype=np.float32) * 0.8   # high vacuity = open field
        U    = build_potential_field(vac, goal=(50, 50), k_rep=1.0)
        path = birrt((10, 10), (50, 50), U, max_iter=2000, step_size=3.0)
        assert path is not None, "BiRRT should find a path in open field"
        assert len(path) >= 2


# ────────────────────────────────────────────────────────────────────
# End-to-end repair test
# ────────────────────────────────────────────────────────────────────

class TestRepair:
    def test_repair_two_disks_to_one(self):
        broken = make_two_disks()
        vac    = np.ones((64, 64), dtype=np.float32) * 0.9
        repaired = repair_structure(
            broken, vac,
            target_betti=(1, 0),
            cfg={"max_iter": 3000, "step_size": 3.0, "k_rep": 5.0,
                 "k_att": 1.0, "rho_0": 10.0, "goal_bias": 0.2,
                 "connect_radius": 5.0, "dilation_sigma": 1.5},
        )
        from topology.betti import compute_betti
        b0, b1 = compute_betti(repaired, use_gudhi=False)
        assert b0 == 1, f"After repair: β₀ should be 1, got {b0}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
