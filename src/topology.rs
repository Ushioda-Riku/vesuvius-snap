//! Exact Bertrand & Malandain (1994) 3D Digital Topology (26,6)-Simple Point Engine
//! with Lee-Kashyap-Chu 8-Octant Euler Pre-Filter (Δχ == 0) and Unrolled Bit-Parallel BFS.
//!
//! A voxel `x` is (26,6)-simple iff:
//!   T_26(x, FG) == 1  AND  T_6(x, BG) == 1
//! where:
//!   - T_26(x, FG) is the number of 26-connected components of FG in N*_26(x),
//!   - T_6(x, BG)  is the number of 6-connected components of BG in N*_18(x) that are 6-adjacent to x.
//!
//! Flipping ONLY (26,6)-simple points mathematically preserves 3D homotopy (zero new bridges/mergers,
//! zero new splits/holes, zero new handles/tunnels; Betti numbers β0, β1, β2 are strictly invariant).

/// Map the 26 neighbors in 3x3x3 (excluding center (0,0,0)) to bit indices 0..25.
/// Ordering: dz in [-1, 0, 1], dy in [-1, 0, 1], dx in [-1, 0, 1], skipping (0,0,0).
pub const NEIGHBORS_26: [(i8, i8, i8); 26] = [
    (-1, -1, -1), (-1, -1, 0), (-1, -1, 1),
    (-1,  0, -1), (-1,  0, 0), (-1,  0, 1),
    (-1,  1, -1), (-1,  1, 0), (-1,  1, 1),
    ( 0, -1, -1), ( 0, -1, 0), ( 0, -1, 1),
    ( 0,  0, -1),              ( 0,  0, 1),
    ( 0,  1, -1), ( 0,  1, 0), ( 0,  1, 1),
    ( 1, -1, -1), ( 1, -1, 0), ( 1, -1, 1),
    ( 1,  0, -1), ( 1,  0, 0), ( 1,  0, 1),
    ( 1,  1, -1), ( 1,  1, 0), ( 1,  1, 1),
];

const fn find_bit(dz: i8, dy: i8, dx: i8) -> u8 {
    let mut i = 0;
    while i < 26 {
        let (oz, oy, ox) = NEIGHBORS_26[i];
        if oz == dz && oy == dy && ox == dx {
            return i as u8;
        }
        i += 1;
    }
    panic!("offset not found in NEIGHBORS_26");
}

/// Compile-time octant bit indices derived directly from NEIGHBORS_26 (zero mismatch possible).
const OCTANT_BITS: [[u8; 7]; 8] = {
    let signs = [-1i8, 1i8];
    let mut out = [[0u8; 7]; 8];
    let mut k = 0;
    let mut iz = 0;
    while iz < 2 {
        let mut iy = 0;
        while iy < 2 {
            let mut ix = 0;
            while ix < 2 {
                let (sz, sy, sx) = (signs[iz], signs[iy], signs[ix]);
                out[k] = [
                    find_bit(sz, 0, 0),
                    find_bit(0, sy, 0),
                    find_bit(0, 0, sx),
                    find_bit(sz, sy, 0),
                    find_bit(sz, 0, sx),
                    find_bit(0, sy, sx),
                    find_bit(sz, sy, sx),
                ];
                k += 1;
                ix += 1;
            }
            iy += 1;
        }
        iz += 1;
    }
    out
};

/// Exact 8 * Δχ contribution per 7-bit octant mask (128 bytes = 2 L1 cache lines).
const EULER_LUT: [i8; 128] = {
    let mut lut = [0i8; 128];
    let mut m = 0usize;
    while m < 128 {
        let corner_free = (m == 0) as i8;
        let e01_free = ((m & 0b000_1011) == 0) as i8;
        let e02_free = ((m & 0b001_0101) == 0) as i8;
        let e12_free = ((m & 0b010_0110) == 0) as i8;
        let f0_free = ((m & 0b000_0001) == 0) as i8;
        let f1_free = ((m & 0b000_0010) == 0) as i8;
        let f2_free = ((m & 0b000_0100) == 0) as i8;
        lut[m] = 8 * corner_free
            - 4 * (e01_free + e02_free + e12_free)
            + 2 * (f0_free + f1_free + f2_free)
            - 1;
        m += 1;
    }
    lut
};

/// Exact 8 * Δχ(x) via Lee-Kashyap-Chu 8-octant decomposition. Must equal 0 for (26,6)-simple points.
#[inline(always)]
pub fn euler_delta_8oct(fg: u32) -> i32 {
    let mut sum = 0i32;
    let mut k = 0;
    while k < 8 {
        let b = OCTANT_BITS[k];
        let o = ((fg >> b[0]) & 1)
            | (((fg >> b[1]) & 1) << 1)
            | (((fg >> b[2]) & 1) << 2)
            | (((fg >> b[3]) & 1) << 3)
            | (((fg >> b[4]) & 1) << 4)
            | (((fg >> b[5]) & 1) << 5)
            | (((fg >> b[6]) & 1) << 6);
        sum += EULER_LUT[o as usize] as i32;
        k += 1;
    }
    sum
}

/// Bitmask of the 6-adjacent neighbors (|dz|+|dy|+|dx| == 1).
const MASK_N6: u32 = {
    let mut m = 0u32;
    let mut i = 0;
    while i < 26 {
        let (dz, dy, dx) = NEIGHBORS_26[i];
        if dz.abs() + dy.abs() + dx.abs() == 1 {
            m |= 1u32 << i;
        }
        i += 1;
    }
    m
};

/// Bitmask of the 18-adjacent neighbors (|dz|+|dy|+|dx| <= 2).
const MASK_N18: u32 = {
    let mut m = 0u32;
    let mut i = 0;
    while i < 26 {
        let (dz, dy, dx) = NEIGHBORS_26[i];
        if dz.abs() + dy.abs() + dx.abs() <= 2 {
            m |= 1u32 << i;
        }
        i += 1;
    }
    m
};

/// Precomputed 26-adjacency bitmask within N*_26 for each of the 26 positions.
const ADJ_26: [u32; 26] = {
    let mut adj = [0u32; 26];
    let mut i = 0;
    while i < 26 {
        let (z1, y1, x1) = NEIGHBORS_26[i];
        let mut m = 0u32;
        let mut j = 0;
        while j < 26 {
            if i != j {
                let (z2, y2, x2) = NEIGHBORS_26[j];
                if (z1 - z2).abs() <= 1 && (y1 - y2).abs() <= 1 && (x1 - x2).abs() <= 1 {
                    m |= 1u32 << j;
                }
            }
            j += 1;
        }
        adj[i] = m;
        i += 1;
    }
    adj
};

/// Precomputed 6-adjacency bitmask within N*_18 for each of the 26 positions.
const ADJ_6_IN_18: [u32; 26] = {
    let mut adj = [0u32; 26];
    let mut i = 0;
    while i < 26 {
        let (z1, y1, x1) = NEIGHBORS_26[i];
        let mut m = 0u32;
        let mut j = 0;
        while j < 26 {
            if i != j {
                let (z2, y2, x2) = NEIGHBORS_26[j];
                if (z1 - z2).abs() + (y1 - y2).abs() + (x1 - x2).abs() == 1 {
                    m |= 1u32 << j;
                }
            }
            j += 1;
        }
        adj[i] = m & MASK_N18;
        i += 1;
    }
    adj
};

/// Branchless unrolled extraction of the 26-bit foreground neighborhood mask at interior voxel (z, y, x).
#[inline(always)]
pub fn neighborhood_mask_26(vol: &[u8], sy: usize, sx: usize, z: usize, y: usize, x: usize) -> u32 {
    let sz_stride = sy * sx;
    let c = z * sz_stride + y * sx + x;
    let zm = c - sz_stride;
    let zp = c + sz_stride;

    let zm_ym = zm - sx;
    let zm_yp = zm + sx;
    let c_ym = c - sx;
    let c_yp = c + sx;
    let zp_ym = zp - sx;
    let zp_yp = zp + sx;

    // Bit ordering matches NEIGHBORS_26 exactly:
    ((vol[zm_ym - 1] != 0) as u32)
        | (((vol[zm_ym] != 0) as u32) << 1)
        | (((vol[zm_ym + 1] != 0) as u32) << 2)
        | (((vol[zm - 1] != 0) as u32) << 3)
        | (((vol[zm] != 0) as u32) << 4)
        | (((vol[zm + 1] != 0) as u32) << 5)
        | (((vol[zm_yp - 1] != 0) as u32) << 6)
        | (((vol[zm_yp] != 0) as u32) << 7)
        | (((vol[zm_yp + 1] != 0) as u32) << 8)
        | (((vol[c_ym - 1] != 0) as u32) << 9)
        | (((vol[c_ym] != 0) as u32) << 10)
        | (((vol[c_ym + 1] != 0) as u32) << 11)
        | (((vol[c - 1] != 0) as u32) << 12)
        | (((vol[c + 1] != 0) as u32) << 13)
        | (((vol[c_yp - 1] != 0) as u32) << 14)
        | (((vol[c_yp] != 0) as u32) << 15)
        | (((vol[c_yp + 1] != 0) as u32) << 16)
        | (((vol[zp_ym - 1] != 0) as u32) << 17)
        | (((vol[zp_ym] != 0) as u32) << 18)
        | (((vol[zp_ym + 1] != 0) as u32) << 19)
        | (((vol[zp - 1] != 0) as u32) << 20)
        | (((vol[zp] != 0) as u32) << 21)
        | (((vol[zp + 1] != 0) as u32) << 22)
        | (((vol[zp_yp - 1] != 0) as u32) << 23)
        | (((vol[zp_yp] != 0) as u32) << 24)
        | (((vol[zp_yp + 1] != 0) as u32) << 25)
}

/// Count 26-connected components of `fg_mask` in N*_26 using fast bit-BFS (at most 26 bits).
#[inline]
pub fn t26_components(fg_mask: u32) -> u32 {
    let mut rem = fg_mask & 0x03FF_FFFF;
    let mut comps = 0u32;
    while rem != 0 {
        comps += 1;
        let seed = 1u32 << rem.trailing_zeros();
        let mut frontier = seed;
        let mut visited = seed;
        while frontier != 0 {
            let mut next = 0u32;
            let mut f = frontier;
            while f != 0 {
                let idx = f.trailing_zeros() as usize;
                f &= f - 1;
                next |= ADJ_26[idx];
            }
            frontier = next & rem & !visited;
            visited |= frontier;
        }
        rem &= !visited;
    }
    comps
}

/// Count 6-connected components of background in N*_18 that touch N*_6 (Bertrand-Malandain T_6).
#[inline]
pub fn t6_bg_components(fg_mask: u32) -> u32 {
    let bg18 = (!fg_mask) & MASK_N18;
    let mut seeds_n6 = bg18 & MASK_N6;
    let mut comps = 0u32;
    while seeds_n6 != 0 {
        comps += 1;
        let seed = 1u32 << seeds_n6.trailing_zeros();
        let mut frontier = seed;
        let mut visited = seed;
        while frontier != 0 {
            let mut next = 0u32;
            let mut f = frontier;
            while f != 0 {
                let idx = f.trailing_zeros() as usize;
                f &= f - 1;
                next |= ADJ_6_IN_18[idx];
            }
            frontier = next & bg18 & !visited;
            visited |= frontier;
        }
        seeds_n6 &= !visited;
    }
    comps
}

/// Returns true iff flipping the center voxel with 26-neighbor foreground mask `fg_mask`
/// strictly preserves 3D (26,6) digital topology (homotopy invariance).
/// Uses Tier 0 bitmask early-exits + Tier 1 Lee-Kashyap-Chu 8-octant Euler Δχ==0 + Tier 2 bit-BFS.
#[inline(always)]
pub fn is_simple_point_26_6(fg_mask: u32) -> bool {
    let fg = fg_mask & 0x03FF_FFFF;
    let bg6 = (!fg) & MASK_N6;
    // Tier 0: isolated (T_26 == 0) or interior (T_6 == 0)
    if fg == 0 || bg6 == 0 {
        return false;
    }
    // Tier 0: single FG neighbor -> always (26,6)-simple
    if fg.is_power_of_two() {
        return true;
    }
    // Tier 1: Exact Lee-Kashyap-Chu 8-octant Euler characteristic invariant (Δχ == 0)
    if euler_delta_8oct(fg) != 0 {
        return false;
    }
    // Tier 2a: Exact T_26(FG) == 1 check via single bit-BFS
    let seed = fg.isolate_lowest_one();
    let mut visited = seed;
    let mut frontier = seed;
    while frontier != 0 {
        let mut next = 0u32;
        let mut f = frontier;
        while f != 0 {
            let idx = f.trailing_zeros() as usize;
            f &= f - 1;
            next |= ADJ_26[idx];
        }
        frontier = next & fg & !visited;
        visited |= frontier;
    }
    if visited != fg {
        return false;
    }
    // If only 1 BG neighbor in N6, T_6(BG) == 1 is guaranteed!
    if bg6.is_power_of_two() {
        return true;
    }
    // Tier 2b: Exact T_6(BG in N18) == 1 check
    let bg18 = (!fg) & MASK_N18;
    let seed_b = bg6.isolate_lowest_one();
    let mut vis_b = seed_b;
    let mut front_b = seed_b;
    while front_b != 0 && (vis_b & bg6) != bg6 {
        let mut next = 0u32;
        let mut f = front_b;
        while f != 0 {
            let idx = f.trailing_zeros() as usize;
            f &= f - 1;
            next |= ADJ_6_IN_18[idx];
        }
        front_b = next & bg18 & !vis_b;
        vis_b |= front_b;
    }
    (vis_b & bg6) == bg6
}

/// Count 26-connected foreground components in a binary volume (for Betti-0 evaluation).
pub fn count_cc_26(vol: &[u8], sz: usize, sy: usize, sx: usize) -> usize {
    let n = sz * sy * sx;
    let mut visited = vec![false; n];
    let mut stack = Vec::with_capacity(4096);
    let stride_z = sy * sx;
    let mut comps = 0usize;

    for z in 0..sz {
        for y in 0..sy {
            for x in 0..sx {
                let idx = z * stride_z + y * sx + x;
                if vol[idx] == 0 || visited[idx] {
                    continue;
                }
                comps += 1;
                visited[idx] = true;
                stack.push((z, y, x));
                while let Some((cz, cy, cx)) = stack.pop() {
                    let z0 = cz.saturating_sub(1);
                    let z1 = (cz + 1).min(sz - 1);
                    let y0 = cy.saturating_sub(1);
                    let y1 = (cy + 1).min(sy - 1);
                    let x0 = cx.saturating_sub(1);
                    let x1 = (cx + 1).min(sx - 1);
                    for nz in z0..=z1 {
                        for ny in y0..=y1 {
                            let row = nz * stride_z + ny * sx;
                            for nx in x0..=x1 {
                                let nidx = row + nx;
                                if vol[nidx] != 0 && !visited[nidx] {
                                    visited[nidx] = true;
                                    stack.push((nz, ny, nx));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    comps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bridge_voxel_is_non_simple() {
        let mut mask = 0u32;
        for (i, &(dz, dy, dx)) in NEIGHBORS_26.iter().enumerate() {
            if (dz == -1 || dz == 1) && dy == 0 && dx == 0 {
                mask |= 1u32 << i;
            }
        }
        assert_eq!(t26_components(mask), 2);
        assert_eq!(euler_delta_8oct(mask), -8);
        assert!(!is_simple_point_26_6(mask));
    }

    #[test]
    fn test_surface_bump_is_simple() {
        let mut mask = 0u32;
        for (i, &(dz, _dy, _dx)) in NEIGHBORS_26.iter().enumerate() {
            if dz == -1 {
                mask |= 1u32 << i;
            }
        }
        assert_eq!(t26_components(mask), 1);
        assert_eq!(t6_bg_components(mask), 1);
        assert_eq!(euler_delta_8oct(mask), 0);
        assert!(is_simple_point_26_6(mask));
    }

    #[test]
    fn test_hole_punching_is_non_simple() {
        let mut mask = 0u32;
        for (i, &(dz, _dy, _dx)) in NEIGHBORS_26.iter().enumerate() {
            if dz == 0 {
                mask |= 1u32 << i;
            }
        }
        assert_eq!(t26_components(mask), 1);
        assert_eq!(t6_bg_components(mask), 2);
        assert!(!is_simple_point_26_6(mask));
    }

    #[test]
    fn test_euler_fast_path_exact_equivalence_50k_random() {
        // Verify 100% exact equivalence between fast `is_simple_point_26_6` (with Euler LUT)
        // and canonical Bertrand-Malandain definition `t26 == 1 && t6 == 1` across 50,000 masks!
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..50_000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mask = (rng as u32) & 0x03FF_FFFF;
            let exact = t26_components(mask) == 1 && t6_bg_components(mask) == 1;
            assert_eq!(
                is_simple_point_26_6(mask),
                exact,
                "Mismatch on mask 0x{mask:07x} (euler={})",
                euler_delta_8oct(mask)
            );
        }
    }
}
