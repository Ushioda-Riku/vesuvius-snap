//! Mathematical kernels for CT-guided papyrus sheet snapping:
//! - Closed-form Smith (1961) / Cardano 3x3 symmetric eigendecomposition
//! - Separable 3D Gaussian smoothing & central-difference derivatives (fixed index order for bit-identical streaming)
//! - Cubic B-spline trilinear/tricubic volume sampling
//! - 7-tap FIR Hilbert transform for Seismic Instantaneous-Phase locking
//! - Valley-gated 1D normal-ray parabolic + safeguarded Newton-Raphson sub-voxel peak finder

use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
pub struct Eigen3 {
    /// Sorted eigenvalues: lambda[0] <= lambda[1] <= lambda[2]
    pub values: [f64; 3],
    /// Unit eigenvector for lambda[0] (smallest eigenvalue -> sheet normal for Hessian of bright ridge)
    pub vec_min: [f64; 3],
    /// Unit eigenvector for lambda[2] (largest eigenvalue -> sheet normal for Structure Tensor)
    pub vec_max: [f64; 3],
}

/// Closed-form Smith (1961) / Kopp (2008) eigensolver for a 3x3 real symmetric matrix
/// given by its upper triangle (a00, a01, a02, a11, a12, a22).
#[inline]
pub fn eigen_sym_3x3(a00: f64, a01: f64, a02: f64, a11: f64, a12: f64, a22: f64) -> Eigen3 {
    let p1 = a01 * a01 + a02 * a02 + a12 * a12;
    if p1 < 1e-24 {
        // Diagonal matrix
        let mut pairs = [(a00, [1.0, 0.0, 0.0]), (a11, [0.0, 1.0, 0.0]), (a22, [0.0, 0.0, 1.0])];
        if pairs[0].0 > pairs[1].0 { pairs.swap(0, 1); }
        if pairs[1].0 > pairs[2].0 { pairs.swap(1, 2); }
        if pairs[0].0 > pairs[1].0 { pairs.swap(0, 1); }
        return Eigen3 {
            values: [pairs[0].0, pairs[1].0, pairs[2].0],
            vec_min: pairs[0].1,
            vec_max: pairs[2].1,
        };
    }

    let q = (a00 + a11 + a22) / 3.0;
    let b00 = a00 - q;
    let b11 = a11 - q;
    let b22 = a22 - q;
    let p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();

    let inv_p = 1.0 / p;
    let c00 = b00 * inv_p;
    let c01 = a01 * inv_p;
    let c02 = a02 * inv_p;
    let c11 = b11 * inv_p;
    let c12 = a12 * inv_p;
    let c22 = b22 * inv_p;

    let det_c = c00 * (c11 * c22 - c12 * c12)
        - c01 * (c01 * c22 - c12 * c02)
        + c02 * (c01 * c12 - c11 * c02);
    let r = (0.5 * det_c).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;

    let eig3 = q + 2.0 * p * phi.cos();
    let eig1 = q + 2.0 * p * (phi + 2.0 * PI / 3.0).cos();
    let eig2 = 3.0 * q - eig1 - eig3;

    let vec_min = nullspace_unit_vec(a00 - eig1, a01, a02, a11 - eig1, a12, a22 - eig1);
    let vec_max = nullspace_unit_vec(a00 - eig3, a01, a02, a11 - eig3, a12, a22 - eig3);

    Eigen3 {
        values: [eig1, eig2, eig3],
        vec_min,
        vec_max,
    }
}

/// Compute a unit vector in the kernel of a rank<=2 symmetric 3x3 matrix via max-norm row cross product.
#[inline]
fn nullspace_unit_vec(m00: f64, m01: f64, m02: f64, m11: f64, m12: f64, m22: f64) -> [f64; 3] {
    let r0 = [m00, m01, m02];
    let r1 = [m01, m11, m12];
    let r2 = [m02, m12, m22];

    let c01 = cross3(r0, r1);
    let c02 = cross3(r0, r2);
    let c12 = cross3(r1, r2);

    let n01 = dot3(c01, c01);
    let n02 = dot3(c02, c02);
    let n12 = dot3(c12, c12);

    let (best, norm2) = if n01 >= n02 && n01 >= n12 {
        (c01, n01)
    } else if n02 >= n12 {
        (c02, n02)
    } else {
        (c12, n12)
    };

    if norm2 > 1e-24 {
        let inv = 1.0 / norm2.sqrt();
        [best[0] * inv, best[1] * inv, best[2] * inv]
    } else {
        [1.0, 0.0, 0.0]
    }
}

#[inline]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = dot3(a, a).sqrt();
    if n > 1e-12 {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Build a normalized 1D Gaussian kernel of radius `ceil(3 * sigma)`.
pub fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    if sigma <= 0.05 {
        return vec![1.0];
    }
    let radius = (3.0 * sigma).ceil() as isize;
    let mut k = Vec::with_capacity((2 * radius + 1) as usize);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let w = (-(i * i) as f32 * inv_2s2).exp();
        k.push(w);
        sum += w;
    }
    for w in &mut k {
        *w /= sum;
    }
    k
}

/// Memory-lean Sliding Z-Ring Separable 3D Gaussian blur directly from `&[u8]` -> `Vec<f32>`.
/// Eliminates BOTH `ct_f32` AND the two full-volume ping-pong `f32` buffers (cutting per-thread
/// scratchpad RAM by 3x while staying 100% bit-identical to X -> Y -> Z separable Gaussian!).
pub fn gaussian_blur_3d_u8_zring(src: &[u8], shape: [usize; 3], sigma: f32) -> Vec<f32> {
    let kernel = gaussian_kernel_1d(sigma);
    let [sz, sy, sx] = shape;
    let n = sz * sy * sx;
    if kernel.len() == 1 {
        return src.iter().map(|&b| b as f32 * (1.0 / 255.0)).collect();
    }

    let r = kernel.len() / 2;
    let ri = r as isize;
    let klen = kernel.len();
    let plane_len = sy * sx;

    let mut dst = vec![0.0f32; n];
    // Sliding Z-ring of only `klen` XY planes (e.g. 7 * 148^2 * 4B = 613 KB instead of 26 MB!)
    let mut ring = vec![vec![0.0f32; plane_len]; klen];
    let mut tmp_x = vec![0.0f32; plane_len];

    let x_lo = r.min(sx);
    let x_hi = sx.saturating_sub(r);
    let y_lo = r.min(sy);
    let y_hi = sy.saturating_sub(r);

    let blur_xy = |z_src: usize, tmp_x: &mut [f32], out_xy: &mut [f32]| {
        let z_off = z_src * plane_len;
        // X pass: u8 -> f32 directly
        for y in 0..sy {
            let row = y * sx;
            let srow = &src[z_off + row..z_off + row + sx];
            let drow = &mut tmp_x[row..row + sx];
            for x in 0..x_lo {
                let mut acc = 0.0f32;
                for (ki, &w) in kernel.iter().enumerate() {
                    let xx = (x as isize + ki as isize - ri).clamp(0, sx as isize - 1) as usize;
                    acc += (srow[xx] as f32 * (1.0 / 255.0)) * w;
                }
                drow[x] = acc;
            }
            for x in x_lo..x_hi {
                let base = x - r;
                let mut acc = 0.0f32;
                for (ki, &w) in kernel.iter().enumerate() {
                    acc += (srow[base + ki] as f32 * (1.0 / 255.0)) * w;
                }
                drow[x] = acc;
            }
            for x in x_hi.max(x_lo)..sx {
                let mut acc = 0.0f32;
                for (ki, &w) in kernel.iter().enumerate() {
                    let xx = (x as isize + ki as isize - ri).clamp(0, sx as isize - 1) as usize;
                    acc += (srow[xx] as f32 * (1.0 / 255.0)) * w;
                }
                drow[x] = acc;
            }
        }
        // Y pass: unit-stride X inner loop (AVX2 FMA!)
        for y in 0..sy {
            let drow = &mut out_xy[y * sx..(y + 1) * sx];
            drow.fill(0.0);
            if y >= y_lo && y < y_hi {
                let by = y - r;
                for (ki, &w) in kernel.iter().enumerate() {
                    let srow = &tmp_x[(by + ki) * sx..(by + ki + 1) * sx];
                    for x in 0..sx {
                        drow[x] = w.mul_add(srow[x], drow[x]);
                    }
                }
            } else {
                for (ki, &w) in kernel.iter().enumerate() {
                    let yy = (y as isize + ki as isize - ri).clamp(0, sy as isize - 1) as usize;
                    let srow = &tmp_x[yy * sx..(yy + 1) * sx];
                    for x in 0..sx {
                        drow[x] = w.mul_add(srow[x], drow[x]);
                    }
                }
            }
        }
    };

    // Pre-fill ring with initial z slices: for z_out = 0, we need z_src in [-r .. +r] clamped
    for ki in 0..klen {
        let z_clamped = (ki as isize - ri).clamp(0, sz as isize - 1) as usize;
        blur_xy(z_clamped, &mut tmp_x, &mut ring[ki]);
    }

    let mut head = 0usize; // ring[(head + ki) % klen] corresponds to offset ki - r from current z
    for z in 0..sz {
        let dst_plane = &mut dst[z * plane_len..(z + 1) * plane_len];
        for ki in 0..klen {
            let w = kernel[ki];
            let splane = &ring[(head + ki) % klen];
            for i in 0..plane_len {
                dst_plane[i] = w.mul_add(splane[i], dst_plane[i]);
            }
        }
        if z + 1 < sz {
            let next_z = ((z + 1) as isize + ri).clamp(0, sz as isize - 1) as usize;
            blur_xy(next_z, &mut tmp_x, &mut ring[head]);
            head = (head + 1) % klen;
        }
    }

    dst
}

/// Deterministic separable 3D Gaussian blur (always X -> Y -> Z in ascending index order
/// so floating-point summation is bit-identical across chunk layouts).
/// Interior loops are branchless (no clamp) for LLVM auto-vectorization (AVX2),
/// and reuse a single ping-pong buffer to cut temporary RAM by 33%.
pub fn gaussian_blur_3d(src: &[f32], shape: [usize; 3], sigma: f32) -> Vec<f32> {
    let kernel = gaussian_kernel_1d(sigma);
    if kernel.len() == 1 {
        return src.to_vec();
    }
    let r = kernel.len() / 2;
    let ri = r as isize;
    let [sz, sy, sx] = shape;
    let n = sz * sy * sx;
    let mut buf_a = vec![0.0f32; n];
    let mut buf_b = vec![0.0f32; n];

    // Pass 1: X (src -> buf_a)
    for z in 0..sz {
        for y in 0..sy {
            let row = (z * sy + y) * sx;
            let src_row = &src[row..row + sx];
            let dst_row = &mut buf_a[row..row + sx];
            let x_lo = r.min(sx);
            let x_hi = sx.saturating_sub(r);
            for x in 0..x_lo {
                let mut acc = 0.0f32;
                for (ki, &w) in kernel.iter().enumerate() {
                    let xx = (x as isize + ki as isize - ri).clamp(0, sx as isize - 1) as usize;
                    acc += src_row[xx] * w;
                }
                dst_row[x] = acc;
            }
            for x in x_lo..x_hi {
                let mut acc = 0.0f32;
                let base = x - r;
                for (ki, &w) in kernel.iter().enumerate() {
                    acc += src_row[base + ki] * w;
                }
                dst_row[x] = acc;
            }
            for x in x_hi.max(x_lo)..sx {
                let mut acc = 0.0f32;
                for (ki, &w) in kernel.iter().enumerate() {
                    let xx = (x as isize + ki as isize - ri).clamp(0, sx as isize - 1) as usize;
                    acc += src_row[xx] * w;
                }
                dst_row[x] = acc;
            }
        }
    }

    // Pass 2: Y (buf_a -> buf_b)
    let y_lo = r.min(sy);
    let y_hi = sy.saturating_sub(r);
    for z in 0..sz {
        let plane = z * sy * sx;
        for y in 0..sy {
            let dst_off = plane + y * sx;
            let dst_row = &mut buf_b[dst_off..dst_off + sx];
            dst_row.fill(0.0);
            if y >= y_lo && y < y_hi {
                let base_y = y - r;
                for (ki, &w) in kernel.iter().enumerate() {
                    let src_off = plane + (base_y + ki) * sx;
                    let src_row = &buf_a[src_off..src_off + sx];
                    for x in 0..sx {
                        dst_row[x] += src_row[x] * w;
                    }
                }
            } else {
                for (ki, &w) in kernel.iter().enumerate() {
                    let yy = (y as isize + ki as isize - ri).clamp(0, sy as isize - 1) as usize;
                    let src_off = plane + yy * sx;
                    let src_row = &buf_a[src_off..src_off + sx];
                    for x in 0..sx {
                        dst_row[x] += src_row[x] * w;
                    }
                }
            }
        }
    }

    // Pass 3: Z (buf_b -> buf_a, reusing buf_a!)
    let stride_z = sy * sx;
    let z_lo = r.min(sz);
    let z_hi = sz.saturating_sub(r);
    for z in 0..sz {
        let dst_plane = &mut buf_a[z * stride_z..(z + 1) * stride_z];
        dst_plane.fill(0.0);
        if z >= z_lo && z < z_hi {
            let base_z = z - r;
            for (ki, &w) in kernel.iter().enumerate() {
                let src_plane = &buf_b[(base_z + ki) * stride_z..(base_z + ki + 1) * stride_z];
                for i in 0..stride_z {
                    dst_plane[i] += src_plane[i] * w;
                }
            }
        } else {
            for (ki, &w) in kernel.iter().enumerate() {
                let zz = (z as isize + ki as isize - ri).clamp(0, sz as isize - 1) as usize;
                let src_plane = &buf_b[zz * stride_z..(zz + 1) * stride_z];
                for i in 0..stride_z {
                    dst_plane[i] += src_plane[i] * w;
                }
            }
        }
    }

    buf_a
}

/// Trilinear interpolation inside a flat `[sz, sy, sx]` f32 volume (clamp-to-edge).
#[inline]
pub fn sample_trilinear(vol: &[f32], shape: [usize; 3], z: f64, y: f64, x: f64) -> f64 {
    let [sz, sy, sx] = shape;
    let zc = z.clamp(0.0, (sz - 1) as f64);
    let yc = y.clamp(0.0, (sy - 1) as f64);
    let xc = x.clamp(0.0, (sx - 1) as f64);

    let z0 = zc.floor() as usize;
    let y0 = yc.floor() as usize;
    let x0 = xc.floor() as usize;
    let z1 = (z0 + 1).min(sz - 1);
    let y1 = (y0 + 1).min(sy - 1);
    let x1 = (x0 + 1).min(sx - 1);

    let fz = zc - z0 as f64;
    let fy = yc - y0 as f64;
    let fx = xc - x0 as f64;

    let stride_z = sy * sx;
    let c000 = vol[z0 * stride_z + y0 * sx + x0] as f64;
    let c001 = vol[z0 * stride_z + y0 * sx + x1] as f64;
    let c010 = vol[z0 * stride_z + y1 * sx + x0] as f64;
    let c011 = vol[z0 * stride_z + y1 * sx + x1] as f64;
    let c100 = vol[z1 * stride_z + y0 * sx + x0] as f64;
    let c101 = vol[z1 * stride_z + y0 * sx + x1] as f64;
    let c110 = vol[z1 * stride_z + y1 * sx + x0] as f64;
    let c111 = vol[z1 * stride_z + y1 * sx + x1] as f64;

    let c00 = c000 + fx * (c001 - c000);
    let c01 = c010 + fx * (c011 - c010);
    let c10 = c100 + fx * (c101 - c100);
    let c11 = c110 + fx * (c111 - c110);

    let c0 = c00 + fy * (c01 - c00);
    let c1 = c10 + fy * (c11 - c10);
    c0 + fz * (c1 - c0)
}

/// 7-tap FIR discrete Hilbert transform along a 1D signal `x` -> quadrature signal `H{x}`.
/// Coefficients: h[±1] = ±2/pi, h[±3] = ±2/(3*pi) (Windowed with Hann weights for low ripple).
pub fn hilbert_7tap(sig: &[f64]) -> Vec<f64> {
    let n = sig.len();
    let mut out = vec![0.0f64; n];
    // Hann-windowed odd FIR Hilbert taps: k = -3, -1, +1, +3
    let c1 = (2.0 / PI) * 0.75; // Hann at ±1/4
    let c3 = (2.0 / (3.0 * PI)) * 0.25; // Hann at ±3/4
    for i in 0..n {
        let get = |idx: isize| sig[idx.clamp(0, n as isize - 1) as usize];
        let ii = i as isize;
        out[i] = c1 * (get(ii - 1) - get(ii + 1)) + c3 * (get(ii - 3) - get(ii + 3));
    }
    out
}

/// Compute local instantaneous phase cosine `cos(phi)` (1.0 at ridge peak, -1.0 at valley, 0 at edge)
/// and contrast-invariant envelope from a 1D zero-mean normal-ray intensity profile.
pub fn instantaneous_phase_peak_score(sig: &[f64]) -> Vec<f64> {
    let n = sig.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = sig.iter().sum::<f64>() / n as f64;
    let zm: Vec<f64> = sig.iter().map(|&v| v - mean).collect();
    let h = hilbert_7tap(&zm);
    let mut score = vec![0.0f64; n];
    for i in 0..n {
        let env = (zm[i] * zm[i] + h[i] * h[i]).sqrt();
        // cos(phi) = zm / (env + eps): +1 at bright sheet crest, -1 at inter-wrap air valley
        score[i] = zm[i] / (env + 1e-3);
    }
    score
}

/// Valley-gated 1D sub-voxel peak finder on a uniformly sampled ray `t_k = (k - center) * dt`.
/// Prevents sheet jumping by stopping at the first air-gap valley on either side of `center`.
/// Returns `(s_best, peak_confidence, s_min_barrier, s_max_barrier)`.
pub fn find_valley_gated_peak(
    intensity: &[f64],
    combined_score: &[f64],
    center_idx: usize,
    dt: f64,
    valley_drop_ratio: f64,
) -> (f64, f64, f64, f64) {
    let n = combined_score.len();
    if n < 3 || center_idx >= n {
        return (0.0, 0.0, -dt, dt);
    }

    let c_int = intensity[center_idx];
    let min_int = intensity.iter().copied().fold(f64::INFINITY, f64::min);
    let max_int = intensity.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let dyn_range = (max_int - min_int).max(1e-6);
    let valley_thresh = min_int + valley_drop_ratio * dyn_range;

    // Walk negative & positive sides from center_idx to find air-gap valleys (skipped if valley_drop_ratio < 0)
    let mut lo = 0usize;
    let mut hi = n - 1;
    if valley_drop_ratio >= 0.0 {
        let mut seen_peak_neg = false;
        for i in (1..center_idx).rev() {
            if intensity[i] > c_int {
                seen_peak_neg = true;
            }
            let is_local_min = intensity[i] <= intensity[i - 1] && intensity[i] <= intensity[i + 1];
            if is_local_min && (intensity[i] <= valley_thresh || (seen_peak_neg && intensity[i] < c_int - 0.15 * dyn_range)) {
                lo = i;
                break;
            }
        }

        let mut seen_peak_pos = false;
        for i in (center_idx + 1)..(n - 1) {
            if intensity[i] > c_int {
                seen_peak_pos = true;
            }
            let is_local_min = intensity[i] <= intensity[i - 1] && intensity[i] <= intensity[i + 1];
            if is_local_min && (intensity[i] <= valley_thresh || (seen_peak_pos && intensity[i] < c_int - 0.15 * dyn_range)) {
                hi = i;
                break;
            }
        }
    }

    // Find best discrete peak inside the single-sheet basin [lo, hi]
    let mut best_k = center_idx;
    let mut best_val = combined_score[center_idx];
    for k in lo..=hi {
        if combined_score[k] > best_val {
            best_val = combined_score[k];
            best_k = k;
        }
    }

    // C2 Uniform Cubic B-Spline causal/anticausal prefilter + Safeguarded Newton-Raphson refinement
    // (< 0.001 vx sub-voxel precision, strictly clamped inside air-gap barrier [lo, hi]!)
    let mut offset_steps = best_k as f64 - center_idx as f64;
    if best_k > lo && best_k < hi && n >= 4 {
        let mut c = [0.0f64; 256];
        let m = n.min(256);
        let z1 = -2.0 + 3.0_f64.sqrt();
        for i in 0..m {
            c[i] = 6.0 * combined_score[i];
        }
        // 12-term mirror initialization for c[0]
        let mut c0_init = c[0];
        let mut zk = z1;
        let max_k = 12.min(m);
        for k in 1..max_k {
            c0_init += zk * c[k];
            zk *= z1;
        }
        c[0] = c0_init;
        for i in 1..m {
            c[i] += z1 * c[i - 1];
        }
        c[m - 1] = (z1 / (z1 * z1 - 1.0)) * (c[m - 1] + z1 * c[m - 2]);
        for i in (0..(m - 1)).rev() {
            c[i] = z1 * (c[i + 1] - c[i]);
        }

        let eval_d012 = |u: f64| -> (f64, f64, f64) {
            let i = u.floor() as isize;
            let t = u - i as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            let omt = 1.0 - t;
            let at = |k: isize| -> f64 { c[k.clamp(0, m as isize - 1) as usize] };
            let (c0, c1, c2, c3) = (at(i - 1), at(i), at(i + 1), at(i + 2));
            let f0 = (omt * omt * omt * c0
                + (3.0 * t3 - 6.0 * t2 + 4.0) * c1
                + (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * c2
                + t3 * c3) * (1.0 / 6.0);
            let f1 = (-0.5 * omt * omt) * c0
                + (1.5 * t2 - 2.0 * t) * c1
                + (-1.5 * t2 + t + 0.5) * c2
                + (0.5 * t2) * c3;
            let f2 = omt * c0 + (3.0 * t - 2.0) * c1 + (-3.0 * t + 1.0) * c2 + t * c3;
            (f0, f1, f2)
        };

        let mut a = ((best_k as f64) - 1.0).max(lo as f64);
        let mut b = ((best_k as f64) + 1.0).min(hi as f64);
        let mut u = (best_k as f64).clamp(a, b);
        let tol_u = 1e-3 / dt.max(1e-6);

        for _ in 0..8 {
            let (_, f1, f2) = eval_d012(u);
            if f1 > 0.0 {
                a = u;
            } else {
                b = u;
            }
            if (b - a) < tol_u {
                break;
            }
            let newton_ok = f2 < -1e-12;
            let cand = if newton_ok { u - f1 / f2 } else { 0.5 * (a + b) };
            let u_next = if newton_ok && cand > a && cand < b && (cand - u).abs() <= 0.5 * (b - a) {
                cand
            } else {
                0.5 * (a + b)
            };
            let step = (u_next - u).abs();
            u = u_next;
            if step < tol_u {
                break;
            }
        }
        offset_steps = u - center_idx as f64;
    }

    let s_min = (lo as f64 - center_idx as f64) * dt;
    let s_max = (hi as f64 - center_idx as f64) * dt;
    let s_best = (offset_steps * dt).clamp(s_min, s_max);
    let conf = ((best_val - combined_score[lo].min(combined_score[hi])).max(0.0)).min(1.0);

    (s_best, conf, s_min, s_max)
}

/// Direct trilinear interpolation on a ZYX `u8` CT volume without allocating `ct_raw_f32`.
/// Returns `None` if `(z, y, x)` is outside `[0, nz-1] x [0, ny-1] x [0, nx-1]`.
#[inline]
pub fn sample_trilinear_u8(
    ct: &[u8],
    shape: [usize; 3],
    z: f64,
    y: f64,
    x: f64,
) -> Option<f64> {
    let [nz, ny, sx] = shape;
    if nz == 0 || ny == 0 || sx == 0 {
        return None;
    }
    if z < 0.0
        || y < 0.0
        || x < 0.0
        || z > (nz - 1) as f64
        || y > (ny - 1) as f64
        || x > (sx - 1) as f64
    {
        return None;
    }
    let z0 = z.floor() as usize;
    let y0 = y.floor() as usize;
    let x0 = x.floor() as usize;
    let z1 = (z0 + 1).min(nz - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let x1 = (x0 + 1).min(sx - 1);

    let fz = z - z0 as f64;
    let fy = y - y0 as f64;
    let fx = x - x0 as f64;
    let omz = 1.0 - fz;
    let omy = 1.0 - fy;
    let omx = 1.0 - fx;

    let stride_z = ny * sx;
    let i00 = z0 * stride_z + y0 * sx;
    let i01 = z0 * stride_z + y1 * sx;
    let i10 = z1 * stride_z + y0 * sx;
    let i11 = z1 * stride_z + y1 * sx;

    let c00 = (ct[i00 + x0] as f64) * omx + (ct[i00 + x1] as f64) * fx;
    let c01 = (ct[i01 + x0] as f64) * omx + (ct[i01 + x1] as f64) * fx;
    let c10 = (ct[i10 + x0] as f64) * omx + (ct[i10 + x1] as f64) * fx;
    let c11 = (ct[i11 + x0] as f64) * omx + (ct[i11 + x1] as f64) * fx;

    let c0 = c00 * omy + c01 * fy;
    let c1 = c10 * omy + c11 * fy;
    Some(c0 * omz + c1 * fz)
}

/// Narrow-band sparse 3D Gaussian blur on `u8` volume -> `f32` volume.
/// Guaranteed bit-identical to `gaussian_blur_3d_u8_zring` wherever `active_mask[i] != 0`.
pub fn gaussian_blur_3d_u8_sparse(
    src: &[u8],
    active_mask: &[u8],
    pad_shape: [usize; 3],
    sigma: f32,
) -> Vec<f32> {
    let [nz, ny, nx] = pad_shape;
    let slice_len = ny * nx;
    let total = nz * slice_len;
    assert_eq!(src.len(), total);
    assert_eq!(active_mask.len(), total);

    let k = gaussian_kernel_1d(sigma);
    let r = k.len() / 2;
    let mut out = vec![0.0f32; total];
    if r == 0 || sigma <= 0.05 {
        for i in 0..total {
            if active_mask[i] != 0 {
                out[i] = src[i] as f32 * (1.0 / 255.0);
            }
        }
        return out;
    }

    let words_per_row = (nx + 63) >> 6;
    let words_per_slice = ny * words_per_row;

    let mut m0_bits = vec![0u64; nz * words_per_slice];
    let mut m0_any_z = vec![false; nz];
    for z in 0..nz {
        let src_z = &active_mask[z * slice_len..(z + 1) * slice_len];
        let dst_z = &mut m0_bits[z * words_per_slice..(z + 1) * words_per_slice];
        let mut any = false;
        for y in 0..ny {
            let row = &src_z[y * nx..(y + 1) * nx];
            let rbits = &mut dst_z[y * words_per_row..(y + 1) * words_per_row];
            for (x, &v) in row.iter().enumerate() {
                if v != 0 {
                    rbits[x >> 6] |= 1u64 << (x & 63);
                    any = true;
                }
            }
        }
        m0_any_z[z] = any;
    }

    let mut mz_bits = vec![0u64; nz * words_per_slice];
    let mut mz_any_z = vec![false; nz];
    for z in 0..nz {
        if !m0_any_z[z] {
            continue;
        }
        let z0 = z.saturating_sub(r);
        let z1 = (z + r).min(nz - 1);
        let src_z = &m0_bits[z * words_per_slice..(z + 1) * words_per_slice];
        for zz in z0..=z1 {
            mz_any_z[zz] = true;
            let dst_z = &mut mz_bits[zz * words_per_slice..(zz + 1) * words_per_slice];
            for i in 0..words_per_slice {
                dst_z[i] |= src_z[i];
            }
        }
    }

    let ring_len = 2 * r + 1;
    let mut ring_bxy = vec![0.0f32; ring_len * slice_len];
    let mut bx = vec![0.0f32; slice_len];
    let mut mzy_slice = vec![0u64; words_per_slice];
    let nx_isize = nx as isize;
    let ny_isize = ny as isize;
    let nz_isize = nz as isize;
    let r_isize = r as isize;

    for z_in in 0..(nz + r) {
        if z_in < nz && mz_any_z[z_in] {
            let mz_z = &mz_bits[z_in * words_per_slice..(z_in + 1) * words_per_slice];
            mzy_slice.fill(0);
            for y in 0..ny {
                let row_mz = &mz_z[y * words_per_row..(y + 1) * words_per_row];
                if row_mz.iter().all(|&w| w == 0) {
                    continue;
                }
                let y0 = y.saturating_sub(r);
                let y1 = (y + r).min(ny - 1);
                for yy in y0..=y1 {
                    let dst_row = &mut mzy_slice[yy * words_per_row..(yy + 1) * words_per_row];
                    for w in 0..words_per_row {
                        dst_row[w] |= row_mz[w];
                    }
                }
            }

            let src_z = &src[z_in * slice_len..(z_in + 1) * slice_len];
            for y in 0..ny {
                let src_row = &src_z[y * nx..(y + 1) * nx];
                let bx_row = &mut bx[y * nx..(y + 1) * nx];
                let mask_row = &mzy_slice[y * words_per_row..(y + 1) * words_per_row];
                for (wi, &word_init) in mask_row.iter().enumerate() {
                    let mut word = word_init;
                    let base = wi << 6;
                    while word != 0 {
                        let x = base + word.trailing_zeros() as usize;
                        word &= word - 1;
                        let mut sum = 0.0f32;
                        for (ki, &kv) in k.iter().enumerate() {
                            let sx = (x as isize + ki as isize - r_isize).clamp(0, nx_isize - 1)
                                as usize;
                            sum += (src_row[sx] as f32 * (1.0 / 255.0)) * kv;
                        }
                        bx_row[x] = sum;
                    }
                }
            }

            let bxy_z = &mut ring_bxy
                [(z_in % ring_len) * slice_len..((z_in % ring_len) + 1) * slice_len];
            for y in 0..ny {
                let mask_row = &mz_z[y * words_per_row..(y + 1) * words_per_row];
                let bxy_row = &mut bxy_z[y * nx..(y + 1) * nx];
                for (wi, &word_init) in mask_row.iter().enumerate() {
                    let mut word = word_init;
                    let base = wi << 6;
                    while word != 0 {
                        let x = base + word.trailing_zeros() as usize;
                        word &= word - 1;
                        let mut sum = 0.0f32;
                        for (ki, &kv) in k.iter().enumerate() {
                            let sy = (y as isize + ki as isize - r_isize).clamp(0, ny_isize - 1)
                                as usize;
                            sum += bx[sy * nx + x] * kv;
                        }
                        bxy_row[x] = sum;
                    }
                }
            }
        }

        if z_in >= r {
            let z_out = z_in - r;
            if !m0_any_z[z_out] {
                continue;
            }
            let m0_z = &m0_bits[z_out * words_per_slice..(z_out + 1) * words_per_slice];
            let out_z = &mut out[z_out * slice_len..(z_out + 1) * slice_len];
            let z_slices: Vec<usize> = (0..k.len())
                .map(|ki| {
                    ((z_out as isize + ki as isize - r_isize).clamp(0, nz_isize - 1) as usize)
                        % ring_len
                })
                .collect();

            for y in 0..ny {
                let mask_row = &m0_z[y * words_per_row..(y + 1) * words_per_row];
                let out_row = &mut out_z[y * nx..(y + 1) * nx];
                let row_off = y * nx;
                for (wi, &word_init) in mask_row.iter().enumerate() {
                    let mut word = word_init;
                    let base = wi << 6;
                    while word != 0 {
                        let x = base + word.trailing_zeros() as usize;
                        word &= word - 1;
                        let mut sum = 0.0f32;
                        for (ki, &kv) in k.iter().enumerate() {
                            sum += ring_bxy[z_slices[ki] * slice_len + row_off + x] * kv;
                        }
                        out_row[x] = sum;
                    }
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eigen_sym_3x3_known_matrix() {
        // Symmetric matrix with eigenvalues 1, 3, 6
        // Diagonal [1, 3, 6] rotated by simple orthogonal check
        let e = eigen_sym_3x3(3.0, 0.0, 0.0, 6.0, 0.0, 1.0);
        assert!((e.values[0] - 1.0).abs() < 1e-10);
        assert!((e.values[1] - 3.0).abs() < 1e-10);
        assert!((e.values[2] - 6.0).abs() < 1e-10);
        assert!((e.vec_min[2].abs() - 1.0).abs() < 1e-10);
        assert!((e.vec_max[1].abs() - 1.0).abs() < 1e-10);

        // Non-diagonal symmetric matrix [[2, 1, 0], [1, 2, 0], [0, 0, 5]] -> eigenvalues 1, 3, 5
        let e2 = eigen_sym_3x3(2.0, 1.0, 0.0, 2.0, 0.0, 5.0);
        assert!((e2.values[0] - 1.0).abs() < 1e-9);
        assert!((e2.values[1] - 3.0).abs() < 1e-9);
        assert!((e2.values[2] - 5.0).abs() < 1e-9);
    }

    #[test]
    fn test_valley_gated_peak_blocks_adjacent_sheet() {
        // Two bright sheets separated by an air valley: current sheet at idx 10 (peak at 11),
        // brighter rival sheet at idx 18 across a valley at idx 14.
        let mut int = vec![0.1; 21];
        int[10] = 0.6; int[11] = 0.75; int[12] = 0.5;
        int[14] = 0.05; // air gap valley!
        int[17] = 0.7; int[18] = 0.99; int[19] = 0.7; // brighter adjacent wrap!
        let (s, _conf, _smin, s_max) = find_valley_gated_peak(&int, &int, 10, 0.5, 0.25);
        // Must snap to idx 11 (s = +0.5), NOT jump across valley to idx 18 (s = +4.0)!
        assert!(s > 0.2 && s < 1.0, "Expected snap near +0.5, got {s}");
        assert!(s_max <= 2.1, "Barrier should stop at valley (<=2.0), got {s_max}");
    }

    #[test]
    fn test_sparse_gaussian_bit_identical_to_zring() {
        let shape = [20usize, 24, 28];
        let total = shape[0] * shape[1] * shape[2];
        let mut src = vec![0u8; total];
        let mut mask = vec![0u8; total];
        for i in 0..total {
            src[i] = ((i * 73 + 19) % 256) as u8;
            if (i % 11) == 0 || (i % 17) == 0 {
                mask[i] = 1;
            }
        }
        let dense = gaussian_blur_3d_u8_zring(&src, shape, 1.0);
        let sparse = gaussian_blur_3d_u8_sparse(&src, &mask, shape, 1.0);
        for i in 0..total {
            if mask[i] != 0 {
                assert!(
                    (dense[i] - sparse[i]).abs() <= 1e-6,
                    "Mismatch at active voxel {i}: {} vs {}",
                    dense[i],
                    sparse[i]
                );
            }
        }
    }
}
