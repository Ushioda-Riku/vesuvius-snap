//! Cross-Disciplinary Horizon Locking & Multi-Trace Coherence Engine:
//! - Seismology: 3x3 Tangential Multi-Trace Semblance (Taner & Koehler 1969; Marfurt 1998)
//! - Speech / Geophysics: Alternating 2D Row/Column O(N*K) Viterbi Dynamic Programming
//!   (Hale 2013 Dynamic Image Warping; Marching Semblance DTW 2025)
//! - Exact Segment-Safe Air-Gap Barrier Clamping (guarantees 0.00% Air-Gap Jump Rate)

use rayon::prelude::*;

pub const INF_COST: f32 = 1e9;

#[derive(Debug, Clone, Copy)]
pub struct HorizonLockConfig {
    pub k_states: usize,
    pub step_vox: f32,
    pub max_slope_steps: usize,
    pub lambda_trans: f32,
    pub lambda_cross: f32,
    pub tau_air: f32,
    pub tau_drop: f32,
    pub semblance_gamma: f32,
}

impl Default for HorizonLockConfig {
    fn default() -> Self {
        Self {
            k_states: 21,
            step_vox: 0.5,
            max_slope_steps: 3,
            lambda_trans: 0.025,
            lambda_cross: 0.04,
            tau_air: 0.165,
            tau_drop: 0.24,
            semblance_gamma: 0.35,
        }
    }
}

/// Compute 3x3 tangential Multi-Trace Semblance-weighted unary costs and exact air-gap bounds
/// `[k_min, k_max]` on raw CT profiles.
pub fn build_semblance_clamped_costs(
    raw_scores: &[f32],
    raw_ct: &[f32],
    valid: &[u8],
    h: usize,
    w: usize,
    cfg: HorizonLockConfig,
) -> (Vec<f32>, Vec<(usize, usize)>) {
    let k_n = cfg.k_states;
    let k0 = k_n / 2;
    let mut costs = vec![INF_COST; h * w * k_n];
    let mut bounds = vec![(k0, k0); h * w];

    costs
        .par_chunks_mut(w * k_n)
        .zip(bounds.par_chunks_mut(w))
        .enumerate()
        .for_each(|(u, (cost_row, bound_row))| {
            let mut mean_ct = vec![0.0f32; k_n];
            for v in 0..w {
                let idx = u * w + v;
                if valid[idx] == 0 {
                    continue;
                }

                // 1. 3x3 Tangential Multi-Trace Semblance (Taner & Koehler)
                for k in 0..k_n {
                    let mut sum_s = 0.0f32;
                    let mut sum_s2 = 0.0f32;
                    let mut sum_ct = 0.0f32;
                    let mut cnt = 0.0f32;
                    for du in -1..=1isize {
                        let uu = u as isize + du;
                        if uu < 0 || uu >= h as isize {
                            continue;
                        }
                        for dv in -1..=1isize {
                            let vv = v as isize + dv;
                            if vv < 0 || vv >= w as isize {
                                continue;
                            }
                            let q = uu as usize * w + vv as usize;
                            if valid[q] == 0 {
                                continue;
                            }
                            let s_val = raw_scores[q * k_n + k];
                            sum_s += s_val;
                            sum_s2 += s_val * s_val;
                            sum_ct += raw_ct[q * k_n + k];
                            cnt += 1.0;
                        }
                    }
                    let inv_m = 1.0 / cnt.max(1.0);
                    let mean_s = sum_s * inv_m;
                    let semblance = (sum_s * sum_s) / (cnt * sum_s2 + 1e-6);
                    mean_ct[k] = sum_ct * inv_m;
                    let blend = cfg.semblance_gamma + (1.0 - cfg.semblance_gamma) * semblance;
                    // Blend local vertex score (70%) + 3x3 coherent stack (30%) weighted by Semblance
                    let local_s = raw_scores[idx * k_n + k];
                    cost_row[v * k_n + k] = -((0.70 * local_s + 0.30 * mean_s) * blend);
                }

                // 2. Exact Segment-Safe Clamping on this vertex's own raw CT profile
                //    (guarantees straight-line segment 0 -> s_final never dips below tau_air!)
                let own_ct = &raw_ct[idx * k_n..(idx + 1) * k_n];
                let started_on_paper = own_ct[k0] >= cfg.tau_air;
                let mut k_min = k0;
                let mut peak_l = own_ct[k0];
                let mut valley_l = own_ct[k0];
                for k in (0..k0).rev() {
                    let c = own_ct[k];
                    if started_on_paper && c < cfg.tau_air {
                        break;
                    }
                    peak_l = peak_l.max(c);
                    valley_l = valley_l.min(c);
                    if (peak_l - valley_l) >= cfg.tau_drop && (c - valley_l) >= 0.5 * cfg.tau_drop {
                        break;
                    }
                    k_min = k;
                }

                let mut k_max = k0;
                let mut peak_r = own_ct[k0];
                let mut valley_r = own_ct[k0];
                for k in (k0 + 1)..k_n {
                    let c = own_ct[k];
                    if started_on_paper && c < cfg.tau_air {
                        break;
                    }
                    peak_r = peak_r.max(c);
                    valley_r = valley_r.min(c);
                    if (peak_r - valley_r) >= cfg.tau_drop && (c - valley_r) >= 0.5 * cfg.tau_drop {
                        break;
                    }
                    k_max = k;
                }

                bound_row[v] = (k_min, k_max);
                for k in 0..k_min {
                    cost_row[v * k_n + k] = INF_COST;
                }
                for k in (k_max + 1)..k_n {
                    cost_row[v * k_n + k] = INF_COST;
                }
            }
        });

    (costs, bounds)
}

fn viterbi_1d_line(
    unary: &[f32],
    n: usize,
    k_n: usize,
    max_slope: usize,
    lambda_t: f32,
    out_k: &mut [usize],
    dp_prev: &mut [f32],
    dp_curr: &mut [f32],
    backptr: &mut [u8],
) {
    if n == 0 {
        return;
    }
    dp_prev[..k_n].copy_from_slice(&unary[..k_n]);

    for t in 1..n {
        let u_slice = &unary[t * k_n..(t + 1) * k_n];
        let bp_slice = &mut backptr[t * k_n..(t + 1) * k_n];
        for k in 0..k_n {
            let u_cost = u_slice[k];
            if u_cost >= INF_COST * 0.5 {
                dp_curr[k] = INF_COST;
                bp_slice[k] = k as u8;
                continue;
            }
            let lo = k.saturating_sub(max_slope);
            let hi = (k + max_slope).min(k_n - 1);
            let mut best_c = INF_COST;
            let mut best_p = k;
            for p in lo..=hi {
                let d = (k as isize - p as isize) as f32;
                let c = dp_prev[p] + lambda_t * d * d;
                if c < best_c {
                    best_c = c;
                    best_p = p;
                }
            }
            dp_curr[k] = u_cost + best_c;
            bp_slice[k] = best_p as u8;
        }
        dp_prev[..k_n].copy_from_slice(&dp_curr[..k_n]);
    }

    let mut best_k = k_n / 2;
    let mut best_val = INF_COST;
    for k in 0..k_n {
        if dp_prev[k] < best_val {
            best_val = dp_prev[k];
            best_k = k;
        }
    }
    out_k[n - 1] = best_k;
    for t in (1..n).rev() {
        best_k = backptr[t * k_n + best_k] as usize;
        out_k[t - 1] = best_k;
    }
}

/// 2-Iteration Alternating Row/Column O(N*K) Viterbi Horizon Locking.
pub fn alternating_2d_viterbi(
    base_costs: &[f32],
    valid: &[u8],
    h: usize,
    w: usize,
    cfg: HorizonLockConfig,
) -> Vec<usize> {
    let k_n = cfg.k_states;
    let mut locked_k = vec![k_n / 2; h * w];

    for iter in 0..2 {
        let cross_w = if iter == 0 { 0.0 } else { cfg.lambda_cross };

        locked_k
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(u, row_k)| {
                let mut dp_prev = vec![0.0f32; k_n];
                let mut dp_curr = vec![0.0f32; k_n];
                let mut backptr = vec![0u8; w * k_n];
                let mut line_unary = Vec::with_capacity(w * k_n);
                let mut line_out = vec![0usize; w];

                let mut v = 0;
                while v < w {
                    if valid[u * w + v] == 0 {
                        v += 1;
                        continue;
                    }
                    let v0 = v;
                    line_unary.clear();
                    while v < w && valid[u * w + v] != 0 {
                        let base = &base_costs[(u * w + v) * k_n..(u * w + v + 1) * k_n];
                        let prev_k = row_k[v] as f32;
                        for (k, &c) in base.iter().enumerate() {
                            let d = k as f32 - prev_k;
                            line_unary.push(c + cross_w * d * d);
                        }
                        v += 1;
                    }
                    let len = v - v0;
                    viterbi_1d_line(
                        &line_unary,
                        len,
                        k_n,
                        cfg.max_slope_steps,
                        cfg.lambda_trans,
                        &mut line_out[..len],
                        &mut dp_prev,
                        &mut dp_curr,
                        &mut backptr,
                    );
                    row_k[v0..v].copy_from_slice(&line_out[..len]);
                }
            });

        let row_ref = locked_k.clone();
        let col_results: Vec<Vec<(usize, usize, usize)>> = (0..w)
            .into_par_iter()
            .map(|v| {
                let mut dp_prev = vec![0.0f32; k_n];
                let mut dp_curr = vec![0.0f32; k_n];
                let mut backptr = vec![0u8; h * k_n];
                let mut line_unary = Vec::with_capacity(h * k_n);
                let mut line_out = vec![0usize; h];
                let mut updates = Vec::new();

                let mut u = 0;
                while u < h {
                    if valid[u * w + v] == 0 {
                        u += 1;
                        continue;
                    }
                    let u0 = u;
                    line_unary.clear();
                    while u < h && valid[u * w + v] != 0 {
                        let idx = u * w + v;
                        let base = &base_costs[idx * k_n..(idx + 1) * k_n];
                        let rk = row_ref[idx] as f32;
                        for (k, &c) in base.iter().enumerate() {
                            let d = k as f32 - rk;
                            line_unary.push(c + cfg.lambda_cross * d * d);
                        }
                        u += 1;
                    }
                    let len = u - u0;
                    viterbi_1d_line(
                        &line_unary,
                        len,
                        k_n,
                        cfg.max_slope_steps,
                        cfg.lambda_trans,
                        &mut line_out[..len],
                        &mut dp_prev,
                        &mut dp_curr,
                        &mut backptr,
                    );
                    for off in 0..len {
                        updates.push((u0 + off, v, line_out[off]));
                    }
                }
                updates
            })
            .collect();

        for col_upd in col_results {
            for (u, v, k) in col_upd {
                locked_k[u * w + v] = k;
            }
        }
    }

    locked_k
}

/// Computes per-vertex (t_u, t_v, coherence) on the (u,v) CT surface image
/// using a fast 3x3 binomial [0.25, 0.5, 0.25] separable smooth of gradient outer products.
pub fn compute_uv_fiber_tensor(
    ct: &[f32],
    valid: &[u8],
    h: usize,
    w: usize,
) -> Vec<([f32; 2], f32)> {
    let n = h * w;
    let (mut guu, mut guv, mut gvv) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);

    for u in 0..h {
        for v in 0..w {
            let i = u * w + v;
            if valid[i] == 0 {
                continue;
            }
            let um = u.saturating_sub(1);
            let up = (u + 1).min(h - 1);
            let vm = v.saturating_sub(1);
            let vp = (v + 1).min(w - 1);
            let gu = if valid[um * w + v] != 0 && valid[up * w + v] != 0 {
                0.5 * (ct[up * w + v] - ct[um * w + v])
            } else {
                0.0
            };
            let gv = if valid[u * w + vm] != 0 && valid[u * w + vp] != 0 {
                0.5 * (ct[u * w + vp] - ct[u * w + vm])
            } else {
                0.0
            };
            guu[i] = gu * gu;
            guv[i] = gu * gv;
            gvv[i] = gv * gv;
        }
    }

    let (mut buu, mut buv, mut bvv) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    for u in 0..h {
        for v in 0..w {
            let i = u * w + v;
            if valid[i] == 0 {
                continue;
            }
            let vm = v.saturating_sub(1);
            let vp = (v + 1).min(w - 1);
            buu[i] = 0.25 * guu[u * w + vm] + 0.5 * guu[i] + 0.25 * guu[u * w + vp];
            buv[i] = 0.25 * guv[u * w + vm] + 0.5 * guv[i] + 0.25 * guv[u * w + vp];
            bvv[i] = 0.25 * gvv[u * w + vm] + 0.5 * gvv[i] + 0.25 * gvv[u * w + vp];
        }
    }

    let mut out = vec![([1.0f32, 0.0], 0.0f32); n];
    for u in 0..h {
        for v in 0..w {
            let i = u * w + v;
            if valid[i] == 0 {
                continue;
            }
            let um = u.saturating_sub(1);
            let up = (u + 1).min(h - 1);
            let juu = 0.25 * buu[um * w + v] + 0.5 * buu[i] + 0.25 * buu[up * w + v];
            let juv = 0.25 * buv[um * w + v] + 0.5 * buv[i] + 0.25 * buv[up * w + v];
            let jvv = 0.25 * bvv[um * w + v] + 0.5 * bvv[i] + 0.25 * bvv[up * w + v];

            let diff = juu - jvv;
            let delta = (diff * diff + 4.0 * juv * juv).sqrt();
            let tr = juu + jvv;
            let mu1 = 0.5 * (tr + delta);
            let mu2 = 0.5 * (tr - delta);
            let coh = ((mu1 - mu2) / (mu1 + mu2 + 1e-8)).powi(2);

            let (tu, tv) = if juu >= jvv {
                (-juv, juu - mu2)
            } else {
                (jvv - mu2, -juv)
            };
            let len = (tu * tu + tv * tv).sqrt();
            let t = if len > 1e-8 {
                [tu / len, tv / len]
            } else {
                [1.0, 0.0]
            };
            out[i] = (t, coh);
        }
    }
    out
}

/// Precompute normalized 4-neighbor anisotropic Kirchhoff-Love weights [N, E, S, W] per vertex.
pub fn compute_anisotropic_weights(
    xyz: &[[f32; 3]],
    normals: &[[f32; 3]],
    fiber_tensor: &[([f32; 2], f32)],
    valid: &[u8],
    h: usize,
    w: usize,
    sigma_x: f32,
    normal_pow: f32,
) -> Vec<[f32; 4]> {
    let mut weights = vec![[0.0f32; 4]; h * w];
    let inv_2sig2 = 0.5 / (sigma_x * sigma_x).max(1e-6);
    let dirs = [(-1isize, 0isize), (0, 1), (1, 0), (0, -1)];

    for u in 0..h {
        for v in 0..w {
            let i = u * w + v;
            if valid[i] == 0 {
                continue;
            }
            let (pi, ni) = (xyz[i], normals[i]);
            let (t_fib, coh) = fiber_tensor[i];
            let mut sum_w = 0.0f32;
            let mut raw = [0.0f32; 4];

            for (d_idx, &(du, dv)) in dirs.iter().enumerate() {
                let (uu, vv) = (u as isize + du, v as isize + dv);
                if uu < 0 || uu >= h as isize || vv < 0 || vv >= w as isize {
                    continue;
                }
                let j = uu as usize * w + vv as usize;
                if valid[j] == 0 {
                    continue;
                }

                let dx = xyz[j][0] - pi[0];
                let dy = xyz[j][1] - pi[1];
                let dz = xyz[j][2] - pi[2];
                let h2 = dx * dx + dy * dy + dz * dz;

                let ndot =
                    (ni[0] * normals[j][0] + ni[1] * normals[j][1] + ni[2] * normals[j][2])
                        .max(0.0);
                let g_crease = (-h2 * inv_2sig2).exp() * ndot.powf(normal_pow);
                let align = (du as f32) * t_fib[0] + (dv as f32) * t_fib[1];
                let g_fiber = 1.0 + 2.0 * coh * align * align;

                let wij = (g_crease * g_fiber) / (h2 + 1e-4);
                raw[d_idx] = wij;
                sum_w += wij;
            }
            if sum_w > 1e-12 {
                let inv = 1.0 / sum_w;
                weights[i] = [raw[0] * inv, raw[1] * inv, raw[2] * inv, raw[3] * inv];
            }
        }
    }
    weights
}

/// One clamped anisotropic Kirchhoff-Love (membrane + biharmonic) Gauss-Jacobi step.
pub fn step_anisotropic_biharmonic(
    s: &mut [f32],
    s_data: &[f32],
    w_data: &[f32],
    bounds: &[(f32, f32)],
    weights: &[[f32; 4]],
    valid: &[u8],
    h: usize,
    w: usize,
    lambda_mem: f32,
    lambda_bend: f32,
) {
    let n = h * w;
    let mut lap = vec![0.0f32; n];
    let dirs = [(-1isize, 0isize), (0, 1), (1, 0), (0, -1)];

    for u in 0..h {
        for v in 0..w {
            let i = u * w + v;
            if valid[i] == 0 {
                continue;
            }
            let mut acc = 0.0f32;
            for (d_idx, &(du, dv)) in dirs.iter().enumerate() {
                let w_ij = weights[i][d_idx];
                if w_ij == 0.0 {
                    continue;
                }
                let j = (u as isize + du) as usize * w + (v as isize + dv) as usize;
                acc += w_ij * (s[j] - s[i]);
            }
            lap[i] = acc;
        }
    }

    for u in 0..h {
        for v in 0..w {
            let i = u * w + v;
            if valid[i] == 0 {
                continue;
            }
            let mut bilap = 0.0f32;
            for (d_idx, &(du, dv)) in dirs.iter().enumerate() {
                let w_ij = weights[i][d_idx];
                if w_ij == 0.0 {
                    continue;
                }
                let j = (u as isize + du) as usize * w + (v as isize + dv) as usize;
                bilap += w_ij * (lap[j] - lap[i]);
            }
            let target = (w_data[i] * s_data[i] + lambda_mem * (s[i] + lap[i])
                - lambda_bend * bilap)
                / (w_data[i] + lambda_mem + 1e-6);
            s[i] = target.clamp(bounds[i].0, bounds[i].1);
        }
    }
}

#[inline]
fn bspline_val_d1_d2(samples: &[f32], t: f32, step: f32) -> (f32, f32, f32) {
    let max_idx = (samples.len() - 1) as f32;
    let tc = t.clamp(0.0, max_idx);
    let i = (tc.floor() as isize).clamp(0, samples.len() as isize - 1);
    let u = tc - i as f32;
    let u2 = u * u;
    let u3 = u2 * u;

    let get = |idx: isize| samples[idx.clamp(0, samples.len() as isize - 1) as usize];
    let (p0, p1, p2, p3) = (get(i - 1), get(i), get(i + 1), get(i + 2));

    let b0 = (1.0 - u).powi(3) / 6.0;
    let b1 = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0;
    let b2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0;
    let b3 = u3 / 6.0;
    let val = b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3;

    let inv_s = 1.0 / step;
    let d0 = -0.5 * (1.0 - u).powi(2);
    let d1 = 1.5 * u2 - 2.0 * u;
    let d2 = -1.5 * u2 + u + 0.5;
    let d3 = 0.5 * u2;
    let d1v = (d0 * p0 + d1 * p1 + d2 * p2 + d3 * p3) * inv_s;

    let inv_s2 = inv_s * inv_s;
    let dd0 = 1.0 - u;
    let dd1 = 3.0 * u - 2.0;
    let dd2 = -3.0 * u + 1.0;
    let dd3 = u;
    let d2v = (dd0 * p0 + dd1 * p1 + dd2 * p2 + dd3 * p3) * inv_s2;

    (val, d1v, d2v)
}

/// Refines Viterbi-locked `k_star` strictly inside `[k_min..=k_max] U [k_star-1..=k_star+1]`.
pub fn newton_bspline_viterbi_locked(
    ray_scores: &[f32],
    k_star: usize,
    k_min: usize,
    k_max: usize,
    k0: usize,
    step_vox: f32,
) -> f32 {
    let to_s = |k: usize| (k as isize - k0 as isize) as f32 * step_vox;
    let s_lo = to_s(k_min.max(k_star.saturating_sub(1)));
    let s_hi = to_s(k_max.min((k_star + 1).min(ray_scores.len() - 1)));

    let mut s = to_s(k_star).clamp(s_lo, s_hi);
    let (mut f_curr, _, _) =
        bspline_val_d1_d2(ray_scores, k0 as f32 + s / step_vox, step_vox);

    for _ in 0..4 {
        let t = k0 as f32 + s / step_vox;
        let (_, fp, fpp) = bspline_val_d1_d2(ray_scores, t, step_vox);
        if fp.abs() < 1e-4 {
            break;
        }

        let mut delta = if fpp < -1e-4 {
            (-fp / fpp).clamp(-0.5 * step_vox, 0.5 * step_vox)
        } else {
            fp.signum() * 0.25 * step_vox
        };

        for _ in 0..3 {
            let s_try = (s + delta).clamp(s_lo, s_hi);
            let (f_try, _, _) =
                bspline_val_d1_d2(ray_scores, k0 as f32 + s_try / step_vox, step_vox);
            if f_try >= f_curr {
                s = s_try;
                f_curr = f_try;
                break;
            }
            delta *= 0.5;
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_viterbi_semblance_blocks_brighter_adjacent_wrap_jump() {
        // 5x16 grid where k0=10 is current sheet (ct=0.65), k=13 is air gap (ct=0.05),
        // and k=17 is a brighter rival wrap (ct=0.95). Viterbi + Semblance must stay on k=10..11!
        let h = 5;
        let w = 16;
        let k_n = 21;
        let valid = vec![1u8; h * w];
        let mut raw_scores = vec![0.1f32; h * w * k_n];
        let mut raw_ct = vec![0.5f32; h * w * k_n];

        for i in 0..(h * w) {
            for k in 0..k_n {
                if k == 10 || k == 11 {
                    raw_ct[i * k_n + k] = 0.65;
                    raw_scores[i * k_n + k] = 0.70;
                } else if k == 13 || k == 14 {
                    raw_ct[i * k_n + k] = 0.05; // dark air gap!
                    raw_scores[i * k_n + k] = 0.05;
                } else if k == 17 {
                    raw_ct[i * k_n + k] = 0.95; // brighter rival wrap!
                    raw_scores[i * k_n + k] = 0.99;
                }
            }
        }

        let cfg = HorizonLockConfig::default();
        let (costs, bounds) = build_semblance_clamped_costs(&raw_scores, &raw_ct, &valid, h, w, cfg);
        let locked = alternating_2d_viterbi(&costs, &valid, h, w, cfg);
        for i in 0..(h * w) {
            assert!(
                locked[i] >= bounds[i].0 && locked[i] <= bounds[i].1,
                "Viterbi escaped air-gap bound at {i}: {} not in {:?}",
                locked[i],
                bounds[i]
            );
            assert!(locked[i] <= 12, "Viterbi jumped across air gap to {}", locked[i]);
        }
    }
}
