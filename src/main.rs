use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use vesuvius_snap::snap_tifxyz::{snap_tifxyz_streaming, SnapTifxyzConfig};
use vesuvius_snap::snap_zarr::{snap_zarr_streaming, SnapZarrConfig};
use vesuvius_snap::tifxyz::TifxyzSurface;
use vesuvius_snap::zarr::ZarrReader;

#[derive(Parser)]
#[command(
    name = "vesuvius-snap",
    version,
    about = "Pure-Rust OME-Zarr chunk-streaming CT-guided surface & volumetric label snapper for the Vesuvius Challenge"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Snap a tifxyz quadmesh surface along local normals onto the true CT recto sheet
    SnapTifxyz {
        #[arg(long)]
        ct_zarr: PathBuf,
        #[arg(long)]
        surf_zarr: Option<PathBuf>,
        #[arg(long)]
        in_tifxyz: PathBuf,
        #[arg(long)]
        out_tifxyz: PathBuf,
        #[arg(long, default_value_t = 5.0)]
        max_shift: f64,
        #[arg(long, default_value_t = 0.5)]
        step_size: f64,
        #[arg(long, default_value_t = 1.0)]
        sigma: f32,
        #[arg(long, default_value_t = 0.55)]
        lambda_smooth: f64,
        #[arg(long, default_value_t = 0.25)]
        lambda_bend: f64,
        #[arg(long, default_value_t = 14)]
        smooth_iters: usize,
        #[arg(long, default_value_t = 64)]
        cache_chunks: usize,
        /// Ablation flag: disable seismic instantaneous phase locking (w_phase = 0)
        #[arg(long, default_value_t = false)]
        no_phase: bool,
        /// Ablation flag: disable valley-gating air-gap barrier
        #[arg(long, default_value_t = false)]
        no_valley: bool,
        /// Ablation flag: snap strictly to raw CT midline peak (no recto gradient or phase)
        #[arg(long, default_value_t = false)]
        midline_only: bool,
    },
    /// Stream an OME-Zarr surface label volume with exact (26,6)-topology preservation
    SnapZarr {
        #[arg(long)]
        ct_zarr: PathBuf,
        #[arg(long)]
        label_zarr: PathBuf,
        #[arg(long)]
        out_zarr: PathBuf,
        #[arg(long, default_value_t = 128)]
        label_threshold: u8,
        #[arg(long, default_value_t = 1)]
        ct_phantom_min: u8,
        #[arg(long, default_value_t = 1.0)]
        sigma: f32,
        #[arg(long, default_value_t = 2)]
        topo_iters: usize,
        #[arg(long, default_value_t = 128)]
        tile_size: usize,
        #[arg(long, default_value_t = 48)]
        cache_chunks: usize,
        /// Enable chunk-invariant surgical bridge cutting BEFORE (26,6)-simple-point snapping
        #[arg(long, default_value_t = false)]
        cut_bridges: bool,
        /// Ablation flag: disable (26,6)-simple-point topology preservation guard
        #[arg(long, default_value_t = false)]
        no_topo: bool,
        /// Output chunk compression: "none" (raw uint8) or "lz4" (Pure-Rust Blosc-LZ4)
        #[arg(long, default_value = "none")]
        compress: String,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let t0 = Instant::now();

    match cli.command {
        Commands::SnapTifxyz {
            ct_zarr,
            surf_zarr,
            in_tifxyz,
            out_tifxyz,
            max_shift,
            step_size,
            sigma,
            lambda_smooth,
            lambda_bend,
            smooth_iters,
            cache_chunks,
            no_phase,
            no_valley,
            midline_only,
        } => {
            let ct = ZarrReader::open(&ct_zarr, None, cache_chunks)?;
            let surf = match &surf_zarr {
                Some(p) => Some(ZarrReader::open(p, None, cache_chunks / 2)?),
                None => None,
            };
            let mut mesh = TifxyzSurface::load(&in_tifxyz)?;
            let mut cfg = SnapTifxyzConfig {
                max_shift,
                step_size,
                sigma,
                lambda_smooth,
                lambda_bend,
                smooth_iters,
                ..Default::default()
            };
            if no_phase {
                cfg.w_phase = 0.0;
            }
            if no_valley {
                cfg.valley_drop_ratio = -1.0;
            }
            if midline_only {
                cfg.w_intensity = 1.0;
                cfg.w_phase = 0.0;
                cfg.w_gradient = 0.0;
                cfg.w_surface_pred = 0.0;
            }
            let stats = snap_tifxyz_streaming(&mut mesh, &ct, surf.as_ref(), &cfg)?;
            mesh.save(&out_tifxyz)?;
            let elapsed = t0.elapsed().as_secs_f64();
            let (hits, misses) = ct.cache_stats();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "mode": "snap-tifxyz",
                    "elapsed_sec": elapsed,
                    "vertices_per_sec": if elapsed > 0.0 { stats.snapped_vertices as f64 / elapsed } else { 0.0 },
                    "total_valid_vertices": stats.total_valid_vertices,
                    "vertices_in_volume": stats.vertices_in_volume,
                    "snapped_vertices": stats.snapped_vertices,
                    "mean_abs_shift_vx": stats.mean_abs_shift_vx,
                    "max_abs_shift_vx": stats.max_abs_shift_vx,
                    "mean_ct_before": stats.mean_ct_before,
                    "mean_ct_after": stats.mean_ct_after,
                    "mean_surf_pred_before": stats.mean_surf_pred_before,
                    "mean_surf_pred_after": stats.mean_surf_pred_after,
                    "mean_normal_consistency_before": stats.mean_normal_consistency_before,
                    "mean_normal_consistency_after": stats.mean_normal_consistency_after,
                    "grid_normal_smoothness_before": stats.grid_normal_smoothness_before,
                    "grid_normal_smoothness_after": stats.grid_normal_smoothness_after,
                    "barrier_clamped_count": stats.barrier_clamped_count,
                    "airgap_vetoed_count": stats.airgap_vetoed_count,
                    "chunks_processed": stats.chunks_processed,
                    "ct_cache_hits": hits,
                    "ct_cache_misses": misses,
                }))?
            );
        }
        Commands::SnapZarr {
            ct_zarr,
            label_zarr,
            out_zarr,
            label_threshold,
            ct_phantom_min,
            sigma,
            topo_iters,
            tile_size,
            cache_chunks,
            cut_bridges,
            no_topo,
            compress,
        } => {
            let ct = ZarrReader::open(&ct_zarr, None, cache_chunks)?;
            let lbl = ZarrReader::open(&label_zarr, None, cache_chunks / 2)?;
            let compress_lz4 = compress.eq_ignore_ascii_case("lz4");
            let cfg = SnapZarrConfig {
                label_threshold,
                ct_phantom_min,
                sigma,
                topo_iters,
                tile_size,
                cut_bridges,
                disable_topo_guard: no_topo,
                compress_lz4,
                ..Default::default()
            };
            let stats = snap_zarr_streaming(&ct, &lbl, &out_zarr, &cfg)?;
            let elapsed = t0.elapsed().as_secs_f64();
            let mvox_s = (stats.total_voxels as f64 / 1e6) / elapsed.max(1e-9);
            let (hits, misses) = ct.cache_stats();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "mode": "snap-zarr",
                    "elapsed_sec": elapsed,
                    "throughput_mvox_sec": mvox_s,
                    "total_voxels": stats.total_voxels,
                    "fg_before": stats.fg_before,
                    "fg_after": stats.fg_after,
                    "phantoms_removed": stats.phantoms_removed,
                    "simple_adds": stats.simple_adds,
                    "simple_erodes": stats.simple_erodes,
                    "bridges_blocked": stats.bridges_blocked,
                    "holes_blocked": stats.holes_blocked,
                    "bridges_cut": stats.bridges_cut,
                    "mean_ct_fg_before": stats.mean_ct_fg_before,
                    "mean_ct_fg_after": stats.mean_ct_fg_after,
                    "tiles_processed": stats.tiles_processed,
                    "stage_io_decode_ms": stats.io_decode_ms,
                    "stage_gauss_ms": stats.gauss_ms,
                    "stage_topo_ms": stats.topo_ms,
                    "stage_write_ms": stats.write_ms,
                    "ct_cache_hits": hits,
                    "ct_cache_misses": misses,
                }))?
            );
        }
    }
    Ok(())
}
