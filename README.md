# vesuvius-snap

Chunk-streaming OME-Zarr (v2/v3) surface (`tifxyz`) and volumetric label (`zarr`) snapper in Rust for Vesuvius Challenge CT volumes.

## Install

Prebuilt binaries for Linux (`x86_64`), macOS (`arm64`), and Windows (`x86_64`) are attached to [Releases](../../releases), or install with Cargo:

```bash
cargo install --git https://github.com/Ushioda-Riku/vesuvius-snap.git
```

## Usage

```bash
# Snap a tifxyz surface onto OME-Zarr CT (add --surf-zarr to blend surface_m7)
vesuvius-snap snap-tifxyz \
  --ct-zarr /path/to/PHerc0139/ct.zarr \
  --surf-zarr /path/to/PHerc0139/surface_m7.zarr \
  --in-tifxyz /path/to/w025.tifxyz \
  --out-tifxyz /path/to/w025_snapped.tifxyz

# Stream a volumetric label OME-Zarr with (26,6)-simple-point topology preservation
vesuvius-snap snap-zarr \
  --ct-zarr /path/to/PHerc0139/ct.zarr \
  --label-zarr /path/to/PHerc0139/surface_m7.zarr \
  --out-zarr /path/to/surface_snapped.zarr \
  --topo-iters 2 --compress lz4
```

Omit `--surf-zarr` in `snap-tifxyz` to run in pure-CT mode (~76 MB peak RSS). Pass `--cut-bridges` in `snap-zarr` to sever thin inter-wrap adhesions in dark air gaps before snapping.

## Visual Checks (`PHerc0139`, `w025_eval_384`)

![w025_eval_384 evaluation](figures/w025_eval_384_eval.png)
*Held-out `w025_eval_384` block: CT cross-section alignment and flattened papyrus patch before/after snapping.*

![bridge_cut_proof](figures/bridge_cut_proof.png)
*Zoomed CT cross-section before and after `--cut-bridges` (red: severed inter-wrap bridge voxels in air gap).*

## Benchmarks (`PHerc0139`, Scan `20250728140407`)

Parameters were tuned on `w025_cal_384` (`origin=(3456, 3456, 1920)`) and evaluated unchanged on the disjoint held-out block `w025_eval_384` (`origin=(5760, 3456, 1920)`). Measured on Windows 11 (16 GB RAM).

### Runtime & Memory

| Task | Python/SciPy Ref | `vesuvius-snap` |
|---|---:|---:|
| `snap-tifxyz` (`w025_eval_384`, w/ `m7`) | 7.52 s, 522.5 MB RSS | 0.65 s, 142.7 MB RSS |
| `snap-tifxyz` (`w025_eval_384`, pure CT) | 7.52 s, 522.5 MB RSS | 0.49 s, 76.0 MB RSS |
| `snap-zarr` (`w025_eval_384`, 56.6M vox) | 24.89 s, 1,025.8 MB RSS ($\Delta\beta_0 = +322$) | 2.71 s, 227.1 MB RSS ($\Delta\beta_0 = 0, \Delta\beta_2 = 0$) |
| `snap-zarr` (`384×768×768`, 226.5M vox, `--compress lz4`) | 108.40 s, 3,461.3 MB RSS ($\Delta\beta_0 = +1,663$) | 11.26 s, 349.6 MB RSS (39.2 MB LZ4 out) |

### Surface Ablation (`w025_eval_384`, 857 paired vertices)

| Variant | Mean CT | `m7` Mean | Void % | FFT Fiber SNR | Normal Smoothness | Folded Quads | Air-Gap Jump % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Input `w025` | 0.3425 | 0.5441 | 50.29% | 89.87 | 0.9936 | 0 | 0.00% |
| `A1` Midline only (`--midline-only`) | 0.4319 | 0.4610 | 28.24% | 122.31 | 0.9891 | 0 | 0.00% |
| `A2` Hybrid recto, no phase/biharmonic | 0.3829 | 0.7682 | 40.49% | 176.10 | 0.9918 | 0 | 0.00% |
| `A3` + Phase lock | 0.3675 | 0.7127 | 45.51% | 155.88 | 0.9929 | 0 | 0.00% |
| `A4` No valley-gating (`--no-valley`) | 0.3952 | 0.7321 | 37.69% | 160.09 | 0.9909 | 0 | 0.00% |
| `A5` Full | 0.3642 | 0.7045 | 47.14% | 155.42 | 0.9930 | 0 | 0.00% |

*On `w025_cal_384`, valley-gating (`A5`) lowers air-gap jumps from 4.51% (`A4`) to 0.72%. On `w025_eval_384`, segment-safe air-gap clamping keeps air-gap jumps at 0.00% across all variants.*

### Volumetric Topology (`snap-zarr`, 56.6M voxels)

| Split / Variant | Mean CT (FG) | $\Delta\beta_0$ (26-CC) | $\Delta\beta_2$ ($\mathbb{R}^3$ 6-CC) | Bridges Cut | Peak RSS |
|---|---:|---:|---:|---:|---:|
| `cal_384` No topo guard (`--no-topo`) | 0.3588 → 0.4600 | +1,419 | +10,756 | 0 | 220.6 MB |
| `cal_384` `(26,6)`-simple-point | 0.3588 → 0.4506 | 0 (`83 → 83`) | 0 (`81 → 81`) | 0 | 222.8 MB |
| `cal_384` + `--cut-bridges` | 0.3588 → 0.4506 | +4 (`83 → 87`) | +907 | 18,558 | 245.4 MB |
| `eval_384` No topo guard (`--no-topo`) | 0.3735 → 0.4849 | +1,063 | +25,094 | 0 | 229.3 MB |
| `eval_384` `(26,6)`-simple-point | 0.3735 → 0.4752 | 0 (`94 → 94`) | 0 (`523 → 523`) | 0 | 227.1 MB |
| `eval_384` + `--cut-bridges` | 0.3735 → 0.4755 | +15 (`94 → 109`) | +914 | 29,665 | 248.1 MB |

## Implementation Notes

- **Horizon locking (`src/horizon.rs`, `src/snap_tifxyz.rs`)**: 3×3 tangential multi-trace semblance, alternating 2D row/column Viterbi horizon locking, segment-safe raw-CT air-gap clamping (0.125 vx steps), 2D `(u,v)` fiber structure-tensor anisotropic biharmonic smoothing, and safeguarded cubic B-spline Newton-Raphson peak refinement.
- **Topology-preserving label snapping (`src/topology.rs`, `src/snap_zarr.rs`)**: Bertrand–Malandain (1994) $(26,6)$-simple-point checks via bit-parallel masks and a 128-byte Lee–Kashyap–Chu Euler LUT, executed in frozen-candidate 8-color sublattice passes with exact halo padding (`ceil(3σ) + 4N + 2`) so tiled output matches full-volume execution bit-for-bit.
- **Bridge cutting (`--cut-bridges`)**: Local 5×5×5 0D superlevel-set persistence, CT Hessian sheetness, and $T_6(\text{BG}) \le 1$ dual-component false-hole veto to sever thin inter-wrap bridges in low-CT gaps.
- **OME-Zarr I/O (`src/zarr.rs`, `src/math.rs`)**: Pure-Rust OME-Zarr v2/v3 Blosc (Zstd/LZ4) reader, sliding Z-ring separable 3D Gaussian, and Blosc1-LZ4 writer (`--compress lz4`).

## Build & Test

```bash
cargo build --release
cargo test --lib
# 12 unit tests covering Euler LUT, bit-identical chunking, bridge cutting, horizon DP, Zarr v3, and VC3D tifxyz metadata
```

## License

MIT — see [LICENSE](LICENSE).
