//! Pure-Rust OME-Zarr (v2/v3) chunk-streaming reader/writer with Blosc (Zstd/LZ4 + Byte/BitShuffle),
//! bounded-RAM LRU chunk cache, and exact halo-padded tile extraction.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ZarrError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Unsupported Zarr metadata or codec: {0}")]
    Unsupported(String),
    #[error("Corrupt Blosc/Zarr chunk: {0}")]
    CorruptChunk(String),
}

pub type Result<T> = std::result::Result<T, ZarrError>;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ZarrV2Compressor {
    pub id: String,
    #[serde(default)]
    pub cname: Option<String>,
    #[serde(default)]
    pub clevel: Option<i32>,
    #[serde(default)]
    pub shuffle: Option<i32>,
    #[serde(default)]
    pub blocksize: Option<usize>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ZarrV2ArrayMeta {
    pub shape: [usize; 3],
    pub chunks: [usize; 3],
    pub dtype: String,
    #[serde(default)]
    pub fill_value: Option<serde_json::Value>,
    #[serde(default = "default_order")]
    pub order: String,
    #[serde(default = "default_sep")]
    pub dimension_separator: String,
    #[serde(default)]
    pub compressor: Option<ZarrV2Compressor>,
    #[serde(default = "default_zarr_format")]
    pub zarr_format: u32,
}

fn default_order() -> String {
    "C".to_string()
}
fn default_sep() -> String {
    ".".to_string()
}
fn default_zarr_format() -> u32 {
    2
}

#[derive(Debug, Clone)]
pub struct ZarrVolumeMeta {
    pub root_dir: PathBuf,
    pub array_dir: PathBuf,
    pub zarr_format: u8,
    pub shape: [usize; 3],  // [Z, Y, X]
    pub chunks: [usize; 3], // [cZ, cY, cX]
    pub fill_value: u8,
    pub key_prefix: String, // "" for v2, "c" for v3 default
    pub dimension_separator: String,
    pub compressor: Option<ZarrV2Compressor>,
    pub global_origin_zyx: [i64; 3],
}

impl ZarrVolumeMeta {
    pub fn open(path: impl AsRef<Path>, scale_level: Option<&str>) -> Result<Self> {
        let root_dir = path.as_ref().to_path_buf();
        let (array_dir, is_v3) = if let Some(lvl) = scale_level {
            let d = root_dir.join(lvl);
            let v3 = d.join("zarr.json").exists() && !d.join(".zarray").exists();
            (d, v3)
        } else if root_dir.join(".zarray").exists() {
            (root_dir.clone(), false)
        } else if root_dir.join("0").join(".zarray").exists() {
            (root_dir.join("0"), false)
        } else if root_dir.join("zarr.json").exists() {
            let txt = fs::read_to_string(root_dir.join("zarr.json")).unwrap_or_default();
            if txt.contains("\"node_type\"") && txt.contains("\"array\"") {
                (root_dir.clone(), true)
            } else if root_dir.join("0").join("zarr.json").exists() {
                (root_dir.join("0"), true)
            } else {
                (root_dir.clone(), true)
            }
        } else if root_dir.join("0").join("zarr.json").exists() {
            (root_dir.join("0"), true)
        } else {
            return Err(ZarrError::Unsupported(format!(
                "No .zarray or zarr.json found in {:?} or {:?}",
                root_dir,
                root_dir.join("0")
            )));
        };

        // Optional global_origin_zyx from .zattrs or root zarr.json attributes
        let mut global_origin_zyx = [0i64; 3];
        for attr_file in [root_dir.join(".zattrs"), root_dir.join("zarr.json")] {
            if attr_file.exists()
                && let Ok(text) = fs::read_to_string(&attr_file)
                    && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                        let attr_node = val.get("attributes").unwrap_or(&val);
                        if let Some(arr) = attr_node.get("global_origin_zyx").and_then(|v| v.as_array())
                            && arr.len() == 3 {
                                global_origin_zyx = [
                                    arr[0].as_i64().unwrap_or(0),
                                    arr[1].as_i64().unwrap_or(0),
                                    arr[2].as_i64().unwrap_or(0),
                                ];
                            }
                    }
        }

        if is_v3 {
            let meta_bytes = fs::read(array_dir.join("zarr.json"))?;
            let v: serde_json::Value = serde_json::from_slice(&meta_bytes)?;
            let parse3 = |node: &serde_json::Value, name: &str| -> Result<[usize; 3]> {
                let arr = node.as_array().ok_or_else(|| ZarrError::Unsupported(format!("v3 missing {name}")))?;
                if arr.len() != 3 {
                    return Err(ZarrError::Unsupported(format!("v3 {name} must be 3D")));
                }
                Ok([
                    arr[0].as_u64().unwrap_or(0) as usize,
                    arr[1].as_u64().unwrap_or(0) as usize,
                    arr[2].as_u64().unwrap_or(0) as usize,
                ])
            };
            let shape = parse3(&v["shape"], "shape")?;
            let chunks = parse3(&v["chunk_grid"]["configuration"]["chunk_shape"], "chunk_shape")?;
            let dtype = v.get("data_type").and_then(|d| d.as_str()).unwrap_or("uint8");
            if dtype != "uint8" {
                return Err(ZarrError::Unsupported(format!("Only uint8 Zarr v3 supported, got {dtype}")));
            }
            let fill_value = v.get("fill_value").and_then(|f| f.as_u64()).unwrap_or(0) as u8;
            let enc_name = v.pointer("/chunk_key_encoding/name").and_then(|s| s.as_str()).unwrap_or("default");
            let is_v2_enc = enc_name == "v2";
            let sep = v
                .pointer("/chunk_key_encoding/configuration/separator")
                .and_then(|s| s.as_str())
                .unwrap_or(if is_v2_enc { "." } else { "/" })
                .to_string();
            let key_prefix = if is_v2_enc { String::new() } else { "c".to_string() };
            let mut compressor = None;
            if let Some(codecs) = v.get("codecs").and_then(|c| c.as_array()) {
                for c in codecs {
                    match c.get("name").and_then(|n| n.as_str()).unwrap_or("") {
                        "blosc" => {
                            compressor = Some(ZarrV2Compressor {
                                id: "blosc".to_string(),
                                cname: c.pointer("/configuration/cname").and_then(|s| s.as_str()).map(String::from),
                                clevel: None,
                                shuffle: None,
                                blocksize: None,
                            });
                        }
                        "zstd" => {
                            compressor = Some(ZarrV2Compressor {
                                id: "zstd".to_string(),
                                cname: None,
                                clevel: None,
                                shuffle: None,
                                blocksize: None,
                            });
                        }
                        _ => {}
                    }
                }
            }
            return Ok(Self {
                root_dir,
                array_dir,
                zarr_format: 3,
                shape,
                chunks,
                fill_value,
                key_prefix,
                dimension_separator: sep,
                compressor,
                global_origin_zyx,
            });
        }

        let meta_bytes = fs::read(array_dir.join(".zarray"))?;
        let raw: ZarrV2ArrayMeta = serde_json::from_slice(&meta_bytes)?;
        if raw.dtype != "|u1" && raw.dtype != "<u1" && raw.dtype != "u1" {
            return Err(ZarrError::Unsupported(format!(
                "Only uint8 (|u1) OME-Zarr is supported in v0.1, got {}",
                raw.dtype
            )));
        }
        if raw.order != "C" {
            return Err(ZarrError::Unsupported(format!(
                "Only C-order Zarr arrays are supported, got {}",
                raw.order
            )));
        }

        let fill_value = raw
            .fill_value
            .as_ref()
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u8;

        Ok(Self {
            root_dir,
            array_dir,
            zarr_format: 2,
            shape: raw.shape,
            chunks: raw.chunks,
            fill_value,
            key_prefix: String::new(),
            dimension_separator: raw.dimension_separator,
            compressor: raw.compressor,
            global_origin_zyx,
        })
    }

    pub fn chunk_grid_shape(&self) -> [usize; 3] {
        [
            self.shape[0].div_ceil(self.chunks[0]),
            self.shape[1].div_ceil(self.chunks[1]),
            self.shape[2].div_ceil(self.chunks[2]),
        ]
    }

    pub fn chunk_voxels(&self) -> usize {
        self.chunks[0] * self.chunks[1] * self.chunks[2]
    }

    pub fn chunk_path(&self, cz: usize, cy: usize, cx: usize) -> PathBuf {
        let base = if self.key_prefix.is_empty() {
            self.array_dir.clone()
        } else {
            self.array_dir.join(&self.key_prefix)
        };
        if self.dimension_separator == "/" {
            base.join(cz.to_string()).join(cy.to_string()).join(cx.to_string())
        } else {
            base.join(format!(
                "{}{}{}{}{}",
                cz, self.dimension_separator, cy, self.dimension_separator, cx
            ))
        }
    }
}

/// Blosc v1 pure-Rust decompressor supporting memcpy, LZ4, and Zstd + ByteShuffle/BitShuffle.
pub fn decompress_blosc(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() < 16 {
        return Err(ZarrError::CorruptChunk("Blosc header < 16 bytes".into()));
    }
    let _version = data[0];
    let _versionlz = data[1];
    let flags = data[2];
    let typesize = data[3] as usize;
    let nbytes = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let blocksize = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
    let cbytes = u32::from_le_bytes([data[12], data[13], data[14], data[15]]) as usize;

    if cbytes > data.len() {
        return Err(ZarrError::CorruptChunk(format!(
            "Blosc cbytes ({cbytes}) > buffer len ({})",
            data.len()
        )));
    }
    if nbytes == 0 {
        return Ok(Vec::new());
    }

    let do_shuffle = (flags & 0x01) != 0;
    let is_memcpy = (flags & 0x02) != 0;
    let do_bitshuffle = (flags & 0x04) != 0;
    let comp_code = (flags & 0xE0) >> 5;
    // Blosc v1 comp_code: 0=blosclz, 1=lz4, 2=snappy, 3=zlib, 4=zstd

    if is_memcpy {
        if 16 + nbytes > data.len() {
            return Err(ZarrError::CorruptChunk("Blosc memcpy truncated".into()));
        }
        return Ok(data[16..16 + nbytes].to_vec());
    }

    if blocksize == 0 {
        return Err(ZarrError::CorruptChunk("Blosc blocksize == 0".into()));
    }

    let nblocks = nbytes.div_ceil(blocksize);
    let bstarts_offset = 16;
    let bstarts_end = bstarts_offset + nblocks * 4;
    if bstarts_end > data.len() {
        return Err(ZarrError::CorruptChunk("Blosc bstarts table truncated".into()));
    }

    let mut out = vec![0u8; nbytes];
    // Fast parallel multi-block decoding via rayon when nblocks >= 4!
    let decode_block = |b: usize, dst: &mut [u8]| -> Result<()> {
        let off = bstarts_offset + b * 4;
        let bstart = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
            as usize;
        if bstart + 4 > data.len() {
            return Err(ZarrError::CorruptChunk("Blosc block header truncated".into()));
        }
        let csize_i32 = i32::from_le_bytes([
            data[bstart],
            data[bstart + 1],
            data[bstart + 2],
            data[bstart + 3],
        ]);
        let dst_len = dst.len();
        let need_unshuffle = (do_shuffle && typesize > 1) || (do_bitshuffle && typesize >= 1);

        if csize_i32 <= 0 {
            let raw_len = (-csize_i32) as usize;
            if raw_len == 0 {
                dst.fill(0);
                return Ok(());
            } else if bstart + 4 + raw_len <= data.len() && raw_len == dst_len {
                let raw = &data[bstart + 4..bstart + 4 + raw_len];
                if do_shuffle && typesize > 1 {
                    byte_unshuffle(raw, dst, typesize);
                } else if do_bitshuffle && typesize >= 1 {
                    bit_unshuffle(raw, dst, typesize);
                } else {
                    dst.copy_from_slice(raw);
                }
                return Ok(());
            } else {
                return Err(ZarrError::CorruptChunk("Blosc raw block truncated".into()));
            }
        }

        let csize = csize_i32 as usize;
        let src_end = bstart + 4 + csize;
        if src_end > data.len() {
            return Err(ZarrError::CorruptChunk("Blosc compressed block truncated".into()));
        }
        let cslice = &data[bstart + 4..src_end];

        if csize == dst_len && comp_code != 4 {
            if do_shuffle && typesize > 1 {
                byte_unshuffle(cslice, dst, typesize);
            } else if do_bitshuffle && typesize >= 1 {
                bit_unshuffle(cslice, dst, typesize);
            } else {
                dst.copy_from_slice(cslice);
            }
            return Ok(());
        }

        let mut scratch = if need_unshuffle {
            Vec::with_capacity(dst_len)
        } else {
            Vec::new()
        };

        match comp_code {
            1 => {
                if need_unshuffle {
                    scratch = lz4_flex::block::decompress(cslice, dst_len)
                        .map_err(|e| ZarrError::CorruptChunk(format!("LZ4: {e}")))?;
                } else {
                    let dec_len = lz4_flex::block::decompress_into(cslice, dst)
                        .map_err(|e| ZarrError::CorruptChunk(format!("LZ4: {e}")))?;
                    if dec_len != dst_len {
                        return Err(ZarrError::CorruptChunk(format!(
                            "Blosc LZ4 block {b} decoded {dec_len}, expected {dst_len}"
                        )));
                    }
                    return Ok(());
                }
            }
            4 => {
                let mut decoder = ruzstd::StreamingDecoder::new(cslice)
                    .map_err(|e| ZarrError::CorruptChunk(format!("Zstd init: {e}")))?;
                if need_unshuffle {
                    decoder
                        .read_to_end(&mut scratch)
                        .map_err(|e| ZarrError::CorruptChunk(format!("Zstd read: {e}")))?;
                } else {
                    // Decode directly into dst slice with ZERO extra Vec allocation!
                    let mut filled = 0;
                    while filled < dst_len {
                        let n = decoder
                            .read(&mut dst[filled..])
                            .map_err(|e| ZarrError::CorruptChunk(format!("Zstd read: {e}")))?;
                        if n == 0 {
                            break;
                        }
                        filled += n;
                    }
                    if filled != dst_len {
                        return Err(ZarrError::CorruptChunk(format!(
                            "Blosc Zstd block {b} decoded {filled}, expected {dst_len}"
                        )));
                    }
                    return Ok(());
                }
            }
            other => {
                return Err(ZarrError::Unsupported(format!(
                    "Unsupported Blosc codec code {other}"
                )));
            }
        }

        if scratch.len() != dst_len {
            return Err(ZarrError::CorruptChunk(format!(
                "Blosc block {b} decoded {} bytes, expected {dst_len}",
                scratch.len()
            )));
        }
        if do_shuffle && typesize > 1 {
            byte_unshuffle(&scratch, dst, typesize);
        } else if do_bitshuffle && typesize >= 1 {
            bit_unshuffle(&scratch, dst, typesize);
        } else {
            dst.copy_from_slice(&scratch);
        }
        Ok(())
    };

    if nblocks >= 4 {
        use rayon::prelude::*;
        out.par_chunks_mut(blocksize)
            .enumerate()
            .try_for_each(|(b, dst)| decode_block(b, dst))?;
    } else {
        for (b, dst) in out.chunks_mut(blocksize).enumerate() {
            decode_block(b, dst)?;
        }
    }

    Ok(out)
}

#[inline]
fn byte_unshuffle(src: &[u8], dst: &mut [u8], typesize: usize) {
    let n = src.len();
    let elems = n / typesize;
    let rem = n % typesize;
    for byte_idx in 0..typesize {
        let base = byte_idx * elems;
        for i in 0..elems {
            dst[i * typesize + byte_idx] = src[base + i];
        }
    }
    if rem > 0 {
        let tail = elems * typesize;
        dst[tail..].copy_from_slice(&src[tail..]);
    }
}

#[inline]
fn bit_unshuffle(src: &[u8], dst: &mut [u8], typesize: usize) {
    // Bitshuffle operates on blocks of 8 elements (8 * typesize bytes)
    let n = src.len();
    let group_bytes = 8 * typesize;
    let full_bytes = (n / group_bytes) * group_bytes;
    let n_groups = full_bytes / group_bytes;
    let total_elems = n_groups * 8;
    let n_bits = typesize * 8;

    dst.fill(0);
    for bit in 0..n_bits {
        let out_byte_in_elem = bit / 8;
        let out_bit_in_byte = bit % 8;
        let src_row_off = bit * n_groups;
        for g in 0..n_groups {
            let packed = src[src_row_off + g];
            let base_elem = g * 8;
            for k in 0..8 {
                if ((packed >> k) & 1) != 0 {
                    let elem_idx = base_elem + k;
                    dst[elem_idx * typesize + out_byte_in_elem] |= 1u8 << out_bit_in_byte;
                }
            }
        }
    }
    let _ = total_elems;
    if full_bytes < n {
        dst[full_bytes..].copy_from_slice(&src[full_bytes..]);
    }
}

/// Zero-copy chunk storage: uncompressed local chunks stay mmap'd without memcpy.
pub enum ChunkData {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl ChunkData {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            ChunkData::Mmap(m) => &m[..],
            ChunkData::Owned(v) => &v[..],
        }
    }
}

/// Bounded-RAM thread-safe LRU chunk cache for OME-Zarr streaming.
struct LruState {
    map: HashMap<(usize, usize, usize), Arc<ChunkData>>,
    order: VecDeque<(usize, usize, usize)>,
    max_chunks: usize,
    hits: u64,
    misses: u64,
}

pub struct ZarrReader {
    pub meta: ZarrVolumeMeta,
    cache: Mutex<LruState>,
}

impl ZarrReader {
    pub fn open(path: impl AsRef<Path>, scale_level: Option<&str>, max_cached_chunks: usize) -> Result<Self> {
        let meta = ZarrVolumeMeta::open(path, scale_level)?;
        Ok(Self {
            meta,
            cache: Mutex::new(LruState {
                map: HashMap::with_capacity(max_cached_chunks.min(256)),
                order: VecDeque::with_capacity(max_cached_chunks.min(256)),
                max_chunks: max_cached_chunks.max(8),
                hits: 0,
                misses: 0,
            }),
        })
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        let st = self.cache.lock().unwrap();
        (st.hits, st.misses)
    }

    pub fn read_chunk(&self, cz: usize, cy: usize, cx: usize) -> Result<Arc<ChunkData>> {
        let key = (cz, cy, cx);
        {
            let mut st = self.cache.lock().unwrap();
            if let Some(buf) = st.map.get(&key).cloned() {
                st.hits += 1;
                return Ok(buf);
            }
            st.misses += 1;
        }

        let path = self.meta.chunk_path(cz, cy, cx);
        let expected = self.meta.chunk_voxels();
        let data = if !path.exists() {
            ChunkData::Owned(vec![self.meta.fill_value; expected])
        } else {
            let file = File::open(&path)?;
            let mmap = unsafe { Mmap::map(&file)? };
            match &self.meta.compressor {
                None => {
                    if mmap.len() != expected {
                        return Err(ZarrError::CorruptChunk(format!(
                            "Raw chunk {:?} has {} bytes, expected {expected}",
                            path,
                            mmap.len()
                        )));
                    }
                    ChunkData::Mmap(mmap)
                }
                Some(comp) => match comp.id.as_str() {
                    "blosc" => ChunkData::Owned(decompress_blosc(&mmap)?),
                    "zstd" => {
                        let mut decoder = ruzstd::StreamingDecoder::new(&mmap[..])
                            .map_err(|e| ZarrError::CorruptChunk(format!("Zstd: {e}")))?;
                        let mut out = Vec::with_capacity(expected);
                        decoder.read_to_end(&mut out)?;
                        ChunkData::Owned(out)
                    }
                    other => {
                        return Err(ZarrError::Unsupported(format!(
                            "Unsupported Zarr compressor: {other}"
                        )));
                    }
                },
            }
        };

        let arc = Arc::new(data);
        let mut st = self.cache.lock().unwrap();
        if !st.map.contains_key(&key) {
            if st.order.len() >= st.max_chunks
                && let Some(old) = st.order.pop_front() {
                    st.map.remove(&old);
                }
            st.order.push_back(key);
            st.map.insert(key, Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// Extract a padded 3D tile `[z0 - halo .. z0 + sz + halo]`.
    /// When `zero_pad_outside` is false, uses clamp-to-edge (for CT intensity).
    /// When `zero_pad_outside` is true, fills out-of-bounds voxels with 0 (required for
    /// exact (26,6)-topology invariance at volume boundaries!).
    pub fn read_padded_tile_ex(
        &self,
        origin: [usize; 3],
        size: [usize; 3],
        halo: usize,
        zero_pad_outside: bool,
    ) -> Result<(Vec<u8>, [usize; 3])> {
        let pad_shape = [size[0] + 2 * halo, size[1] + 2 * halo, size[2] + 2 * halo];
        let mut out = vec![if zero_pad_outside { 0 } else { self.meta.fill_value }; pad_shape[0] * pad_shape[1] * pad_shape[2]];
        let [vz, vy, vx] = self.meta.shape;
        let [cz_sz, cy_sz, cx_sz] = self.meta.chunks;

        let z_min = origin[0] as isize - halo as isize;
        let y_min = origin[1] as isize - halo as isize;
        let x_min = origin[2] as isize - halo as isize;

        let z_max = z_min + pad_shape[0] as isize - 1;
        let y_max = y_min + pad_shape[1] as isize - 1;
        let x_max = x_min + pad_shape[2] as isize - 1;

        let cz_lo = (z_min.clamp(0, vz as isize - 1) as usize) / cz_sz;
        let cz_hi = (z_max.clamp(0, vz as isize - 1) as usize) / cz_sz;
        let cy_lo = (y_min.clamp(0, vy as isize - 1) as usize) / cy_sz;
        let cy_hi = (y_max.clamp(0, vy as isize - 1) as usize) / cy_sz;
        let cx_lo = (x_min.clamp(0, vx as isize - 1) as usize) / cx_sz;
        let cx_hi = (x_max.clamp(0, vx as isize - 1) as usize) / cx_sz;

        let mut local_chunks: HashMap<(usize, usize, usize), Arc<ChunkData>> = HashMap::new();
        for cz in cz_lo..=cz_hi {
            for cy in cy_lo..=cy_hi {
                for cx in cx_lo..=cx_hi {
                    local_chunks.insert((cz, cy, cx), self.read_chunk(cz, cy, cx)?);
                }
            }
        }

        let stride_y = pad_shape[2];
        let stride_z = pad_shape[1] * pad_shape[2];
        let c_stride_y = cx_sz;
        let c_stride_z = cy_sz * cx_sz;

        for lz in 0..pad_shape[0] {
            let gz_raw = z_min + lz as isize;
            if zero_pad_outside && (gz_raw < 0 || gz_raw >= vz as isize) {
                continue;
            }
            let gz = gz_raw.clamp(0, vz as isize - 1) as usize;
            let cz = gz / cz_sz;
            let iz = gz % cz_sz;
            for ly in 0..pad_shape[1] {
                let gy_raw = y_min + ly as isize;
                if zero_pad_outside && (gy_raw < 0 || gy_raw >= vy as isize) {
                    continue;
                }
                let gy = gy_raw.clamp(0, vy as isize - 1) as usize;
                let cy = gy / cy_sz;
                let iy = gy % cy_sz;
                let dst_row_base = lz * stride_z + ly * stride_y;

                let mut lx = 0;
                while lx < pad_shape[2] {
                    let g_raw = x_min + lx as isize;
                    if zero_pad_outside && (g_raw < 0 || g_raw >= vx as isize) {
                        lx += 1;
                        continue;
                    }
                    let gx = g_raw.clamp(0, vx as isize - 1) as usize;
                    let cx = gx / cx_sz;
                    let ix = gx % cx_sz;
                    let chunk = local_chunks[&(cz, cy, cx)].as_slice();
                    if g_raw >= 0 && (g_raw as usize) < vx {
                        let avail_chunk = cx_sz - ix;
                        let avail_vol = vx - gx;
                        let avail_dst = pad_shape[2] - lx;
                        let run = avail_chunk.min(avail_vol).min(avail_dst);
                        let src_off = iz * c_stride_z + iy * c_stride_y + ix;
                        out[dst_row_base + lx..dst_row_base + lx + run]
                            .copy_from_slice(&chunk[src_off..src_off + run]);
                        lx += run;
                    } else {
                        out[dst_row_base + lx] = chunk[iz * c_stride_z + iy * c_stride_y + ix];
                        lx += 1;
                    }
                }
            }
        }

        Ok((out, pad_shape))
    }

    pub fn read_padded_tile(
        &self,
        origin: [usize; 3],
        size: [usize; 3],
        halo: usize,
    ) -> Result<(Vec<u8>, [usize; 3])> {
        self.read_padded_tile_ex(origin, size, halo, false)
    }

    /// Sample a single voxel with clamp-to-edge (convenience for trilinear/B-spline sampling).
    #[inline]
    pub fn sample_u8(&self, gz: isize, gy: isize, gx: isize) -> Result<u8> {
        let z = gz.clamp(0, self.meta.shape[0] as isize - 1) as usize;
        let y = gy.clamp(0, self.meta.shape[1] as isize - 1) as usize;
        let x = gx.clamp(0, self.meta.shape[2] as isize - 1) as usize;
        let cz = z / self.meta.chunks[0];
        let cy = y / self.meta.chunks[1];
        let cx = x / self.meta.chunks[2];
        let chunk = self.read_chunk(cz, cy, cx)?;
        let iz = z % self.meta.chunks[0];
        let iy = y % self.meta.chunks[1];
        let ix = x % self.meta.chunks[2];
        Ok(chunk.as_slice()[iz * self.meta.chunks[1] * self.meta.chunks[2] + iy * self.meta.chunks[2] + ix])
    }
}

/// Fast u64 all-zero check for OME-Zarr sparse chunk skipping.
#[inline]
pub fn is_all_zero_u64(buf: &[u8]) -> bool {
    let (prefix, middle, suffix) = unsafe { buf.align_to::<u64>() };
    prefix.iter().all(|&b| b == 0)
        && middle.iter().all(|&w| w == 0)
        && suffix.iter().all(|&b| b == 0)
}

/// Pure-Rust Blosc1-LZ4 chunk encoder for `|u1` (typesize=1) Zarr v2 chunks.
/// Readable by `numcodecs.Blosc`, `zarr-python`, and `vc_reader`.
pub fn encode_blosc_lz4_u8(src: &[u8]) -> Vec<u8> {
    const BLOSC_VERSION_FORMAT: u8 = 2;
    const BLOSC_LZ4_VERSION_FORMAT: u8 = 1;
    const BLOSC_LZ4_FORMAT: u8 = 1;
    const BLOSC_MEMCPYED: u8 = 0x02;
    const DONT_SPLIT: u8 = 0x10;
    const HEADER_LEN: usize = 16;
    const MIN_BUFFERSIZE: usize = 128;
    const DEFAULT_BLOCKSIZE: usize = 256 * 1024;

    let nbytes = src.len();
    assert!(nbytes <= i32::MAX as usize, "Blosc1 chunk exceeds 2 GiB");

    let blocksize = nbytes.clamp(1, DEFAULT_BLOCKSIZE);
    let base_flags = (BLOSC_LZ4_FORMAT << 5) | DONT_SPLIT;

    if nbytes < MIN_BUFFERSIZE {
        let total = HEADER_LEN + nbytes;
        let mut out = Vec::with_capacity(total);
        out.push(BLOSC_VERSION_FORMAT);
        out.push(BLOSC_LZ4_VERSION_FORMAT);
        out.push(base_flags | BLOSC_MEMCPYED);
        out.push(1);
        out.extend_from_slice(&(nbytes as u32).to_le_bytes());
        out.extend_from_slice(&(blocksize as u32).to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(src);
        return out;
    }

    let nblocks = nbytes.div_ceil(blocksize);
    let bstarts_bytes = nblocks * 4;
    let mut out = Vec::with_capacity(HEADER_LEN + bstarts_bytes + nbytes / 2);

    out.resize(HEADER_LEN + bstarts_bytes, 0);
    out[0] = BLOSC_VERSION_FORMAT;
    out[1] = BLOSC_LZ4_VERSION_FORMAT;
    out[2] = base_flags;
    out[3] = 1;
    out[4..8].copy_from_slice(&(nbytes as u32).to_le_bytes());
    out[8..12].copy_from_slice(&(blocksize as u32).to_le_bytes());

    let mut aborted_to_memcpy = false;
    for j in 0..nblocks {
        let start = j * blocksize;
        let end = (start + blocksize).min(nbytes);
        let block = &src[start..end];
        let bsize = block.len();

        let bstart = out.len() as i32;
        out[HEADER_LEN + j * 4..HEADER_LEN + (j + 1) * 4]
            .copy_from_slice(&bstart.to_le_bytes());

        let comp = lz4_flex::block::compress(block);
        if comp.len() < bsize {
            out.extend_from_slice(&(comp.len() as i32).to_le_bytes());
            out.extend_from_slice(&comp);
        } else {
            out.extend_from_slice(&(bsize as i32).to_le_bytes());
            out.extend_from_slice(block);
        }

        if out.len() >= HEADER_LEN + nbytes {
            aborted_to_memcpy = true;
            break;
        }
    }

    if aborted_to_memcpy {
        let total = HEADER_LEN + nbytes;
        out.truncate(HEADER_LEN);
        out[2] = base_flags | BLOSC_MEMCPYED;
        out[12..16].copy_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(src);
        return out;
    }

    let total = out.len() as u32;
    out[12..16].copy_from_slice(&total.to_le_bytes());
    out
}

/// Create a VC3D-compatible OME-Zarr v2 output store with optional Blosc-LZ4 compression.
pub fn create_ome_zarr_v2_ex(
    out_root: impl AsRef<Path>,
    shape: [usize; 3],
    chunks: [usize; 3],
    global_origin_zyx: [i64; 3],
    compress_lz4: bool,
) -> Result<ZarrVolumeMeta> {
    let root = out_root.as_ref();
    let arr_dir = root.join("0");
    fs::create_dir_all(&arr_dir)?;

    fs::write(root.join(".zgroup"), r#"{"zarr_format": 2}"#)?;
    let zattrs = serde_json::json!({
        "global_origin_zyx": global_origin_zyx,
        "multiscales": [{
            "axes": [
                {"name": "z", "type": "space"},
                {"name": "y", "type": "space"},
                {"name": "x", "type": "space"}
            ],
            "datasets": [{
                "path": "0",
                "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]
            }]
        }]
    });
    fs::write(root.join(".zattrs"), serde_json::to_vec_pretty(&zattrs)?)?;

    let compressor = if compress_lz4 {
        Some(ZarrV2Compressor {
            id: "blosc".to_string(),
            cname: Some("lz4".to_string()),
            clevel: Some(5),
            shuffle: Some(1),
            blocksize: Some(0),
        })
    } else {
        None
    };

    let zarray = ZarrV2ArrayMeta {
        shape,
        chunks,
        dtype: "|u1".to_string(),
        fill_value: Some(serde_json::Value::from(0)),
        order: "C".to_string(),
        dimension_separator: "/".to_string(),
        compressor,
        zarr_format: 2,
    };
    fs::write(arr_dir.join(".zarray"), serde_json::to_vec_pretty(&zarray)?)?;

    ZarrVolumeMeta::open(root, Some("0"))
}

/// Create a VC3D-compatible OME-Zarr v2 output store (uncompressed uint8 chunks).
pub fn create_ome_zarr_v2(
    out_root: impl AsRef<Path>,
    shape: [usize; 3],
    chunks: [usize; 3],
    global_origin_zyx: [i64; 3],
) -> Result<ZarrVolumeMeta> {
    create_ome_zarr_v2_ex(out_root, shape, chunks, global_origin_zyx, false)
}

pub fn write_raw_chunk(meta: &ZarrVolumeMeta, cz: usize, cy: usize, cx: usize, data: &[u8]) -> Result<()> {
    // Skip writing all-zero chunks (Zarr sparse optimization!)
    if meta.fill_value == 0 && is_all_zero_u64(data) {
        return Ok(());
    }
    if data.iter().all(|&b| b == meta.fill_value) {
        return Ok(());
    }
    let path = meta.chunk_path(cz, cy, cx);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut f = File::create(path)?;
    if let Some(comp) = &meta.compressor
        && comp.id == "blosc" && comp.cname.as_deref() == Some("lz4") {
            let encoded = encode_blosc_lz4_u8(data);
            f.write_all(&encoded)?;
            return Ok(());
        }
    f.write_all(data)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zarr_v3_metadata_and_chunk_read() {
        let tmp = std::env::temp_dir().join("vesuvius_snap_test_v3");
        let _ = fs::remove_dir_all(&tmp);
        let arr_dir = tmp.join("0");
        fs::create_dir_all(arr_dir.join("c").join("0").join("0")).unwrap();
        let zarr_json = r#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4, 4],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4, 4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        }"#;
        fs::write(arr_dir.join("zarr.json"), zarr_json).unwrap();
        let payload: Vec<u8> = (0u8..64u8).collect();
        fs::write(arr_dir.join("c").join("0").join("0").join("0"), &payload).unwrap();

        let reader = ZarrReader::open(&tmp, None, 4).unwrap();
        assert_eq!(reader.meta.zarr_format, 3);
        assert_eq!(reader.meta.shape, [4, 4, 4]);
        assert_eq!(reader.sample_u8(2, 1, 3).unwrap(), 2 * 16 + 4 + 3);
        let _ = fs::remove_dir_all(&tmp);
    }
}
