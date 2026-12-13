//! Pure-Rust reader/writer for Vesuvius Challenge `tifxyz` quadmesh surfaces
//! (`x.tif`, `y.tif`, `z.tif` float32 2D grids + `meta.json`).

use std::fs::{self, File};
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tiff::decoder::{Decoder, DecodingResult};
use tiff::encoder::colortype::{Gray32Float, Gray8};
use tiff::encoder::TiffEncoder;

#[derive(Debug, Error)]
pub enum TifxyzError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("TIFF error: {0}")]
    Tiff(#[from] tiff::TiffError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid tifxyz format: {0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, TifxyzError>;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TifxyzMeta {
    #[serde(default)]
    pub area_vx2: Option<f64>,
    #[serde(default)]
    pub bbox: Option<[[f64; 3]; 2]>,
    #[serde(default = "default_format")]
    pub format: String,
    #[serde(default)]
    pub scale: Option<[f64; 2]>,
    #[serde(rename = "type", default)]
    pub seg_type: Option<String>,
    #[serde(default)]
    pub uuid: Option<String>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn default_format() -> String {
    "tifxyz".to_string()
}

#[derive(Debug, Clone)]
pub struct TifxyzSurface {
    pub height: usize, // rows (v)
    pub width: usize,  // cols (u)
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    pub meta: TifxyzMeta,
}

impl TifxyzSurface {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let meta_path = dir.join("meta.json");
        let meta: TifxyzMeta = if meta_path.exists() {
            serde_json::from_slice(&fs::read(&meta_path)?)?
        } else {
            TifxyzMeta {
                area_vx2: None,
                bbox: None,
                format: "tifxyz".to_string(),
                scale: None,
                seg_type: Some("seg".to_string()),
                uuid: None,
                extra: serde_json::Map::new(),
            }
        };

        let (x, wx, hx) = read_f32_tiff(dir.join("x.tif"))?;
        let (y, wy, hy) = read_f32_tiff(dir.join("y.tif"))?;
        let (z, wz, hz) = read_f32_tiff(dir.join("z.tif"))?;

        if wx != wy || wx != wz || hx != hy || hx != hz {
            return Err(TifxyzError::Invalid(format!(
                "Mismatched TIFF dimensions: x=({wx},{hx}) y=({wy},{hy}) z=({wz},{hz})"
            )));
        }

        Ok(Self {
            height: hx,
            width: wx,
            x,
            y,
            z,
            meta,
        })
    }

    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let n = self.width * self.height;
        let mut x_out = vec![-1.0f32; n];
        let mut y_out = vec![-1.0f32; n];
        let mut z_out = vec![-1.0f32; n];
        let mut mask_u8 = vec![0u8; n];
        for r in 0..self.height {
            for c in 0..self.width {
                let i = self.idx(r, c);
                if self.is_valid(r, c) {
                    x_out[i] = self.x[i];
                    y_out[i] = self.y[i];
                    z_out[i] = self.z[i];
                    mask_u8[i] = 255;
                }
            }
        }
        write_f32_tiff(dir.join("x.tif"), &x_out, self.width, self.height)?;
        write_f32_tiff(dir.join("y.tif"), &y_out, self.width, self.height)?;
        write_f32_tiff(dir.join("z.tif"), &z_out, self.width, self.height)?;
        write_u8_tiff(dir.join("mask.tif"), &mask_u8, self.width, self.height)?;

        let mut meta = self.meta.clone();
        if let Some((min_p, max_p)) = self.compute_bbox() {
            meta.bbox = Some([min_p, max_p]);
        }
        if meta.uuid.as_deref().is_none_or(|s| s.is_empty()) {
            meta.uuid = Some(generate_uuid_v4(self.width, self.height));
        }
        let area_vx2 = self.compute_area_vx2();
        meta.area_vx2 = Some(area_vx2);
        meta.extra
            .entry("area".to_string())
            .or_insert_with(|| serde_json::json!(area_vx2));

        let tmp_meta = dir.join("meta.json.tmp");
        let mut bytes = serde_json::to_vec_pretty(&meta)?;
        bytes.push(b'\n');
        fs::write(&tmp_meta, bytes)?;
        fs::rename(&tmp_meta, dir.join("meta.json"))?;
        Ok(())
    }

    #[inline]
    pub fn idx(&self, r: usize, c: usize) -> usize {
        r * self.width + c
    }

    #[inline]
    pub fn is_valid(&self, r: usize, c: usize) -> bool {
        let i = self.idx(r, c);
        let x = self.x[i];
        let y = self.y[i];
        let z = self.z[i];
        x >= 0.0
            && y >= 0.0
            && z >= 0.0
            && x.is_finite()
            && y.is_finite()
            && z.is_finite()
            && (x != 0.0 || y != 0.0 || z != 0.0)
    }

    #[inline]
    pub fn pos(&self, r: usize, c: usize) -> [f64; 3] {
        let i = self.idx(r, c);
        [self.x[i] as f64, self.y[i] as f64, self.z[i] as f64]
    }

    pub fn compute_area_vx2(&self) -> f64 {
        let mut area = 0.0f64;
        for r in 0..self.height.saturating_sub(1) {
            for c in 0..self.width.saturating_sub(1) {
                if self.is_valid(r, c)
                    && self.is_valid(r, c + 1)
                    && self.is_valid(r + 1, c)
                    && self.is_valid(r + 1, c + 1)
                {
                    let p00 = self.pos(r, c);
                    let p01 = self.pos(r, c + 1);
                    let p10 = self.pos(r + 1, c);
                    let p11 = self.pos(r + 1, c + 1);
                    let d1 = sub3(p11, p00);
                    let d2 = sub3(p10, p01);
                    let cr = crate::math::cross3(d1, d2);
                    area += 0.5 * crate::math::dot3(cr, cr).sqrt();
                }
            }
        }
        area
    }

    pub fn compute_bbox(&self) -> Option<([f64; 3], [f64; 3])> {
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        let mut any = false;
        for r in 0..self.height {
            for c in 0..self.width {
                if self.is_valid(r, c) {
                    let p = self.pos(r, c);
                    for k in 0..3 {
                        mn[k] = mn[k].min(p[k]);
                        mx[k] = mx[k].max(p[k]);
                    }
                    any = true;
                }
            }
        }
        if any { Some((mn, mx)) } else { None }
    }

    /// Compute unit surface normals at every valid grid vertex via central differences (du × dv).
    pub fn compute_normals(&self) -> Vec<Option<[f64; 3]>> {
        let mut normals = vec![None; self.height * self.width];
        for r in 0..self.height {
            for c in 0..self.width {
                if !self.is_valid(r, c) {
                    continue;
                }
                let du = if c > 0 && c + 1 < self.width && self.is_valid(r, c - 1) && self.is_valid(r, c + 1) {
                    sub3(self.pos(r, c + 1), self.pos(r, c - 1))
                } else if c + 1 < self.width && self.is_valid(r, c + 1) {
                    sub3(self.pos(r, c + 1), self.pos(r, c))
                } else if c > 0 && self.is_valid(r, c - 1) {
                    sub3(self.pos(r, c), self.pos(r, c - 1))
                } else {
                    continue;
                };

                let dv = if r > 0 && r + 1 < self.height && self.is_valid(r - 1, c) && self.is_valid(r + 1, c) {
                    sub3(self.pos(r + 1, c), self.pos(r - 1, c))
                } else if r + 1 < self.height && self.is_valid(r + 1, c) {
                    sub3(self.pos(r + 1, c), self.pos(r, c))
                } else if r > 0 && self.is_valid(r - 1, c) {
                    sub3(self.pos(r, c), self.pos(r - 1, c))
                } else {
                    continue;
                };

                let n = crate::math::cross3(du, dv);
                let len = crate::math::dot3(n, n).sqrt();
                if len > 1e-9 {
                    normals[self.idx(r, c)] = Some([n[0] / len, n[1] / len, n[2] / len]);
                }
            }
        }
        normals
    }
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn read_f32_tiff(path: impl AsRef<Path>) -> Result<(Vec<f32>, usize, usize)> {
    let file = File::open(path)?;
    let mut decoder = Decoder::new(file)?;
    let (w, h) = decoder.dimensions()?;
    let data = match decoder.read_image()? {
        DecodingResult::F32(v) => v,
        DecodingResult::F64(v) => v.into_iter().map(|x| x as f32).collect(),
        other => {
            return Err(TifxyzError::Invalid(format!(
                "Expected F32 TIFF for tifxyz, got {:?}",
                std::mem::discriminant(&other)
            )));
        }
    };
    Ok((data, w as usize, h as usize))
}

fn write_f32_tiff(path: impl AsRef<Path>, data: &[f32], width: usize, height: usize) -> Result<()> {
    let file = File::create(path)?;
    let mut encoder = TiffEncoder::new(file)?;
    encoder.write_image::<Gray32Float>(width as u32, height as u32, data)?;
    Ok(())
}

fn generate_uuid_v4(w: usize, h: usize) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut s1 = (nanos as u64) ^ ((w as u64) << 32) ^ (h as u64) ^ 0x9E37_79B9_7F4A_7C15;
    s1 ^= s1 >> 30;
    s1 = s1.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    s1 ^= s1 >> 27;
    s1 = s1.wrapping_mul(0x94D0_49BB_1331_11EB);
    s1 ^= s1 >> 31;
    let mut s2 = ((nanos >> 64) as u64) ^ s1.rotate_left(17) ^ 0xA076_1D64_78BD_642F;
    s2 ^= s2 >> 30;
    s2 = s2.wrapping_mul(0xE703_7ED1_A0B4_28DB);
    s2 ^= s2 >> 27;
    let b = ((s1 as u128) << 64) | (s2 as u128);
    let time_low = (b >> 96) as u32;
    let time_mid = (b >> 80) as u16;
    let time_hi = (((b >> 64) as u16) & 0x0FFF) | 0x4000;
    let clock_seq = (((b >> 48) as u16) & 0x3FFF) | 0x8000;
    let node = (b as u64) & 0xFFFF_FFFF_FFFF;
    format!("{time_low:08x}-{time_mid:04x}-{time_hi:04x}-{clock_seq:04x}-{node:012x}")
}

fn write_u8_tiff(path: impl AsRef<Path>, data: &[u8], width: usize, height: usize) -> Result<()> {
    let file = File::create(path)?;
    let mut encoder = TiffEncoder::new(file)?;
    encoder.write_image::<Gray8>(width as u32, height as u32, data)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tifxyz_save_normalizes_invalid_sentinels_and_meta() {
        let tmp = std::env::temp_dir().join("vesuvius_snap_test_tifxyz_vc3d");
        let _ = fs::remove_dir_all(&tmp);
        let surf = TifxyzSurface {
            height: 2,
            width: 2,
            x: vec![10.0, 20.0, f32::NAN, 0.0],
            y: vec![10.0, 10.0, 20.0, 0.0],
            z: vec![5.0, 5.0, 5.0, 0.0],
            meta: TifxyzMeta {
                area_vx2: None,
                bbox: None,
                format: "tifxyz".to_string(),
                scale: Some([0.05, 0.05]),
                seg_type: Some("seg".to_string()),
                uuid: None,
                extra: serde_json::Map::new(),
            },
        };
        surf.save(&tmp).unwrap();
        let reloaded = TifxyzSurface::load(&tmp).unwrap();
        assert_eq!(reloaded.x[2], -1.0);
        assert_eq!(reloaded.y[2], -1.0);
        assert_eq!(reloaded.z[2], -1.0);
        assert_eq!(reloaded.x[3], -1.0);
        assert!(reloaded.meta.uuid.as_deref().is_some_and(|u| u.len() == 36));
        assert!(reloaded.meta.bbox.is_some());
        assert!(reloaded.meta.area_vx2.is_some());
        let _ = fs::remove_dir_all(&tmp);
    }
}
