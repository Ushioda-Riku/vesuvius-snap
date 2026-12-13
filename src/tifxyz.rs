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
        write_f32_tiff(dir.join("x.tif"), &self.x, self.width, self.height)?;
        write_f32_tiff(dir.join("y.tif"), &self.y, self.width, self.height)?;
        write_f32_tiff(dir.join("z.tif"), &self.z, self.width, self.height)?;

        let mut mask_u8 = vec![0u8; self.width * self.height];
        for r in 0..self.height {
            for c in 0..self.width {
                if self.is_valid(r, c) {
                    mask_u8[self.idx(r, c)] = 255;
                }
            }
        }
        write_u8_tiff(dir.join("mask.tif"), &mask_u8, self.width, self.height)?;

        let mut meta = self.meta.clone();
        if let Some((min_p, max_p)) = self.compute_bbox() {
            meta.bbox = Some([min_p, max_p]);
        }
        fs::write(dir.join("meta.json"), serde_json::to_vec_pretty(&meta)?)?;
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

fn write_u8_tiff(path: impl AsRef<Path>, data: &[u8], width: usize, height: usize) -> Result<()> {
    let file = File::create(path)?;
    let mut encoder = TiffEncoder::new(file)?;
    encoder.write_image::<Gray8>(width as u32, height as u32, data)?;
    Ok(())
}
