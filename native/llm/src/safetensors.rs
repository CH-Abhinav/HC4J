//! Pure-Rust zero-dependency `.safetensors` reader (single-file and sharded
//! `model.safetensors.index.json`, `F32` / `F16` / `BF16`) and test writer.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use hc4rs::kernels::quant::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
use hc4rs::{DType, Hc4jError, Hc4jResult, Tensor, memory};

use crate::json::JsonValue;

/// Supported Safetensors scalar element types.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SafetensorsDType {
    F32,
    F16,
    BF16,
}

impl SafetensorsDType {
    fn from_tag(tag: &str) -> Hc4jResult<Self> {
        match tag.to_ascii_uppercase().as_str() {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            _ => Err(Hc4jError::Unsupported("unsupported safetensors dtype")),
        }
    }

    pub const fn tag(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
        }
    }

    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }
}

/// Metadata descriptor for one tensor in a `.safetensors` file or shard.
#[derive(Clone, Debug)]
pub struct SafetensorsTensorInfo {
    pub name: String,
    pub dtype: SafetensorsDType,
    pub shape: Vec<usize>,
    pub begin_offset: u64,
    pub end_offset: u64,
    pub payload_offset: u64,
    pub shard_path: PathBuf,
}

/// Streaming `.safetensors` reader supporting single files and sharded `model.safetensors.index.json`.
#[derive(Debug)]
pub struct SafetensorsReader {
    tensors: HashMap<String, SafetensorsTensorInfo>,
    shards: HashSet<PathBuf>,
}

impl SafetensorsReader {
    /// Opens a `.safetensors` file or model directory (`model.safetensors.index.json` or `model.safetensors`).
    pub fn open(path: impl AsRef<Path>) -> Hc4jResult<Self> {
        let path = path.as_ref();
        let mut reader = Self {
            tensors: HashMap::new(),
            shards: HashSet::new(),
        };

        if path.is_dir() {
            let index_path = path.join("model.safetensors.index.json");
            if index_path.exists() {
                reader.load_index(&index_path, path)?;
            } else {
                let single_path = path.join("model.safetensors");
                if single_path.exists() {
                    reader.load_single_shard(&single_path)?;
                } else {
                    return Err(Hc4jError::NotFound);
                }
            }
        } else {
            reader.load_single_shard(path)?;
        }

        Ok(reader)
    }

    fn load_index(&mut self, index_path: &Path, base_dir: &Path) -> Hc4jResult<()> {
        let json_str = fs::read_to_string(index_path).map_err(Hc4jError::HostIo)?;
        let root = JsonValue::parse(&json_str)?;
        let weight_map = root
            .get("weight_map")
            .and_then(JsonValue::as_object)
            .ok_or(Hc4jError::InvalidParam("invalid safetensors index: missing weight_map"))?;

        let mut shard_names = HashSet::new();
        for val in weight_map.values() {
            if let Some(s) = val.as_str() {
                shard_names.insert(s.to_string());
            }
        }
        for shard_name in shard_names {
            self.load_single_shard(&base_dir.join(shard_name))?;
        }
        Ok(())
    }

    fn load_single_shard(&mut self, shard_path: &Path) -> Hc4jResult<()> {
        let canonical = shard_path
            .canonicalize()
            .unwrap_or_else(|_| shard_path.to_path_buf());
        if self.shards.contains(&canonical) {
            return Ok(());
        }

        let mut file = File::open(&canonical).map_err(Hc4jError::HostIo)?;
        let file_len = file.metadata().map_err(Hc4jError::HostIo)?.len();
        if file_len < 8 {
            return Err(Hc4jError::InvalidParam("safetensors file smaller than 8-byte header"));
        }

        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(Hc4jError::HostIo)?;
        let header_size = u64::from_le_bytes(len_buf);
        if header_size == 0 || header_size > file_len - 8 || header_size > 128 * 1024 * 1024 {
            return Err(Hc4jError::InvalidParam("invalid safetensors header length"));
        }

        let mut header_bytes = vec![0u8; header_size as usize];
        file.read_exact(&mut header_bytes).map_err(Hc4jError::HostIo)?;
        let header_str = std::str::from_utf8(&header_bytes)
            .map_err(|_| Hc4jError::InvalidParam("invalid UTF-8 in safetensors header"))?;
        let header_json = JsonValue::parse(header_str)?;
        let header_obj = header_json
            .as_object()
            .ok_or(Hc4jError::InvalidParam("safetensors header is not a JSON object"))?;

        let payload_offset = 8u64 + header_size;
        for (name, val) in header_obj {
            if name == "__metadata__" {
                continue;
            }
            let obj = val
                .as_object()
                .ok_or(Hc4jError::InvalidParam("safetensors tensor entry is not an object"))?;
            let dtype = SafetensorsDType::from_tag(
                obj.get("dtype")
                    .and_then(JsonValue::as_str)
                    .ok_or(Hc4jError::InvalidParam("safetensors tensor missing dtype"))?,
            )?;
            let shape_arr = obj
                .get("shape")
                .and_then(JsonValue::as_array)
                .ok_or(Hc4jError::InvalidParam("safetensors tensor missing shape"))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                shape.push(
                    dim.as_usize()
                        .ok_or(Hc4jError::InvalidParam("invalid safetensors dim"))?,
                );
            }
            let offsets = obj
                .get("data_offsets")
                .and_then(JsonValue::as_array)
                .filter(|a| a.len() == 2)
                .ok_or(Hc4jError::InvalidParam("safetensors tensor missing data_offsets"))?;
            let begin = offsets[0]
                .as_u64()
                .ok_or(Hc4jError::InvalidParam("invalid begin offset"))?;
            let end = offsets[1]
                .as_u64()
                .ok_or(Hc4jError::InvalidParam("invalid end offset"))?;
            if end < begin || payload_offset + end > file_len {
                return Err(Hc4jError::InvalidParam("safetensors data_offsets out of bounds"));
            }

            let numel = shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                .ok_or(Hc4jError::InvalidParam("safetensors shape overflows u64"))?;
            if end - begin != numel * dtype.byte_size() as u64 {
                return Err(Hc4jError::InvalidParam(
                    "safetensors byte range does not match shape * dtype",
                ));
            }

            self.tensors.insert(
                name.clone(),
                SafetensorsTensorInfo {
                    name: name.clone(),
                    dtype,
                    shape,
                    begin_offset: begin,
                    end_offset: end,
                    payload_offset,
                    shard_path: canonical.clone(),
                },
            );
        }

        self.shards.insert(canonical);
        Ok(())
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_info(&self, name: &str) -> Option<&SafetensorsTensorInfo> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    /// Reads raw little-endian payload bytes for `name` directly from its shard file.
    pub fn read_raw_bytes(&self, name: &str) -> Hc4jResult<Vec<u8>> {
        let info = self.tensors.get(name).ok_or(Hc4jError::NotFound)?;
        let len = usize::try_from(info.end_offset - info.begin_offset)
            .map_err(|_| Hc4jError::InvalidParam("tensor byte size exceeds usize"))?;
        let mut file = File::open(&info.shard_path).map_err(Hc4jError::HostIo)?;
        file.seek(SeekFrom::Start(info.payload_offset + info.begin_offset))
            .map_err(Hc4jError::HostIo)?;
        let mut buf = vec![0u8; len];
        file.read_exact(&mut buf).map_err(Hc4jError::HostIo)?;
        Ok(buf)
    }

    /// Loads `name` into GPU memory converted to `target_dtype` (`F32` or `F16`).
    pub fn load_tensor(&self, name: &str, target_dtype: DType) -> Hc4jResult<Tensor> {
        let info = self.tensors.get(name).ok_or(Hc4jError::NotFound)?;
        let raw = self.read_raw_bytes(name)?;
        match (info.dtype, target_dtype) {
            (SafetensorsDType::F32, DType::F32) => {
                let t = Tensor::uninit(&info.shape, DType::F32)?;
                memory::write_bytes(t.id(), &raw)?;
                Ok(t)
            }
            (SafetensorsDType::F16, DType::F16) => {
                let t = Tensor::uninit(&info.shape, DType::F16)?;
                memory::write_bytes(t.id(), &raw)?;
                Ok(t)
            }
            (SafetensorsDType::F32, DType::F16) => {
                let (chunks, _) = raw.as_chunks::<4>();
                let bits: Vec<u16> = chunks
                    .iter()
                    .map(|&c| f32_to_f16_bits(f32::from_le_bytes(c)))
                    .collect();
                Tensor::from_slice_f16_bits(&bits, &info.shape)
            }
            (SafetensorsDType::F16, DType::F32) => {
                let (chunks, _) = raw.as_chunks::<2>();
                let vals: Vec<f32> = chunks
                    .iter()
                    .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
                    .collect();
                Tensor::from_f32(&vals, &info.shape)
            }
            (SafetensorsDType::BF16, DType::F32) => {
                let (chunks, _) = raw.as_chunks::<2>();
                let vals: Vec<f32> = chunks
                    .iter()
                    .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
                    .collect();
                Tensor::from_f32(&vals, &info.shape)
            }
            (SafetensorsDType::BF16, DType::F16) => {
                let (chunks, _) = raw.as_chunks::<2>();
                let bits: Vec<u16> = chunks
                    .iter()
                    .map(|&c| f32_to_f16_bits(bf16_bits_to_f32(u16::from_le_bytes(c))))
                    .collect();
                Tensor::from_slice_f16_bits(&bits, &info.shape)
            }
            _ => Err(Hc4jError::Unsupported("target_dtype must be F32 or F16")),
        }
    }
}

struct PendingPayload {
    name: String,
    dtype: SafetensorsDType,
    shape: Vec<usize>,
    data: Vec<u8>,
}

/// Test helper for writing valid `.safetensors` files.
#[derive(Default)]
pub struct SafetensorsWriter {
    entries: Vec<PendingPayload>,
}

impl SafetensorsWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_f32(&mut self, name: impl Into<String>, shape: &[usize], data: &[f32]) -> &mut Self {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.entries.push(PendingPayload {
            name: name.into(),
            dtype: SafetensorsDType::F32,
            shape: shape.to_vec(),
            data: bytes,
        });
        self
    }

    pub fn add_bf16_from_f32(&mut self, name: impl Into<String>, shape: &[usize], data: &[f32]) -> &mut Self {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        self.entries.push(PendingPayload {
            name: name.into(),
            dtype: SafetensorsDType::BF16,
            shape: shape.to_vec(),
            data: bytes,
        });
        self
    }

    pub fn add_f16_from_f32(&mut self, name: impl Into<String>, shape: &[usize], data: &[f32]) -> &mut Self {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        self.entries.push(PendingPayload {
            name: name.into(),
            dtype: SafetensorsDType::F16,
            shape: shape.to_vec(),
            data: bytes,
        });
        self
    }

    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Hc4jResult<()> {
        if let Some(parent) = path.as_ref().parent() {
            fs::create_dir_all(parent).map_err(Hc4jError::HostIo)?;
        }
        let mut header_map = BTreeMap::new();
        let mut cur = 0u64;
        for entry in &self.entries {
            let begin = cur;
            let end = begin + entry.data.len() as u64;
            cur = end;
            let mut meta = BTreeMap::new();
            meta.insert("dtype".to_string(), JsonValue::String(entry.dtype.tag().to_string()));
            meta.insert(
                "shape".to_string(),
                JsonValue::Array(entry.shape.iter().map(|&d| JsonValue::Number(d as f64)).collect()),
            );
            meta.insert(
                "data_offsets".to_string(),
                JsonValue::Array(vec![
                    JsonValue::Number(begin as f64),
                    JsonValue::Number(end as f64),
                ]),
            );
            header_map.insert(entry.name.clone(), JsonValue::Object(meta));
        }
        let header_json = JsonValue::Object(header_map).to_json_string();
        let header_bytes = header_json.as_bytes();

        let file = File::create(path.as_ref()).map_err(Hc4jError::HostIo)?;
        let mut w = BufWriter::new(file);
        w.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .map_err(Hc4jError::HostIo)?;
        w.write_all(header_bytes).map_err(Hc4jError::HostIo)?;
        for entry in &self.entries {
            w.write_all(&entry.data).map_err(Hc4jError::HostIo)?;
        }
        w.flush().map_err(Hc4jError::HostIo)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_round_trip_f32_f16_bf16() {
        let dir = std::env::temp_dir().join(format!("hc4x_st_test_{}", std::process::id()));
        let file = dir.join("model.safetensors");
        let mut writer = SafetensorsWriter::new();
        writer
            .add_f32("a", &[2, 2], &[1.0, -2.0, 3.5, 4.25])
            .add_f16_from_f32("b", &[2], &[0.5, -1.5])
            .add_bf16_from_f32("c", &[2], &[2.0, -4.0]);
        writer.write_to_file(&file).unwrap();

        let reader = SafetensorsReader::open(&dir).unwrap();
        assert!(reader.has_tensor("a"));
        assert_eq!(reader.tensor_info("a").unwrap().shape, vec![2, 2]);
        assert_eq!(reader.tensor_info("b").unwrap().dtype, SafetensorsDType::F16);
        assert_eq!(reader.tensor_info("c").unwrap().dtype, SafetensorsDType::BF16);

        let _ = fs::remove_dir_all(&dir);
    }
}
