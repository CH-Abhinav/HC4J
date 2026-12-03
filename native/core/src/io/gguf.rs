//! Pure-Rust, zero-dependency GGUF v2/v3 binary reader and writer.
//!
//! GGUF stores tensor dimensions inner-first (`gguf_dims = [ne0, ne1, ...]`).
//! [`GgufTensorInfo::logical_shape`] reverses `gguf_dims` to HC4X/PyTorch row-major
//! order (`[..., out_features, in_features]`).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::engine::error::{Hc4jError, Hc4jResult};
use crate::kernels::quant::{QuantType, bf16_bits_to_f32};
use crate::{DType, QuantizedTensor, Tensor, memory};

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_ARRAY_DEPTH: usize = 8;

/// Standard GGML tensor element / block types defined by the GGUF specification.
#[allow(non_camel_case_types)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    BF16,
    Unknown(u32),
}

impl GgmlType {
    /// Converts a raw GGUF `u32` type code into [`GgmlType`].
    pub const fn from_u32(code: u32) -> Self {
        match code {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            30 => Self::BF16,
            other => Self::Unknown(other),
        }
    }

    /// Returns the raw GGUF `u32` type code.
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2_K => 10,
            Self::Q3_K => 11,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::Q8_K => 15,
            Self::BF16 => 30,
            Self::Unknown(code) => code,
        }
    }

    /// Converts this GGML type to [`QuantType`] if it is one of the 4 GPU-accelerated quantized formats.
    pub const fn to_quant_type(self) -> Option<QuantType> {
        match self {
            Self::Q4_0 => Some(QuantType::Q4_0),
            Self::Q8_0 => Some(QuantType::Q8_0),
            Self::Q4_K => Some(QuantType::Q4_K),
            Self::Q6_K => Some(QuantType::Q6_K),
            _ => None,
        }
    }

    /// Returns `(block_size, block_bytes)` for known GGML types.
    pub const fn block_layout(self) -> Option<(u64, u64)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Q2_K => Some((256, 84)),
            Self::Q3_K => Some((256, 110)),
            Self::Q4_K => Some((256, 144)),
            Self::Q5_K => Some((256, 176)),
            Self::Q6_K => Some((256, 210)),
            Self::Q8_K => Some((256, 292)),
            Self::Unknown(_) => None,
        }
    }

    /// Computes exact byte size given GGUF dimensions `[ne0, ne1, ...]`.
    pub fn byte_size_for_dims(self, gguf_dims: &[u64]) -> Hc4jResult<u64> {
        if gguf_dims.is_empty() || gguf_dims.contains(&0) {
            return Err(Hc4jError::InvalidParam("GGUF tensor dims must be non-empty and positive"));
        }
        let (bs, bb) = self
            .block_layout()
            .ok_or(Hc4jError::Unsupported("unsupported GGML tensor type in GGUF"))?;
        let ne0 = gguf_dims[0];
        if !ne0.is_multiple_of(bs) {
            return Err(Hc4jError::InvalidParam(
                "GGUF inner dimension ne0 is not divisible by GGML block_size",
            ));
        }
        let total_elems = gguf_dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or(Hc4jError::InvalidParam("GGUF tensor element count overflows u64"))?;
        (total_elems / bs)
            .checked_mul(bb)
            .ok_or(Hc4jError::InvalidParam("GGUF tensor byte size overflows u64"))
    }
}

/// Typed GGUF metadata value across all 13 GGUF value tags.
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    const fn type_tag(&self) -> u32 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::Array(_) => 9,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U8(v) => Some(v as u32),
            Self::U16(v) => Some(v as u32),
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v as u64).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<Vec<&str>> {
        match self {
            Self::Array(items) => items.iter().map(GgufValue::as_str).collect(),
            _ => None,
        }
    }

    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        match self {
            Self::Array(items) => items.iter().map(GgufValue::as_f32).collect(),
            _ => None,
        }
    }
}

/// Header descriptor for one tensor in a GGUF file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTensorInfo {
    /// Tensor name in GGUF (e.g. `"blk.0.attn_q.weight"`).
    pub name: String,
    /// Raw GGUF inner-first dimensions (`[ne0, ne1, ...]`).
    pub gguf_dims: Vec<u64>,
    /// Row-major logical shape (`gguf_dims` reversed, e.g. `[out_features, in_features]`).
    pub logical_shape: Vec<u64>,
    /// GGML storage type.
    pub ggml_type: GgmlType,
    /// Byte offset relative to the start of the GGUF tensor data section (`data_offset`).
    pub offset: u64,
    /// Validated payload byte size.
    pub byte_size: u64,
}

/// Opened GGUF v2/v3 file with parsed metadata and tensor index for streaming reads.
#[derive(Debug)]
pub struct GgufFile {
    path: PathBuf,
    version: u32,
    alignment: u64,
    data_offset: u64,
    metadata: HashMap<String, GgufValue>,
    tensor_names: Vec<String>,
    tensors: HashMap<String, GgufTensorInfo>,
}

impl GgufFile {
    /// Opens and validates a GGUF v2/v3 file from disk without loading tensor payloads.
    pub fn open(path: impl AsRef<Path>) -> Hc4jResult<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf).map_err(Hc4jError::HostIo)?;
        let file_len = file.metadata().map_err(Hc4jError::HostIo)?.len();
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)
            .map_err(|_| Hc4jError::InvalidParam("truncated GGUF header (missing magic)"))?;
        if magic != GGUF_MAGIC {
            return Err(Hc4jError::InvalidParam("invalid GGUF magic header"));
        }

        let version = read_u32(&mut r)?;
        if version != 2 && version != 3 {
            return Err(Hc4jError::Unsupported("only GGUF v2 and v3 are supported"));
        }

        let tensor_count = read_u64(&mut r)?;
        let metadata_kv_count = read_u64(&mut r)?;
        if tensor_count > 1_000_000 || metadata_kv_count > 1_000_000 {
            return Err(Hc4jError::InvalidParam("GGUF header counts exceed sanity limits"));
        }

        let mut metadata = HashMap::with_capacity(metadata_kv_count as usize);
        for _ in 0..metadata_kv_count {
            let key = read_string(&mut r, file_len)?;
            let val_type = read_u32(&mut r)?;
            let val = read_value(&mut r, val_type, file_len, 0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .unwrap_or(DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(Hc4jError::InvalidParam("GGUF general.alignment must be a power of 2"));
        }

        let mut tensor_names = Vec::with_capacity(tensor_count as usize);
        let mut tensors = HashMap::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = read_string(&mut r, file_len)?;
            let n_dims = read_u32(&mut r)?;
            if n_dims == 0 || n_dims > 8 {
                return Err(Hc4jError::InvalidParam("GGUF tensor n_dims must be in 1..=8"));
            }
            let mut gguf_dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                gguf_dims.push(read_u64(&mut r)?);
            }
            let logical_shape: Vec<u64> = gguf_dims.iter().copied().rev().collect();
            let ggml_type = GgmlType::from_u32(read_u32(&mut r)?);
            let offset = read_u64(&mut r)?;
            let byte_size = ggml_type.byte_size_for_dims(&gguf_dims)?;

            tensor_names.push(name.clone());
            if tensors
                .insert(
                    name,
                    GgufTensorInfo {
                        name: tensor_names.last().cloned().unwrap_or_default(),
                        gguf_dims,
                        logical_shape,
                        ggml_type,
                        offset,
                        byte_size,
                    },
                )
                .is_some()
            {
                return Err(Hc4jError::InvalidParam("duplicate tensor name in GGUF header"));
            }
        }

        let header_end = r.stream_position().map_err(Hc4jError::HostIo)?;
        let data_offset = align_up(header_end, alignment)?;

        for info in tensors.values() {
            let abs_start = data_offset
                .checked_add(info.offset)
                .ok_or(Hc4jError::InvalidParam("GGUF tensor offset overflows u64"))?;
            let abs_end = abs_start
                .checked_add(info.byte_size)
                .ok_or(Hc4jError::InvalidParam("GGUF tensor end offset overflows u64"))?;
            if abs_end > file_len {
                return Err(Hc4jError::InvalidParam("GGUF tensor payload extends past EOF"));
            }
        }

        Ok(Self {
            path: path_buf,
            version,
            alignment,
            data_offset,
            metadata,
            tensor_names,
            tensors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    pub fn metadata(&self) -> &HashMap<String, GgufValue> {
        &self.metadata
    }

    pub fn get_meta(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.get_meta("general.architecture").and_then(GgufValue::as_str)
    }

    pub fn tensor_names(&self) -> &[String] {
        &self.tensor_names
    }

    pub fn tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.get(name)
    }

    /// Streams raw payload bytes for `name` directly from the GGUF file on disk.
    pub fn read_tensor_bytes(&self, name: &str) -> Hc4jResult<Vec<u8>> {
        let info = self.tensors.get(name).ok_or(Hc4jError::NotFound)?;
        let byte_len = usize::try_from(info.byte_size)
            .map_err(|_| Hc4jError::InvalidParam("tensor byte size exceeds usize"))?;
        let mut file = File::open(&self.path).map_err(Hc4jError::HostIo)?;
        file.seek(SeekFrom::Start(self.data_offset + info.offset))
            .map_err(Hc4jError::HostIo)?;
        let mut buf = vec![0u8; byte_len];
        file.read_exact(&mut buf).map_err(Hc4jError::HostIo)?;
        Ok(buf)
    }

    /// Streams a `Q4_0`, `Q8_0`, `Q4_K`, or `Q6_K` tensor from disk straight into GPU memory.
    pub fn load_quantized_tensor(&self, name: &str) -> Hc4jResult<QuantizedTensor> {
        let info = self.tensors.get(name).ok_or(Hc4jError::NotFound)?;
        let qtype = info
            .ggml_type
            .to_quant_type()
            .ok_or(Hc4jError::Unsupported("tensor is not a supported GPU QuantType"))?;
        let shape = logical_shape_usize(&info.logical_shape)?;
        let bytes = self.read_tensor_bytes(name)?;
        QuantizedTensor::from_bytes(&bytes, qtype, &shape)
    }

    /// Loads any supported GGUF tensor (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) as an `F32` GPU [`Tensor`].
    pub fn load_f32_tensor(&self, name: &str) -> Hc4jResult<Tensor> {
        let info = self.tensors.get(name).ok_or(Hc4jError::NotFound)?;
        let shape = logical_shape_usize(&info.logical_shape)?;
        match info.ggml_type {
            GgmlType::F32 => {
                let bytes = self.read_tensor_bytes(name)?;
                let tensor = Tensor::uninit(&shape, DType::F32)?;
                memory::write_bytes(tensor.id(), &bytes)?;
                Ok(tensor)
            }
            GgmlType::F16 => {
                let f16_tensor = self.load_f16_tensor(name)?;
                f16_tensor.to_f32()
            }
            GgmlType::BF16 => {
                let bytes = self.read_tensor_bytes(name)?;
                let (pairs, _) = bytes.as_chunks::<2>();
                let f32_vals: Vec<f32> = pairs
                    .iter()
                    .map(|&pair| bf16_bits_to_f32(u16::from_le_bytes(pair)))
                    .collect();
                Tensor::from_f32(&f32_vals, &shape)
            }
            _ if info.ggml_type.to_quant_type().is_some() => {
                let qt = self.load_quantized_tensor(name)?;
                qt.dequantize()
            }
            _ => Err(Hc4jError::Unsupported("unsupported GGML type for load_f32_tensor")),
        }
    }

    /// Loads any supported GGUF tensor as a packed `F16` GPU [`Tensor`].
    pub fn load_f16_tensor(&self, name: &str) -> Hc4jResult<Tensor> {
        let info = self.tensors.get(name).ok_or(Hc4jError::NotFound)?;
        let shape = logical_shape_usize(&info.logical_shape)?;
        match info.ggml_type {
            GgmlType::F16 => {
                let bytes = self.read_tensor_bytes(name)?;
                let tensor = Tensor::uninit(&shape, DType::F16)?;
                memory::write_bytes(tensor.id(), &bytes)?;
                Ok(tensor)
            }
            _ => self.load_f32_tensor(name)?.to_f16(),
        }
    }
}

struct PendingTensor {
    name: String,
    gguf_dims: Vec<u64>,
    ggml_type: GgmlType,
    bytes: Vec<u8>,
}

/// Spec-compliant GGUF v3 writer for tests and model conversion tooling.
pub struct GgufWriter {
    alignment: u64,
    metadata: Vec<(String, GgufValue)>,
    tensors: Vec<PendingTensor>,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufWriter {
    /// Creates an empty GGUF v3 writer with 32-byte payload alignment.
    pub fn new() -> Self {
        Self {
            alignment: DEFAULT_ALIGNMENT,
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn set_metadata(&mut self, key: impl Into<String>, value: GgufValue) -> &mut Self {
        self.metadata.push((key.into(), value));
        self
    }

    /// Appends a tensor with explicit GGUF inner-first dimensions `[ne0, ne1, ...]`.
    pub fn add_tensor_raw(
        &mut self,
        name: impl Into<String>,
        gguf_dims: Vec<u64>,
        ggml_type: GgmlType,
        bytes: Vec<u8>,
    ) -> Hc4jResult<&mut Self> {
        let expected = ggml_type.byte_size_for_dims(&gguf_dims)?;
        if bytes.len() as u64 != expected {
            return Err(Hc4jError::InvalidParam(
                "GgufWriter tensor byte length does not match dims and type",
            ));
        }
        self.tensors.push(PendingTensor {
            name: name.into(),
            gguf_dims,
            ggml_type,
            bytes,
        });
        Ok(self)
    }

    /// Appends an `F32` tensor specified in row-major `logical_shape`.
    pub fn add_f32(&mut self, name: impl Into<String>, logical_shape: &[usize], data: &[f32]) -> Hc4jResult<&mut Self> {
        let gguf_dims: Vec<u64> = logical_shape.iter().rev().map(|&d| d as u64).collect();
        let bytes = bytemuck::cast_slice(data).to_vec();
        self.add_tensor_raw(name, gguf_dims, GgmlType::F32, bytes)
    }

    /// Appends an `F16` tensor specified in row-major `logical_shape` from raw `u16` bits.
    pub fn add_f16_bits(
        &mut self,
        name: impl Into<String>,
        logical_shape: &[usize],
        bits: &[u16],
    ) -> Hc4jResult<&mut Self> {
        let gguf_dims: Vec<u64> = logical_shape.iter().rev().map(|&d| d as u64).collect();
        let mut bytes = Vec::with_capacity(bits.len() * 2);
        for &b in bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        self.add_tensor_raw(name, gguf_dims, GgmlType::F16, bytes)
    }

    /// Appends a quantized tensor specified in row-major `logical_shape`.
    pub fn add_quantized(
        &mut self,
        name: impl Into<String>,
        logical_shape: &[usize],
        qtype: QuantType,
        bytes: Vec<u8>,
    ) -> Hc4jResult<&mut Self> {
        let gguf_dims: Vec<u64> = logical_shape.iter().rev().map(|&d| d as u64).collect();
        let ggml_type = GgmlType::from_u32(qtype.ggml_type_id());
        self.add_tensor_raw(name, gguf_dims, ggml_type, bytes)
    }

    /// Serializes the complete GGUF v3 file to `path`.
    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Hc4jResult<()> {
        let file = File::create(path.as_ref()).map_err(Hc4jError::HostIo)?;
        let mut w = BufWriter::new(file);
        w.write_all(&GGUF_MAGIC).map_err(Hc4jError::HostIo)?;
        write_u32(&mut w, 3)?;
        write_u64(&mut w, self.tensors.len() as u64)?;
        write_u64(&mut w, self.metadata.len() as u64)?;

        for (k, v) in &self.metadata {
            write_string(&mut w, k)?;
            write_u32(&mut w, v.type_tag())?;
            write_value(&mut w, v)?;
        }

        let mut cur_offset = 0u64;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            offsets.push(cur_offset);
            let padded = align_up(t.bytes.len() as u64, self.alignment)?;
            cur_offset = cur_offset
                .checked_add(padded)
                .ok_or(Hc4jError::InvalidParam("GGUF total payload size overflows u64"))?;
        }

        for (t, &off) in self.tensors.iter().zip(&offsets) {
            write_string(&mut w, &t.name)?;
            write_u32(&mut w, t.gguf_dims.len() as u32)?;
            for &d in &t.gguf_dims {
                write_u64(&mut w, d)?;
            }
            write_u32(&mut w, t.ggml_type.to_u32())?;
            write_u64(&mut w, off)?;
        }

        let pos = w.stream_position().map_err(Hc4jError::HostIo)?;
        let data_start = align_up(pos, self.alignment)?;
        let header_pad = (data_start - pos) as usize;
        if header_pad > 0 {
            w.write_all(&vec![0u8; header_pad]).map_err(Hc4jError::HostIo)?;
        }

        for t in &self.tensors {
            w.write_all(&t.bytes).map_err(Hc4jError::HostIo)?;
            let padded = align_up(t.bytes.len() as u64, self.alignment)?;
            let pad = (padded - t.bytes.len() as u64) as usize;
            if pad > 0 {
                w.write_all(&vec![0u8; pad]).map_err(Hc4jError::HostIo)?;
            }
        }
        w.flush().map_err(Hc4jError::HostIo)?;
        Ok(())
    }
}

fn align_up(val: u64, align: u64) -> Hc4jResult<u64> {
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem)
            .ok_or(Hc4jError::InvalidParam("GGUF alignment overflow"))
    }
}

fn logical_shape_usize(logical: &[u64]) -> Hc4jResult<Vec<usize>> {
    logical
        .iter()
        .map(|&d| usize::try_from(d).map_err(|_| Hc4jError::InvalidParam("GGUF dim exceeds usize")))
        .collect()
}

fn read_u8(r: &mut impl Read) -> Hc4jResult<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)
        .map_err(|_| Hc4jError::InvalidParam("unexpected EOF reading GGUF u8"))?;
    Ok(b[0])
}

fn read_u16(r: &mut impl Read) -> Hc4jResult<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)
        .map_err(|_| Hc4jError::InvalidParam("unexpected EOF reading GGUF u16"))?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32(r: &mut impl Read) -> Hc4jResult<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)
        .map_err(|_| Hc4jError::InvalidParam("unexpected EOF reading GGUF u32"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Hc4jResult<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|_| Hc4jError::InvalidParam("unexpected EOF reading GGUF u64"))?;
    Ok(u64::from_le_bytes(b))
}

fn read_string(r: &mut impl Read, file_len: u64) -> Hc4jResult<String> {
    let len = read_u64(r)?;
    if len > file_len || len > 16 * 1024 * 1024 {
        return Err(Hc4jError::InvalidParam("GGUF string length exceeds file bounds"));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)
        .map_err(|_| Hc4jError::InvalidParam("unexpected EOF reading GGUF string"))?;
    String::from_utf8(buf).map_err(|_| Hc4jError::InvalidParam("invalid UTF-8 in GGUF string"))
}

fn read_value(r: &mut impl Read, tag: u32, file_len: u64, depth: usize) -> Hc4jResult<GgufValue> {
    match tag {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(read_string(r, file_len)?)),
        9 => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(Hc4jError::InvalidParam("GGUF nested array exceeds max depth"));
            }
            let elem_tag = read_u32(r)?;
            let count = read_u64(r)?;
            if count > file_len {
                return Err(Hc4jError::InvalidParam("GGUF array length exceeds file bounds"));
            }
            let mut items = Vec::with_capacity((count as usize).min(1024));
            for _ in 0..count {
                items.push(read_value(r, elem_tag, file_len, depth + 1)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        _ => Err(Hc4jError::InvalidParam("unknown GGUF metadata value type tag")),
    }
}

fn write_u8(w: &mut impl Write, v: u8) -> Hc4jResult<()> {
    w.write_all(&[v]).map_err(Hc4jError::HostIo)
}

fn write_u16(w: &mut impl Write, v: u16) -> Hc4jResult<()> {
    w.write_all(&v.to_le_bytes()).map_err(Hc4jError::HostIo)
}

fn write_u32(w: &mut impl Write, v: u32) -> Hc4jResult<()> {
    w.write_all(&v.to_le_bytes()).map_err(Hc4jError::HostIo)
}

fn write_u64(w: &mut impl Write, v: u64) -> Hc4jResult<()> {
    w.write_all(&v.to_le_bytes()).map_err(Hc4jError::HostIo)
}

fn write_string(w: &mut impl Write, s: &str) -> Hc4jResult<()> {
    write_u64(w, s.len() as u64)?;
    w.write_all(s.as_bytes()).map_err(Hc4jError::HostIo)
}

fn write_value(w: &mut impl Write, v: &GgufValue) -> Hc4jResult<()> {
    match v {
        GgufValue::U8(x) => write_u8(w, *x),
        GgufValue::I8(x) => write_u8(w, *x as u8),
        GgufValue::U16(x) => write_u16(w, *x),
        GgufValue::I16(x) => write_u16(w, *x as u16),
        GgufValue::U32(x) => write_u32(w, *x),
        GgufValue::I32(x) => write_u32(w, *x as u32),
        GgufValue::F32(x) => write_u32(w, x.to_bits()),
        GgufValue::Bool(x) => write_u8(w, u8::from(*x)),
        GgufValue::String(s) => write_string(w, s),
        GgufValue::Array(items) => {
            let elem_tag = items.first().map_or(0, GgufValue::type_tag);
            write_u32(w, elem_tag)?;
            write_u64(w, items.len() as u64)?;
            for item in items {
                if item.type_tag() != elem_tag {
                    return Err(Hc4jError::InvalidParam("GGUF array elements must have uniform type"));
                }
                write_value(w, item)?;
            }
            Ok(())
        }
        GgufValue::U64(x) => write_u64(w, *x),
        GgufValue::I64(x) => write_u64(w, *x as u64),
        GgufValue::F64(x) => write_u64(w, x.to_bits()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::quant::{f32_to_f16_bits, quantize_row_cpu};

    #[test]
    fn gguf_v3_round_trip_metadata_shapes_and_truncation() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("hc4j_gguf_test_{}.gguf", std::process::id()));

        let mut writer = GgufWriter::new();
        writer
            .set_metadata("general.architecture", GgufValue::String("qwen3".to_string()))
            .set_metadata("qwen3.block_count", GgufValue::U32(28))
            .set_metadata("qwen3.rope.freq_base", GgufValue::F32(1_000_000.0))
            .set_metadata("qwen3.tie_word_embeddings", GgufValue::Bool(true))
            .set_metadata(
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::String("<unk>".to_string()),
                    GgufValue::String("hello".to_string()),
                ]),
            );

        let f32_data: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        writer.add_f32("norm.weight", &[12], &f32_data).unwrap();

        let f16_bits: Vec<u16> = f32_data.iter().map(|&v| f32_to_f16_bits(v)).collect();
        writer.add_f16_bits("f16.weight", &[3, 4], &f16_bits).unwrap();

        let mk_data = |n: usize| -> Vec<f32> { (0..n).map(|i| ((i as f32) * 0.1).sin()).collect() };
        let q4_0 = quantize_row_cpu(QuantType::Q4_0, &mk_data(64)).unwrap();
        let q8_0 = quantize_row_cpu(QuantType::Q8_0, &mk_data(64)).unwrap();
        let q4_k = quantize_row_cpu(QuantType::Q4_K, &mk_data(512)).unwrap();
        let q6_k = quantize_row_cpu(QuantType::Q6_K, &mk_data(512)).unwrap();

        // Logical shape [N=2, K=32] -> GGUF dims [K=32, N=2]
        writer.add_quantized("w.q4_0", &[2, 32], QuantType::Q4_0, q4_0.clone()).unwrap();
        writer.add_quantized("w.q8_0", &[2, 32], QuantType::Q8_0, q8_0.clone()).unwrap();
        writer.add_quantized("w.q4_k", &[2, 256], QuantType::Q4_K, q4_k.clone()).unwrap();
        writer.add_quantized("w.q6_k", &[2, 256], QuantType::Q6_K, q6_k.clone()).unwrap();

        writer.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        assert_eq!(gguf.version(), 3);
        assert_eq!(gguf.alignment(), 32);
        assert_eq!(gguf.architecture(), Some("qwen3"));
        assert_eq!(gguf.get_meta("qwen3.block_count").and_then(GgufValue::as_u32), Some(28));
        assert_eq!(
            gguf.get_meta("qwen3.rope.freq_base").and_then(GgufValue::as_f32),
            Some(1_000_000.0)
        );
        assert_eq!(
            gguf.get_meta("qwen3.tie_word_embeddings").and_then(GgufValue::as_bool),
            Some(true)
        );
        assert_eq!(
            gguf.get_meta("tokenizer.ggml.tokens")
                .and_then(GgufValue::as_string_array),
            Some(vec!["<unk>", "hello"])
        );

        let w4k = gguf.tensor_info("w.q4_k").unwrap();
        assert_eq!(w4k.gguf_dims, vec![256, 2]);
        assert_eq!(w4k.logical_shape, vec![2, 256]);
        assert_eq!(w4k.ggml_type, GgmlType::Q4_K);
        assert_eq!(w4k.byte_size, 288);

        assert_eq!(gguf.read_tensor_bytes("w.q4_0").unwrap(), q4_0);
        assert_eq!(gguf.read_tensor_bytes("w.q8_0").unwrap(), q8_0);
        assert_eq!(gguf.read_tensor_bytes("w.q4_k").unwrap(), q4_k);
        assert_eq!(gguf.read_tensor_bytes("w.q6_k").unwrap(), q6_k);

        // Truncated file rejection (cut into the last tensor's actual payload past alignment padding)
        let raw = std::fs::read(&path).unwrap();
        let trunc_path = dir.join(format!("hc4j_gguf_trunc_{}.gguf", std::process::id()));
        std::fs::write(&trunc_path, &raw[..raw.len() - 64]).unwrap();
        assert!(GgufFile::open(&trunc_path).is_err());

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&trunc_path);
    }
}
