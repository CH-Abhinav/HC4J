//! `hc4rs` — Safe Rust GPU tensor engine, WGSL kernel suite, Vulkan P2P
//! collective runtime, and Exact Zero-Parameter Theorems 1–4 Workload Optimizer.
//!
//! All modules under `hc4rs` expose pure safe Rust APIs; the panic-guarded C-ABI
//! shared library (`hc4j.dll` / `libhc4j.so` / `libhc4j.dylib`) lives cleanly
//! in the sibling `hc4x-ffi` crate.

pub mod collective;
pub mod engine;
pub mod io;
pub mod kernels;
pub mod memory;

use std::sync::Arc;

pub use collective::backend::{
    DeviceProfileC, LinkInfo, TRANSPORT_HOST_SHARED_DMA, TRANSPORT_HOST_STAGED, TRANSPORT_PEER_TO_PEER,
};
pub use collective::cpu_kernels::{
    CPU_ACT_GELU, CPU_ACT_NONE, CPU_ACT_RELU, CPU_ACT_SILU, cpu_gemm_f32, cpu_gemm_f32_f16,
    cpu_mlp_slice_f32, cpu_split_kv_attn_f32, cpu_split_kv_attn_strided_f32,
};
pub use collective::distributed::merge_split_kv_f32;
pub use collective::planner::{
    AllSubsetsRingTable, DEFAULT_VRAM_UTILIZATION, DeviceRole, HOST_CPU_RANK, HostCpuProfile, IslandInfo, RolePlan,
    ShardAllocation, SplitKvAssignment, SplitKvSpec, WorkloadPlan, WorkloadSpec,
};
pub use engine::EngineStats;
pub use engine::adapter::AdapterInfoC;
pub use engine::error::{Hc4jError, Hc4jResult};
pub use io::gguf::{GgmlType, GgufFile, GgufTensorInfo, GgufValue, GgufWriter};
pub use kernels::quant::types::QuantType;
pub use memory::{MemStats, TensorId};

use kernels::linalg::{FLAG_TRANS_A, FLAG_TRANS_B};
use kernels::math::{BinaryOp, DataType, TrigOp};
use kernels::nn::Activation;

/// Supported element data types for [`Tensor`] buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// IEEE-754 32-bit floating point (`f32`).
    F32,
    /// Signed 32-bit two's-complement integer (`i32`).
    I32,
    /// Packed IEEE-754 16-bit floating point (`u32` word pairs; 2 elements/word).
    F16,
}

impl DType {
    /// Element byte size (`4` for `F32`/`I32`, `2` for packed `F16`).
    pub const fn byte_size(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::F16 => 2,
        }
    }

    pub(crate) fn elem_byte_len(self, numel: usize) -> Hc4jResult<u64> {
        let raw = (numel as u64)
            .checked_mul(self.byte_size() as u64)
            .ok_or(Hc4jError::InvalidParam("tensor byte size overflows"))?;
        Ok(match self {
            DType::F16 => (raw.saturating_add(3)) & !3,
            _ => raw,
        })
    }
}

/// Human-readable adapter identity queried from the active GPU engine.
#[derive(Debug, Clone)]
pub struct AdapterInfo {
    pub name: String,
    pub driver: String,
    pub driver_info: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub backend: u32,
}

/// Handle to the initialized global WebGPU compute engine.
#[derive(Debug, Clone, Copy)]
pub struct Engine;

impl Engine {
    /// Initializes the global WebGPU engine, tiered memory manager, and background
    /// shader warm-up (idempotent).
    pub fn init() -> Hc4jResult<Self> {
        engine::init()?;
        Ok(Self)
    }

    /// Queries the active adapter name, vendor/device IDs, driver string, and backend.
    pub fn adapter_info(&self) -> Hc4jResult<AdapterInfo> {
        let raw = engine::query_adapter_info()?;
        let str_from = |bytes: &[u8], len: u32| {
            let n = (len as usize).min(bytes.len());
            String::from_utf8_lossy(&bytes[..n]).into_owned()
        };
        Ok(AdapterInfo {
            name: str_from(&raw.name, raw.name_len),
            driver: str_from(&raw.driver, raw.driver_len),
            driver_info: str_from(&raw.driver_info, raw.driver_info_len),
            vendor_id: raw.vendor_id,
            device_id: raw.device_id,
            device_type: raw.device_type,
            backend: raw.backend,
        })
    }

    /// Returns cumulative command-stream submission counters and device feature flags.
    pub fn stats(&self) -> Hc4jResult<EngineStats> {
        engine::stats()
    }

    /// Returns tiered VRAM/host/disk allocation statistics.
    pub fn memory_stats(&self) -> Hc4jResult<MemStats> {
        memory::stats()
    }

    /// Configures VRAM and host-RAM budgets in bytes (`0` keeps existing value).
    pub fn configure_memory(&self, vram_budget_bytes: u64, host_budget_bytes: u64) -> Hc4jResult<()> {
        memory::configure(vram_budget_bytes, host_budget_bytes)
    }

    /// Executes `f` inside a nested command-batching scope, submitting on exit.
    pub fn batch<R>(&self, f: impl FnOnce() -> Hc4jResult<R>) -> Hc4jResult<R> {
        engine::batch_begin()?;
        let res = f();
        let end_res = engine::batch_end();
        match res {
            Ok(val) => {
                end_res?;
                Ok(val)
            }
            Err(err) => Err(err),
        }
    }

    /// Opens an RAII command-batching scope that calls `batch_end()` on drop.
    pub fn open_batch(&self) -> Hc4jResult<BatchGuard> {
        engine::batch_begin()?;
        Ok(BatchGuard { active: true })
    }

    /// Blocks until all previously submitted GPU work has completed.
    pub fn synchronize(&self) -> Hc4jResult<()> {
        engine::synchronize()
    }
}

/// RAII guard for a WebGPU command batch opened via [`Engine::open_batch`].
#[derive(Debug)]
pub struct BatchGuard {
    active: bool,
}

impl BatchGuard {
    /// Ends the batch explicitly, returning any submission error.
    pub fn finish(mut self) -> Hc4jResult<()> {
        if self.active {
            self.active = false;
            engine::batch_end()
        } else {
            Ok(())
        }
    }
}

impl Drop for BatchGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = engine::batch_end();
        }
    }
}

#[derive(Debug)]
struct TensorGuard {
    id: TensorId,
}

impl Drop for TensorGuard {
    fn drop(&mut self) {
        let _ = memory::free(self.id);
    }
}

/// Reference-counted RAII GPU/tiered tensor handle supporting zero-copy strided views
/// (`reshape`, `permute`, `unsqueeze`, `broadcast_to`, `slice_ranges`).
/// Automatically frees the underlying [`TensorId`] when the final clone drops.
#[derive(Debug, Clone)]
pub struct Tensor {
    guard: Arc<TensorGuard>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
    numel: usize,
    dtype: DType,
}

impl Tensor {
    fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1usize; shape.len()];
        let mut acc = 1usize;
        for i in (0..shape.len()).rev() {
            strides[i] = acc;
            acc *= shape[i];
        }
        strides
    }

    fn checked_numel(shape: &[usize]) -> Hc4jResult<usize> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(Hc4jError::InvalidParam("tensor shape must be non-empty with positive dimensions"));
        }
        shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or(Hc4jError::InvalidParam("tensor element count overflows usize"))
    }

    fn alloc_raw(shape: &[usize], dtype: DType, zeroed: bool) -> Hc4jResult<Self> {
        let numel = Self::checked_numel(shape)?;
        let bytes = dtype.elem_byte_len(numel)?;
        let id = memory::alloc_bytes(bytes, zeroed)?;
        Ok(Self {
            guard: Arc::new(TensorGuard { id }),
            shape: shape.to_vec(),
            strides: Self::contiguous_strides(shape),
            offset: 0,
            numel,
            dtype,
        })
    }

    /// Allocates a zero-initialized tensor of the given shape and `dtype`.
    pub fn zeros(shape: &[usize], dtype: DType) -> Hc4jResult<Self> {
        Self::alloc_raw(shape, dtype, true)
    }

    /// Allocates an uninitialized tensor (for kernels that overwrite every element).
    pub fn uninit(shape: &[usize], dtype: DType) -> Hc4jResult<Self> {
        Self::alloc_raw(shape, dtype, false)
    }

    /// Uploads `data` (`f32`) into a device/tiered tensor of the specified `shape`.
    pub fn from_f32(data: &[f32], shape: &[usize]) -> Hc4jResult<Self> {
        let numel = Self::checked_numel(shape)?;
        if data.len() != numel {
            return Err(Hc4jError::InvalidParam("data length does not match shape"));
        }
        let tensor = Self::uninit(shape, DType::F32)?;
        memory::write_f32(tensor.id(), data)?;
        Ok(tensor)
    }

    /// Uploads `data` (`i32`) into a device/tiered tensor of the specified `shape`.
    pub fn from_i32(data: &[i32], shape: &[usize]) -> Hc4jResult<Self> {
        let numel = Self::checked_numel(shape)?;
        if data.len() != numel {
            return Err(Hc4jError::InvalidParam("data length does not match shape"));
        }
        let tensor = Self::uninit(shape, DType::I32)?;
        memory::write_bytes(tensor.id(), bytemuck::cast_slice(data))?;
        Ok(tensor)
    }

    /// Uploads raw IEEE-754 half-precision bits (`u16`) into a packed `DType::F16` tensor.
    pub fn from_slice_f16_bits(bits: &[u16], shape: &[usize]) -> Hc4jResult<Self> {
        let numel = Self::checked_numel(shape)?;
        if bits.len() != numel {
            return Err(Hc4jError::InvalidParam("f16 bits length does not match shape"));
        }
        let tensor = Self::uninit(shape, DType::F16)?;
        let mut bytes = Vec::with_capacity(bits.len() * 2);
        for &b in bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        memory::write_bytes(tensor.id(), &bytes)?;
        Ok(tensor)
    }

    pub fn id(&self) -> TensorId {
        self.guard.id
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn numel(&self) -> usize {
        self.numel
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns `true` when this tensor is row-major contiguous.
    pub fn is_contiguous(&self) -> bool {
        let mut expected = 1usize;
        for i in (0..self.shape.len()).rev() {
            if self.shape[i] != 1 && self.strides[i] != expected {
                return false;
            }
            expected *= self.shape[i];
        }
        true
    }

    /// Returns a contiguous zero-offset tensor with identical logical contents.
    pub fn contiguous(&self) -> Hc4jResult<Self> {
        if self.is_contiguous() && self.offset == 0 {
            return Ok(self.clone());
        }
        if self.dtype == DType::F16 {
            return Err(Hc4jError::Unsupported("strided materialization does not support F16 views"));
        }
        let out = Tensor::uninit(&self.shape, self.dtype)?;
        let shape_u32: Vec<u32> = self
            .shape
            .iter()
            .map(|&d| u32::try_from(d).map_err(|_| Hc4jError::InvalidParam("dim exceeds u32")))
            .collect::<Hc4jResult<_>>()?;
        let strides_u32: Vec<u32> = self
            .strides
            .iter()
            .map(|&s| u32::try_from(s).map_err(|_| Hc4jError::InvalidParam("stride exceeds u32")))
            .collect::<Hc4jResult<_>>()?;
        kernels::elementwise::run_copy_strided(
            self.id(),
            out.id(),
            self.offset as u64,
            &shape_u32,
            &strides_u32,
            self.numel,
        )?;
        Ok(out)
    }

    /// Returns a view (or contiguous copy if strided) with `new_shape`.
    pub fn reshape(&self, new_shape: &[usize]) -> Hc4jResult<Self> {
        let new_numel = Self::checked_numel(new_shape)?;
        if new_numel != self.numel {
            return Err(Hc4jError::InvalidParam("reshape element count mismatch"));
        }
        let base = if self.is_contiguous() && self.offset == 0 {
            self.clone()
        } else {
            self.contiguous()?
        };
        Ok(Self {
            guard: base.guard,
            shape: new_shape.to_vec(),
            strides: Self::contiguous_strides(new_shape),
            offset: 0,
            numel: new_numel,
            dtype: base.dtype,
        })
    }

    /// Returns a zero-copy permuted view according to `order`.
    pub fn permute(&self, order: &[usize]) -> Hc4jResult<Self> {
        let ndim = self.shape.len();
        if order.len() != ndim {
            return Err(Hc4jError::InvalidParam("permute order rank mismatch"));
        }
        let mut seen = vec![false; ndim];
        let mut new_shape = Vec::with_capacity(ndim);
        let mut new_strides = Vec::with_capacity(ndim);
        for &ax in order {
            if ax >= ndim || seen[ax] {
                return Err(Hc4jError::InvalidParam("permute order must be a valid permutation"));
            }
            seen[ax] = true;
            new_shape.push(self.shape[ax]);
            new_strides.push(self.strides[ax]);
        }
        Ok(Self {
            guard: self.guard.clone(),
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
            numel: self.numel,
            dtype: self.dtype,
        })
    }

    /// Returns a zero-copy view with a size-1 dimension inserted at `dim`.
    pub fn unsqueeze(&self, dim: usize) -> Hc4jResult<Self> {
        if dim > self.shape.len() {
            return Err(Hc4jError::InvalidParam("unsqueeze dim out of bounds"));
        }
        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();
        new_shape.insert(dim, 1);
        new_strides.insert(dim, 0);
        Ok(Self {
            guard: self.guard.clone(),
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
            numel: self.numel,
            dtype: self.dtype,
        })
    }

    /// Returns a zero-copy NumPy-broadcasted view of `target_shape`.
    pub fn broadcast_to(&self, target_shape: &[usize]) -> Hc4jResult<Self> {
        let new_numel = Self::checked_numel(target_shape)?;
        let r_src = self.shape.len();
        let r_tgt = target_shape.len();
        if r_src > r_tgt {
            return Err(Hc4jError::InvalidParam("broadcast_to target rank smaller than source"));
        }
        let mut new_strides = vec![0usize; r_tgt];
        let off = r_tgt - r_src;
        for i in 0..r_src {
            let src_d = self.shape[i];
            let tgt_d = target_shape[off + i];
            if src_d == tgt_d {
                new_strides[off + i] = self.strides[i];
            } else if src_d == 1 {
                new_strides[off + i] = 0;
            } else {
                return Err(Hc4jError::InvalidParam("incompatible shapes for broadcast_to"));
            }
        }
        Ok(Self {
            guard: self.guard.clone(),
            shape: target_shape.to_vec(),
            strides: new_strides,
            offset: self.offset,
            numel: new_numel,
            dtype: self.dtype,
        })
    }

    /// Returns a zero-copy slice view over `[start, end)` per axis.
    pub fn slice_ranges(&self, ranges: &[(usize, usize)]) -> Hc4jResult<Self> {
        if ranges.len() != self.shape.len() {
            return Err(Hc4jError::InvalidParam("slice_ranges rank mismatch"));
        }
        let mut new_shape = Vec::with_capacity(ranges.len());
        let mut new_offset = self.offset;
        for (ax, &(start, end)) in ranges.iter().enumerate() {
            if start >= end || end > self.shape[ax] {
                return Err(Hc4jError::InvalidParam("slice_ranges out of bounds"));
            }
            new_offset += start * self.strides[ax];
            new_shape.push(end - start);
        }
        let new_numel = Self::checked_numel(&new_shape)?;
        Ok(Self {
            guard: self.guard.clone(),
            shape: new_shape,
            strides: self.strides.clone(),
            offset: new_offset,
            numel: new_numel,
            dtype: self.dtype,
        })
    }

    /// Queries the current residency tier (`0 = VRAM`, `1 = Host RAM`, `2 = Disk`).
    pub fn residency(&self) -> Hc4jResult<i32> {
        memory::residency(self.id())
    }

    /// Downloads tensor contents as `Vec<f32>`.
    pub fn to_f32_vec(&self) -> Hc4jResult<Vec<f32>> {
        if self.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("tensor dtype is not F32"));
        }
        if !self.is_contiguous() || self.offset != 0 {
            return self.contiguous()?.to_f32_vec();
        }
        let mut out = vec![0.0f32; self.numel];
        memory::download_f32(self.id(), &mut out)?;
        Ok(out)
    }

    /// Alias for [`Tensor::to_f32_vec`].
    pub fn to_vec_f32(&self) -> Hc4jResult<Vec<f32>> {
        self.to_f32_vec()
    }

    /// Downloads tensor contents as `Vec<i32>`.
    pub fn to_i32_vec(&self) -> Hc4jResult<Vec<i32>> {
        if self.dtype != DType::I32 {
            return Err(Hc4jError::InvalidParam("tensor dtype is not I32"));
        }
        if !self.is_contiguous() || self.offset != 0 {
            return self.contiguous()?.to_i32_vec();
        }
        let mut out = vec![0i32; self.numel];
        memory::download_bytes(self.id(), bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Alias for [`Tensor::to_i32_vec`].
    pub fn to_vec_i32(&self) -> Hc4jResult<Vec<i32>> {
        self.to_i32_vec()
    }

    /// Downloads raw packed bytes of a contiguous zero-offset tensor (`F32`, `I32`, or `F16`).
    pub fn raw_bytes(&self) -> Hc4jResult<Vec<u8>> {
        if !self.is_contiguous() || self.offset != 0 {
            return self.contiguous()?.raw_bytes();
        }
        let nbytes = self
            .numel
            .checked_mul(self.dtype.byte_size())
            .ok_or(Hc4jError::InvalidParam("tensor raw byte count overflows"))?;
        let mut out = vec![0u8; nbytes];
        memory::download_bytes(self.id(), &mut out)?;
        Ok(out)
    }

    /// Converts an `F32` tensor to packed `F16` storage (`u32` pairs).
    pub fn to_f16(&self) -> Hc4jResult<Tensor> {
        if self.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("to_f16 requires an F32 tensor"));
        }
        let src = self.contiguous()?;
        let out = Tensor::uninit(&src.shape, DType::F16)?;
        kernels::math::run_cast_f32_to_f16(src.id(), out.id(), src.numel as u64)?;
        Ok(out)
    }

    /// Converts an `F16` (or `I32`) tensor to `F32`.
    pub fn to_f32(&self) -> Hc4jResult<Tensor> {
        match self.dtype {
            DType::F32 => self.contiguous(),
            DType::F16 => {
                let out = Tensor::uninit(&self.shape, DType::F32)?;
                kernels::math::run_cast_f16_to_f32(self.id(), out.id(), self.numel as u64)?;
                Ok(out)
            }
            DType::I32 => {
                let src = self.contiguous()?;
                let out = Tensor::uninit(&src.shape, DType::F32)?;
                kernels::math::run_cast(src.id(), out.id(), src.numel as u64, 0, 1)?;
                Ok(out)
            }
        }
    }

    fn u32_vec(vals: &[usize]) -> Hc4jResult<Vec<u32>> {
        vals.iter()
            .map(|&v| u32::try_from(v).map_err(|_| Hc4jError::InvalidParam("layout value exceeds u32")))
            .collect()
    }

    fn binary_into(&self, rhs: &Tensor, out: &Tensor, op: BinaryOp) -> Hc4jResult<()> {
        if self.shape != rhs.shape || self.shape != out.shape || self.dtype != rhs.dtype || self.dtype != out.dtype {
            return Err(Hc4jError::InvalidParam("binary operand shapes or dtypes do not match"));
        }
        if !out.is_contiguous() || out.offset != 0 {
            return Err(Hc4jError::InvalidParam("binary output must be contiguous with zero offset"));
        }
        let dtype_code = match self.dtype {
            DType::I32 => 0,
            DType::F32 => 1,
            DType::F16 => return Err(Hc4jError::InvalidParam("binary arithmetic supports F32 and I32")),
        };
        let a = if self.offset != 0 { self.contiguous()? } else { self.clone() };
        let b = if rhs.offset != 0 { rhs.contiguous()? } else { rhs.clone() };

        if a.is_contiguous() && b.is_contiguous() {
            kernels::math::run_binary(op, dtype_code, a.id(), b.id(), out.id(), out.numel, None)
        } else {
            let shape_u32 = Self::u32_vec(&out.shape)?;
            let sa_u32 = Self::u32_vec(&a.strides)?;
            let sb_u32 = Self::u32_vec(&b.strides)?;
            let sc_u32 = Self::u32_vec(&out.strides)?;
            kernels::math::run_binary(
                op,
                dtype_code,
                a.id(),
                b.id(),
                out.id(),
                out.numel,
                Some((&shape_u32, &sa_u32, &sb_u32, &sc_u32)),
            )
        }
    }

    fn binary(&self, rhs: &Tensor, op: BinaryOp) -> Hc4jResult<Tensor> {
        let out = Tensor::uninit(&self.shape, self.dtype)?;
        self.binary_into(rhs, &out, op)?;
        Ok(out)
    }

    pub fn add(&self, rhs: &Tensor) -> Hc4jResult<Tensor> {
        self.binary(rhs, BinaryOp::Add)
    }

    pub fn sub(&self, rhs: &Tensor) -> Hc4jResult<Tensor> {
        self.binary(rhs, BinaryOp::Sub)
    }

    pub fn mul(&self, rhs: &Tensor) -> Hc4jResult<Tensor> {
        self.binary(rhs, BinaryOp::Mul)
    }

    pub fn div(&self, rhs: &Tensor) -> Hc4jResult<Tensor> {
        self.binary(rhs, BinaryOp::Div)
    }

    /// In-place addition `self += rhs` (safe when `self` is contiguous with zero offset).
    pub fn add_in_place(&self, rhs: &Tensor) -> Hc4jResult<()> {
        self.binary_into(rhs, self, BinaryOp::Add)
    }

    /// In-place multiplication `self *= rhs` (safe when `self` is contiguous with zero offset).
    pub fn mul_in_place(&self, rhs: &Tensor) -> Hc4jResult<()> {
        self.binary_into(rhs, self, BinaryOp::Mul)
    }

    /// Elementwise scalar addition `self + val`.
    pub fn add_scalar(&self, val: f32) -> Hc4jResult<Tensor> {
        if self.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("add_scalar requires F32 tensor"));
        }
        let s = Tensor::from_f32(&[val], &[1])?.broadcast_to(&self.shape)?;
        self.add(&s)
    }

    /// Elementwise scalar multiplication `self * val`.
    pub fn mul_scalar(&self, val: f32) -> Hc4jResult<Tensor> {
        if self.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("mul_scalar requires F32 tensor"));
        }
        let s = Tensor::from_f32(&[val], &[1])?.broadcast_to(&self.shape)?;
        self.mul(&s)
    }

    /// In-place scalar multiplication `self *= val`.
    pub fn mul_scalar_in_place(&self, val: f32) -> Hc4jResult<()> {
        if self.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("mul_scalar_in_place requires F32 tensor"));
        }
        let s = Tensor::from_f32(&[val], &[1])?.broadcast_to(&self.shape)?;
        self.mul_in_place(&s)
    }

    /// Elementwise hyperbolic tangent `tanh(self)`.
    pub fn tanh(&self) -> Hc4jResult<Tensor> {
        if self.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("tanh requires F32 tensor"));
        }
        let src = self.contiguous()?;
        let out = Tensor::uninit(&src.shape, DType::F32)?;
        kernels::math::run_trig_op(TrigOp::Tanh, src.id(), out.id(), src.numel, None)?;
        Ok(out)
    }
}

/// Reference-counted RAII GPU/tiered block-quantized tensor handle (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`).
/// Automatically frees the underlying [`TensorId`] when the final clone drops.
#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    guard: Arc<TensorGuard>,
    shape: Vec<usize>,
    numel: usize,
    quant_type: QuantType,
    byte_size: u64,
}

impl QuantizedTensor {
    fn validate_quant_shape(qtype: QuantType, shape: &[usize]) -> Hc4jResult<(usize, u64)> {
        let numel = Tensor::checked_numel(shape)?;
        let last_dim = *shape
            .last()
            .ok_or(Hc4jError::InvalidParam("quantized tensor shape cannot be empty"))?;
        if !last_dim.is_multiple_of(qtype.block_size()) {
            return Err(Hc4jError::InvalidParam(
                "quantized tensor innermost dimension must be divisible by block_size",
            ));
        }
        let byte_size = qtype.byte_size_for_elements(numel as u64)?;
        Ok((numel, byte_size))
    }

    /// Uploads raw GGML quantized bytes (`Q4_0`, `Q8_0`, `Q4_K`, or `Q6_K`) into GPU/tiered memory.
    pub fn from_bytes(bytes: &[u8], qtype: QuantType, shape: &[usize]) -> Hc4jResult<Self> {
        let (numel, expected_bytes) = Self::validate_quant_shape(qtype, shape)?;
        if bytes.len() as u64 != expected_bytes {
            return Err(Hc4jError::InvalidParam(
                "quantized byte length does not match shape and quant_type",
            ));
        }
        let id = memory::alloc_bytes(expected_bytes, false)?;
        if let Err(err) = memory::write_bytes(id, bytes) {
            let _ = memory::free(id);
            return Err(err);
        }
        Ok(Self {
            guard: Arc::new(TensorGuard { id }),
            shape: shape.to_vec(),
            numel,
            quant_type: qtype,
            byte_size: expected_bytes,
        })
    }

    /// Quantizes `f32` host weights into `qtype` blocks on the CPU and uploads them to GPU/tiered memory.
    pub fn quantize_from_f32(data: &[f32], qtype: QuantType, shape: &[usize]) -> Hc4jResult<Self> {
        let (numel, _) = Self::validate_quant_shape(qtype, shape)?;
        if data.len() != numel {
            return Err(Hc4jError::InvalidParam("data length does not match shape"));
        }
        let encoded = kernels::quant::quantize_row_cpu(qtype, data)?;
        Self::from_bytes(&encoded, qtype, shape)
    }

    /// Dequantizes all quantized blocks on the GPU into a new `DType::F32` [`Tensor`].
    pub fn dequantize(&self) -> Hc4jResult<Tensor> {
        let out = Tensor::uninit(&self.shape, DType::F32)?;
        kernels::quant::run_dequantize_f32(
            self.id(),
            out.id(),
            self.numel as u64,
            self.quant_type as u32,
        )?;
        Ok(out)
    }

    pub fn id(&self) -> TensorId {
        self.guard.id
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn numel(&self) -> usize {
        self.numel
    }

    pub fn quant_type(&self) -> QuantType {
        self.quant_type
    }

    pub fn byte_size(&self) -> u64 {
        self.byte_size
    }

    /// Queries the current residency tier (`0 = VRAM`, `1 = Host RAM`, `2 = Disk`).
    pub fn residency(&self) -> Hc4jResult<i32> {
        memory::residency(self.id())
    }

    /// Downloads raw packed GGML quantized bytes.
    pub fn raw_bytes(&self) -> Hc4jResult<Vec<u8>> {
        let len = usize::try_from(self.byte_size)
            .map_err(|_| Hc4jError::InvalidParam("quantized byte size exceeds usize"))?;
        let mut out = vec![0u8; len];
        memory::download_bytes(self.id(), &mut out)?;
        Ok(out)
    }
}

/// Safe linear algebra operations (`GEMM`, `GEMV`, mixed `f32 x f16`, `transpose`).
pub struct Linalg;

impl Linalg {
    /// Computes 2-D matrix multiplication `C = A @ B`. Supports `F32 @ F32` and `F32 @ F16`.
    pub fn matmul(a: &Tensor, b: &Tensor) -> Hc4jResult<Tensor> {
        Self::matmul_ex(a, b, false, false)
    }

    /// Computes 2-D or 3-D+ matrix multiplication `C = A @ B^T`. Supports `F32 @ F32` and `F32 @ F16`.
    pub fn matmul_transposed_b(a: &Tensor, b: &Tensor) -> Hc4jResult<Tensor> {
        if a.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("matmul left operand must be F32"));
        }
        if b.shape.len() != 2 {
            return Err(Hc4jError::InvalidParam("matmul_transposed_b right operand must be 2-D [N, K]"));
        }
        if a.shape.len() == 2 {
            return Self::matmul_ex(a, b, false, true);
        }
        let n = b.shape[0];
        let k = b.shape[1];
        let ea = a.contiguous()?;
        let eb = b.contiguous()?;
        let (m, out_shape) = if ea.shape.len() == 1 {
            if ea.shape[0] != k {
                return Err(Hc4jError::InvalidParam("matmul inner K dimension mismatch"));
            }
            (1usize, vec![n])
        } else {
            let ka = *ea.shape.last().unwrap_or(&0);
            if ka != k {
                return Err(Hc4jError::InvalidParam("matmul inner K dimension mismatch"));
            }
            let m = ea.shape[..ea.shape.len() - 1]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(Hc4jError::InvalidParam("leading M dimension overflows usize"))?;
            let mut s = ea.shape.clone();
            if let Some(last) = s.last_mut() {
                *last = n;
            }
            (m, s)
        };
        let m_u32 = u32::try_from(m).map_err(|_| Hc4jError::InvalidParam("M exceeds u32"))?;
        let n_u32 = u32::try_from(n).map_err(|_| Hc4jError::InvalidParam("N exceeds u32"))?;
        let k_u32 = u32::try_from(k).map_err(|_| Hc4jError::InvalidParam("K exceeds u32"))?;
        let out = Tensor::uninit(&out_shape, DType::F32)?;
        match eb.dtype {
            DType::F32 => kernels::linalg::run_matmul(ea.id(), eb.id(), out.id(), m_u32, n_u32, k_u32, FLAG_TRANS_B)?,
            DType::F16 => {
                kernels::linalg::run_matmul_f32_f16(ea.id(), eb.id(), out.id(), m_u32, n_u32, k_u32, FLAG_TRANS_B)?;
            }
            DType::I32 => return Err(Hc4jError::InvalidParam("matmul does not support I32 operands")),
        }
        Ok(out)
    }

    /// Computes 2-D matrix multiplication `C = op(A) @ op(B)` with explicit transpose flags.
    pub fn matmul_ex(a: &Tensor, b: &Tensor, trans_a: bool, trans_b: bool) -> Hc4jResult<Tensor> {
        if a.shape.len() != 2 || b.shape.len() != 2 {
            return Err(Hc4jError::InvalidParam("matmul expects 2-D matrices"));
        }
        if a.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("matmul left operand must be F32"));
        }
        let ea = a.contiguous()?;
        let eb = if b.dtype == DType::F16 { b.clone() } else { b.contiguous()? };
        let (m, ka) = if trans_a {
            (ea.shape[1], ea.shape[0])
        } else {
            (ea.shape[0], ea.shape[1])
        };
        let (kb, n) = if trans_b {
            (eb.shape[1], eb.shape[0])
        } else {
            (eb.shape[0], eb.shape[1])
        };
        if ka != kb {
            return Err(Hc4jError::InvalidParam("matmul inner K dimension mismatch"));
        }

        let m_u32 = u32::try_from(m).map_err(|_| Hc4jError::InvalidParam("M exceeds u32"))?;
        let n_u32 = u32::try_from(n).map_err(|_| Hc4jError::InvalidParam("N exceeds u32"))?;
        let k_u32 = u32::try_from(ka).map_err(|_| Hc4jError::InvalidParam("K exceeds u32"))?;
        let mut flags = 0u32;
        if trans_a {
            flags |= FLAG_TRANS_A;
        }
        if trans_b {
            flags |= FLAG_TRANS_B;
        }

        let out = Tensor::uninit(&[m, n], DType::F32)?;
        match eb.dtype {
            DType::F32 => kernels::linalg::run_matmul(ea.id(), eb.id(), out.id(), m_u32, n_u32, k_u32, flags)?,
            DType::F16 => {
                if trans_a {
                    return Err(Hc4jError::Unsupported("f32 x f16 matmul does not support trans_a"));
                }
                kernels::linalg::run_matmul_f32_f16(ea.id(), eb.id(), out.id(), m_u32, n_u32, k_u32, flags)?;
            }
            DType::I32 => return Err(Hc4jError::InvalidParam("matmul does not support I32 operands")),
        }
        Ok(out)
    }

    /// Computes batched 3-D..6-D `F32` matrix multiplication `C = A @ B` with NumPy batch broadcasting.
    pub fn matmul_batched(a: &Tensor, b: &Tensor) -> Hc4jResult<Tensor> {
        if a.dtype != DType::F32 || b.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("matmul_batched requires F32 operands"));
        }
        if a.shape.len() < 2 || b.shape.len() < 2 {
            return Err(Hc4jError::InvalidParam("matmul_batched requires rank >= 2"));
        }
        if a.shape.len() == 2 && b.shape.len() == 2 {
            return Self::matmul(a, b);
        }
        let ea = a.contiguous()?;
        let eb = b.contiguous()?;
        let (ra, rb) = (ea.shape.len(), eb.shape.len());
        let (m, ka) = (ea.shape[ra - 2], ea.shape[ra - 1]);
        let (kb, n) = (eb.shape[rb - 2], eb.shape[rb - 1]);
        if ka != kb {
            return Err(Hc4jError::InvalidParam("matmul_batched inner K dimension mismatch"));
        }
        let batch_a = &ea.shape[..ra - 2];
        let batch_b = &eb.shape[..rb - 2];
        let batch_rank = batch_a.len().max(batch_b.len());
        if !(1..=4).contains(&batch_rank) {
            return Err(Hc4jError::InvalidParam("matmul_batched batch rank must be in 1..=4"));
        }
        let mut batch_shape = Vec::with_capacity(batch_rank);
        let mut a_bstrides = Vec::with_capacity(batch_rank);
        let mut b_bstrides = Vec::with_capacity(batch_rank);
        let off_a = batch_rank - batch_a.len();
        let off_b = batch_rank - batch_b.len();
        for i in 0..batch_rank {
            let da = if i < off_a { 1 } else { batch_a[i - off_a] };
            let db = if i < off_b { 1 } else { batch_b[i - off_b] };
            if da != db && da != 1 && db != 1 {
                return Err(Hc4jError::InvalidParam("matmul_batched incompatible batch shapes"));
            }
            let d = da.max(db);
            batch_shape.push(u32::try_from(d).map_err(|_| Hc4jError::InvalidParam("batch dim exceeds u32"))?);
            let sa = if i < off_a || (da == 1 && d > 1) { 0 } else { ea.strides[i - off_a] };
            let sb = if i < off_b || (db == 1 && d > 1) { 0 } else { eb.strides[i - off_b] };
            a_bstrides.push(u32::try_from(sa).map_err(|_| Hc4jError::InvalidParam("stride exceeds u32"))?);
            b_bstrides.push(u32::try_from(sb).map_err(|_| Hc4jError::InvalidParam("stride exceeds u32"))?);
        }

        let mut out_shape: Vec<usize> = batch_shape.iter().map(|&d| d as usize).collect();
        out_shape.push(m);
        out_shape.push(n);
        let out = Tensor::uninit(&out_shape, DType::F32)?;
        kernels::linalg::run_batched_matmul(
            ea.id(),
            eb.id(),
            out.id(),
            u32::try_from(m).map_err(|_| Hc4jError::InvalidParam("M exceeds u32"))?,
            u32::try_from(n).map_err(|_| Hc4jError::InvalidParam("N exceeds u32"))?,
            u32::try_from(ka).map_err(|_| Hc4jError::InvalidParam("K exceeds u32"))?,
            batch_rank as u32,
            &batch_shape,
            &a_bstrides,
            &b_bstrides,
            0,
        )?;
        Ok(out)
    }

    /// Returns the transpose `A^T` of a 2-D `F32` matrix.
    pub fn transpose(a: &Tensor) -> Hc4jResult<Tensor> {
        if a.shape.len() != 2 || a.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("transpose expects a 2-D F32 matrix"));
        }
        let rows = u32::try_from(a.shape[0]).map_err(|_| Hc4jError::InvalidParam("rows exceeds u32"))?;
        let cols = u32::try_from(a.shape[1]).map_err(|_| Hc4jError::InvalidParam("cols exceeds u32"))?;
        let out = Tensor::uninit(&[a.shape[1], a.shape[0]], DType::F32)?;
        kernels::linalg::run_transpose(a.id(), out.id(), rows, cols)?;
        Ok(out)
    }

    /// Computes fused quantized matrix multiplication `C = A @ dequant(B)^T` with on-the-fly
    /// dequantization (`A` is `F32` `[K]` or `[..., M, K]`, `b_transposed` is quantized `[N, K]`).
    pub fn matmul_quantized(a: &Tensor, b_transposed: &QuantizedTensor) -> Hc4jResult<Tensor> {
        if a.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("matmul_quantized left operand must be F32"));
        }
        if b_transposed.shape.len() != 2 {
            return Err(Hc4jError::InvalidParam(
                "matmul_quantized right operand must be 2-D [N, K]",
            ));
        }
        let n = b_transposed.shape[0];
        let k = b_transposed.shape[1];
        let (m, out_shape) = if a.shape.len() == 1 {
            if a.shape[0] != k {
                return Err(Hc4jError::InvalidParam("matmul_quantized inner K dimension mismatch"));
            }
            (1usize, vec![n])
        } else {
            let ka = *a.shape.last().unwrap_or(&0);
            if ka != k {
                return Err(Hc4jError::InvalidParam("matmul_quantized inner K dimension mismatch"));
            }
            let m = a.shape[..a.shape.len() - 1]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or(Hc4jError::InvalidParam("leading M dimension overflows usize"))?;
            let mut s = a.shape.clone();
            if let Some(last) = s.last_mut() {
                *last = n;
            }
            (m, s)
        };

        let ea = a.contiguous()?;
        let m_u32 = u32::try_from(m).map_err(|_| Hc4jError::InvalidParam("M exceeds u32"))?;
        let n_u32 = u32::try_from(n).map_err(|_| Hc4jError::InvalidParam("N exceeds u32"))?;
        let k_u32 = u32::try_from(k).map_err(|_| Hc4jError::InvalidParam("K exceeds u32"))?;

        let out = Tensor::uninit(&out_shape, DType::F32)?;
        kernels::quant::run_matmul_f32_quant(
            ea.id(),
            b_transposed.id(),
            out.id(),
            m_u32,
            n_u32,
            k_u32,
            b_transposed.quant_type as u32,
        )?;
        Ok(out)
    }
}

/// Safe neural-network operations (`RmsNorm`, `LayerNorm`, `Softmax`, activations, `Embedding`, `RoPE`).
pub struct Nn;

impl Nn {
    fn rows_cols(x: &Tensor) -> Hc4jResult<(u32, u32)> {
        if x.dtype != DType::F32 || x.shape.len() < 2 {
            return Err(Hc4jError::InvalidParam("row operation expects an >= 2-D F32 tensor"));
        }
        let cols_usize = *x.shape.last().unwrap_or(&0);
        let rows_usize: usize = x.shape[..x.shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or(Hc4jError::InvalidParam("rows overflows usize"))?;
        let rows = u32::try_from(rows_usize).map_err(|_| Hc4jError::InvalidParam("rows exceeds u32"))?;
        let cols = u32::try_from(cols_usize).map_err(|_| Hc4jError::InvalidParam("cols exceeds u32"))?;
        Ok((rows, cols))
    }

    /// Computes row-wise RMS normalization over a 2-D or 3-D+ `F32` tensor (normalizing the last axis).
    pub fn rms_norm(x: &Tensor, gamma: Option<&Tensor>, eps: f32) -> Hc4jResult<Tensor> {
        let ex = x.contiguous()?;
        let (rows, cols) = Self::rows_cols(&ex)?;
        if let Some(g) = gamma
            && (g.dtype != DType::F32 || g.numel != cols as usize)
        {
            return Err(Hc4jError::InvalidParam("gamma must be F32 with length == cols"));
        }
        let out = Tensor::uninit(&ex.shape, DType::F32)?;
        let g_id = gamma.map_or(0, Tensor::id);
        kernels::nn::run_rmsnorm_rows_f32(ex.id(), g_id, out.id(), rows, cols, eps.to_bits())?;
        Ok(out)
    }

    /// Computes row-wise layer normalization over a 2-D or 3-D+ `F32` tensor.
    pub fn layer_norm(
        x: &Tensor,
        gamma: Option<&Tensor>,
        beta: Option<&Tensor>,
        eps: f32,
    ) -> Hc4jResult<Tensor> {
        let ex = x.contiguous()?;
        let (rows, cols) = Self::rows_cols(&ex)?;
        let out = Tensor::uninit(&ex.shape, DType::F32)?;
        let g_id = gamma.map_or(0, Tensor::id);
        let b_id = beta.map_or(0, Tensor::id);
        kernels::nn::run_layernorm_rows_f32(ex.id(), g_id, b_id, out.id(), rows, cols, eps.to_bits())?;
        Ok(out)
    }

    /// Computes row-wise numerically stable softmax over the last axis of a 2-D or 3-D+ `F32` tensor.
    pub fn softmax(x: &Tensor) -> Hc4jResult<Tensor> {
        let ex = x.contiguous()?;
        let (rows, cols) = Self::rows_cols(&ex)?;
        let out = Tensor::uninit(&ex.shape, DType::F32)?;
        kernels::nn::run_softmax_rows_f32(ex.id(), out.id(), rows, cols, false)?;
        Ok(out)
    }

    /// Computes row-wise log-softmax over the last axis of a 2-D or 3-D+ `F32` tensor.
    pub fn log_softmax(x: &Tensor) -> Hc4jResult<Tensor> {
        let ex = x.contiguous()?;
        let (rows, cols) = Self::rows_cols(&ex)?;
        let out = Tensor::uninit(&ex.shape, DType::F32)?;
        kernels::nn::run_softmax_rows_f32(ex.id(), out.id(), rows, cols, true)?;
        Ok(out)
    }

    fn activate(x: &Tensor, act: Activation, alpha: f32) -> Hc4jResult<Tensor> {
        if x.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("activation expects an F32 tensor"));
        }
        let ex = x.contiguous()?;
        let out = Tensor::uninit(&ex.shape, DType::F32)?;
        kernels::nn::run_activation_f32(ex.id(), out.id(), ex.numel, None, act as u32, alpha.to_bits())?;
        Ok(out)
    }

    pub fn relu(x: &Tensor) -> Hc4jResult<Tensor> {
        Self::activate(x, Activation::Relu, 0.0)
    }

    pub fn gelu(x: &Tensor) -> Hc4jResult<Tensor> {
        Self::activate(x, Activation::Gelu, 0.0)
    }

    pub fn silu(x: &Tensor) -> Hc4jResult<Tensor> {
        Self::activate(x, Activation::Silu, 0.0)
    }

    pub fn sigmoid(x: &Tensor) -> Hc4jResult<Tensor> {
        Self::activate(x, Activation::Sigmoid, 0.0)
    }

    pub fn tanh(x: &Tensor) -> Hc4jResult<Tensor> {
        x.tanh()
    }

    /// Fused SwiGLU / GeGLU gating: `out[i] = silu_or_gelu(gate[i]) * up[i]`.
    pub fn gated_act_mul(gate: &Tensor, up: &Tensor, use_geglu: bool) -> Hc4jResult<Tensor> {
        if gate.dtype != DType::F32 || up.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("gated_act_mul requires F32 tensors"));
        }
        if gate.shape != up.shape {
            return Err(Hc4jError::InvalidParam("gated_act_mul gate and up shapes must match"));
        }
        let eg = gate.contiguous()?;
        let eu = up.contiguous()?;
        let out = Tensor::uninit(&eg.shape, DType::F32)?;
        kernels::nn::run_gated_act_mul_f32(eg.id(), eu.id(), out.id(), eg.numel, use_geglu)?;
        Ok(out)
    }

    /// Fused split-input SwiGLU / GeGLU over `[rows, 2 * inter_dim]` concatenated `[gate; up]`.
    pub fn gated_act_mul_split(gate_up: &Tensor, use_geglu: bool) -> Hc4jResult<Tensor> {
        let eg = gate_up.contiguous()?;
        let (rows, double_inter) = Self::rows_cols(&eg)?;
        if !double_inter.is_multiple_of(2) {
            return Err(Hc4jError::InvalidParam(
                "gated_act_mul_split last dimension must be even (2 * inter_dim)",
            ));
        }
        let inter_dim = double_inter / 2;
        let mut out_shape = eg.shape.clone();
        if let Some(last) = out_shape.last_mut() {
            *last = inter_dim as usize;
        }
        let out = Tensor::uninit(&out_shape, DType::F32)?;
        kernels::nn::run_gated_act_mul_split_f32(eg.id(), out.id(), rows, inter_dim, use_geglu)?;
        Ok(out)
    }

    /// Splits concatenated `[rows, q_dim + 2 * kv_dim]` into `(Q [rows, q_dim], K [rows, kv_dim], V [rows, kv_dim])`.
    pub fn split_qkv(qkv: &Tensor, q_dim: usize, kv_dim: usize) -> Hc4jResult<(Tensor, Tensor, Tensor)> {
        let eq = qkv.contiguous()?;
        let (rows, cols) = Self::rows_cols(&eq)?;
        let expected = q_dim
            .checked_add(kv_dim.checked_mul(2).ok_or(Hc4jError::InvalidParam("kv_dim overflows"))?)
            .ok_or(Hc4jError::InvalidParam("q_dim + 2*kv_dim overflows"))?;
        if cols as usize != expected || q_dim == 0 || kv_dim == 0 {
            return Err(Hc4jError::InvalidParam(
                "split_qkv cols must equal q_dim + 2 * kv_dim",
            ));
        }
        let rows_u = rows as usize;
        let q = Tensor::uninit(&[rows_u, q_dim], DType::F32)?;
        let k = Tensor::uninit(&[rows_u, kv_dim], DType::F32)?;
        let v = Tensor::uninit(&[rows_u, kv_dim], DType::F32)?;
        let q_u32 = u32::try_from(q_dim).map_err(|_| Hc4jError::InvalidParam("q_dim exceeds u32"))?;
        let kv_u32 = u32::try_from(kv_dim).map_err(|_| Hc4jError::InvalidParam("kv_dim exceeds u32"))?;
        kernels::nn::run_split_qkv_f32(eq.id(), q.id(), k.id(), v.id(), rows, q_u32, kv_u32)?;
        Ok((q, k, v))
    }

    /// Fused Residual Add + RMSNorm: updates `x = x + residual` in-place and returns
    /// `rms_norm(x_updated, gamma, eps)`. Requires `x` to be contiguous with `offset == 0`.
    pub fn residual_rms_norm(
        x: &Tensor,
        residual: &Tensor,
        gamma: Option<&Tensor>,
        eps: f32,
    ) -> Hc4jResult<Tensor> {
        if x.dtype != DType::F32 || !x.is_contiguous() || x.offset != 0 {
            return Err(Hc4jError::InvalidParam(
                "residual_rms_norm x must be contiguous zero-offset F32",
            ));
        }
        let er = residual.contiguous()?;
        if x.shape != er.shape {
            return Err(Hc4jError::InvalidParam(
                "residual_rms_norm x and residual shapes must match",
            ));
        }
        let (rows, cols) = Self::rows_cols(x)?;
        if let Some(g) = gamma
            && (g.dtype != DType::F32 || g.numel != cols as usize)
        {
            return Err(Hc4jError::InvalidParam("gamma must be F32 with length == cols"));
        }
        let out = Tensor::uninit(&x.shape, DType::F32)?;
        let g_id = gamma.map_or(0, Tensor::id);
        kernels::nn::run_residual_rms_norm_f32(
            x.id(),
            er.id(),
            g_id,
            out.id(),
            rows,
            cols,
            eps.to_bits(),
        )?;
        Ok(out)
    }

    /// Token embedding lookup (`table` may be `F32` or packed `F16`, `indices` is `I32`).
    pub fn embedding(table: &Tensor, indices: &Tensor) -> Hc4jResult<Tensor> {
        if table.shape.len() != 2 || indices.dtype != DType::I32 {
            return Err(Hc4jError::InvalidParam("embedding expects 2-D table and I32 indices"));
        }
        let is_f16 = match table.dtype {
            DType::F32 => false,
            DType::F16 => true,
            DType::I32 => return Err(Hc4jError::InvalidParam("embedding table cannot be I32")),
        };
        let vocab = u32::try_from(table.shape[0]).map_err(|_| Hc4jError::InvalidParam("vocab exceeds u32"))?;
        let hidden = u32::try_from(table.shape[1]).map_err(|_| Hc4jError::InvalidParam("hidden exceeds u32"))?;
        let num_tokens = u32::try_from(indices.numel).map_err(|_| Hc4jError::InvalidParam("tokens exceed u32"))?;
        let out = Tensor::uninit(&[indices.numel, table.shape[1]], DType::F32)?;
        kernels::nn::run_embedding(table.id(), indices.id(), out.id(), vocab, hidden, num_tokens, is_f16)?;
        Ok(out)
    }

    /// Fused quantized token embedding lookup (`table` is 2-D `[vocab, hidden]` quantized, `token_ids` is `I32`).
    pub fn embedding_quantized(table: &QuantizedTensor, token_ids: &Tensor) -> Hc4jResult<Tensor> {
        if table.shape.len() != 2 || token_ids.dtype != DType::I32 {
            return Err(Hc4jError::InvalidParam(
                "embedding_quantized expects 2-D quantized table and I32 token_ids",
            ));
        }
        let vocab = u32::try_from(table.shape[0]).map_err(|_| Hc4jError::InvalidParam("vocab exceeds u32"))?;
        let hidden = u32::try_from(table.shape[1]).map_err(|_| Hc4jError::InvalidParam("hidden exceeds u32"))?;
        let num_tokens =
            u32::try_from(token_ids.numel).map_err(|_| Hc4jError::InvalidParam("tokens exceed u32"))?;
        let mut out_shape = token_ids.shape.clone();
        out_shape.push(table.shape[1]);
        let out = Tensor::uninit(&out_shape, DType::F32)?;
        kernels::quant::run_embedding_quant(
            table.id(),
            token_ids.id(),
            out.id(),
            vocab,
            hidden,
            num_tokens,
            table.quant_type as u32,
        )?;
        Ok(out)
    }

    /// Applies NeoX half-split Rotary Position Embedding (RoPE) to `[batch, seq_len, num_heads, head_dim]`.
    pub fn rope(x: &Tensor, pos_offset: u32, theta: f32) -> Hc4jResult<Tensor> {
        Self::rope_with_mode(x, pos_offset, theta, false)
    }

    fn rope_dims(x: &Tensor) -> Hc4jResult<(u32, u32, u32, u32)> {
        if x.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("rope expects an F32 tensor"));
        }
        let (b, s, h, d) = match *x.shape.as_slice() {
            [b, s, h, d] => (b, s, h, d),
            [s, h, d] => (1, s, h, d),
            [s, d] => (1, s, 1, d),
            _ => {
                return Err(Hc4jError::InvalidParam(
                    "rope expects 2-D, 3-D, or 4-D F32 tensor",
                ));
            }
        };
        Ok((
            u32::try_from(b).map_err(|_| Hc4jError::InvalidParam("batch exceeds u32"))?,
            u32::try_from(s).map_err(|_| Hc4jError::InvalidParam("seq_len exceeds u32"))?,
            u32::try_from(h).map_err(|_| Hc4jError::InvalidParam("num_heads exceeds u32"))?,
            u32::try_from(d).map_err(|_| Hc4jError::InvalidParam("head_dim exceeds u32"))?,
        ))
    }

    /// Applies Rotary Position Embedding (RoPE) with selectable pair convention
    /// (`interleaved == false` for NeoX half-split; `interleaved == true` for GGML Llama/Mistral).
    pub fn rope_with_mode(x: &Tensor, pos_offset: u32, theta: f32, interleaved: bool) -> Hc4jResult<Tensor> {
        let ex = x.contiguous()?;
        let (b, s, h, d) = Self::rope_dims(&ex)?;
        let out = Tensor::uninit(&ex.shape, DType::F32)?;
        kernels::nn::run_rope_f32_with_mode(
            ex.id(),
            out.id(),
            b,
            s,
            h,
            d,
            pos_offset,
            theta.to_bits(),
            interleaved,
        )?;
        Ok(out)
    }

    /// Applies Rotary Position Embedding (RoPE) in-place on a contiguous zero-offset tensor.
    pub fn rope_in_place_with_mode(x: &Tensor, pos_offset: u32, theta: f32, interleaved: bool) -> Hc4jResult<()> {
        if !x.is_contiguous() || x.offset != 0 {
            return Err(Hc4jError::InvalidParam("rope_in_place requires contiguous zero-offset tensor"));
        }
        let (b, s, h, d) = Self::rope_dims(x)?;
        kernels::nn::run_rope_f32_with_mode(
            x.id(),
            x.id(),
            b,
            s,
            h,
            d,
            pos_offset,
            theta.to_bits(),
            interleaved,
        )
    }

    /// Linear layer `x @ weight^T (+ bias)` where `weight` is 2-D `[N, K]` (`F32` or `F16`).
    pub fn linear_transposed(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Hc4jResult<Tensor> {
        let y = Linalg::matmul_transposed_b(input, weight)?;
        match bias {
            Some(b) => Self::add_row_bias(&y, b),
            None => Ok(y),
        }
    }

    /// Appends `[seq_len, num_kv_heads, head_dim]` into VRAM KV cache `[num_kv_heads, max_seq_len, head_dim]`.
    pub fn kv_cache_append(cache: &Tensor, new_values: &Tensor, pos_offset: u32) -> Hc4jResult<()> {
        if cache.dtype != DType::F32 || new_values.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("kv_cache_append requires F32 tensors"));
        }
        if !cache.is_contiguous() || cache.offset != 0 {
            return Err(Hc4jError::InvalidParam("kv_cache_append cache must be contiguous zero-offset"));
        }
        let en = new_values.contiguous()?;
        if cache.shape.len() != 3 || en.shape.len() != 3 {
            return Err(Hc4jError::InvalidParam("kv_cache_append expects 3-D cache and new_values"));
        }
        if en.shape[1] != cache.shape[0] || en.shape[2] != cache.shape[2] {
            return Err(Hc4jError::InvalidParam("kv_cache_append shape mismatch"));
        }
        kernels::nn::run_kv_cache_append_f32(
            en.id(),
            cache.id(),
            u32::try_from(cache.shape[0]).map_err(|_| Hc4jError::InvalidParam("kv_heads exceeds u32"))?,
            u32::try_from(cache.shape[1]).map_err(|_| Hc4jError::InvalidParam("max_seq_len exceeds u32"))?,
            u32::try_from(cache.shape[2]).map_err(|_| Hc4jError::InvalidParam("head_dim exceeds u32"))?,
            u32::try_from(en.shape[0]).map_err(|_| Hc4jError::InvalidParam("seq_len exceeds u32"))?,
            pos_offset,
        )
    }

    /// Appends `F32` `[seq_len, num_kv_heads, head_dim]` into a packed `DType::F16`
    /// VRAM KV cache `[num_kv_heads, max_seq_len, head_dim]`.
    pub fn kv_cache_append_f16(cache: &Tensor, new_values: &Tensor, pos_offset: u32) -> Hc4jResult<()> {
        if cache.dtype != DType::F16 || new_values.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam(
                "kv_cache_append_f16 expects F16 cache and F32 new_values",
            ));
        }
        if !cache.is_contiguous() || cache.offset != 0 {
            return Err(Hc4jError::InvalidParam("kv_cache_append_f16 cache must be contiguous zero-offset"));
        }
        let en = new_values.contiguous()?;
        if cache.shape.len() != 3 || en.shape.len() != 3 {
            return Err(Hc4jError::InvalidParam("kv_cache_append_f16 expects 3-D cache and new_values"));
        }
        if en.shape[1] != cache.shape[0] || en.shape[2] != cache.shape[2] {
            return Err(Hc4jError::InvalidParam("kv_cache_append_f16 shape mismatch"));
        }
        kernels::nn::run_kv_cache_append_f16(
            en.id(),
            cache.id(),
            u32::try_from(cache.shape[0]).map_err(|_| Hc4jError::InvalidParam("kv_heads exceeds u32"))?,
            u32::try_from(cache.shape[1]).map_err(|_| Hc4jError::InvalidParam("max_seq_len exceeds u32"))?,
            u32::try_from(cache.shape[2]).map_err(|_| Hc4jError::InvalidParam("head_dim exceeds u32"))?,
            u32::try_from(en.shape[0]).map_err(|_| Hc4jError::InvalidParam("seq_len exceeds u32"))?,
            pos_offset,
        )
    }

    /// Unpacks `[0..num_kv_heads, start_pos..start_pos + len, 0..head_dim]` from a packed
    /// `DType::F16` KV cache into a contiguous `DType::F32` `[num_kv_heads, len, head_dim]` tensor.
    pub fn kv_cache_unpack_f16(cache: &Tensor, start_pos: u32, len: u32) -> Hc4jResult<Tensor> {
        if cache.dtype != DType::F16 || !cache.is_contiguous() || cache.offset != 0 || cache.shape.len() != 3 {
            return Err(Hc4jError::InvalidParam(
                "kv_cache_unpack_f16 expects a contiguous zero-offset 3-D F16 cache",
            ));
        }
        let num_kv_heads = u32::try_from(cache.shape[0]).map_err(|_| Hc4jError::InvalidParam("kv_heads exceeds u32"))?;
        let max_seq_len = u32::try_from(cache.shape[1]).map_err(|_| Hc4jError::InvalidParam("max_seq_len exceeds u32"))?;
        let head_dim = u32::try_from(cache.shape[2]).map_err(|_| Hc4jError::InvalidParam("head_dim exceeds u32"))?;
        let out = Tensor::uninit(&[cache.shape[0], len as usize, cache.shape[2]], DType::F32)?;
        kernels::nn::run_kv_cache_unpack_f16(
            cache.id(),
            out.id(),
            num_kv_heads,
            max_seq_len,
            head_dim,
            start_pos,
            len,
        )?;
        Ok(out)
    }

    /// Fused single-token GQA/MHA decode attention reading directly from VRAM KV caches.
    pub fn fused_gqa_decode_attn(
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        total_len: u32,
        scale: f32,
    ) -> Hc4jResult<Tensor> {
        if q.dtype != DType::F32 || k_cache.dtype != DType::F32 || v_cache.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("fused_gqa_decode_attn requires F32 tensors"));
        }
        if !k_cache.is_contiguous() || k_cache.offset != 0 || !v_cache.is_contiguous() || v_cache.offset != 0 {
            return Err(Hc4jError::InvalidParam("KV caches must be contiguous zero-offset"));
        }
        if k_cache.shape.len() != 3 || k_cache.shape != v_cache.shape {
            return Err(Hc4jError::InvalidParam("KV caches must have matching 3-D shapes"));
        }
        let eq = q.contiguous()?;
        let (num_heads, head_dim, out_shape) = match *eq.shape.as_slice() {
            [1, h, d] => (h, d, vec![1, h * d]),
            [h, d] => (h, d, vec![h, d]),
            _ => {
                return Err(Hc4jError::InvalidParam(
                    "fused_gqa_decode_attn q must be [1, num_heads, head_dim] or [num_heads, head_dim]",
                ));
            }
        };
        if head_dim != k_cache.shape[2] {
            return Err(Hc4jError::InvalidParam("fused_gqa_decode_attn head_dim mismatch"));
        }
        let out = Tensor::uninit(&out_shape, DType::F32)?;
        kernels::nn::run_gqa_decode_attn_f32(
            eq.id(),
            k_cache.id(),
            v_cache.id(),
            out.id(),
            u32::try_from(num_heads).map_err(|_| Hc4jError::InvalidParam("num_heads exceeds u32"))?,
            u32::try_from(k_cache.shape[0]).map_err(|_| Hc4jError::InvalidParam("kv_heads exceeds u32"))?,
            u32::try_from(k_cache.shape[1]).map_err(|_| Hc4jError::InvalidParam("max_seq_len exceeds u32"))?,
            total_len,
            u32::try_from(head_dim).map_err(|_| Hc4jError::InvalidParam("head_dim exceeds u32"))?,
            scale.to_bits(),
        )?;
        Ok(out)
    }

    /// Fused single-token GQA/MHA decode attention reading packed `DType::F16` VRAM KV caches.
    pub fn fused_gqa_decode_attn_f16_kv(
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        total_len: u32,
        scale: f32,
    ) -> Hc4jResult<Tensor> {
        if q.dtype != DType::F32 || k_cache.dtype != DType::F16 || v_cache.dtype != DType::F16 {
            return Err(Hc4jError::InvalidParam(
                "fused_gqa_decode_attn_f16_kv expects F32 q and F16 KV caches",
            ));
        }
        if !k_cache.is_contiguous() || k_cache.offset != 0 || !v_cache.is_contiguous() || v_cache.offset != 0 {
            return Err(Hc4jError::InvalidParam("KV caches must be contiguous zero-offset"));
        }
        if k_cache.shape.len() != 3 || k_cache.shape != v_cache.shape {
            return Err(Hc4jError::InvalidParam("KV caches must have matching 3-D shapes"));
        }
        let eq = q.contiguous()?;
        let (num_heads, head_dim, out_shape) = match *eq.shape.as_slice() {
            [1, h, d] => (h, d, vec![1, h * d]),
            [h, d] => (h, d, vec![h, d]),
            _ => {
                return Err(Hc4jError::InvalidParam(
                    "fused_gqa_decode_attn_f16_kv q must be [1, num_heads, head_dim] or [num_heads, head_dim]",
                ));
            }
        };
        if head_dim != k_cache.shape[2] {
            return Err(Hc4jError::InvalidParam("fused_gqa_decode_attn_f16_kv head_dim mismatch"));
        }
        let out = Tensor::uninit(&out_shape, DType::F32)?;
        kernels::nn::run_gqa_decode_attn_f16_kv(
            eq.id(),
            k_cache.id(),
            v_cache.id(),
            out.id(),
            u32::try_from(num_heads).map_err(|_| Hc4jError::InvalidParam("num_heads exceeds u32"))?,
            u32::try_from(k_cache.shape[0]).map_err(|_| Hc4jError::InvalidParam("kv_heads exceeds u32"))?,
            u32::try_from(k_cache.shape[1]).map_err(|_| Hc4jError::InvalidParam("max_seq_len exceeds u32"))?,
            total_len,
            u32::try_from(head_dim).map_err(|_| Hc4jError::InvalidParam("head_dim exceeds u32"))?,
            scale.to_bits(),
        )?;
        Ok(out)
    }

    /// Fused FlashAttention Prefill (or sliding-window / softcap attention) reading
    /// directly from `F32` or packed `F16` VRAM KV caches `[num_kv_heads, max_seq_len, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_prefill_attn(
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        total_len: u32,
        pos_offset: u32,
        scale: f32,
        sliding_window: u32,
        softcap: f32,
    ) -> Hc4jResult<Tensor> {
        if q.dtype != DType::F32 {
            return Err(Hc4jError::InvalidParam("flash_prefill_attn requires F32 q"));
        }
        let kv_is_f16 = match (k_cache.dtype, v_cache.dtype) {
            (DType::F32, DType::F32) => false,
            (DType::F16, DType::F16) => true,
            _ => {
                return Err(Hc4jError::InvalidParam(
                    "flash_prefill_attn KV caches must both be F32 or both be F16",
                ));
            }
        };
        if !k_cache.is_contiguous() || k_cache.offset != 0 || !v_cache.is_contiguous() || v_cache.offset != 0 {
            return Err(Hc4jError::InvalidParam("KV caches must be contiguous zero-offset"));
        }
        if k_cache.shape.len() != 3 || k_cache.shape != v_cache.shape {
            return Err(Hc4jError::InvalidParam("KV caches must have matching 3-D shapes"));
        }
        let eq = q.contiguous()?;
        let (seq_len, num_heads, head_dim) = match *eq.shape.as_slice() {
            [s, h, d] => (s, h, d),
            _ => {
                return Err(Hc4jError::InvalidParam(
                    "flash_prefill_attn q must have shape [seq_len, num_heads, head_dim]",
                ));
            }
        };
        if head_dim != k_cache.shape[2] {
            return Err(Hc4jError::InvalidParam("flash_prefill_attn head_dim mismatch"));
        }
        let out = Tensor::uninit(&[seq_len, num_heads * head_dim], DType::F32)?;
        kernels::nn::run_flash_prefill_attn(
            eq.id(),
            k_cache.id(),
            v_cache.id(),
            out.id(),
            u32::try_from(seq_len).map_err(|_| Hc4jError::InvalidParam("seq_len exceeds u32"))?,
            total_len,
            pos_offset,
            u32::try_from(k_cache.shape[1]).map_err(|_| Hc4jError::InvalidParam("max_seq_len exceeds u32"))?,
            u32::try_from(num_heads).map_err(|_| Hc4jError::InvalidParam("num_heads exceeds u32"))?,
            u32::try_from(k_cache.shape[0]).map_err(|_| Hc4jError::InvalidParam("kv_heads exceeds u32"))?,
            u32::try_from(head_dim).map_err(|_| Hc4jError::InvalidParam("head_dim exceeds u32"))?,
            scale,
            sliding_window,
            softcap,
            kv_is_f16,
        )?;
        Ok(out)
    }

    /// Computes row-wise `argmax` returning `DType::I32` indices of shape `x.shape[..ndim - 1]`.
    pub fn argmax_rows(x: &Tensor) -> Hc4jResult<Tensor> {
        let ex = x.contiguous()?;
        let (rows, cols) = Self::rows_cols(&ex)?;
        let out_shape = if ex.shape.len() == 2 && ex.shape[0] == 1 {
            vec![1]
        } else {
            ex.shape[..ex.shape.len() - 1].to_vec()
        };
        let out = Tensor::uninit(&out_shape, DType::I32)?;
        kernels::reduce::run_row_argmax(ex.id(), out.id(), rows, cols, true)?;
        Ok(out)
    }

    /// Adds 1-D bias `[cols]` onto each row of `[..., rows, cols]`.
    pub fn add_row_bias(x: &Tensor, bias: &Tensor) -> Hc4jResult<Tensor> {
        let ex = x.contiguous()?;
        let (rows, cols) = Self::rows_cols(&ex)?;
        if bias.dtype != DType::F32 || bias.numel != cols as usize {
            return Err(Hc4jError::InvalidParam("bias must be F32 with length == cols"));
        }
        let eb = bias.contiguous()?;
        let out = Tensor::uninit(&ex.shape, DType::F32)?;
        kernels::nn::run_row_bias(ex.id(), eb.id(), out.id(), rows, cols)?;
        Ok(out)
    }
}

/// RAII wrapper around a multi-device collective runtime context.
#[derive(Debug)]
pub struct Collective {
    handle: u64,
}

impl Collective {
    /// Opens a multi-device collective session for `ranks` GPUs using `HC4J_COLLECTIVE_BACKEND`.
    pub fn open(ranks: u32) -> Hc4jResult<Self> {
        let handle = collective::open_backend(ranks)?;
        Ok(Self { handle })
    }

    pub fn handle(&self) -> u64 {
        self.handle
    }

    pub fn ranks(&self) -> Hc4jResult<u32> {
        collective::with_backend(self.handle, |b| Ok(b.ranks() as u32))
    }

    pub fn backend_name(&self) -> Hc4jResult<String> {
        collective::with_backend(self.handle, |b| Ok(b.backend_name().to_string()))
    }

    pub fn device_name(&self, rank: u32) -> Hc4jResult<String> {
        collective::with_backend(self.handle, |b| b.device_name(rank as usize))
    }

    pub fn device_profile(&self, rank: u32) -> Hc4jResult<DeviceProfileC> {
        collective::with_backend(self.handle, |b| {
            let profiles = b.device_profiles();
            profiles
                .get(rank as usize)
                .copied()
                .ok_or(Hc4jError::InvalidParam("rank out of range"))
        })
    }

    pub fn device_profiles(&self) -> Hc4jResult<Vec<DeviceProfileC>> {
        collective::with_backend(self.handle, |b| Ok(b.device_profiles().to_vec()))
    }

    pub fn links(&self) -> Hc4jResult<Vec<LinkInfo>> {
        collective::with_backend(self.handle, |b| Ok(b.links().to_vec()))
    }

    pub fn ring_order(&self) -> Hc4jResult<Vec<u32>> {
        collective::with_backend(self.handle, |b| Ok(b.ring_order().to_vec()))
    }

    pub fn islands(&self) -> Hc4jResult<Vec<IslandInfo>> {
        collective::with_backend(self.handle, |b| Ok(b.islands().to_vec()))
    }

    pub fn alloc(&self, rank: u32, elements: u64) -> Hc4jResult<u64> {
        collective::with_backend(self.handle, |b| b.alloc(rank as usize, elements))
    }

    pub fn alloc_bytes(&self, rank: u32, byte_len: u64) -> Hc4jResult<u64> {
        collective::with_backend(self.handle, |b| b.alloc_bytes(rank as usize, byte_len))
    }

    pub fn free(&self, buffer_id: u64) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| b.free(buffer_id))
    }

    pub fn write(&self, buffer_id: u64, data: &[f32]) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| b.write(buffer_id, data))
    }

    pub fn write_bytes(&self, buffer_id: u64, data: &[u8]) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| b.write_bytes(buffer_id, data))
    }

    pub fn read(&self, buffer_id: u64, out: &mut [f32]) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| b.read(buffer_id, out))
    }

    pub fn allreduce_sum(&self, buffers: &[u64]) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| b.allreduce_sum(buffers))
    }

    pub fn allreduce_sum_subset(&self, buffers: &[u64]) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| b.allreduce_sum_subset(buffers))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bias_act(
        &self,
        rank: u32,
        buf_a: u64,
        buf_b: u64,
        buf_bias: u64,
        buf_c: u64,
        m: u32,
        n: u32,
        k: u32,
        flags: u32,
    ) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| {
            b.gemm_bias_act(rank as usize, buf_a, buf_b, buf_bias, buf_c, m, n, k, flags)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_kv_attn(
        &self,
        rank: u32,
        buf_q: u64,
        buf_k: u64,
        buf_v: u64,
        buf_out_o: u64,
        buf_out_stats: u64,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        local_tokens: u32,
        scale: f32,
    ) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| {
            b.split_kv_attn(
                rank as usize,
                buf_q,
                buf_k,
                buf_v,
                buf_out_o,
                buf_out_stats,
                num_heads,
                num_kv_heads,
                head_dim,
                local_tokens,
                scale,
            )
        })
    }

    /// Merges Split-KV partial attention outputs and online-softmax `(m_i, l_i)` stats across workers.
    pub fn merge_split_kv_f32(
        num_heads: u32,
        head_dim: u32,
        partials_o: &[&[f32]],
        partials_stats: &[&[f32]],
        out: &mut [f32],
    ) -> Hc4jResult<()> {
        collective::merge_split_kv_f32(num_heads, head_dim, partials_o, partials_stats, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_kv_attn_strided(
        &self,
        rank: u32,
        buf_q: u64,
        buf_k: u64,
        buf_v: u64,
        buf_out_o: u64,
        buf_out_stats: u64,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        local_tokens: u32,
        cache_stride_tokens: u32,
        scale: f32,
    ) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| {
            b.split_kv_attn_strided(
                rank as usize,
                buf_q,
                buf_k,
                buf_v,
                buf_out_o,
                buf_out_stats,
                num_heads,
                num_kv_heads,
                head_dim,
                local_tokens,
                cache_stride_tokens,
                scale,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_f32(
        &self,
        rank: u32,
        buf_src: u64,
        buf_cache: u64,
        num_kv_heads: u32,
        max_shard_tokens: u32,
        head_dim: u32,
        seq_len: u32,
        pos_offset: u32,
    ) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| {
            b.kv_append_f32(
                rank as usize,
                buf_src,
                buf_cache,
                num_kv_heads,
                max_shard_tokens,
                head_dim,
                seq_len,
                pos_offset,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_transposed_b(
        &self,
        rank: u32,
        buf_a: u64,
        buf_w: u64,
        buf_c: u64,
        m: u32,
        n: u32,
        k: u32,
        weight_format: u32,
    ) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| {
            b.linear_transposed_b(rank as usize, buf_a, buf_w, buf_c, m, n, k, weight_format)
        })
    }

    pub fn gated_act_mul(
        &self,
        rank: u32,
        buf_gate: u64,
        buf_up: u64,
        buf_out: u64,
        len: u32,
        use_geglu: bool,
    ) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| {
            b.gated_act_mul(rank as usize, buf_gate, buf_up, buf_out, len, use_geglu)
        })
    }

    pub fn elem_mul(&self, rank: u32, buf_a: u64, buf_b: u64, buf_out: u64, count: u32) -> Hc4jResult<()> {
        collective::with_backend(self.handle, |b| b.elem_mul(rank as usize, buf_a, buf_b, buf_out, count))
    }
}

/// Safe Rust facade for multi-threaded SIMD CPU-in-Place kernels.
pub struct Cpu;

impl Cpu {
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32(
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        flags: u32,
    ) -> Hc4jResult<()> {
        collective::cpu_gemm_f32(a, b, out, m, n, k, flags)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_f16(
        a: &[f32],
        b_f16: &[u16],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        flags: u32,
    ) -> Hc4jResult<()> {
        collective::cpu_gemm_f32_f16(a, b_f16, out, m, n, k, flags)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mlp_slice_f32(
        x: &[f32],
        w1: &[f32],
        b1: Option<&[f32]>,
        w2: &[f32],
        out: &mut [f32],
        m: usize,
        d_in: usize,
        h: usize,
        d_out: usize,
        h_start: usize,
        units: usize,
        act_code: i32,
    ) -> Hc4jResult<()> {
        collective::cpu_mlp_slice_f32(x, w1, b1, w2, out, m, d_in, h, d_out, h_start, units, act_code)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_kv_attn_f32(
        q: &[f32],
        k_shard: &[f32],
        v_shard: &[f32],
        out_o: &mut [f32],
        out_stats: &mut [f32],
        tokens: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Hc4jResult<()> {
        collective::cpu_split_kv_attn_f32(
            q, k_shard, v_shard, out_o, out_stats, tokens, num_heads, num_kv_heads, head_dim, scale,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_kv_attn_strided_f32(
        q: &[f32],
        k_shard: &[f32],
        v_shard: &[f32],
        out_o: &mut [f32],
        out_stats: &mut [f32],
        tokens: usize,
        stride_tokens: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Hc4jResult<()> {
        collective::cpu_split_kv_attn_strided_f32(
            q,
            k_shard,
            v_shard,
            out_o,
            out_stats,
            tokens,
            stride_tokens,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )
    }
}

impl Drop for Collective {
    fn drop(&mut self) {
        let _ = collective::close_backend(self.handle);
    }
}

/// Exact Zero-Parameter Theorems 1–4 Workload & Split-KV Role Optimizer facade.
pub struct Optimizer;

impl Optimizer {
    /// Plans optimal Tensor Parallel shard allocations and 3-tier memory spilling across
    /// GPU subsets and optional host CPU offload.
    pub fn plan_work(
        devices: &[DeviceProfileC],
        topology: &[LinkInfo],
        spec: &WorkloadSpec,
    ) -> Hc4jResult<WorkloadPlan> {
        collective::planner::plan_work(devices, topology, spec)
    }

    /// Plans joint Tensor Parallel + Zero-Waste Split-KV role assignments.
    pub fn plan_roles(
        devices: &[DeviceProfileC],
        topology: &[LinkInfo],
        tp_spec: &WorkloadSpec,
        kv_spec: &SplitKvSpec,
    ) -> Hc4jResult<RolePlan> {
        collective::planner::plan_roles(devices, topology, tp_spec, kv_spec)
    }

    /// Precomputes exact bottleneck bandwidth & max hop latency across all `2^N - 1` subsets.
    pub fn precompute_all_subsets_ring(
        n: usize,
        bw: &[Vec<f64>],
        lat_us: &[Vec<f64>],
    ) -> AllSubsetsRingTable {
        collective::planner::precompute_all_subsets_ring(n, bw, lat_us)
    }
}

/// Backwards-compatible internal constant check helper for `DType::F32` / `I32`.
pub fn binary_dtype_code(dt: DataType) -> u32 {
    match dt {
        DataType::I32 => 0,
        DataType::F32 => 1,
    }
}
