#[cfg(all(feature = "vulkan-p2p", any(target_os = "windows", target_os = "linux")))]
pub mod vulkan;

pub mod backend;
pub mod cpu_kernels;
pub mod distributed;
pub mod planner;
pub mod topology_cache;
pub mod wgpu_backend;

pub use backend::*;
pub use cpu_kernels::*;
pub use distributed::*;
pub use planner::*;
pub use topology_cache::*;
pub use wgpu_backend::*;

#[cfg(all(feature = "vulkan-p2p", any(target_os = "windows", target_os = "linux")))]
pub(crate) use vulkan::VulkanP2pBackend;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::engine::error::{Hc4jError, Hc4jResult};

/// Opens a collective backend instance with `ranks` devices (safe public entry point).
pub fn open_backend(ranks: u32) -> Hc4jResult<u64> {
    if ranks == 0 {
        return Err(Hc4jError::InvalidParam("collective ranks must be positive"));
    }
    let backend = create_backend(ranks)?;
    Ok(register_backend(backend))
}

/// Closes a collective handle created by [`open_backend`].
pub fn close_backend(handle: u64) -> Hc4jResult<()> {
    destroy_backend(handle)
}

static CONTEXTS: OnceLock<Mutex<HashMap<u64, Arc<dyn CollectiveBackend>>>> = OnceLock::new();
static NEXT_CONTEXT: Mutex<u64> = Mutex::new(1);

fn contexts() -> &'static Mutex<HashMap<u64, Arc<dyn CollectiveBackend>>> {
    CONTEXTS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn with_backend<R>(handle: u64, f: impl FnOnce(&dyn CollectiveBackend) -> Hc4jResult<R>) -> Hc4jResult<R> {
    let backend = {
        let guard = contexts().lock().unwrap_or_else(|p| p.into_inner());
        guard.get(&handle).cloned().ok_or(Hc4jError::NotFound)?
    };
    f(&*backend)
}

pub fn register_backend(backend: Arc<dyn CollectiveBackend>) -> u64 {
    let mut ids = NEXT_CONTEXT.lock().unwrap_or_else(|p| p.into_inner());
    let handle = *ids;
    *ids += 1;
    contexts().lock().unwrap_or_else(|p| p.into_inner()).insert(handle, backend);
    handle
}

pub fn destroy_backend(handle: u64) -> Hc4jResult<()> {
    contexts()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&handle)
        .map(|_| ())
        .ok_or(Hc4jError::NotFound)
}

/// Creates a collective backend instance according to `HC4J_COLLECTIVE_BACKEND`.
pub fn create_backend(ranks: u32) -> Hc4jResult<Arc<dyn CollectiveBackend>> {
    let backend_var = std::env::var("HC4J_COLLECTIVE_BACKEND")
        .map(|v| v.to_ascii_lowercase())
        .unwrap_or_else(|_| "auto".to_string());
    let _force_tier_active = std::env::var("HC4J_COLLECTIVE_FORCE_TIER")
        .map(|v| {
            let t = v.trim().to_ascii_lowercase();
            !t.is_empty() && t != "auto"
        })
        .unwrap_or(false);

    match backend_var.as_str() {
        "auto" | "" => {
            #[cfg(all(feature = "vulkan-p2p", any(target_os = "windows", target_os = "linux")))]
            {
                match VulkanP2pBackend::new(ranks) {
                    Ok(backend) => return Ok(Arc::new(backend)),
                    Err(e) => {
                        if _force_tier_active {
                            return Err(e);
                        }
                        eprintln!("[HC4J] vulkan-p2p backend unavailable ({e}); falling back to wgpu-staged");
                    }
                }
            }
            let backend = WgpuStagedBackend::create(ranks as usize)?;
            eprintln!("[HC4J] collective backend: {}", backend.backend_name());
            Ok(Arc::new(backend))
        }
        "vulkan" => {
            #[cfg(all(feature = "vulkan-p2p", any(target_os = "windows", target_os = "linux")))]
            {
                let backend = VulkanP2pBackend::new(ranks)?;
                Ok(Arc::new(backend))
            }
            #[cfg(not(all(feature = "vulkan-p2p", any(target_os = "windows", target_os = "linux"))))]
            {
                Err(Hc4jError::Unsupported("vulkan-p2p collective backend is not supported on this platform"))
            }
        }
        "wgpu" => {
            let backend = WgpuStagedBackend::create(ranks as usize)?;
            eprintln!("[HC4J] collective backend: {}", backend.backend_name());
            Ok(Arc::new(backend))
        }
        other => {
            eprintln!("[HC4J] unknown collective backend '{other}'");
            Err(Hc4jError::InvalidParam("unknown collective backend"))
        }
    }
}
