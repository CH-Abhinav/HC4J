# Getting Started with `hc4x`

Run your first GPU tensor computation or local LLM in under a minute on Windows (DX12/Vulkan), Linux (Vulkan), or macOS (Metal).

---

## 1. Standalone CLI (`hc4x`)

### Install Prebuilt Binary
```bash
# Linux (x86_64/aarch64) & macOS (arm64/x86_64)
curl -fsSL https://raw.githubusercontent.com/CH-Abhinav/HC4X/main/scripts/install.sh | sh
```
```powershell
# Windows (x86_64 / aarch64)
irm https://raw.githubusercontent.com/CH-Abhinav/HC4X/main/scripts/install.ps1 | iex
```

### Build from Source (Rust >= 1.88)
```bash
cargo build --manifest-path native/Cargo.toml --release -p hc4x-cli
./native/target/release/hc4x info
```

### Run & Serve a Model
```bash
hc4x run hf://Qwen/Qwen2.5-0.5B-Instruct-GGUF --prompt "Summarize WebGPU compute in 3 bullets"
hc4x serve hf://Qwen/Qwen2.5-0.5B-Instruct-GGUF --port 8080
```

---

## 2. Rust (`hc4rs` & `hc4x-llm`)

Add `hc4rs` (or `hc4x-llm` for transformer inference) to `Cargo.toml`:
```toml
[dependencies]
hc4rs = "0.1.0"
```

```rust
use hc4rs::{Engine, Linalg, Tensor};

fn main() -> hc4rs::Hc4jResult<()> {
    let engine = Engine::init()?;
    println!("Adapter: {}", engine.adapter_info()?.name);

    let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    let b = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2])?;
    let c = Linalg::matmul(&a, &b)?;
    println!("c = {:?}", c.to_f32_vec()?);
    Ok(())
}
```

---

## 3. Java 25 (`hc4j`, Pure `java.base` JPMS)

Add `io.github.ch-abhinav:hc4j:0.1.0` to Gradle/Maven. Include `--enable-native-access=ALL-UNNAMED` (or `--enable-native-access=hc4j` when using JPMS module-path). `NativeLoader` extracts bundled native libraries or verifies/caches from [GitHub Releases](https://github.com/CH-Abhinav/HC4X/releases).

```java
import hc4j.*;

public class HelloHc4j {
    public static void main(String[] args) {
        try (GpuScope scope = GpuScope.open()) {
            Tensor x = scope.track(Tensor.fromArray(new float[] {0f, 1f, 2f, 3f}, 4));
            Tensor y = scope.track(x.lazy().sin().mul(2f).add(1f).eval());
            System.out.println(java.util.Arrays.toString(y.toFloatArray()));
        }
    }
}
```

---

## 4. Python (`hc4py`)

```bash
pip install "hc4py[numpy]"
```

For local development from source:
```bash
cargo build --manifest-path native/Cargo.toml --release -p hc4x-ffi
PYTHONPATH=sdks/python python3 -c "import hc4py; print(hc4py.adapter_info())"
```

---

## 5. Selecting Backend & Adapter (`HC4J_*`)

- Force backend: `HC4J_BACKEND=vulkan` (or `dx12`, `metal`; comma-separated).
- Filter GPU by name substring: `HC4J_ADAPTER="RTX"`.
- Headless CPU Vulkan testing (Linux Mesa Lavapipe):
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`
