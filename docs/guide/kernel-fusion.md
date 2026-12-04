# Kernel Fusion (`FusedExpr`)

Chained elementwise operations (`(sin(a) + b) * c`, GELU residuals, scalings) suffer memory-bandwidth and dispatch latency penalties when launched as separate kernels. `hc4x`'s fusion subsystem compiles expression DAGs into a **single dynamic `vec4<f32>` WGSL kernel** cached by canonical expression key.

---

## 1. How It Compiles (`native/core/src/kernels/fusion/mod.rs`)

Unlike an on-GPU bytecode interpreter:
1. Java (`FusedExpr`) or Python (`FusedExpr`) builds an immutable AST and serializes it in **strict post-order** into `u32` wire words (`MAX_PROGRAM_WORDS = 1024`, `MAX_STACK = 64`).
2. `hc4j_fused_dispatch` validates stack depth, finite `CONST` `f32` payloads, and uniform shapes/contiguous `f32` layouts.
3. Rust lowers the stack program into an SSA expression graph, applies **Local Value Numbering (LVN)** and **commutative canonicalization** (`ADD`, `MUL`, `MAX`, `MIN`), and emits only the WGSL helper functions actually referenced (preventing D3D12 FXC compile-time bloat).
4. The pipeline compiles once under cache key `"fused_{n_inputs}_{hexwords}"` and executes via `elementwise::run_contiguous` (`vec4<f32>`, out-of-core streaming capable).

---

## 2. Wire Format & Supported Opcodes

Every instruction is `((opcode & 0xFF) << 24) | (operand & 0x00FFFFFF)`:

| Opcode | Name | Operand / Trailing Word | Semantics |
| :--- | :--- | :--- | :--- |
| `0x01` | `LOAD` | `input_idx` (`0 .. n_inputs - 1`) | Push element from `inputs[operand]` |
| `0x02` | `CONST` | Followed by `1` `u32` IEEE-754 bit-word | Push finite scalar constant |
| `0x10..0x11` | `NEG`, `ABS` | `0` | `-x`, `abs(x)` |
| `0x12..0x1D` | Trig (`SIN` .. `ATANH`) | `0` | Standard WGSL circular & hyperbolic trig |
| `0x1E..0x20` | `EXP`, `LOG`, `SQRT` | `0` | `exp(x)`, `log(x)`, `sqrt(x)` |
| `0x21..0x25` | `RELU`, `SIGMOID`, `GELU`, `SILU`, `SOFTPLUS` | `0` | Neural-network activations |
| `0x40..0x46` | `ADD`, `SUB`, `MUL`, `DIV`, `MAX`, `MIN`, `POW` | `0` | Pops `right`, then `left`, pushes `op(left, right)` |

---

## 3. Usage Examples

- **Java 25 (`hc4j`):**
  ```java
  try (Tensor out = a.lazy().sin().add(b).mul(2.0f).silu().eval()) { ... }
  // Reverse scalar forms also supported:
  try (Tensor inv = x.lazy().rdiv(1.0f).eval()) { ... }
  ```
- **Python (`hc4py`):**
  ```python
  with a.lazy().sin().add(b).mul(2.0).silu().eval() as out:
      arr = out.numpy()
  ```
*Constraints:* Inputs and outputs must be contiguous `f32` tensors with identical shapes (`Tensor.lazy()` materializes non-contiguous inputs if needed, or validates contiguity before dispatch).
