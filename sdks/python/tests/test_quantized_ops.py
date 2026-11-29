# Copyright 2026 Abhinav Chinnala (chinnala.abhinav5@gmail.com)
# SPDX-License-Identifier: Apache-2.0

"""Tests for QuantType, QuantizedTensor, dequantize, matmul_quantized, and embedding_quantized."""

from __future__ import annotations

import math
import struct
import unittest

import hc4py as hc


def _f32_to_f16_bits(val: float) -> int:
    b = struct.pack("<e", max(-65504.0, min(65504.0, val)))
    return struct.unpack("<H", b)[0]


def _f16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def _quantize_cpu(qt: hc.QuantType, src: list[float]) -> bytes:
    bs = qt.block_size
    blocks = len(src) // bs
    out = bytearray()

    if qt == hc.QuantType.Q4_0:
        for b in range(blocks):
            sub = src[b * 32 : (b + 1) * 32]
            max_val = max(sub, key=abs)
            d_bits = _f32_to_f16_bits(max_val / -8.0)
            d = _f16_bits_to_f32(d_bits)
            inv = (1.0 / d) if d != 0.0 else 0.0
            out.extend(struct.pack("<H", d_bits))
            for j in range(16):
                q0 = max(0, min(15, math.floor(sub[j] * inv + 8.5)))
                q1 = max(0, min(15, math.floor(sub[j + 16] * inv + 8.5)))
                out.append(q0 | (q1 << 4))
    elif qt == hc.QuantType.Q8_0:
        for b in range(blocks):
            sub = src[b * 32 : (b + 1) * 32]
            amax = max(abs(x) for x in sub)
            d_bits = _f32_to_f16_bits(amax / 127.0)
            d = _f16_bits_to_f32(d_bits)
            inv = (1.0 / d) if d != 0.0 else 0.0
            out.extend(struct.pack("<H", d_bits))
            for x in sub:
                q = max(-127, min(127, round(x * inv)))
                out.extend(struct.pack("<b", q))
    elif qt == hc.QuantType.Q4_K:
        for b in range(blocks):
            sub = src[b * 256 : (b + 1) * 256]
            sub_sc = []
            sub_mn = []
            for j in range(8):
                chunk = sub[j * 32 : (j + 1) * 32]
                vmin = min(0.0, min(chunk))
                vmax = max(chunk)
                sub_sc.append(max(0.0, (vmax - vmin) / 15.0))
                sub_mn.append(-vmin)
            d_bits = _f32_to_f16_bits(max(sub_sc) / 63.0)
            dmin_bits = _f32_to_f16_bits(max(sub_mn) / 63.0)
            d = _f16_bits_to_f32(d_bits)
            dmin = _f16_bits_to_f32(dmin_bits)
            out.extend(struct.pack("<HH", d_bits, dmin_bits))
            sc_q = [max(0, min(63, round(s / d))) if d > 0.0 else 0 for s in sub_sc]
            mn_q = [max(0, min(63, round(m / dmin))) if dmin > 0.0 else 0 for m in sub_mn]
            scales = bytearray(12)
            for j in range(4):
                scales[j] = sc_q[j] | ((sc_q[j + 4] >> 4) << 6)
                scales[j + 4] = mn_q[j] | ((mn_q[j + 4] >> 4) << 6)
                scales[j + 8] = (sc_q[j + 4] & 0xF) | ((mn_q[j + 4] & 0xF) << 4)
            out.extend(scales)
            for c in range(4):
                ed0, em0 = d * sc_q[2 * c], dmin * mn_q[2 * c]
                ed1, em1 = d * sc_q[2 * c + 1], dmin * mn_q[2 * c + 1]
                inv0 = (1.0 / ed0) if ed0 > 0.0 else 0.0
                inv1 = (1.0 / ed1) if ed1 > 0.0 else 0.0
                for l in range(32):
                    q0 = max(0, min(15, round((sub[c * 64 + l] + em0) * inv0)))
                    q1 = max(0, min(15, round((sub[c * 64 + 32 + l] + em1) * inv1)))
                    out.append(q0 | (q1 << 4))
    elif qt == hc.QuantType.Q6_K:
        for b in range(blocks):
            sub = src[b * 256 : (b + 1) * 256]
            sb_sc = []
            for sb in range(16):
                chunk = sub[sb * 16 : (sb + 1) * 16]
                smax = max(chunk, key=abs)
                sb_sc.append(smax / -32.0)
            d_bits = _f32_to_f16_bits(max(abs(s) for s in sb_sc) / 127.0)
            d = _f16_bits_to_f32(d_bits)
            ql = bytearray(128)
            qh = bytearray(64)
            sc_bytes = bytearray(16)
            qu6 = [32] * 256
            for sb in range(16):
                sc = max(-127, min(127, round(sb_sc[sb] / d))) if d != 0.0 else 0
                sc_bytes[sb] = sc & 0xFF
                eff = d * sc
                inv = (1.0 / eff) if eff != 0.0 else 0.0
                for j in range(16):
                    q = max(-32, min(31, round(sub[sb * 16 + j] * inv)))
                    qu6[sb * 16 + j] = q + 32
            for half in range(2):
                n = half * 128
                for l in range(32):
                    q1, q2, q3, q4 = qu6[n + l], qu6[n + l + 32], qu6[n + l + 64], qu6[n + l + 96]
                    ql[half * 64 + l] = (q1 & 0xF) | ((q3 & 0xF) << 4)
                    ql[half * 64 + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4)
                    qh[half * 32 + l] = (
                        ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6)
                    )
            out.extend(ql)
            out.extend(qh)
            out.extend(sc_bytes)
            out.extend(struct.pack("<H", d_bits))
    return bytes(out)


def _dequantize_cpu(qt: hc.QuantType, data: bytes, num_elems: int) -> list[float]:
    out = [0.0] * num_elems
    blocks = num_elems // qt.block_size
    if qt == hc.QuantType.Q4_0:
        for b in range(blocks):
            off = b * 18
            d = _f16_bits_to_f32(struct.unpack_from("<H", data, off)[0])
            for j in range(16):
                u = data[off + 2 + j]
                out[b * 32 + j] = ((u & 0xF) - 8) * d
                out[b * 32 + j + 16] = ((u >> 4) - 8) * d
    elif qt == hc.QuantType.Q8_0:
        for b in range(blocks):
            off = b * 34
            d = _f16_bits_to_f32(struct.unpack_from("<H", data, off)[0])
            for j in range(32):
                q = struct.unpack_from("<b", data, off + 2 + j)[0]
                out[b * 32 + j] = q * d
    elif qt == hc.QuantType.Q4_K:
        for b in range(blocks):
            off = b * 144
            d, dmin = struct.unpack_from("<HH", data, off)
            df, dminf = _f16_bits_to_f32(d), _f16_bits_to_f32(dmin)
            sc = data[off + 4 : off + 16]
            for c in range(4):
                for idx_pair in range(2):
                    j = 2 * c + idx_pair
                    if j < 4:
                        s_v, m_v = sc[j] & 63, sc[j + 4] & 63
                    else:
                        s_v = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)
                        m_v = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)
                    for l in range(32):
                        u = data[off + 16 + c * 32 + l]
                        q = (u & 0xF) if idx_pair == 0 else (u >> 4)
                        out[b * 256 + c * 64 + idx_pair * 32 + l] = df * s_v * q - dminf * m_v
    elif qt == hc.QuantType.Q6_K:
        for b in range(blocks):
            off = b * 210
            d = _f16_bits_to_f32(struct.unpack_from("<H", data, off + 208)[0])
            for half in range(2):
                n = b * 256 + half * 128
                ql_off = off + half * 64
                qh_off = off + 128 + half * 32
                sc_off = off + 192 + half * 8
                for l in range(32):
                    iss = l // 16
                    ql_lo, ql_hi = data[ql_off + l], data[ql_off + l + 32]
                    qh_b = data[qh_off + l]
                    q1 = ((ql_lo & 0xF) | ((qh_b & 3) << 4)) - 32
                    q2 = ((ql_hi & 0xF) | (((qh_b >> 2) & 3) << 4)) - 32
                    q3 = ((ql_lo >> 4) | (((qh_b >> 4) & 3) << 4)) - 32
                    q4 = ((ql_hi >> 4) | (((qh_b >> 6) & 3) << 4)) - 32
                    s0 = struct.unpack_from("<b", data, sc_off + iss)[0]
                    s1 = struct.unpack_from("<b", data, sc_off + iss + 2)[0]
                    s2 = struct.unpack_from("<b", data, sc_off + iss + 4)[0]
                    s3 = struct.unpack_from("<b", data, sc_off + iss + 6)[0]
                    out[n + l] = d * s0 * q1
                    out[n + l + 32] = d * s1 * q2
                    out[n + l + 64] = d * s2 * q3
                    out[n + l + 96] = d * s3 * q4
    return out


class QuantizedOpsTest(unittest.TestCase):
    def test_all_four_quant_formats_and_zero_vram_leak(self) -> None:
        if not hc.is_gpu_available():
            self.skipTest("No WebGPU adapter available")
        hc.init()
        # Warm up the 64 MiB slab pool before measuring steady-state VRAM usage.
        with hc.Tensor.from_list([1.0, 2.0, 3.0, 4.0], dtype=hc.DType.f32):
            pass
        before_stats = hc.mem_stats()
        before = before_stats.vram_used
        before_tensors = before_stats.tensors_device

        for qt in hc.QuantType:
            n_rows, k_cols = 33, 256
            b_src = [math.sin(i * 0.11) * 1.3 for i in range(n_rows * k_cols)]
            b_bytes = _quantize_cpu(qt, b_src)
            b_ref = _dequantize_cpu(qt, b_bytes, n_rows * k_cols)

            a_dec = [math.cos(i * 0.07) * 0.7 for i in range(k_cols)]
            a_pre = [((i % 31) - 15) * 0.04 for i in range(5 * k_cols)]
            vocab = 8
            emb_src = [math.sin(i * 0.05) * 1.1 for i in range(vocab * k_cols)]
            emb_bytes = _quantize_cpu(qt, emb_src)
            emb_ref = _dequantize_cpu(qt, emb_bytes, vocab * k_cols)

            with (
                hc.QuantizedTensor.from_bytes(b_bytes, qt, (n_rows, k_cols)) as b_q,
                b_q.dequantize() as b_deq,
                hc.Tensor.from_list([a_dec], dtype=hc.DType.f32) as a_dec_t,
                hc.matmul_quantized(a_dec_t, b_q) as out_dec,
                hc.Tensor.from_list([a_pre[i * k_cols : (i + 1) * k_cols] for i in range(5)], dtype=hc.DType.f32) as a_pre_t,
                hc.matmul_quantized(a_pre_t, b_q) as out_pre,
                hc.QuantizedTensor.from_bytes(emb_bytes, qt, (vocab, k_cols)) as emb_q,
                hc.Tensor.from_list([0, 6, -1, 8], dtype=hc.DType.i32) as tok_t,
                hc.nn.embedding_quantized(emb_q, tok_t) as out_emb,
            ):
                got_deq = b_deq.to_list()
                flat_deq = [v for row in got_deq for v in row]
                max_deq = max(abs(a - b) for a, b in zip(flat_deq, b_ref))
                self.assertLessEqual(max_deq, 1e-5, f"{qt.name} dequant err={max_deq}")

                got_dec = out_dec.to_list()[0]
                for r in range(n_rows):
                    ref = sum(a_dec[k] * b_ref[r * k_cols + k] for k in range(k_cols))
                    self.assertAlmostEqual(got_dec[r], ref, delta=1e-3)

                got_pre = out_pre.to_list()
                for m in range(5):
                    for r in range(n_rows):
                        ref = sum(a_pre[m * k_cols + k] * b_ref[r * k_cols + k] for k in range(k_cols))
                        self.assertAlmostEqual(got_pre[m][r], ref, delta=1e-3)

                got_emb = out_emb.to_list()
                for ti, tok in enumerate((0, 6, -1, 8)):
                    if tok < 0 or tok >= vocab:
                        self.assertTrue(all(math.isnan(v) for v in got_emb[ti]))
                    else:
                        ref_row = emb_ref[tok * k_cols : (tok + 1) * k_cols]
                        max_e = max(abs(a - b) for a, b in zip(got_emb[ti], ref_row))
                        self.assertLessEqual(max_e, 1e-5)

        after_stats = hc.mem_stats()
        self.assertEqual(before_tensors, after_stats.tensors_device, "QuantizedTensor leaked live device tensors")
        self.assertEqual(before, after_stats.vram_used, "QuantizedTensor leaked VRAM")


if __name__ == "__main__":
    unittest.main()
