/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 * Copyright (c) 2026 Edward Ashdown
 */

/* ============================================================================
 * Inkling-2-Mini Wave 14 (R18 â€” Zero-Unfusion Tree Speculation):
 *   1. ie_inkling_rel_attn_ver_swa_wmma_tree_r18
 *        Tree-aware 16x16 FP16 WMMA SWA Verify Attention + optional H15 fused
 *        OP_GATE(sigmoid) + Q8_0 epilogue for ANY rooted tree T <= 8 (40 SWA layers).
 *   2. ie_inkling_wo_sconv_post_tree_r18
 *        Tree-aware H18 W_o + 4-tap ShortConv + Residual/BlockCopy + hist/ring
 *        using LDS-resident token outputs (0 extra global reads, -48 launches/step).
 *   3. ie_inkling_qkv_sconv_kv_tree_r18
 *        Tree-aware H20 QKV + tree-depth q_clip + inline k_dyn/v_dyn + tree 4-tap
 *        K/V ShortConv + per-head vclip + strict f32->f16 KV store + hist/ring
 *        (-288 launches/step).
 * Target: AMD Radeon AI PRO R9700 / RX 9070 XT (gfx1201, wave32, NT=256, 64 CUs)
 * ========================================================================== */

#ifndef IE_MEGA

_Static_assert(sizeof(kvt) == 2u, "ink_r18_tz requires f16 KV cache");
_Static_assert(sizeof(f16) == 2u, "ink_r18_tz f16 must be 2 bytes");
_Static_assert(sizeof(float) == 4u && sizeof(u32) == 4u, "ink_r18_tz float/u32 must be 4 bytes");

#define INK_R18_TZ_HD    128u
#define INK_R18_TZ_DREL  16u
#define INK_R18_TZ_GQA   3u
#define INK_R18_TZ_PSTR  130u
#define INK_R18_TZ_LOG2E 1.44269504088896340736f
#define INK_R18_TZ_LN2   0.69314718055994530942f
#define INK_R18_TZ_QSC   (0.08838834764831844299f * 1.44269504088896340736f)
#define INK_R18_TZ_CT    8u

typedef unsigned long long ink_r18_tz_u64;

/* ============================================================================
 * 1. ie_inkling_rel_attn_ver_swa_wmma_tree_r18
 *    29 args: exact 27 args of ver_swa_wmma_exact_r16 + (tree_mask, pos_off_packed)
 *    Grid: (n_kv * nsplit, 1u, 1u), NT = 256, T = 2..8, win > 0.
 * ========================================================================== */

static inline __attribute__((always_inline)) void ink_r18_tz_apply_rb16_tree(
    const v8f rb, const u32 base_off, const u32 hl, const u32 kb,
    const u32 pos0, const u32 T, const u32 dep_t, const u32 w_q, const u32 rmask_t,
    const u32 pos_off_packed, const u32 extent_lim, const u32 d_base,
    LDSP float *sc_row, v8f *sv) {
  u32 kp_lo = kb + 8u * hl;
  __asm__ volatile("" : "+v"(kp_lo));
  const u32 off0 = d_base + base_off;
  if (hl == 0u) {
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) sc_row[v] = rb[v];
  }
  __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
#pragma clang loop unroll(disable)
  for (u32 v = 0u; v < 8u; v++) {
    const u32 kp = kp_lo + v;
    int valid = 0;
    u32 dist = 0u;
    if (kp < pos0) {
      if (kp >= w_q) {
        valid = 1;
        dist = (pos0 + dep_t) - kp;
      }
    } else {
      const u32 j = kp - pos0;
      if (j < T && ((rmask_t >> j) & 1u) != 0u) {
        valid = 1;
        const u32 dep_j = (pos_off_packed >> (j << 2u)) & 0xFu;
        dist = (dep_t >= dep_j) ? (dep_t - dep_j) : 0u;
      }
    }
    if (valid && dist < extent_lim) {
      const u32 rel = dist - off0;
      if (rel < 8u) (*sv)[v] += sc_row[rel];
    }
  }
  __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
  if (hl == 1u) {
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) sc_row[v] = rb[v];
  }
  __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
  const u32 off1 = off0 + 8u;
#pragma clang loop unroll(disable)
  for (u32 v = 0u; v < 8u; v++) {
    const u32 kp = kp_lo + v;
    int valid = 0;
    u32 dist = 0u;
    if (kp < pos0) {
      if (kp >= w_q) {
        valid = 1;
        dist = (pos0 + dep_t) - kp;
      }
    } else {
      const u32 j = kp - pos0;
      if (j < T && ((rmask_t >> j) & 1u) != 0u) {
        valid = 1;
        const u32 dep_j = (pos_off_packed >> (j << 2u)) & 0xFu;
        dist = (dep_t >= dep_j) ? (dep_t - dep_j) : 0u;
      }
    }
    if (valid && dist < extent_lim) {
      const u32 rel = dist - off1;
      if (rel < 8u) (*sv)[v] += sc_row[rel];
    }
  }
  __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
}

KERNEL ie_inkling_rel_attn_ver_swa_wmma_tree_r18(
    const G float *q, const G kvt *kc, const G kvt *vc,
    const G float *R, const G float *rel_bias, const G float *sink,
    G float *part, G float *out, u32 pos0, u32 T, u32 kv_len, u32 hd,
    u32 n_head, u32 n_kv, u32 d_rel, u32 rel_extent, u32 win, u32 nsplit,
    u32 qs, u32 rs, u32 ss, u32 os, G u32 *count,
    ink_r18_tz_u64 tree_mask, u32 pos_off_packed,
    const G float *agate, G u8 *oq, u32 gs, u32 oqs) {
  if (T == 0u || T > 8u || win == 0u || hd != INK_R18_TZ_HD || d_rel != INK_R18_TZ_DREL ||
      n_kv == 0u || n_head != INK_R18_TZ_GQA * n_kv || kv_len == 0u || nsplit == 0u)
    return;

  const u32 kh = (u32)__builtin_amdgcn_readfirstlane((int)(wgid() / nsplit));
  const u32 s = (u32)__builtin_amdgcn_readfirstlane((int)(wgid() % nsplit));
  if (kh >= n_kv) return;

  const u32 h0 = kh * INK_R18_TZ_GQA;
  const u32 kvd = n_kv * INK_R18_TZ_HD;
  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(tid() >> 5u));
  const u32 l = lane(), hl = l >> 4u, rl = l & 15u;

  const u32 nq_tot = T * INK_R18_TZ_GQA;
  const u32 npg = (nq_tot > 16u) ? 2u : 1u;
  const u32 pend = pos0 + T;
  const u32 w0 = (pos0 + 1u > win) ? (pos0 + 1u - win) : 0u;
  const u32 np = pend - w0;
  const u32 ch = (np + nsplit - 1u) / nsplit;
  const u32 off0 = s * ch;
  const u32 p0 = (off0 < np) ? (w0 + off0) : pend;
  const u32 p1 = (off0 < np && off0 + ch < np) ? (w0 + off0 + ch) : pend;

  if (nsplit > 1u && p0 >= p1) {
    for (u32 qi = w; qi < nq_tot; qi += 8u) {
      const u32 t = qi / INK_R18_TZ_GQA;
      const u32 h = h0 + (qi - t * INK_R18_TZ_GQA);
      G float *pp = part + (unsigned long)((t * n_head + h) * nsplit + s) * INK_R18_TZ_PSTR;
      if (l == 0u) { pp[0] = -1e30f; pp[1] = 0.0f; }
      pp[2u + 4u * l + 0u] = 0.0f;
      pp[2u + 4u * l + 1u] = 0.0f;
      pp[2u + 4u * l + 2u] = 0.0f;
      pp[2u + 4u * l + 3u] = 0.0f;
    }
  } else {
    const u32 extent_lim = (win < rel_extent) ? win : rel_extent;
    const int is_pow2 = ((kv_len & (kv_len - 1u)) == 0u);
    const u32 kv_mask = kv_len - 1u;

    const u32 q_rows = npg * 16u;
    for (u32 idx = tid(); idx < q_rows * 16u; idx += NT) {
      const u32 qr = idx >> 4u;
      const u32 c8 = idx & 15u;
      h8 qh = (h8)(0.0f);
      if (qr < nq_tot) {
        const u32 tj = qr / INK_R18_TZ_GQA;
        const u32 gi = qr - tj * INK_R18_TZ_GQA;
        const G f32x4 *qp = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)tj * qs) +
                                              (unsigned long)(h0 + gi) * INK_R18_TZ_HD);
        qh = ink_r16_er_scale_f32x8_to_h8(qp[2u * c8 + 0u], qp[2u * c8 + 1u], INK_R18_TZ_QSC);
      }
      *(LDSP h8 *)(ink_r16_er_sw_lds.kv.q + ink_r16_er_sw_q_off(qr, c8)) = qh;
    }
    if (extent_lim > 0u) {
      if (tid() < q_rows * 2u) {
        const u32 qr = tid() >> 1u;
        const u32 h8i = tid() & 1u;
        h8 rh = (h8)(0.0f);
        if (qr < nq_tot) {
          const u32 tj = qr / INK_R18_TZ_GQA;
          const u32 gi = qr - tj * INK_R18_TZ_GQA;
          const G f32x4 *rp = (const G f32x4 *)((const G float *)((const G u8 *)R + (unsigned long)tj * rs) +
                                                (unsigned long)(h0 + gi) * INK_R18_TZ_DREL);
          rh = ink_r16_er_scale_f32x8_to_h8(rp[2u * h8i + 0u], rp[2u * h8i + 1u], INK_R18_TZ_LOG2E);
        }
        *(LDSP h8 *)(ink_r16_er_sw_lds.kv.r + qr * 16u + 8u * h8i) = rh;
      }
    }
    lbarrier();

    const G kvt *kc_h = kc + (unsigned long)kh * INK_R18_TZ_HD;
    const G kvt *vc_h = vc + (unsigned long)kh * INK_R18_TZ_HD;

    const v8f zero = (v8f)(0.0f);
    v8f acc0 = zero, acc1 = zero;
    float m0 = -__builtin_inff(), ls0 = 0.0f;
    float m1 = -__builtin_inff(), ls1 = 0.0f;

    const u32 p_off = ink_r16_er_sw_p_off(rl, hl);
    const u32 t_q0 = rl / INK_R18_TZ_GQA;
    const u32 t_q1 = (16u + rl) / INK_R18_TZ_GQA;
    const u32 dep_q0 = (t_q0 < T) ? ((pos_off_packed >> (t_q0 << 2u)) & 0xFu) : 0u;
    const u32 dep_q1 = (t_q1 < T) ? ((pos_off_packed >> (t_q1 << 2u)) & 0xFu) : 0u;
    const u32 pos_q0 = pos0 + dep_q0;
    const u32 pos_q1 = pos0 + dep_q1;
    const u32 w_q0 = (pos_q0 + 1u > win) ? (pos_q0 + 1u - win) : 0u;
    const u32 w_q1 = (pos_q1 + 1u > win) ? (pos_q1 + 1u - win) : 0u;
    const u32 rmask_q0 = (t_q0 < T) ? (u32)((tree_mask >> (t_q0 << 3u)) & 0xFFull) : 0u;
    const u32 rmask_q1 = (t_q1 < T) ? (u32)((tree_mask >> (t_q1 << 3u)) & 0xFFull) : 0u;

#pragma clang loop unroll(disable)
    for (u32 c0 = p0; c0 < p1; c0 += 128u) {
      const u32 kb = (u32)__builtin_amdgcn_readfirstlane((int)(c0 + 16u * w));
      const u32 chunk_end = (u32)__builtin_amdgcn_readfirstlane((int)((c0 + 128u < p1) ? (c0 + 128u) : p1));

      v8f sp0 = (v8f)(-__builtin_inff());
      v8f sp1 = (v8f)(-__builtin_inff());

      if (kb < chunk_end) {
        const u32 kp_row = kb + rl;
        const int row_ok = (kp_row < chunk_end);
        const u32 kp_cl = row_ok ? kp_row : (chunk_end - 1u);
        const u32 kv_row = ink_r16_er_sw_wrap(kp_cl, kv_len, kv_mask, is_pow2);
        const G f16 *k_base = kc_h + (unsigned long)kv_row * kvd + 8u * hl;

        sp0 = zero;
        sp1 = zero;
        h8 kk0 = row_ok ? *(const G h8 *)(k_base + 0u) : (h8)(0.0f);
        h8 kk1 = row_ok ? *(const G h8 *)(k_base + 16u) : (h8)(0.0f);
#pragma clang loop unroll(disable)
        for (u32 ks = 0u; ks < 8u; ks += 2u) {
          const u32 c_a = 2u * ks + hl;
          const u32 c_b = 2u * (ks + 1u) + hl;
          const h8 q0_a = *(const LDSP h8 *)(ink_r16_er_sw_lds.kv.q + ink_r16_er_sw_q_off(rl, c_a));
          sp0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kk0, q0_a, sp0);
          if (npg > 1u) {
            const h8 q1_a = *(const LDSP h8 *)(ink_r16_er_sw_lds.kv.q + ink_r16_er_sw_q_off(16u + rl, c_a));
            sp1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kk0, q1_a, sp1);
          }
          if (ks + 2u < 8u) kk0 = row_ok ? *(const G h8 *)(k_base + 16u * (ks + 2u)) : (h8)(0.0f);
          __builtin_amdgcn_sched_barrier(0);
          const h8 q0_b = *(const LDSP h8 *)(ink_r16_er_sw_lds.kv.q + ink_r16_er_sw_q_off(rl, c_b));
          sp0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kk1, q0_b, sp0);
          if (npg > 1u) {
            const h8 q1_b = *(const LDSP h8 *)(ink_r16_er_sw_lds.kv.q + ink_r16_er_sw_q_off(16u + rl, c_b));
            sp1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kk1, q1_b, sp1);
          }
          if (ks + 2u < 8u) kk1 = row_ok ? *(const G h8 *)(k_base + 16u * (ks + 3u)) : (h8)(0.0f);
          __builtin_amdgcn_sched_barrier(0);
        }

        if (extent_lim > 0u) {
          const int d_min_s = (int)pos0 - (int)(kb + 15u);
          const u32 d_base = d_min_s > 0 ? (u32)d_min_s : 0u;
          if (d_base < extent_lim) {
            LDSP float *sc_row = ((LDSP float *)ink_r16_er_sw_lds.kv.scratch.v_sc[w]) + rl * 8u;
            const u32 n_rb_pass = (d_base + 16u < extent_lim && (pos0 + T - 1u) >= kb + d_base + 16u) ? 2u : 1u;
#pragma clang loop unroll(disable)
            for (u32 rbp = 0u; rbp < n_rb_pass; rbp++) {
              const u32 boff = rbp << 4u;
              const u32 dd = d_base + boff + rl;
              h8 bb = (h8)(0.0f);
              if (dd < extent_lim) {
                const G f32x4 *rp = (const G f32x4 *)(rel_bias + (unsigned long)dd * 16ul + 8ul * hl);
                const f32x4 v0 = rp[0], v1 = rp[1];
                bb = (h8){(f16)v0.x, (f16)v0.y, (f16)v0.z, (f16)v0.w,
                          (f16)v1.x, (f16)v1.y, (f16)v1.z, (f16)v1.w};
              }
              const h8 ra0 = *(const LDSP h8 *)(ink_r16_er_sw_lds.kv.r + rl * 16u + 8u * hl);
              const v8f rb0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bb, ra0, zero);
              ink_r18_tz_apply_rb16_tree(rb0, boff, hl, kb, pos0, T, dep_q0, w_q0, rmask_q0,
                                         pos_off_packed, extent_lim, d_base, sc_row, &sp0);
              if (npg > 1u) {
                const h8 ra1 = *(const LDSP h8 *)(ink_r16_er_sw_lds.kv.r + (16u + rl) * 16u + 8u * hl);
                const v8f rb1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bb, ra1, zero);
                ink_r18_tz_apply_rb16_tree(rb1, boff, hl, kb, pos0, T, dep_q1, w_q1, rmask_q1,
                                           pos_off_packed, extent_lim, d_base, sc_row, &sp1);
              }
            }
          }
        }

#pragma clang loop unroll(disable)
        for (u32 v = 0u; v < 8u; v++) {
          const u32 kp = kb + 8u * hl + v;
          if (kp >= chunk_end) {
            sp0[v] = -__builtin_inff();
            if (npg > 1u) sp1[v] = -__builtin_inff();
          } else if (kp < pos0) {
            if (kp < w_q0) sp0[v] = -__builtin_inff();
            if (npg > 1u && kp < w_q1) sp1[v] = -__builtin_inff();
          } else {
            const u32 j = kp - pos0;
            if (j >= T || ((rmask_q0 >> j) & 1u) == 0u) sp0[v] = -__builtin_inff();
            if (npg > 1u && (j >= T || ((rmask_q1 >> j) & 1u) == 0u)) sp1[v] = -__builtin_inff();
          }
        }
      }

      u32x4 vr0 = (u32x4)(0u);
      {
        const u32 vp = c0 + rl;
        if (vp < chunk_end) {
          const u32 kv_v = ink_r16_er_sw_wrap(vp, kv_len, kv_mask, is_pow2);
          vr0 = *(const G u32x4 *)(vc_h + (unsigned long)kv_v * kvd + 16u * w + 8u * hl);
        }
      }
      lbarrier();

      float mx0 = sp0[0];
#pragma unroll
      for (u32 v = 1u; v < 8u; v++) mx0 = __builtin_fmaxf(mx0, sp0[v]);
      mx0 = __builtin_fmaxf(mx0, ink_r16_er_xrow(mx0));
      if (hl == 0u) ink_r16_er_sw_lds.kv.scratch.red.mx[0][16u * w + rl] = mx0;

      if (npg > 1u) {
        float mx1 = sp1[0];
#pragma unroll
        for (u32 v = 1u; v < 8u; v++) mx1 = __builtin_fmaxf(mx1, sp1[v]);
        mx1 = __builtin_fmaxf(mx1, ink_r16_er_xrow(mx1));
        if (hl == 0u) ink_r16_er_sw_lds.kv.scratch.red.mx[1][16u * w + rl] = mx1;
      }
      lbarrier();

      float mc0 = ink_r16_er_sw_lds.kv.scratch.red.mx[0][rl];
#pragma unroll
      for (u32 x = 1u; x < 8u; x++) mc0 = __builtin_fmaxf(mc0, ink_r16_er_sw_lds.kv.scratch.red.mx[0][16u * x + rl]);
      const float mn0 = __builtin_fmaxf(m0, mc0);
      if (mn0 != m0) {
        const float rs0 = (ls0 > 0.0f && mn0 > -1e30f) ? __builtin_amdgcn_exp2f(m0 - mn0) : 0.0f;
        acc0 *= rs0; ls0 *= rs0; m0 = mn0;
      }

      h8 ph0 = (h8)(0.0f);
      float lc0 = 0.0f;
      if (mn0 > -1e30f) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const float p = __builtin_amdgcn_exp2f(sp0[v] - mn0);
          lc0 += p;
          ph0[v] = (f16)p;
        }
      }
      lc0 += ink_r16_er_xrow(lc0);
      if (hl == 0u) ink_r16_er_sw_lds.kv.scratch.red.ls[0][16u * w + rl] = lc0;

      h8 ph1 = (h8)(0.0f);
      if (npg > 1u) {
        float mc1 = ink_r16_er_sw_lds.kv.scratch.red.mx[1][rl];
#pragma unroll
        for (u32 x = 1u; x < 8u; x++) mc1 = __builtin_fmaxf(mc1, ink_r16_er_sw_lds.kv.scratch.red.mx[1][16u * x + rl]);
        const float mn1 = __builtin_fmaxf(m1, mc1);
        if (mn1 != m1) {
          const float rs1 = (ls1 > 0.0f && mn1 > -1e30f) ? __builtin_amdgcn_exp2f(m1 - mn1) : 0.0f;
          acc1 *= rs1; ls1 *= rs1; m1 = mn1;
        }

        float lc1 = 0.0f;
        if (mn1 > -1e30f) {
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) {
            const float p = __builtin_amdgcn_exp2f(sp1[v] - mn1);
            lc1 += p;
            ph1[v] = (f16)p;
          }
        }
        lc1 += ink_r16_er_xrow(lc1);
        if (hl == 0u) ink_r16_er_sw_lds.kv.scratch.red.ls[1][16u * w + rl] = lc1;
      }

      *(LDSP h8 *)(ink_r16_er_sw_lds.kv.p_tile[w][0] + p_off) = ph0;
      if (npg > 1u) *(LDSP h8 *)(ink_r16_er_sw_lds.kv.p_tile[w][1] + p_off) = ph1;
      lbarrier();

      float sum_l0 = ink_r16_er_sw_lds.kv.scratch.red.ls[0][rl];
#pragma unroll
      for (u32 x = 1u; x < 8u; x++) sum_l0 += ink_r16_er_sw_lds.kv.scratch.red.ls[0][16u * x + rl];
      ls0 += sum_l0;
      if (npg > 1u) {
        float sum_l1 = ink_r16_er_sw_lds.kv.scratch.red.ls[1][rl];
#pragma unroll
        for (u32 x = 1u; x < 8u; x++) sum_l1 += ink_r16_er_sw_lds.kv.scratch.red.ls[1][16u * x + rl];
        ls1 += sum_l1;
      }
      lbarrier();

      LDSP u32 *v_sc_w = ink_r16_er_sw_lds.kv.scratch.v_sc[w];
#pragma clang loop unroll(disable)
      for (u32 kt = 0u; kt < 8u; kt++) {
        if (c0 + 16u * kt >= chunk_end) break;
        const int has_nxt = (kt + 1u < 8u) && (c0 + 16u * (kt + 1u) < chunk_end);
        u32x4 vr_nxt = (u32x4)(0u);
        if (has_nxt) {
          const u32 vp_n = c0 + 16u * (kt + 1u) + rl;
          if (vp_n < chunk_end) {
            const u32 kv_vn = ink_r16_er_sw_wrap(vp_n, kv_len, kv_mask, is_pow2);
            vr_nxt = *(const G u32x4 *)(vc_h + (unsigned long)kv_vn * kvd + 16u * w + 8u * hl);
          }
        }
        __builtin_amdgcn_sched_barrier(0);

        const h8 vt_a = ink_r16_er_sw_v_transpose(vr0, v_sc_w, hl, rl);
        const h8 pt0 = *(const LDSP h8 *)(ink_r16_er_sw_lds.kv.p_tile[kt][0] + p_off);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vt_a, pt0, acc0);
        if (npg > 1u) {
          const h8 pt1 = *(const LDSP h8 *)(ink_r16_er_sw_lds.kv.p_tile[kt][1] + p_off);
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vt_a, pt1, acc1);
        }
        vr0 = vr_nxt;
      }
    }

    lbarrier();
    if (w == 0u && hl == 0u) {
      ink_r16_er_sw_lds.ph4.m[rl] = (ls0 > 0.0f) ? (m0 * INK_R18_TZ_LN2) : -1e30f;
      ink_r16_er_sw_lds.ph4.l[rl] = ls0;
      if (npg > 1u) {
        ink_r16_er_sw_lds.ph4.m[16u + rl] = (ls1 > 0.0f) ? (m1 * INK_R18_TZ_LN2) : -1e30f;
        ink_r16_er_sw_lds.ph4.l[16u + rl] = ls1;
      }
    }
    lbarrier();

#pragma clang loop unroll(disable)
    for (u32 pg = 0u; pg < npg; pg++) {
      const v8f a_cur = (pg == 0u) ? acc0 : acc1;
#pragma unroll
      for (u32 qb = 0u; qb < 2u; qb++) {
        const u32 q_base = 16u * pg + 8u * qb;
        if (q_base >= nq_tot) break;
        if ((rl >> 3u) == qb) {
          const u32 q_loc = rl & 7u;
          LDSP float *dst_w = ink_r16_er_sw_lds.ph4.o_stg[q_loc] + 16u * w + 8u * hl;
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) dst_w[v] = a_cur[v];
        }
        lbarrier();

        const u32 qi = q_base + w;
        if (qi < nq_tot) {
          const u32 t = qi / INK_R18_TZ_GQA;
          const u32 h = h0 + (qi - t * INK_R18_TZ_GQA);
          const f32x4 ov = ((const LDSP f32x4 *)ink_r16_er_sw_lds.ph4.o_stg[w])[l];
          if (nsplit == 1u) {
            const G float *st = (const G float *)((const G u8 *)sink + (unsigned long)t * ss);
            const float sv = st[h];
            const float mq = ink_r16_er_sw_lds.ph4.m[qi];
            const float lq = ink_r16_er_sw_lds.ph4.l[qi];
            const float M = (lq > 0.0f) ? __builtin_fmaxf(sv, mq) : sv;
            const float wx = (lq > 0.0f) ? __builtin_expf(mq - M) : 0.0f;
            const float L = __builtin_expf(sv - M) + lq * wx;
            const f32x4 ow = ov * wx;
            const f32x4 norm = (f32x4){ow.x / L, ow.y / L, ow.z / L, ow.w / L};
            const G float *gt_h = agate ? ((const G float *)((const G u8 *)agate + (unsigned long)t * gs) +
                                           (unsigned long)h * INK_R18_TZ_HD)
                                        : (const G float *)0;
            G float *ot_h = out ? ((G float *)((G u8 *)out + (unsigned long)t * os) +
                                   (unsigned long)h * INK_R18_TZ_HD)
                                : (G float *)0;
            G u8 *oqt = oq ? (oq + (unsigned long)t * oqs) : (G u8 *)0;
            ink_r16_er_gate_q8_head_vec4(norm, gt_h, ot_h, oqt, h, n_head, l);
          } else {
            G float *pp = part + (unsigned long)((t * n_head + h) * nsplit + s) * INK_R18_TZ_PSTR;
            if (l == 0u) {
              pp[0] = ink_r16_er_sw_lds.ph4.m[qi];
              pp[1] = ink_r16_er_sw_lds.ph4.l[qi];
            }
            G float *po = pp + 2u + 4u * l;
            po[0] = ov.x; po[1] = ov.y; po[2] = ov.z; po[3] = ov.w;
          }
        }
        lbarrier();
      }
    }
    if (nsplit == 1u) return;
  }

  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (tid() == 0u) {
    ink_r16_er_sw_lds.ph4.is_last =
        (__scoped_atomic_fetch_add(&count[kh], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == nsplit - 1u) ? 1u : 0u;
  }
  barrier();
  if (!ink_r16_er_sw_lds.ph4.is_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  for (u32 qi = w; qi < nq_tot; qi += 8u) {
    const u32 t = qi / INK_R18_TZ_GQA;
    const u32 h = h0 + (qi - t * INK_R18_TZ_GQA);
    const G float *st = (const G float *)((const G u8 *)sink + (unsigned long)t * ss);
    const G float *gt_h = agate ? ((const G float *)((const G u8 *)agate + (unsigned long)t * gs) +
                                   (unsigned long)h * INK_R18_TZ_HD)
                                : (const G float *)0;
    G float *ot_h = out ? ((G float *)((G u8 *)out + (unsigned long)t * os) +
                           (unsigned long)h * INK_R18_TZ_HD)
                        : (G float *)0;
    G u8 *oqt = oq ? (oq + (unsigned long)t * oqs) : (G u8 *)0;
    const G float *ph = part + (unsigned long)((t * n_head + h) * nsplit) * INK_R18_TZ_PSTR;
    ink_r16_er_sw_merge_head_exact(ph, st[h], nsplit, l, ink_r16_er_sw_lds.ph4.wt[w],
                                   gt_h, ot_h, oqt, h, n_head);
  }
  barrier();
  if (tid() == 0u) count[kh] = 0u;
}

/* ============================================================================
 * 2. ie_inkling_wo_sconv_post_tree_r18
 *    21 args: exact 20 args of wo_sconv_post_t8_r11 + tpar_pack (T <= 8)
 * ========================================================================== */

KERNEL ie_inkling_wo_sconv_post_tree_r18(
    const G u32 *qw, const G f16 *qs, const G u8 *xq,
    const G float *v_conv, G float *ring,
    const G float *block_res, G float *out, G float *blk_dst, G float *hist_out,
    u32 dim, u32 nb, float escale, u32 pos0, u32 T,
    u32 xs, u32 res_s, u32 out_s, u32 blk_s, u32 hist_row_stride, u32 flags, u32 tpar_pack) {
#pragma clang fp contract(off)
  static LDS float ink_r18_tz_wo_v[8u][2u][8u]; /* 512 B: 8 waves x 2 rows x 8 tree nodes */
  if (T == 0u || T > 8u || dim == 0u || nb == 0u || !qw || !qs || !xq) return;

  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(tid() >> 5u));
  const u32 l = lane();
  const u32 ng = (u32)__builtin_amdgcn_readfirstlane((int)ngroups_x());
  const u32 g_u = (u32)__builtin_amdgcn_readfirstlane((int)wgid());
  const u32 n_pairs = (dim + 1u) >> 1u;
  const u32 row_wbytes = nb << 5u;
  const u32 row_sbytes = nb << 1u;
  const u32 da_off0 = nb << 5u;
  const u32 x_tot = (T > 1u) ? (T * xs) : (nb * 40u);
  const __amdgpu_buffer_rsrc_t xr = ink_r11_lm_rsrc(xq, x_tot);
  (void)flags;

#pragma clang loop unroll(disable)
  for (u32 rp_raw = (g_u << 3u) + w; rp_raw < n_pairs; rp_raw += (ng << 3u)) {
    const u32 rp = (u32)__builtin_amdgcn_readfirstlane((int)rp_raw);
    const u32 r0 = rp << 1u;
    const u32 r1 = (r0 + 1u < dim) ? (r0 + 1u) : r0;
    const u32 r_rem = (r0 + 1u < dim) ? 2u : 1u;
    const u32 w1_off = (r0 + 1u < dim) ? row_wbytes : 0u;
    const u32 s1_off = (r0 + 1u < dim) ? row_sbytes : 0u;

    const __amdgpu_buffer_rsrc_t wr = ink_r11_lm_rsrc(
        (const G u8 *)qw + (unsigned long)r0 * (unsigned long)row_wbytes,
        r_rem * row_wbytes);
    const __amdgpu_buffer_rsrc_t sr = ink_r11_lm_rsrc(
        (const G u8 *)qs + (unsigned long)r0 * (unsigned long)row_sbytes,
        r_rem * row_sbytes);

    {
      v8f acc0 = (v8f)(0.0f);
      v8f acc1 = (v8f)(0.0f);
#pragma clang loop unroll(disable)
      for (u32 b = l; b < nb; b += 32u) {
        const u32 bo = b << 5u;
        const u32x4 w0a = ink_r11_lm_rt_ld4(wr, bo);
        const u32x4 w0b = ink_r11_lm_rt_ld4(wr, bo + 16u);
        const float sw0 = ink_r11_lm_rt_f16f(sr, b << 1u);
        const u32x4 w1a = ink_r11_lm_rt_ld4(wr, w1_off + bo);
        const u32x4 w1b = ink_r11_lm_rt_ld4(wr, w1_off + bo + 16u);
        const float sw1 = ink_r11_lm_rt_f16f(sr, s1_off + (b << 1u));
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (u32 j = 0u; j < INK_R18_TZ_CT; j++) {
          if (j < T) {
            const u32 joff = j * xs;
            const u32x4 x0 = ink_r11_lm_rt_ld4(xr, joff + bo);
            const u32x4 x1 = ink_r11_lm_rt_ld4(xr, joff + bo + 16u);
            const float da = ink_r11_lm_rt_f32(xr, joff + da_off0 + (b << 2u));
            acc0[j] = acc0[j] + (sw0 * da) * (float)ink_r11_lm_dot8(w0a, w0b, x0, x1);
            acc1[j] = acc1[j] + (sw1 * da) * (float)ink_r11_lm_dot8(w1a, w1b, x0, x1);
            __builtin_amdgcn_sched_barrier(0);
          }
        }
      }
#pragma unroll
      for (u32 j = 0u; j < INK_R18_TZ_CT; j++) {
        if (j < T) {
          const float s0 = wave_tree_f(acc0[j]);
          const float s1 = wave_tree_f(acc1[j]);
          if (l == 0u) {
            ink_r18_tz_wo_v[w][0u][j] = s0;
            ink_r18_tz_wo_v[w][1u][j] = s1;
          }
        }
      }
    }
    __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");

    if (l < r_rem) {
      const u32 rr = (l == 0u) ? r0 : r1;
      const f32x4 vw = ((const G f32x4 *)v_conv)[rr];
      const float w0s = vw.w, w1s = vw.z, w2s = vw.y, w3s = vw.x;
      float rr1 = 0.0f, rr2 = 0.0f, rr3 = 0.0f;
      if (pos0 > 0u) {
        const f32x4 rg = ((const G f32x4 *)ring)[rr];
        rr1 = ink_r11_lm_pick4(rg, (pos0 - 1u) & 3u);
        if (pos0 >= 2u) rr2 = ink_r11_lm_pick4(rg, (pos0 - 2u) & 3u);
        if (pos0 >= 3u) rr3 = ink_r11_lm_pick4(rg, (pos0 - 3u) & 3u);
      }
      const LDSP float *tv = ink_r18_tz_wo_v[w][l];
#pragma clang loop unroll(disable)
      for (u32 j = 0u; j < T; j++) {
        const float x0 = tv[j];
        float x1, x2, x3;
        if (j == 0u) {
          x1 = rr1; x2 = rr2; x3 = rr3;
        } else {
          const u32 p1 = (tpar_pack >> (j << 2u)) & 0xFu;
          x1 = tv[p1];
          if (p1 == 0u) {
            x2 = rr1; x3 = rr2;
          } else {
            const u32 p2 = (tpar_pack >> (p1 << 2u)) & 0xFu;
            x2 = tv[p2];
            if (p2 == 0u) {
              x3 = rr1;
            } else {
              const u32 p3 = (tpar_pack >> (p2 << 2u)) & 0xFu;
              x3 = tv[p3];
            }
          }
        }
        const float cv = ((x0 * w0s + x1 * w1s) + x2 * w2s) + x3 * w3s;
        const float sc = (x0 + cv) * escale;
        const float rv = ((const G float *)((const G u8 *)block_res + (unsigned long)j * (unsigned long)res_s))[rr];
        G float *op = (G float *)((G u8 *)out + (unsigned long)j * (unsigned long)out_s);
        if (blk_dst) {
          G float *bp = (G float *)((G u8 *)blk_dst + (unsigned long)j * (unsigned long)blk_s);
          bp[rr] = rv;
          op[rr] = sc;
        } else {
          op[rr] = rv + sc;
        }
        if (hist_out) {
          hist_out[(unsigned long)j * (unsigned long)hist_row_stride + (unsigned long)rr] = x0;
        } else if (j + 4u >= T) {
          ring[(unsigned long)rr * 4ul + ((pos0 + j) & 3u)] = x0;
        }
      }
    }
  }
}

/* ============================================================================
 * 3. ie_inkling_qkv_sconv_kv_tree_r18
 *    51 args: exact 49 args of qkv_sconv_kv_r11 + (tpar_pack, tdep_pack)
 * ========================================================================== */

KERNEL ie_inkling_qkv_sconv_kv_tree_r18(
    const G u32 *qw_q, const G f16 *qs_q, const G u8 *xq_q, G float *y_q_raw, G float *y_q_clip,
    const G u32 *qw_k, const G f16 *qs_k, const G u8 *xq_k, G float *y_k,
    const G u32 *qw_v, const G f16 *qs_v, const G u8 *xq_v, G float *y_v,
    const G u32 *qw_kd, const G f16 *qs_kd,
    const G u32 *qw_vd, const G f16 *qs_vd,
    const G float *v_qclip,
    const G float *vk, G float *ring_k, G float *hist_k,
    const G float *vv, G float *ring_v, G float *hist_v,
    G kvt *kc0, G kvt *vc0, G u32 *head_cnt,
    u32 n_head, u32 n_kv, u32 hd, u32 nb, u32 kv_len,
    float q_clamp, u32 norope, float q_escale, u32 win,
    float sc_escale, float k_clamp, float v_eps,
    u32 pos0, u32 T,
    u32 xs_q, u32 xs_k, u32 xs_v,
    u32 ys_qr, u32 ys_qc, u32 ys_k, u32 ys_v, u32 hrs,
    u32 tpar_pack, u32 tdep_pack) {
  static LDS u32   ink_r18_tz_qk_last;
  static LDS float ink_r18_tz_qk_dyn[8u][4u] __attribute__((aligned(16)));

  if (T == 0u || T > 8u || hd != 128u || n_head == 0u || n_kv == 0u || nb == 0u || kv_len == 0u)
    return;

  const u32 qd = n_head * 128u;
  const u32 kvd = n_kv * 128u;
  const u32 wg_q = qd >> 4u;
  const u32 wg_k = kvd >> 4u;
  const u32 wg_v = kvd >> 4u;
  const u32 g = wgid();
  if (g >= wg_q + wg_k + wg_v) return;

  u32 kind = 0u;
  u32 g_sel = g, rows_sel = qd, xs_sel = xs_q, ys_sel = ys_qr;
  const G u32 *qw_sel = qw_q;
  const G f16 *qs_sel = qs_q;
  const G u8  *xq_sel = xq_q;
  G float     *y_sel  = y_q_raw;

  if (g >= wg_q + wg_k) {
    kind = 2u; g_sel = g - (wg_q + wg_k); rows_sel = kvd;
    qw_sel = qw_v; qs_sel = qs_v; xq_sel = xq_v; y_sel = y_v; xs_sel = xs_v; ys_sel = ys_v;
  } else if (g >= wg_q) {
    kind = 1u; g_sel = g - wg_q; rows_sel = kvd;
    qw_sel = qw_k; qs_sel = qs_k; xq_sel = xq_k; y_sel = y_k; xs_sel = xs_k; ys_sel = ys_k;
  }

  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(tid() >> 5u));
  const u32 l = lane();
  const u32 r0 = (g_sel << 4u) + (w << 1u);
  const u32 r1 = (r0 + 1u < rows_sel) ? (r0 + 1u) : r0;

  {
    v8f v0, v1;
    ink_r11_lm_q8_2rows_t8(qw_sel, qs_sel, xq_sel, r0, r1, nb, T, xs_sel, l, &v0, &v1);
    if (l == 0u) {
#pragma unroll
      for (u32 j = 0u; j < INK_R18_TZ_CT; j++) {
        if (j < T) {
          G float *yt = (G float *)((G u8 *)y_sel + (unsigned long)j * (unsigned long)ys_sel);
          yt[r0] = v0[j];
          if (r0 + 1u < rows_sel) yt[r0 + 1u] = v1[j];
        }
      }
    }
  }

  const u32 h = g_sel >> 3u;
  const u32 c_idx = (kind == 0u) ? h : ((kind == 1u) ? (n_head + h) : (n_head + n_kv + h));
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (tid() == 0u) {
    ink_r18_tz_qk_last =
        (__scoped_atomic_fetch_add(head_cnt + c_idx, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 7u) ? 1u : 0u;
  }
  barrier();
  if (!ink_r18_tz_qk_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (tid() == 0u) head_cnt[c_idx] = 0u;

  if (kind == 0u) {
    const G f32x4 *vp = v_qclip ? ((const G f32x4 *)v_qclip + (unsigned long)h * 32ul) : (const G f32x4 *)0;
    const f32x4 vqv = vp ? vp[l] : (f32x4){1.0f, 1.0f, 1.0f, 1.0f};
    if (w < T) {
      const G f32x4 *ah = (const G f32x4 *)((const G u8 *)y_q_raw + (unsigned long)w * (unsigned long)ys_qr)
                          + (unsigned long)h * 32ul;
      G f32x4 *bh = (G f32x4 *)((G u8 *)y_q_clip + (unsigned long)w * (unsigned long)ys_qc)
                    + (unsigned long)h * 32ul;
      f32x4 xv = ah[l];
      if (q_clamp > 0.0f && vp) xv *= vqv;
      float ss = (xv.x * xv.x + xv.y * xv.y) + (xv.z * xv.z + xv.w * xv.w);
      ss = wave_sum_all(ss);
      const u32 dep_w = (tdep_pack >> (w << 2u)) & 0xFu;
      const float f = ink_r11_lm_vclip_scale(ss, 1.0f / 128.0f, q_clamp, norope, q_escale, win, pos0, dep_w);
      f32x4 outv = xv * f;
      if (q_clamp == 0.0f && vp) outv *= vqv;
      bh[l] = outv;
    }
    return;
  }

  const int is_k = (kind == 1u);
  const G u32 *qw_d = is_k ? qw_kd : qw_vd;
  const G f16 *qs_d = is_k ? qs_kd : qs_vd;
  const int has_dyn = (qw_d != (const G u32 *)0 && qs_d != (const G f16 *)0);
  if (has_dyn) {
    if (w < 4u) {
      v8f dv;
      ink_r11_lm_q8_1row_t8(qw_d, qs_d, is_k ? xq_k : xq_v, (h << 2u) + w, nb, T, is_k ? xs_k : xs_v, l, &dv);
      if (l == 0u) {
#pragma unroll
        for (u32 j = 0u; j < INK_R18_TZ_CT; j++) {
          if (j < T) ink_r18_tz_qk_dyn[j][w] = dv[j];
        }
      }
    }
    lbarrier();
  }

  if (w == 0u) {
    const u32 i4 = (h << 5u) + l;
    const u32 i0 = i4 << 2u;
    const G float *vc_w = is_k ? vk : vv;
    G float *ring = is_k ? ring_k : ring_v;
    G float *hist = is_k ? hist_k : hist_v;
    G kvt *kv_dst = is_k ? kc0 : vc0;
    const G float *src_a = is_k ? y_k : y_v;
    const u32 as = is_k ? ys_k : ys_v;

    f32x4 sw0, sw1, sw2, sw3;
    ink_r11_lm_load_sw(vc_w, i0, &sw0, &sw1, &sw2, &sw3);
    f32x4 rr1, rr2, rr3;
    ink_r11_lm_seed_ring(ring, i0, pos0, &rr1, &rr2, &rr3);

    f32x4 x1 = rr1, x2 = rr2, x3 = rr3, prev_x0 = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
    u32 p = pos0 % kv_len;
    const u32 kvd4 = kvd >> 2u;
#pragma clang loop unroll(disable)
    for (u32 t = 0u; t < T; t++) {
      ink_r12_tv_resolve_taps_g((const G u8 *)src_a, as, i4, t, tpar_pack, rr1, rr2, rr3, prev_x0, &x1, &x2, &x3);
      const f32x4 x0 = ((const G f32x4 *)((const G u8 *)src_a + (unsigned long)t * (unsigned long)as))[i4];
      if (hist) ((G f32x4 *)(hist + (unsigned long)t * (unsigned long)hrs))[i4] = x0;

      f32x4 w0 = sw0, w1 = sw1, w2 = sw2, w3 = sw3;
      if (has_dyn) {
        w0 += ink_r18_tz_qk_dyn[t][0u];
        w1 += ink_r18_tz_qk_dyn[t][1u];
        w2 += ink_r18_tz_qk_dyn[t][2u];
        w3 += ink_r18_tz_qk_dyn[t][3u];
      }
      const f32x4 sx = ink_r11_lm_sconv4(x0, x1, x2, x3, w0, w1, w2, w3, sc_escale);
      float ss = (sx.x * sx.x + sx.y * sx.y) + (sx.z * sx.z + sx.w * sx.w);
      ss = wave_sum_all(ss);
      float f;
      if (is_k) {
        f = k_clamp / (__builtin_sqrtf(ss) + 1e-6f);
        if (f > 1.0f) f = 1.0f;
      } else {
        f = 1.0f / __builtin_sqrtf(ss * (1.0f / 128.0f) + v_eps);
      }
      const f32x4 xc = sx * f;
      ((G kv4 *)kv_dst)[(unsigned long)p * (unsigned long)kvd4 + (unsigned long)i4] = ink_r11_lm_f32x4_to_kv4(xc);

      prev_x0 = x0;
      p++;
      if (p == kv_len) p = 0u;
    }
    if (!hist) ink_r11_lm_ring_commit(ring, i0, pos0, T, prev_x0, x1, x2, x3);
  }
}

#undef INK_R18_TZ_HD
#undef INK_R18_TZ_DREL
#undef INK_R18_TZ_GQA
#undef INK_R18_TZ_PSTR
#undef INK_R18_TZ_LOG2E
#undef INK_R18_TZ_LN2
#undef INK_R18_TZ_QSC
#undef INK_R18_TZ_CT

#endif /* IE_MEGA */
