/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 * Copyright (c) 2026 Edward Ashdown
 */

/* ============================================================================
 * Inkling-2 Round 18: Fused Wave-Interleaved IQ4_NL Gate+Up + SITU + Q8
 *   1. ie_inkling_gexp_iq4nl_wave_situ_compact_r18 (T=2..16 verify)
 *   2. ie_inkling_gexp_iq4nl_wave_situ_t1_r18      (T=1 decode)
 *
 * Eliminates 48 K_INK_SITU launches + 48 exp_gu DRAM round-trips + halves WGs
 * (36 vs 72 per pack) for Full IQ4_NL (4.71 bpw) and CoreIQ4 (4.26 bpw).
 * Uses cached global loads (3x looped core L2/MALL reuse), LDS-staged X for
 * nj>=2, 1-step weight prefetch, and parallel wave quant_wave() epilogue.
 * ========================================================================== */

#define INK_R18_IQ4_MAXNB 80u /* nb=72 for Inkling-2 dim=2304 */

typedef struct {
  u32   xq[4u][INK_R18_IQ4_MAXNB * 8u] __attribute__((aligned(16))); /* 10,240 B */
  float xd[4u][INK_R18_IQ4_MAXNB]      __attribute__((aligned(16))); /*  1,280 B */
  float out[4u][32u]                   __attribute__((aligned(16))); /*    512 B */
} ink_r18_iq4_situ_lds_t;

static LDS ink_r18_iq4_situ_lds_t ink_r18_iq4_lds __attribute__((aligned(16)));
_Static_assert(sizeof(ink_r18_iq4_situ_lds_t) == 12032u, "ink_r18_iq4_situ_lds_t <= 16 KiB");

static inline __attribute__((always_inline)) u32x4 ink_r18_ld4(const G void *p) {
  return *(const G u32x4 *)p;
}

#define INK_R18_ACC_FMA(a0, a1, a2, a3, j, v, d) \
  do { \
    if ((j) == 0u)      (a0) = __builtin_fmaf((v), (d), (a0)); \
    else if ((j) == 1u) (a1) = __builtin_fmaf((v), (d), (a1)); \
    else if ((j) == 2u) (a2) = __builtin_fmaf((v), (d), (a2)); \
    else                (a3) = __builtin_fmaf((v), (d), (a3)); \
  } while (0)

/* ============================================================================
 * 1. ie_inkling_gexp_iq4nl_wave_situ_compact_r18 (T=2..16 verify)
 *    Grid: (eff / 32, max_packs, 1), NT=256, 12,032 B LDS, 0 spills.
 * ========================================================================== */
KERNEL ie_inkling_gexp_iq4nl_wave_situ_compact_r18(
    const G u32 *qw0, const G u16 *qs0, const G u8 *X,
    G float *b_out, G u8 *q_out,
    u32 eff, u32 nb,
    const G u32 *list, const G u32 *packs, const G u32 *n_packs,
    u32 qwn, u32 qsn, u32 xs, u32 bstr, u32 qstr, u32 xdiv,
    float beta, float lbeta) {
#pragma clang fp contract(off)
  if (eff == 0u || (eff & 31u) != 0u || nb < 8u || (nb & 7u) != 0u ||
      !qw0 || !qs0 || !X || (!b_out && !q_out) || !list || !packs || !n_packs)
    return;

  const u32 by = tokid();
  const u32 npk = (u32)__builtin_amdgcn_readfirstlane((int)(*n_packs));
  const u32 blk = wgid();
  const u32 nb_out = eff >> 5u;
  if (by >= npk || blk >= nb_out) return;

  const u32 desc = (u32)__builtin_amdgcn_readfirstlane((int)packs[by]);
  const u32 e = desc & 0xFFu;
  const u32 lo = (desc >> 8u) & 0xFFFu;
  const u32 nj = (desc >> 20u) & 0xFu;
  if (nj == 0u) return;

  const u32 t0 = tid();
  const u32 wv = (u32)__builtin_amdgcn_readfirstlane((int)(t0 >> 5u));
  const u32 l = lane(), sub = l >> 3u, sl = l & 7u;
  const u32 r_in_blk = (wv << 2u) + sub;
  const u32 nstep = nb >> 3u;
  const u32 da_off = nb * 32u;

  const u32 rg_g = (blk << 3u) + wv;
  const u32 rg_u = (eff >> 2u) + rg_g;
  const unsigned long exp_qw = (unsigned long)e * (unsigned long)qwn;
  const unsigned long exp_qs = (unsigned long)e * (unsigned long)qsn;
  const unsigned long grp_g = (unsigned long)rg_g * (unsigned long)nb * 4ul;
  const unsigned long grp_u = (unsigned long)rg_u * (unsigned long)nb * 4ul;

  const G u32 *eqw_g = qw0 + exp_qw + grp_g * 4ul;
  const G f16 *eqs_g = (const G f16 *)(qs0 + exp_qs) + grp_g;
  const G u32 *eqw_u = qw0 + exp_qw + grp_u * 4ul;
  const G f16 *eqs_u = (const G f16 *)(qs0 + exp_qs) + grp_u;

  /* ---- Path 1: nj == 1 (8 waves, 1-SB prefetch, 0 X-LDS) ---- */
  if (nj == 1u) {
    const u32 p0 = (u32)__builtin_amdgcn_readfirstlane((int)list[lo]);
    const G u8 *xp0 = X + (unsigned long)ink_r13_rp_div_x(p0, xdiv) * (unsigned long)xs;
    const G float *dap0 = (const G float *)(xp0 + da_off);

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    u32x4 wg_c = ink_r18_ld4(eqw_g + (unsigned long)l * 4ul);
    float sg_c = (float)eqs_g[l];
    u32x4 x0_c = ink_r18_ld4(xp0 + (unsigned long)sl * 32ul);
    u32x4 x1_c = ink_r18_ld4(xp0 + (unsigned long)sl * 32ul + 16ul);
    float dv_c = dap0[sl];

#pragma clang loop unroll(disable)
    for (u32 st4 = 0u; st4 < nstep; st4 += 4u) {
#pragma unroll
      for (u32 ja = 0u; ja < 4u; ja++) {
        const u32 st = st4 + ja;
        if (st < nstep) {
          const u32 st_u = (u32)__builtin_amdgcn_readfirstlane((int)st);
          const u32 st_n = (st_u + 1u < nstep) ? (st_u + 1u) : st_u;
          const unsigned long dblk_c = (unsigned long)(st_u << 5u) + (unsigned long)l;
          const unsigned long dblk_n = (unsigned long)(st_n << 5u) + (unsigned long)l;
          const u32 bn = (st_n << 3u) + sl;

          const u32x4 wu_c = ink_r18_ld4(eqw_u + dblk_c * 4ul);
          const float su_c = (float)eqs_u[dblk_c];
          __builtin_amdgcn_sched_barrier(0);

          const float vg = sg_c * (float)ink_r13_rp_iq4_dot4(wg_c, x0_c, x1_c);
          INK_R18_ACC_FMA(ag0, ag1, ag2, ag3, ja, vg, dv_c);
          __builtin_amdgcn_sched_barrier(0);

          const u32x4 wg_n = ink_r18_ld4(eqw_g + dblk_n * 4ul);
          const float sg_n = (float)eqs_g[dblk_n];
          const u32x4 x0_n = ink_r18_ld4(xp0 + (unsigned long)bn * 32ul);
          const u32x4 x1_n = ink_r18_ld4(xp0 + (unsigned long)bn * 32ul + 16ul);
          const float dv_n = dap0[bn];
          __builtin_amdgcn_sched_barrier(0);

          const float vu = su_c * (float)ink_r13_rp_iq4_dot4(wu_c, x0_c, x1_c);
          INK_R18_ACC_FMA(au0, au1, au2, au3, ja, vu, dv_c);
          __builtin_amdgcn_sched_barrier(0);

          wg_c = wg_n; sg_c = sg_n;
          x0_c = x0_n; x1_c = x1_n; dv_c = dv_n;
        }
      }
    }

    const float gv = ink_r13_rp_oct_tree_f((ag0 + ag2) + (ag1 + ag3));
    const float uv = ink_r13_rp_oct_tree_f((au0 + au2) + (au1 + au3));
    if (sl == 0u) {
      const float gs = beta > 0.0f ? beta * ie_tanhf_s(gv / beta) : gv;
      const float us = lbeta > 0.0f ? lbeta * ie_tanhf_s(uv / lbeta) : uv;
      ink_r18_iq4_lds.out[0u][r_in_blk] = gs * sigmoidf(gv) * us;
    }
    lbarrier();
    if (wv == 0u) {
      const float v = ink_r18_iq4_lds.out[0u][l];
      if (b_out) ((G float *)((G u8 *)b_out + (unsigned long)p0 * (unsigned long)bstr))[(blk << 5u) + l] = v;
      if (q_out) quant_wave(v, blk, q_out + (unsigned long)p0 * (unsigned long)qstr, nb_out);
    }
    return;
  }

  /* ---- Path 2: nj in 2..4 (LDS-staged X read ONCE for Gate & Up) ---- */
  const u32 p0 = (u32)__builtin_amdgcn_readfirstlane((int)list[lo]);
  const u32 p1 = (u32)__builtin_amdgcn_readfirstlane((int)list[lo + 1u]);
  const u32 p2 = nj > 2u ? (u32)__builtin_amdgcn_readfirstlane((int)list[lo + 2u]) : p0;
  const u32 p3 = nj > 3u ? (u32)__builtin_amdgcn_readfirstlane((int)list[lo + 3u]) : p0;
  const G u8 *xp0 = X + (unsigned long)ink_r13_rp_div_x(p0, xdiv) * (unsigned long)xs;
  const G u8 *xp1 = X + (unsigned long)ink_r13_rp_div_x(p1, xdiv) * (unsigned long)xs;
  const G u8 *xp2 = X + (unsigned long)ink_r13_rp_div_x(p2, xdiv) * (unsigned long)xs;
  const G u8 *xp3 = X + (unsigned long)ink_r13_rp_div_x(p3, xdiv) * (unsigned long)xs;

  const u32 n_v4 = nb << 1u;
  for (u32 idx = t0; idx < n_v4; idx += NT) {
    ((LDSP u32x4 *)ink_r18_iq4_lds.xq[0u])[idx] = ink_r18_ld4(xp0 + ((unsigned long)idx << 4u));
    ((LDSP u32x4 *)ink_r18_iq4_lds.xq[1u])[idx] = ink_r18_ld4(xp1 + ((unsigned long)idx << 4u));
    if (nj > 2u) ((LDSP u32x4 *)ink_r18_iq4_lds.xq[2u])[idx] = ink_r18_ld4(xp2 + ((unsigned long)idx << 4u));
    if (nj > 3u) ((LDSP u32x4 *)ink_r18_iq4_lds.xq[3u])[idx] = ink_r18_ld4(xp3 + ((unsigned long)idx << 4u));
  }
  for (u32 idx = t0; idx < nb; idx += NT) {
    ink_r18_iq4_lds.xd[0u][idx] = ((const G float *)(xp0 + da_off))[idx];
    ink_r18_iq4_lds.xd[1u][idx] = ((const G float *)(xp1 + da_off))[idx];
    if (nj > 2u) ink_r18_iq4_lds.xd[2u][idx] = ((const G float *)(xp2 + da_off))[idx];
    if (nj > 3u) ink_r18_iq4_lds.xd[3u][idx] = ((const G float *)(xp3 + da_off))[idx];
  }
  lbarrier();

  /* Gate pass then Up pass (keeps VGPR <= 64, 0 spills, 4 WGs/CU!) */
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

  {
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
    float a2_0 = 0.0f, a2_1 = 0.0f, a3_0 = 0.0f, a3_1 = 0.0f;
    u32x4 w_c = ink_r18_ld4(eqw_g + (unsigned long)l * 4ul);
    float s_c = (float)eqs_g[l];
#pragma clang loop unroll(disable)
    for (u32 st = 0u; st < nstep; st++) {
      const u32 st_u = (u32)__builtin_amdgcn_readfirstlane((int)st);
      const u32 b = (st_u << 3u) + sl;
      const u32 st_n = (st_u + 1u < nstep) ? (st_u + 1u) : st_u;
      const unsigned long dblk_n = (unsigned long)(st_n << 5u) + (unsigned long)l;

      const u32x4 x0_0 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[0u] + (b << 3u));
      const u32x4 x1_0 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[0u] + (b << 3u) + 4u);
      const float d0   = ink_r18_iq4_lds.xd[0u][b];
      const u32x4 x0_1 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[1u] + (b << 3u));
      const u32x4 x1_1 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[1u] + (b << 3u) + 4u);
      const float d1   = ink_r18_iq4_lds.xd[1u][b];

      const u32x4 w_n = ink_r18_ld4(eqw_g + dblk_n * 4ul);
      const float s_n = (float)eqs_g[dblk_n];
      const u32 wx = w_c.x, wy = w_c.y, wz = w_c.z, ww = w_c.w;
      const u32 wl0 = ie_iq4_map(wx & 0x0F0F0F0Fu), wh0 = ie_iq4_map((wx >> 4u) & 0x0F0F0F0Fu);
      const u32 wl1 = ie_iq4_map(wy & 0x0F0F0F0Fu), wh1 = ie_iq4_map((wy >> 4u) & 0x0F0F0F0Fu);
      const u32 wl2 = ie_iq4_map(wz & 0x0F0F0F0Fu), wh2 = ie_iq4_map((wz >> 4u) & 0x0F0F0F0Fu);
      const u32 wl3 = ie_iq4_map(ww & 0x0F0F0F0Fu), wh3 = ie_iq4_map((ww >> 4u) & 0x0F0F0F0Fu);
      __builtin_amdgcn_sched_barrier(0);

      const float v0 = s_c * (float)ink_r13_rp_iq4_dot_pre(wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3, x0_0, x1_0);
      const float v1 = s_c * (float)ink_r13_rp_iq4_dot_pre(wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3, x0_1, x1_1);
      if (st_u & 1u) { a0_1 = __builtin_fmaf(v0, d0, a0_1); a1_1 = __builtin_fmaf(v1, d1, a1_1); }
      else           { a0_0 = __builtin_fmaf(v0, d0, a0_0); a1_0 = __builtin_fmaf(v1, d1, a1_0); }

      if (nj > 2u) {
        const u32x4 x0_2 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[2u] + (b << 3u));
        const u32x4 x1_2 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[2u] + (b << 3u) + 4u);
        const float d2   = ink_r18_iq4_lds.xd[2u][b];
        const float v2 = s_c * (float)ink_r13_rp_iq4_dot_pre(wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3, x0_2, x1_2);
        if (st_u & 1u) a2_1 = __builtin_fmaf(v2, d2, a2_1); else a2_0 = __builtin_fmaf(v2, d2, a2_0);
      }
      if (nj > 3u) {
        const u32x4 x0_3 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[3u] + (b << 3u));
        const u32x4 x1_3 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[3u] + (b << 3u) + 4u);
        const float d3   = ink_r18_iq4_lds.xd[3u][b];
        const float v3 = s_c * (float)ink_r13_rp_iq4_dot_pre(wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3, x0_3, x1_3);
        if (st_u & 1u) a3_1 = __builtin_fmaf(v3, d3, a3_1); else a3_0 = __builtin_fmaf(v3, d3, a3_0);
      }
      w_c = w_n; s_c = s_n;
    }
    g0 = ink_r13_rp_oct_tree_f(a0_0 + a0_1);
    g1 = ink_r13_rp_oct_tree_f(a1_0 + a1_1);
    if (nj > 2u) g2 = ink_r13_rp_oct_tree_f(a2_0 + a2_1);
    if (nj > 3u) g3 = ink_r13_rp_oct_tree_f(a3_0 + a3_1);
  }

  {
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
    float a2_0 = 0.0f, a2_1 = 0.0f, a3_0 = 0.0f, a3_1 = 0.0f;
    u32x4 w_c = ink_r18_ld4(eqw_u + (unsigned long)l * 4ul);
    float s_c = (float)eqs_u[l];
#pragma clang loop unroll(disable)
    for (u32 st = 0u; st < nstep; st++) {
      const u32 st_u = (u32)__builtin_amdgcn_readfirstlane((int)st);
      const u32 b = (st_u << 3u) + sl;
      const u32 st_n = (st_u + 1u < nstep) ? (st_u + 1u) : st_u;
      const unsigned long dblk_n = (unsigned long)(st_n << 5u) + (unsigned long)l;

      const u32x4 x0_0 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[0u] + (b << 3u));
      const u32x4 x1_0 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[0u] + (b << 3u) + 4u);
      const float d0   = ink_r18_iq4_lds.xd[0u][b];
      const u32x4 x0_1 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[1u] + (b << 3u));
      const u32x4 x1_1 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[1u] + (b << 3u) + 4u);
      const float d1   = ink_r18_iq4_lds.xd[1u][b];

      const u32x4 w_n = ink_r18_ld4(eqw_u + dblk_n * 4ul);
      const float s_n = (float)eqs_u[dblk_n];
      const u32 wx = w_c.x, wy = w_c.y, wz = w_c.z, ww = w_c.w;
      const u32 wl0 = ie_iq4_map(wx & 0x0F0F0F0Fu), wh0 = ie_iq4_map((wx >> 4u) & 0x0F0F0F0Fu);
      const u32 wl1 = ie_iq4_map(wy & 0x0F0F0F0Fu), wh1 = ie_iq4_map((wy >> 4u) & 0x0F0F0F0Fu);
      const u32 wl2 = ie_iq4_map(wz & 0x0F0F0F0Fu), wh2 = ie_iq4_map((wz >> 4u) & 0x0F0F0F0Fu);
      const u32 wl3 = ie_iq4_map(ww & 0x0F0F0F0Fu), wh3 = ie_iq4_map((ww >> 4u) & 0x0F0F0F0Fu);
      __builtin_amdgcn_sched_barrier(0);

      const float v0 = s_c * (float)ink_r13_rp_iq4_dot_pre(wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3, x0_0, x1_0);
      const float v1 = s_c * (float)ink_r13_rp_iq4_dot_pre(wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3, x0_1, x1_1);
      if (st_u & 1u) { a0_1 = __builtin_fmaf(v0, d0, a0_1); a1_1 = __builtin_fmaf(v1, d1, a1_1); }
      else           { a0_0 = __builtin_fmaf(v0, d0, a0_0); a1_0 = __builtin_fmaf(v1, d1, a1_0); }

      if (nj > 2u) {
        const u32x4 x0_2 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[2u] + (b << 3u));
        const u32x4 x1_2 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[2u] + (b << 3u) + 4u);
        const float d2   = ink_r18_iq4_lds.xd[2u][b];
        const float v2 = s_c * (float)ink_r13_rp_iq4_dot_pre(wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3, x0_2, x1_2);
        if (st_u & 1u) a2_1 = __builtin_fmaf(v2, d2, a2_1); else a2_0 = __builtin_fmaf(v2, d2, a2_0);
      }
      if (nj > 3u) {
        const u32x4 x0_3 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[3u] + (b << 3u));
        const u32x4 x1_3 = *(const LDSP u32x4 *)(ink_r18_iq4_lds.xq[3u] + (b << 3u) + 4u);
        const float d3   = ink_r18_iq4_lds.xd[3u][b];
        const float v3 = s_c * (float)ink_r13_rp_iq4_dot_pre(wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3, x0_3, x1_3);
        if (st_u & 1u) a3_1 = __builtin_fmaf(v3, d3, a3_1); else a3_0 = __builtin_fmaf(v3, d3, a3_0);
      }
      w_c = w_n; s_c = s_n;
    }
    u0 = ink_r13_rp_oct_tree_f(a0_0 + a0_1);
    u1 = ink_r13_rp_oct_tree_f(a1_0 + a1_1);
    if (nj > 2u) u2 = ink_r13_rp_oct_tree_f(a2_0 + a2_1);
    if (nj > 3u) u3 = ink_r13_rp_oct_tree_f(a3_0 + a3_1);
  }

  if (sl == 0u) {
    float gv[4u] = {g0, g1, g2, g3};
    float uv[4u] = {u0, u1, u2, u3};
    for (u32 j = 0u; j < nj; j++) {
      const float gs = beta > 0.0f ? beta * ie_tanhf_s(gv[j] / beta) : gv[j];
      const float us = lbeta > 0.0f ? lbeta * ie_tanhf_s(uv[j] / lbeta) : uv[j];
      ink_r18_iq4_lds.out[j][r_in_blk] = gs * sigmoidf(gv[j]) * us;
    }
  }
  lbarrier();
  if (wv < nj) {
    const u32 pj = (wv == 0u) ? p0 : (wv == 1u ? p1 : (wv == 2u ? p2 : p3));
    const float v = ink_r18_iq4_lds.out[wv][l];
    if (b_out) ((G float *)((G u8 *)b_out + (unsigned long)pj * (unsigned long)bstr))[(blk << 5u) + l] = v;
    if (q_out) quant_wave(v, blk, q_out + (unsigned long)pj * (unsigned long)qstr, nb_out);
  }
}

/* ============================================================================
 * 2. ie_inkling_gexp_iq4nl_wave_situ_t1_r18 (T=1 decode)
 *    Grid: (eff / 32, K, 1), NT=256, 12,032 B LDS, 0 spills.
 * ========================================================================== */
KERNEL ie_inkling_gexp_iq4nl_wave_situ_t1_r18(
    const G u32 *qw0, const G u16 *qs0, const G u8 *xq,
    G float *b_out, G u8 *q_out,
    u32 eff, u32 nb, const G u32 *rt,
    u32 qwn, u32 qsn, u32 astr, u32 bstr, u32 qstr,
    float beta, float lbeta) {
#pragma clang fp contract(off)
  if (eff == 0u || (eff & 31u) != 0u || nb < 8u || (nb & 7u) != 0u ||
      !qw0 || !qs0 || !xq || (!b_out && !q_out) || !rt)
    return;

  const u32 k_slot = tokid();
  const u32 blk = wgid();
  const u32 nb_out = eff >> 5u;
  if (blk >= nb_out) return;

  const u32 e = (u32)__builtin_amdgcn_readfirstlane((int)rt[k_slot]);
  const u32 t0 = tid();
  const u32 wv = (u32)__builtin_amdgcn_readfirstlane((int)(t0 >> 5u));
  const u32 l = lane(), sub = l >> 3u, sl = l & 7u;
  const u32 r_in_blk = (wv << 2u) + sub;
  const u32 nstep = nb >> 3u;
  const u32 da_off = nb * 32u;

  const u32 rg_g = (blk << 3u) + wv;
  const u32 rg_u = (eff >> 2u) + rg_g;
  const unsigned long exp_qw = (unsigned long)e * (unsigned long)qwn;
  const unsigned long exp_qs = (unsigned long)e * (unsigned long)qsn;
  const unsigned long grp_g = (unsigned long)rg_g * (unsigned long)nb * 4ul;
  const unsigned long grp_u = (unsigned long)rg_u * (unsigned long)nb * 4ul;

  const G u32 *eqw_g = qw0 + exp_qw + grp_g * 4ul;
  const G f16 *eqs_g = (const G f16 *)(qs0 + exp_qs) + grp_g;
  const G u32 *eqw_u = qw0 + exp_qw + grp_u * 4ul;
  const G f16 *eqs_u = (const G f16 *)(qs0 + exp_qs) + grp_u;

  const G u8 *xp0 = xq + (astr ? (unsigned long)k_slot * (unsigned long)astr : 0ul);
  const G float *dap0 = (const G float *)(xp0 + da_off);

  float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

  u32x4 wg_c = ink_r18_ld4(eqw_g + (unsigned long)l * 4ul);
  float sg_c = (float)eqs_g[l];
  u32x4 x0_c = ink_r18_ld4(xp0 + (unsigned long)sl * 32ul);
  u32x4 x1_c = ink_r18_ld4(xp0 + (unsigned long)sl * 32ul + 16ul);
  float dv_c = dap0[sl];

#pragma clang loop unroll(disable)
  for (u32 st4 = 0u; st4 < nstep; st4 += 4u) {
#pragma unroll
    for (u32 ja = 0u; ja < 4u; ja++) {
      const u32 st = st4 + ja;
      if (st < nstep) {
        const u32 st_u = (u32)__builtin_amdgcn_readfirstlane((int)st);
        const u32 st_n = (st_u + 1u < nstep) ? (st_u + 1u) : st_u;
        const unsigned long dblk_c = (unsigned long)(st_u << 5u) + (unsigned long)l;
        const unsigned long dblk_n = (unsigned long)(st_n << 5u) + (unsigned long)l;
        const u32 bn = (st_n << 3u) + sl;

        const u32x4 wu_c = ink_r18_ld4(eqw_u + dblk_c * 4ul);
        const float su_c = (float)eqs_u[dblk_c];
        __builtin_amdgcn_sched_barrier(0);

        const float vg = sg_c * (float)ink_r13_rp_iq4_dot4(wg_c, x0_c, x1_c);
        INK_R18_ACC_FMA(ag0, ag1, ag2, ag3, ja, vg, dv_c);
        __builtin_amdgcn_sched_barrier(0);

        const u32x4 wg_n = ink_r18_ld4(eqw_g + dblk_n * 4ul);
        const float sg_n = (float)eqs_g[dblk_n];
        const u32x4 x0_n = ink_r18_ld4(xp0 + (unsigned long)bn * 32ul);
        const u32x4 x1_n = ink_r18_ld4(xp0 + (unsigned long)bn * 32ul + 16ul);
        const float dv_n = dap0[bn];
        __builtin_amdgcn_sched_barrier(0);

        const float vu = su_c * (float)ink_r13_rp_iq4_dot4(wu_c, x0_c, x1_c);
        INK_R18_ACC_FMA(au0, au1, au2, au3, ja, vu, dv_c);
        __builtin_amdgcn_sched_barrier(0);

        wg_c = wg_n; sg_c = sg_n;
        x0_c = x0_n; x1_c = x1_n; dv_c = dv_n;
      }
    }
  }

  const float gv = ink_r13_rp_oct_tree_f((ag0 + ag2) + (ag1 + ag3));
  const float uv = ink_r13_rp_oct_tree_f((au0 + au2) + (au1 + au3));
  if (sl == 0u) {
    const float gs = beta > 0.0f ? beta * ie_tanhf_s(gv / beta) : gv;
    const float us = lbeta > 0.0f ? lbeta * ie_tanhf_s(uv / lbeta) : uv;
    ink_r18_iq4_lds.out[0u][r_in_blk] = gs * sigmoidf(gv) * us;
  }
  lbarrier();
  if (wv == 0u) {
    const float v = ink_r18_iq4_lds.out[0u][l];
    if (b_out) ((G float *)((G u8 *)b_out + (unsigned long)k_slot * (unsigned long)bstr))[(blk << 5u) + l] = v;
    if (q_out) quant_wave(v, blk, q_out + (unsigned long)k_slot * (unsigned long)qstr, nb_out);
  }
}
