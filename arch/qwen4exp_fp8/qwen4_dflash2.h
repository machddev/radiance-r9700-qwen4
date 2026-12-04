/* qwen4_dflash2.h -- DFlash2 lossless block-diffusion drafter (RadixArk/Qwen4-35B-A3B-Dflash2)
 * wired onto Qwen4-Exp's trunk via arch/common/rad_block_dflash2.h. */
#ifndef QWEN4_DFLASH2_H
#define QWEN4_DFLASH2_H

#include <arch/rad_arch.h>
#include <arch/rad_block_dflash2.h>
#include <arch/rad_linear.h>

#include <cstdlib>
#include <cstring>

namespace qwen4exp_fp8 {

using namespace rad::arch;

inline bool dflash2_present(const RadModelMeta* meta) {
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    return da && std::strstr(da, "DFlash2");
}

inline int64_t dflash2_depth(const RadModelMeta* meta) {
    return rad_meta_geti(meta, "draft.dflash_config.block_size", 0) - 1;
}

constexpr int64_t kQ4Df2Prefetch = (int64_t)12 << 20;

struct Qwen4Dflash2 {
    enum { kMaxTaps = 8 };

    bool    on = false;
    int     n_taps = 0;
    int     tap_layer[kMaxTaps] = {};
    int     tap_mode = 0;       /* 0: hc_mix.read(l), 1: hc_mix.read(l+1), 2: hc_ffn.read(l), 3: b_h stream0(l) */
    int64_t E = 0;
    rad_buf src = 0;            /* [max_tok, n_taps * E] bf16 */
    rad_kvgroup kv = 0;
    Dflash2       df{};
    Dflash2::Wire w{};
    rad_op op_tap_x = 0;
    rad_op op_tap_h = 0;
    rad_op op_tap_add1 = 0;
    rad_op op_tap_add2 = 0;
    rad_op op_tap_add3 = 0;

    int declare(RadBuilder* b, Names& nm, const RadModelMeta* meta, const RadBuildCtx* ctx,
                const Geom& target, int base_layer, int n_layers, rad_buf x_buf, rad_buf h_buf,
                rad_weight embed, rad_weight head, int64_t vocab_full);

    void tap_x(RadCtx* c, rad_buf x_buf, int64_t T, int layer_idx) const {
        if (!on) return;
        for (int t = 0; t < n_taps; ++t)
            if (tap_layer[t] == layer_idx)
                RAD_ISSUE_N(c, op_tap_x, T, brows(x_buf, T),
                            bcol(src, (int64_t)t * E, E, T));
    }
    void tap_h0(RadCtx* c, rad_buf h_buf, int64_t T, int layer_idx) const {
        if (!on) return;
        for (int t = 0; t < n_taps; ++t)
            if (tap_layer[t] == layer_idx)
                RAD_ISSUE_N(c, op_tap_h, T, bcol(h_buf, 0, E, T),
                            bcol(src, (int64_t)t * E, E, T));
    }
    void tap_hmean(RadCtx* c, rad_buf h_buf, int64_t T, int layer_idx) const {
        if (!on) return;
        for (int t = 0; t < n_taps; ++t) {
            if (tap_layer[t] != layer_idx) continue;
            rad_buf dst = src;
            RAD_ISSUE_N(c, op_tap_add1, T, bcol(h_buf, 0, E, T), bcol(h_buf, E, E, T), brows(w.c, T));
            RAD_ISSUE_N(c, op_tap_add2, T, bcol(h_buf, 2 * E, E, T), bcol(h_buf, 3 * E, E, T),
                        bcol(dst, (int64_t)t * E, E, T));
            RAD_ISSUE_N(c, op_tap_add3, T, brows(w.c, T), bcol(dst, (int64_t)t * E, E, T),
                        bcol(dst, (int64_t)t * E, E, T));
        }
    }
    void context(RadCtx* c, const RadBatch* batch) const { df.context(c, batch); }
    void query(RadCtx* c, const RadBatch* batch) const { df.step(c, batch); }
};

inline int Qwen4Dflash2::declare(RadBuilder* b, Names& nm, const RadModelMeta* meta,
                                 const RadBuildCtx* ctx, const Geom& target, int base_layer,
                                 int n_layers, rad_buf x_buf, rad_buf h_buf,
                                 rad_weight embed, rad_weight head, int64_t vocab_full) {
    Geom dg{};
    RAD_ARCH_TRY(drafter_geom(dg, target, meta, "Qwen4 DFlash2"));
    E = dg.n_embd;
    if (rad_meta_geti(meta, "draft.hidden_size", E) != E) {
        fprintf(stderr, "radiance: qwen4exp: DFlash2 drafter hidden_size %lld != target %lld\n",
                (long long)rad_meta_geti(meta, "draft.hidden_size", 0), (long long)E);
        return RAD_E_UNSUPPORTED;
    }

    {
        const char* tm = std::getenv("RAD_DF2_TAP_MODE");
        tap_mode = (tm && *tm) ? std::atoi(tm) : 1;
    }

    {
        int ids[kMaxTaps];
        const int n = parse_layer_ids(rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", ""),
                                      n_layers, ids, kMaxTaps);
        bool ok = n >= 1;
        for (int t = 0; ok && t < n; ++t)
            ok = ids[t] >= 0 && ids[t] < n_layers && (t == 0 || ids[t - 1] < ids[t]);
        if (!ok) {
            fprintf(stderr, "radiance: qwen4exp: invalid DFlash2 target_layer_ids\n");
            return RAD_E_UNSUPPORTED;
        }
        n_taps = n;
        for (int t = 0; t < n; ++t) tap_layer[t] = ids[t];
    }

    Dflash2::Config dc{};
    dc.short_block = 1;
    dc.prefetch    = kQ4Df2Prefetch;
    dc.n_taps      = n_taps;
    dc.block       = ctx->max_spec + 1;
    dc.taps        = rad_meta_geti(meta, "draft.dflash_config.conv_kernel_size", 2);
    dc.group       = rad_meta_geti(meta, "draft.dflash_config.conv_group_size", 16);
    dc.sel_rank    = rad_meta_geti(meta, "draft.dflash_config.selector_rank", 0);
    dc.sel_topk    = rad_meta_geti(meta, "draft.dflash_config.selector_top_k", 0);
    {
        const char* ce = std::getenv("RAD_DF2_CAUSAL");
        dc.causal = (ce && *ce) ? (std::atoi(ce) ? 1 : 0)
                                : (rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0);
    }
    if (rad_meta_geti(meta, "draft.use_sliding_window", 0))
        dc.window = rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                  rad_meta_geti(meta, "draft.sliding_window", 0));
    if (dc.sel_rank <= 0 || dc.sel_topk <= 0) return RAD_E_INVAL;
    if (dc.block < 2 || (dc.block & (dc.block - 1))) {
        fprintf(stderr, "radiance: qwen4exp: DFlash2 block_size %lld must be a power of two\n",
                (long long)dc.block);
        return RAD_E_UNSUPPORTED;
    }
    dc.escale = rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0);
    dc.omul   = rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0);
    dc.scap   = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);
    dc.vocab_real = vocab_full;
    RAD_ARCH_TRY(Dflash2::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;

    RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, base_layer, &kv));

    const int64_t T   = dg.max_tok;
    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    const uint32_t act_dtype = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t act_group = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    const auto act_groups = [act_group](int64_t n) { return (n + act_group - 1) / act_group; };
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > T) qr = T;
    const int64_t sr = dg.max_seqs * dc.steps();

    src = decl_b(b, nm.f("df_src"), RAD_BF16, {T, (int64_t)n_taps * E});
    if (!src) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_buf_concurrent(b, src));

    w.src     = src;
    w.c       = decl_b(b, nm.f("df_c"),    dg.act_dtype, {T, E});
    w.ck      = decl_b(b, nm.f("df_ck"),   dg.act_dtype, {T, kvd});
    w.cv      = decl_b(b, nm.f("df_cv"),   dg.act_dtype, {T, kvd});
    w.x       = decl_b(b, nm.f("df_x"),    dg.act_dtype, {qr, E});
    w.h       = decl_b(b, nm.f("df_h"),    dg.act_dtype, {qr, E});
    w.h2      = decl_b(b, nm.f("df_h2"),   dg.act_dtype, {qr, E});
    w.coef    = decl_b(b, nm.f("df_coef"), dg.act_dtype, {qr, dc.coef_dim(E)});
    w.q       = decl_b(b, nm.f("df_q"),    dg.act_dtype, {qr, qd});
    w.k       = decl_b(b, nm.f("df_k"),    dg.act_dtype, {qr, kvd});
    w.v       = decl_b(b, nm.f("df_v"),    dg.act_dtype, {qr, kvd});
    w.attn    = decl_b(b, nm.f("df_attn"), dg.act_dtype, {qr, qd});
    w.gate_up = decl_b(b, nm.f("df_gate_up"), dg.act_dtype, {qr, 2 * dg.n_ff});
    w.ffn     = decl_b(b, nm.f("df_ffn"),  dg.act_dtype, {qr, dg.n_ff});
    w.srcq    = decl_b(b, nm.f("df_srcq"), act_dtype, {T, (int64_t)n_taps * E});
    w.srcs    = decl_b(b, nm.f("df_srcs"), RAD_F32, {T, act_groups((int64_t)n_taps * E)});
    w.cq      = decl_b(b, nm.f("df_cq"),   act_dtype, {T, E});
    w.cs      = decl_b(b, nm.f("df_cs"),   RAD_F32,   {T, act_groups(E)});
    w.h2q     = decl_b(b, nm.f("df_h2q"),  act_dtype, {qr, E});
    w.h2s     = decl_b(b, nm.f("df_h2s"),  RAD_F32,   {qr, act_groups(E)});
    w.atq     = decl_b(b, nm.f("df_atq"),  act_dtype, {qr, qd});
    w.ats     = decl_b(b, nm.f("df_ats"),  RAD_F32,   {qr, act_groups(qd)});
    w.ffq     = decl_b(b, nm.f("df_ffq"),  act_dtype, {qr, dg.n_ff});
    w.ffs     = decl_b(b, nm.f("df_ffs"),  RAD_F32,   {qr, act_groups(dg.n_ff)});
    w.sel_h   = decl_b(b, nm.f("df_selh"), dg.act_dtype, {sr, E});
    w.hp      = decl_b(b, nm.f("df_hp"),   dg.act_dtype, {sr, dc.sel_rank});
    w.dlog    = decl_b(b, nm.f("df_dlog"), RAD_F32, {sr, Dflash2::head_rows(dg)});
    w.cand    = decl_b(b, nm.f("df_cand"), RAD_I32, {sr, dc.sel_topk});
    w.unary   = decl_b(b, nm.f("df_unary"), RAD_F32, {sr, dc.sel_topk});
    if (Dflash2::head_sharded(dg)) {
        w.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, {sr, dc.sel_topk, 2});
        w.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, {sr, (int64_t)dg.world * dc.sel_topk, 2});
        if (!w.dpair || !w.dgath) return RAD_E_INVAL;
    }
    w.tokens  = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {dg.max_seqs, dc.steps()});
    for (rad_buf h : { w.c, w.ck, w.cv, w.x, w.h, w.h2, w.coef, w.q, w.k, w.v, w.attn, w.gate_up,
                       w.ffn, w.srcq, w.srcs, w.cq, w.cs, w.h2q, w.h2s, w.atq, w.ats, w.ffq, w.ffs,
                       w.sel_h, w.hp, w.dlog, w.cand, w.unary, w.tokens })
        if (!h) return RAD_E_INVAL;

    op_tap_x = cast_op(b, T, E, "bf16", "bf16", x_buf, src);
    op_tap_h = cast_op(b, T, E, "bf16", "bf16", h_buf, src);
    op_tap_add1 = rw(b, RAD_OP(b, "add",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                 RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS), {h_buf, h_buf}, {w.c});
    op_tap_add2 = rw(b, RAD_OP(b, "add",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                 RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS), {h_buf, h_buf}, {src});
    op_tap_add3 = rw(b, RAD_OP(b, "add",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                 RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS), {w.c, src}, {src});
    df.w_thead = head;
    if (!op_tap_x || !op_tap_h || !op_tap_add1 || !op_tap_add2 || !op_tap_add3) return RAD_E_INVAL;

    RAD_ARCH_TRY(df.declare(b, nm, dg, dc, base_layer, kv, embed, "draft", nullptr, w));

    RadDrafterDecl drf{};
    drf.name           = "dflash2";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = w.tokens;
    drf.proposal_pitch = dc.steps();
    drf.window         = dc.window;
    drf.mask_token     = (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id", -1);
    if (drf.mask_token < 0 || drf.mask_token >= vocab_full) {
        fprintf(stderr, "radiance: qwen4exp: DFlash2 mask_token_id %d out of vocab %lld\n",
                drf.mask_token, (long long)vocab_full);
        return RAD_E_FORMAT;
    }
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    if (df.block_lo > 0) RAD_ARCH_TRY(rad_drafter_short_block(b, df.block_lo));
    on = true;

    rad_note(b, "Qwen4 DFlash2 drafter: %lld layers at %d..%d, %lld/%lld heads x %lld, ffn %lld, "
                "%s window %lld, %d taps (mode=%d), proposes %lld tokens in 1 pass",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim,
             (long long)dg.n_ff, dc.causal ? "causal" : "non-causal", (long long)dc.window,
             n_taps, tap_mode, (long long)dc.steps());
    return RAD_OK;
}

}  /* namespace qwen4exp_fp8 */

#endif /* QWEN4_DFLASH2_H */
