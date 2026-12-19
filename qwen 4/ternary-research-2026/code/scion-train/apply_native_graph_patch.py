"""Apply Scion native mixed-precision MoE graph/loader patch to loom-scion-absorb."""
from pathlib import Path

ROOT = Path("/home/penis/Desktop/work/loom-scion-absorb")

def edit(rel, old, new, count=1):
    p = ROOT / rel
    t = p.read_text()
    assert t.count(old) == count, f"{rel}: anchor count {t.count(old)} != {count} for {old[:60]!r}"
    t = t.replace(old, new)
    p.write_text(t)
    print(f"patched {rel}")

# ---------------- llama-arch.h ----------------
edit("src/llama-arch.h",
"""    LLM_TENSOR_FFN_GATE_UP_EXPS,
""",
"""    LLM_TENSOR_FFN_GATE_UP_EXPS,
    LLM_TENSOR_FFN_GATE_UP_EXPS_Q9,
    LLM_TENSOR_FFN_DOWN_EXPS_Q9,
    LLM_TENSOR_SCION_GU_COL,
    LLM_TENSOR_SCION_GU_FOLD,
    LLM_TENSOR_SCION_DN_COL,
    LLM_TENSOR_SCION_DN_FOLD,
    LLM_TENSOR_SCION_MU_X,
    LLM_TENSOR_SCION_MU_H,
    LLM_TENSOR_SCION_BASE_MAP,
    LLM_TENSOR_SCION_Q9_MAP,
    LLM_TENSOR_SCION_BASE_VALID,
    LLM_TENSOR_SCION_Q9_VALID,
""")

# ---------------- llama-arch.cpp ----------------
edit("src/llama-arch.cpp",
'''    { LLM_TENSOR_FFN_GATE_UP_EXPS,                       "blk.%d.ffn_gate_up_exps" },
''',
'''    { LLM_TENSOR_FFN_GATE_UP_EXPS,                       "blk.%d.ffn_gate_up_exps" },
    { LLM_TENSOR_FFN_GATE_UP_EXPS_Q9,                    "blk.%d.ffn_gate_up_exps_q9" },
    { LLM_TENSOR_FFN_DOWN_EXPS_Q9,                       "blk.%d.ffn_down_exps_q9" },
    { LLM_TENSOR_SCION_GU_COL,                           "blk.%d.scion_gu_col" },
    { LLM_TENSOR_SCION_GU_FOLD,                          "blk.%d.scion_gu_fold" },
    { LLM_TENSOR_SCION_DN_COL,                           "blk.%d.scion_dn_col" },
    { LLM_TENSOR_SCION_DN_FOLD,                          "blk.%d.scion_dn_fold" },
    { LLM_TENSOR_SCION_MU_X,                             "blk.%d.scion_mu_x" },
    { LLM_TENSOR_SCION_MU_H,                             "blk.%d.scion_mu_h" },
    { LLM_TENSOR_SCION_BASE_MAP,                         "blk.%d.scion_base_map" },
    { LLM_TENSOR_SCION_Q9_MAP,                           "blk.%d.scion_q9_map" },
    { LLM_TENSOR_SCION_BASE_VALID,                       "blk.%d.scion_base_valid" },
    { LLM_TENSOR_SCION_Q9_VALID,                         "blk.%d.scion_q9_valid" },
''')
edit("src/llama-arch.cpp",
'''    {LLM_TENSOR_FFN_GATE_UP_EXPS,           {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT_ID}},
''',
'''    {LLM_TENSOR_FFN_GATE_UP_EXPS,           {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT_ID}},
    {LLM_TENSOR_FFN_GATE_UP_EXPS_Q9,        {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT_ID}},
    {LLM_TENSOR_FFN_DOWN_EXPS_Q9,           {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT_ID}},
    {LLM_TENSOR_SCION_GU_COL,               {LLM_TENSOR_LAYER_REPEATING, GGML_OP_GET_ROWS}},
    {LLM_TENSOR_SCION_GU_FOLD,              {LLM_TENSOR_LAYER_REPEATING, GGML_OP_GET_ROWS}},
    {LLM_TENSOR_SCION_DN_COL,               {LLM_TENSOR_LAYER_REPEATING, GGML_OP_GET_ROWS}},
    {LLM_TENSOR_SCION_DN_FOLD,              {LLM_TENSOR_LAYER_REPEATING, GGML_OP_GET_ROWS}},
    {LLM_TENSOR_SCION_MU_X,                 {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_SCION_MU_H,                 {LLM_TENSOR_LAYER_REPEATING, GGML_OP_GET_ROWS}},
    {LLM_TENSOR_SCION_BASE_MAP,             {LLM_TENSOR_LAYER_REPEATING, GGML_OP_GET_ROWS}},
    {LLM_TENSOR_SCION_Q9_MAP,               {LLM_TENSOR_LAYER_REPEATING, GGML_OP_GET_ROWS}},
    {LLM_TENSOR_SCION_BASE_VALID,           {LLM_TENSOR_LAYER_REPEATING, GGML_OP_GET_ROWS}},
    {LLM_TENSOR_SCION_Q9_VALID,             {LLM_TENSOR_LAYER_REPEATING, GGML_OP_GET_ROWS}},
''')

# ---------------- llama-model.h ----------------
edit("src/llama-model.h",
"""    struct ggml_tensor * ffn_gate_up_exps  = nullptr;
""",
"""    struct ggml_tensor * ffn_gate_up_exps  = nullptr;
    // Scion native mixed-precision ternary (qwen4exp): q9 bank + fold side tensors
    struct ggml_tensor * ffn_gate_up_exps_q9 = nullptr;
    struct ggml_tensor * ffn_down_exps_q9    = nullptr;
    struct ggml_tensor * scion_gu_col        = nullptr;
    struct ggml_tensor * scion_gu_fold       = nullptr;
    struct ggml_tensor * scion_dn_col        = nullptr;
    struct ggml_tensor * scion_dn_fold       = nullptr;
    struct ggml_tensor * scion_mu_x          = nullptr;
    struct ggml_tensor * scion_mu_h          = nullptr;
    struct ggml_tensor * scion_base_map      = nullptr;
    struct ggml_tensor * scion_q9_map        = nullptr;
    struct ggml_tensor * scion_base_valid    = nullptr;
    struct ggml_tensor * scion_q9_valid      = nullptr;
""")

# ---------------- llama-graph.h ----------------
edit("src/llama-graph.h",
"""             ggml_tensor * post_exp_norm = nullptr,
                   float   post_exp_norm_eps = 1e-5f) const;

    //
    // inputs
    //
""",
"""             ggml_tensor * post_exp_norm = nullptr,
                   float   post_exp_norm_eps = 1e-5f) const;

    // Scion native mixed-precision ternary MoE (qwen4exp): base bank with
    // separate fold epilogue + optional merged 9-level (TQ9_0) bank routed
    // per expert by maps/valid masks.
    ggml_tensor * build_moe_ffn_scion_native(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * gu_base,
             ggml_tensor * dn_base,
             ggml_tensor * gu_q9,
             ggml_tensor * dn_q9,
             ggml_tensor * gu_col,
             ggml_tensor * gu_fold,
             ggml_tensor * mu_x,
             ggml_tensor * dn_col,
             ggml_tensor * dn_fold,
             ggml_tensor * mu_h,
             ggml_tensor * base_map,
             ggml_tensor * q9_map,
             ggml_tensor * base_valid,
             ggml_tensor * q9_valid,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
                    bool   norm_w,
                   float   w_scale,
                     int   il) const;

    //
    // inputs
    //
""")

# ---------------- llama-graph.cpp ----------------
NATIVE_FN = r'''
ggml_tensor * llm_graph_context::build_moe_ffn_scion_native(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * gu_base,
         ggml_tensor * dn_base,
         ggml_tensor * gu_q9,
         ggml_tensor * dn_q9,
         ggml_tensor * gu_col,
         ggml_tensor * gu_fold,
         ggml_tensor * mu_x,
         ggml_tensor * dn_col,
         ggml_tensor * dn_fold,
         ggml_tensor * mu_h,
         ggml_tensor * base_map,
         ggml_tensor * q9_map,
         ggml_tensor * base_valid,
         ggml_tensor * q9_valid,
             int64_t   n_expert,
             int64_t   n_expert_used,
                bool   norm_w,
               float   w_scale,
                 int   il) const {
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];

    // router: softmax, top-k, renormalize weights (qwen4exp convention)
    ggml_tensor * logits = build_lora_mm(gate_inp, cur); // [n_expert, n_tokens]
    cb(logits, "ffn_moe_logits", il);
    ggml_tensor * probs = ggml_soft_max(ctx0, logits);
    cb(probs, "ffn_moe_probs", il);
    ggml_tensor * selected_experts = ggml_argsort_top_k(ctx0, probs, n_expert_used); // [n_expert_used, n_tokens]
    cb(selected_experts, "ffn_moe_topk", il);
    probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);
    if (norm_w) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights);
        cb(weights_sum, "ffn_moe_weights_sum", il);
        weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        weights = ggml_div(ctx0, weights, weights_sum);
        cb(weights, "ffn_moe_weights_norm", il);
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
    }

    ggml_tensor * ids_flat = ggml_reshape_1d(ctx0, selected_experts, n_expert_used * n_tokens);

    auto gather_side = [&](ggml_tensor * tab) -> ggml_tensor * {
        const int64_t dim = tab->ne[0];
        ggml_tensor * out = ggml_get_rows(ctx0, tab, ids_flat); // [dim, n_used*n_tokens]
        return ggml_reshape_3d(ctx0, out, dim, n_expert_used, n_tokens);
    };
    auto gather_tab = [&](ggml_tensor * tab) -> ggml_tensor * {
        ggml_tensor * tab2 = ggml_reshape_2d(ctx0, tab, 1, n_expert);
        ggml_tensor * out = ggml_get_rows(ctx0, tab2, ids_flat); // [1, n_used*n_tokens]
        return ggml_reshape_3d(ctx0, out, 1, n_expert_used, n_tokens);
    };

    ggml_tensor * x_rep  = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
    ggml_tensor * x_full = ggml_repeat_4d(ctx0, x_rep, n_embd, n_expert_used, n_tokens, 1);

    // ---- base bank: exact fold ternary (P = row_scale in block d) ----
    ggml_tensor * ids_base = ggml_reshape_2d(ctx0, gather_tab(base_map), n_expert_used, n_tokens);
    ggml_tensor * w_base   = ggml_mul(ctx0, weights, gather_tab(base_valid));

    ggml_tensor * x_col = ggml_mul(ctx0, x_full, gather_side(gu_col)); // [n_embd, n_used, n_tokens]
    ggml_tensor * gu    = ggml_mul_mat_id(ctx0, gu_base, x_col, ids_base); // [2*n_ff, n_used, n_tokens]
    cb(gu, "scion_moe_gate_up", il);
    {
        ggml_tensor * mu_x2 = ggml_reshape_2d(ctx0, mu_x, n_embd, 1);
        ggml_tensor * sx    = ggml_mul_mat(ctx0, mu_x2, cur); // [1, n_tokens]
        sx = ggml_reshape_3d(ctx0, sx, 1, 1, n_tokens);
        gu = ggml_add(ctx0, gu, ggml_mul(ctx0, gather_side(gu_fold), sx));
        cb(gu, "scion_moe_gate_up_fold", il);
    }
    const int64_t n_ff = gu->ne[0] / 2;
    ggml_tensor * gate = ggml_view_3d(ctx0, gu, n_ff, n_expert_used, n_tokens, gu->nb[1], gu->nb[2], 0);
    ggml_tensor * up   = ggml_view_3d(ctx0, gu, n_ff, n_expert_used, n_tokens, gu->nb[1], gu->nb[2], n_ff * gu->nb[0]);
    ggml_tensor * h    = ggml_swiglu_split(ctx0, gate, up);
    cb(h, "scion_moe_swiglu", il);

    ggml_tensor * h_col = ggml_mul(ctx0, h, gather_side(dn_col)); // [n_ff, n_used, n_tokens]
    ggml_tensor * y     = ggml_mul_mat_id(ctx0, dn_base, h_col, ids_base); // [n_embd, n_used, n_tokens]
    cb(y, "scion_moe_down", il);
    {
        ggml_tensor * hm = ggml_mul(ctx0, h, gather_side(mu_h)); // [n_ff, n_used, n_tokens]
        ggml_tensor * sh = ggml_sum_rows(ctx0, hm); // [1, n_used, n_tokens]
        y = ggml_add(ctx0, y, ggml_mul(ctx0, gather_side(dn_fold), sh));
        cb(y, "scion_moe_down_fold", il);
    }
    y = ggml_mul(ctx0, y, w_base);

    // ---- q9 bank: merged 9-level (TQ9_0), no epilogue ----
    if (gu_q9 != nullptr && dn_q9 != nullptr) {
        ggml_tensor * ids_q9 = ggml_reshape_2d(ctx0, gather_tab(q9_map), n_expert_used, n_tokens);
        ggml_tensor * w_q9   = ggml_mul(ctx0, weights, gather_tab(q9_valid));
        ggml_tensor * gu9    = ggml_mul_mat_id(ctx0, gu_q9, x_rep, ids_q9);
        cb(gu9, "scion_moe_gate_up_q9", il);
        ggml_tensor * gate9 = ggml_view_3d(ctx0, gu9, n_ff, n_expert_used, n_tokens, gu9->nb[1], gu9->nb[2], 0);
        ggml_tensor * up9   = ggml_view_3d(ctx0, gu9, n_ff, n_expert_used, n_tokens, gu9->nb[1], gu9->nb[2], n_ff * gu9->nb[0]);
        ggml_tensor * h9    = ggml_swiglu_split(ctx0, gate9, up9);
        ggml_tensor * y9    = ggml_mul_mat_id(ctx0, dn_q9, h9, ids_q9);
        cb(y9, "scion_moe_down_q9", il);
        y9 = ggml_mul(ctx0, y9, w_q9);
        y  = ggml_add(ctx0, y, y9);
    }

    ggml_build_forward_expand(gf, y);

    ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };
    const uint32_t n_expert_used_il = (uint32_t) n_expert_used;
    for (uint32_t i = 0; i < n_expert_used_il; ++i) {
        cur_experts[i] = ggml_view_2d(ctx0, y, n_embd, n_tokens, y->nb[2], i * y->nb[1]);
        ggml_build_forward_expand(gf, cur_experts[i]);
    }
    ggml_tensor * moe_out = cur_experts[0];
    for (uint32_t i = 1; i < n_expert_used_il; ++i) {
        moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);
        ggml_build_forward_expand(gf, moe_out);
    }
    if (n_expert_used_il == 1) {
        moe_out = ggml_cont(ctx0, moe_out);
    }
    return moe_out;
}

'''
edit("src/llama-graph.cpp",
"// input embeddings with optional lora\n",
NATIVE_FN + "// input embeddings with optional lora\n")

# ---------------- qwen4exp.cpp: loader ----------------
edit("src/models/qwen4exp.cpp",
'''            layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
            create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);
''',
'''            layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
            const std::string scion_col_name = tn(LLM_TENSOR_SCION_GU_COL, "weight", il).str();
            if (ml.get_tensor_meta(scion_col_name.c_str()) != nullptr) {
                // Scion native mixed-precision ternary: variable-size base/q9 banks
                const ggml_tensor * gu_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", il).str().c_str());
                const ggml_tensor * dn_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il).str().c_str());
                if (gu_meta == nullptr || dn_meta == nullptr) {
                    throw std::runtime_error(format("blk.%d: native Scion layer missing base expert banks", il));
                }
                layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", il),
                    { gu_meta->ne[0], gu_meta->ne[1], gu_meta->ne[2] }, flags);
                layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il),
                    { dn_meta->ne[0], dn_meta->ne[1], dn_meta->ne[2] }, flags);
                const ggml_tensor * gu9_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_GATE_UP_EXPS_Q9, "weight", il).str().c_str());
                if (gu9_meta != nullptr) {
                    layer.ffn_gate_up_exps_q9 = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS_Q9, "weight", il),
                        { gu9_meta->ne[0], gu9_meta->ne[1], gu9_meta->ne[2] }, flags);
                    layer.ffn_down_exps_q9 = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS_Q9, "weight", il),
                        { n_ff_exp, n_embd, gu9_meta->ne[2] }, flags);
                }
                layer.scion_gu_col  = create_tensor(tn(LLM_TENSOR_SCION_GU_COL, "weight", il),  { n_embd, n_expert }, flags);
                layer.scion_gu_fold = create_tensor(tn(LLM_TENSOR_SCION_GU_FOLD, "weight", il), { 2 * n_ff_exp, n_expert }, flags);
                layer.scion_dn_col  = create_tensor(tn(LLM_TENSOR_SCION_DN_COL, "weight", il),  { n_ff_exp, n_expert }, flags);
                layer.scion_dn_fold = create_tensor(tn(LLM_TENSOR_SCION_DN_FOLD, "weight", il), { n_embd, n_expert }, flags);
                layer.scion_mu_h    = create_tensor(tn(LLM_TENSOR_SCION_MU_H, "weight", il),    { n_ff_exp, n_expert }, flags);
                layer.scion_mu_x    = create_tensor(tn(LLM_TENSOR_SCION_MU_X, "weight", il),    { n_embd }, flags);
                layer.scion_base_map   = create_tensor(tn(LLM_TENSOR_SCION_BASE_MAP, "weight", il),   { n_expert }, flags);
                layer.scion_q9_map     = create_tensor(tn(LLM_TENSOR_SCION_Q9_MAP, "weight", il),     { n_expert }, flags);
                layer.scion_base_valid = create_tensor(tn(LLM_TENSOR_SCION_BASE_VALID, "weight", il), { n_expert }, flags);
                layer.scion_q9_valid   = create_tensor(tn(LLM_TENSOR_SCION_Q9_VALID, "weight", il),   { n_expert }, flags);
            } else {
                layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
                create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);
            }
''')

# ---------------- qwen4exp.cpp: graph ----------------
edit("src/models/qwen4exp.cpp",
'''    ggml_tensor * moe_out =
        build_moe_ffn(cur_full ? cur_full : cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, (int64_t) hparams.n_expert_used(il),
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
''',
'''    ggml_tensor * moe_out = nullptr;
    if (model.layers[il].scion_gu_col != nullptr) {
        moe_out = build_moe_ffn_scion_native(
            cur_full ? cur_full : cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_gate_up_exps,
            model.layers[il].ffn_down_exps,
            model.layers[il].ffn_gate_up_exps_q9,
            model.layers[il].ffn_down_exps_q9,
            model.layers[il].scion_gu_col,
            model.layers[il].scion_gu_fold,
            model.layers[il].scion_mu_x,
            model.layers[il].scion_dn_col,
            model.layers[il].scion_dn_fold,
            model.layers[il].scion_mu_h,
            model.layers[il].scion_base_map,
            model.layers[il].scion_q9_map,
            model.layers[il].scion_base_valid,
            model.layers[il].scion_q9_valid,
            n_expert, (int64_t) hparams.n_expert_used(il),
            true, hparams.expert_weights_scale, il);
    } else {
        moe_out =
            build_moe_ffn(cur_full ? cur_full : cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                nullptr,
                n_expert, (int64_t) hparams.n_expert_used(il),
                LLM_FFN_SILU, true,
                hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
                nullptr, model.layers[il].ffn_gate_up_exps);
    }
''')
print("all patches applied")
