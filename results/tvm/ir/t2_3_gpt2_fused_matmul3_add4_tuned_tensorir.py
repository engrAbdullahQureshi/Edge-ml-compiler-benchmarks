# from tvm.script import tirx as T
# from tvm.tirx.layout import Axis

@T.prim_func(private=True, s_tir=True)
def main(lv79: T.Buffer((T.int64(128), T.int64(768)), "float32"), p_m_transformer_h_0_attn_c_proj_weight: T.Buffer((T.int64(768), T.int64(768)), "float32"), p_m_transformer_h_0_attn_c_proj_bias: T.Buffer((T.int64(768),), "float32"), T_add_intermediate: T.Buffer((T.int64(128), T.int64(768)), "float32")):
    T.func_attr({"tirx.is_scheduled": True, "tirx.noalias": True})
    # with T.sblock("root"):
    matmul_intermediate = T.sblock_alloc_buffer((T.int64(128), T.int64(768)))
    for i0_0_i1_0_i0_1_i1_1_fused_fused in T.parallel(T.int64(256)):
        for i0_2_init, i1_2_init, i0_3_init, i1_3_init in T.grid(T.int64(8), T.int64(24), T.int64(2), T.int64(1)):
            with T.sblock("matmul_init"):
                v_i0 = T.axis.spatial(T.int64(128), i0_0_i1_0_i0_1_i1_1_fused_fused // T.int64(64) * T.int64(32) + i0_0_i1_0_i0_1_i1_1_fused_fused % T.int64(16) // T.int64(8) * T.int64(16) + i0_2_init * T.int64(2) + i0_3_init)
                v_i1 = T.axis.spatial(T.int64(768), i0_0_i1_0_i0_1_i1_1_fused_fused % T.int64(64) // T.int64(16) * T.int64(192) + i0_0_i1_0_i0_1_i1_1_fused_fused % T.int64(8) * T.int64(24) + i1_2_init + i1_3_init)
                T.reads()
                T.writes(matmul_intermediate[v_i0, v_i1])
                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                matmul_intermediate[v_i0, v_i1] = T.float32(0.0)
        for k_0, i0_2, i1_2, k_1, i0_3, i1_3 in T.grid(T.int64(128), T.int64(8), T.int64(24), T.int64(6), T.int64(2), T.int64(1)):
            with T.sblock("matmul_update"):
                v_i0 = T.axis.spatial(T.int64(128), i0_0_i1_0_i0_1_i1_1_fused_fused // T.int64(64) * T.int64(32) + i0_0_i1_0_i0_1_i1_1_fused_fused % T.int64(16) // T.int64(8) * T.int64(16) + i0_2 * T.int64(2) + i0_3)
                v_i1 = T.axis.spatial(T.int64(768), i0_0_i1_0_i0_1_i1_1_fused_fused % T.int64(64) // T.int64(16) * T.int64(192) + i0_0_i1_0_i0_1_i1_1_fused_fused % T.int64(8) * T.int64(24) + i1_2 + i1_3)
                v_k = T.axis.reduce(T.int64(768), k_0 * T.int64(6) + k_1)
                T.reads(matmul_intermediate[v_i0, v_i1], lv79[v_i0, v_k], p_m_transformer_h_0_attn_c_proj_weight[v_k, v_i1])
                T.writes(matmul_intermediate[v_i0, v_i1])
                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                matmul_intermediate[v_i0, v_i1] = matmul_intermediate[v_i0, v_i1] + lv79[v_i0, v_k] * p_m_transformer_h_0_attn_c_proj_weight[v_k, v_i1]
        for ax0 in range(T.int64(16)):
            for ax1_fused in T.vectorized(T.int64(24)):
                with T.sblock("T_add"):
                    v_ax0 = T.axis.spatial(T.int64(128), i0_0_i1_0_i0_1_i1_1_fused_fused // T.int64(64) * T.int64(32) + i0_0_i1_0_i0_1_i1_1_fused_fused % T.int64(16) // T.int64(8) * T.int64(16) + ax0)
                    v_ax1 = T.axis.spatial(T.int64(768), i0_0_i1_0_i0_1_i1_1_fused_fused % T.int64(64) // T.int64(16) * T.int64(192) + i0_0_i1_0_i0_1_i1_1_fused_fused % T.int64(8) * T.int64(24) + ax1_fused)
                    T.reads(p_m_transformer_h_0_attn_c_proj_bias[v_ax1], matmul_intermediate[v_ax0, v_ax1])
                    T.writes(T_add_intermediate[v_ax0, v_ax1])
                    T_add_intermediate[v_ax0, v_ax1] = p_m_transformer_h_0_attn_c_proj_bias[v_ax1] + matmul_intermediate[v_ax0, v_ax1]