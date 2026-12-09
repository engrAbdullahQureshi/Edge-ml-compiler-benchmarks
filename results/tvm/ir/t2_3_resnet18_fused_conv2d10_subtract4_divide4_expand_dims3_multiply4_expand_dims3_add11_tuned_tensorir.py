# from tvm.script import tirx as T
# from tvm.tirx.layout import Axis

@T.prim_func(private=True, s_tir=True)
def main(lv67: T.Buffer((T.int64(1), T.int64(256), T.int64(14), T.int64(14)), "float32"), p_layer4_0_downsample_0_weight: T.Buffer((T.int64(512), T.int64(256), T.int64(1), T.int64(1)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(512), T.int64(1), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(512), T.int64(1), T.int64(1)), "float32"), p_layer4_0_downsample_1_weight: T.Buffer((T.int64(512),), "float32"), p_layer4_0_downsample_1_bias: T.Buffer((T.int64(512),), "float32"), T_add_intermediate: T.Buffer((T.int64(1), T.int64(512), T.int64(7), T.int64(7)), "float32")):
    T.func_attr({"tirx.is_scheduled": True, "tirx.noalias": True})
    # with T.sblock("root"):
    conv2d_nchw_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(512), T.int64(7), T.int64(7)))
    for nn_0_ff_0_yy_0_xx_0_fused_fused in T.parallel(T.int64(16)):
        for nn_1, ff_1, yy_1, xx_1 in T.grid(T.int64(1), T.int64(4), T.int64(1), T.int64(1)):
            for nn_2_init, ff_2_init, yy_2_init, xx_2_init, nn_3_init, ff_3_init, yy_3_init in T.grid(T.int64(1), T.int64(1), T.int64(7), T.int64(1), T.int64(1), T.int64(8), T.int64(1)):
                for xx_3_fused_init in T.vectorized(T.int64(7)):
                    with T.sblock("conv2d_nchw_init"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                        v_ff = T.axis.spatial(T.int64(512), nn_0_ff_0_yy_0_xx_0_fused_fused * T.int64(32) + ff_1 * T.int64(8) + ff_2_init * T.int64(8) + ff_3_init)
                        v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2_init + yy_3_init)
                        v_xx = T.axis.spatial(T.int64(7), xx_1 * T.int64(7) + xx_2_init * T.int64(7) + xx_3_fused_init)
                        T.reads()
                        T.writes(conv2d_nchw_intermediate[v_nn, v_ff, v_yy, v_xx])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        conv2d_nchw_intermediate[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
            for rc_0, ry_0, rx_0, nn_2, ff_2, yy_2, xx_2, rc_1, ry_1, rx_1, nn_3, ff_3, yy_3 in T.grid(T.int64(4), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1), T.int64(64), T.int64(1), T.int64(1), T.int64(1), T.int64(8), T.int64(1)):
                for xx_3_fused in T.vectorized(T.int64(7)):
                    with T.sblock("conv2d_nchw_update"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                        v_ff = T.axis.spatial(T.int64(512), nn_0_ff_0_yy_0_xx_0_fused_fused * T.int64(32) + ff_1 * T.int64(8) + ff_2 * T.int64(8) + ff_3)
                        v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2 + yy_3)
                        v_xx = T.axis.spatial(T.int64(7), xx_1 * T.int64(7) + xx_2 * T.int64(7) + xx_3_fused)
                        v_rc = T.axis.reduce(T.int64(256), rc_0 * T.int64(64) + rc_1)
                        v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                        v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                        T.reads(conv2d_nchw_intermediate[v_nn, v_ff, v_yy, v_xx], lv67[v_nn, v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx], p_layer4_0_downsample_0_weight[v_ff, v_rc, v_ry, v_rx])
                        T.writes(conv2d_nchw_intermediate[v_nn, v_ff, v_yy, v_xx])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        conv2d_nchw_intermediate[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw_intermediate[v_nn, v_ff, v_yy, v_xx] + lv67[v_nn, v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx] * p_layer4_0_downsample_0_weight[v_ff, v_rc, v_ry, v_rx]
        for ax0, ax1 in T.grid(T.int64(1), T.int64(32)):
            for ax2_ax3_fused in T.vectorized(T.int64(49)):
                with T.sblock("T_add"):
                    v_ax0 = T.axis.spatial(T.int64(1), ax0)
                    v_ax1 = T.axis.spatial(T.int64(512), nn_0_ff_0_yy_0_xx_0_fused_fused * T.int64(32) + ax1)
                    v_ax2 = T.axis.spatial(T.int64(7), ax2_ax3_fused // T.int64(7))
                    v_ax3 = T.axis.spatial(T.int64(7), ax2_ax3_fused % T.int64(7))
                    T.reads(conv2d_nchw_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)], param_1[v_ax0, v_ax1, T.int64(0), T.int64(0)], p_layer4_0_downsample_1_weight[v_ax1], p_layer4_0_downsample_1_bias[v_ax1])
                    T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = (conv2d_nchw_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] - param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)]) / param_1[v_ax0, v_ax1, T.int64(0), T.int64(0)] * p_layer4_0_downsample_1_weight[v_ax1] + p_layer4_0_downsample_1_bias[v_ax1]