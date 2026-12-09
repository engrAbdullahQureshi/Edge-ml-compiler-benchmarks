# from tvm.script import ir as I
# from tvm.script import tirx as T
# from tvm.tirx.layout import Axis
# from tvm.script import relax as R

@I.ir_module
class Module:
    @T.prim_func(private=True, s_tir=True)
    def add(lv5: T.Buffer((T.int64(128),), "int64"), T_add: T.Buffer((T.int64(128),), "int64")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0 in range(T.int64(128)):
            with T.sblock("T_add"):
                v_ax0 = T.axis.spatial(T.int64(128), ax0)
                T.reads(lv5[v_ax0])
                T.writes(T_add[v_ax0])
                T_add[v_ax0] = lv5[v_ax0]

    @T.prim_func(private=True, s_tir=True)
    def add1(lv4: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32"), lv11: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(768)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv4[v_ax0, v_ax1, v_ax2], lv11[v_ax0, v_ax1, v_ax2])
                T.writes(T_add[v_ax0, v_ax1, v_ax2])
                T_add[v_ax0, v_ax1, v_ax2] = lv4[v_ax0, v_ax1, v_ax2] + lv11[v_ax0, v_ax1, v_ax2]

    @T.prim_func(private=True, s_tir=True)
    def add2(p_m_transformer_h_0_attn_c_attn_bias: T.Buffer((T.int64(2304),), "float32"), lv48: T.Buffer((T.int64(128), T.int64(2304)), "float32"), T_add: T.Buffer((T.int64(128), T.int64(2304)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(128), T.int64(2304)):
            with T.sblock("T_add"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(p_m_transformer_h_0_attn_c_attn_bias[v_ax1], lv48[v_ax0, v_ax1])
                T.writes(T_add[v_ax0, v_ax1])
                T_add[v_ax0, v_ax1] = p_m_transformer_h_0_attn_c_attn_bias[v_ax1] + lv48[v_ax0, v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def add3(lv68: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(128)), "float32"), lv45: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(12), T.int64(128), T.int64(128)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv68[v_ax0, v_ax1, v_ax2, v_ax3], lv45[v_ax0, T.int64(0), v_ax2, v_ax3])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv68[v_ax0, v_ax1, v_ax2, v_ax3] + lv45[v_ax0, T.int64(0), v_ax2, v_ax3]

    @T.prim_func(private=True, s_tir=True)
    def add4(p_m_transformer_h_0_attn_c_proj_bias: T.Buffer((T.int64(768),), "float32"), lv80: T.Buffer((T.int64(128), T.int64(768)), "float32"), T_add: T.Buffer((T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(128), T.int64(768)):
            with T.sblock("T_add"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(p_m_transformer_h_0_attn_c_proj_bias[v_ax1], lv80[v_ax0, v_ax1])
                T.writes(T_add[v_ax0, v_ax1])
                T_add[v_ax0, v_ax1] = p_m_transformer_h_0_attn_c_proj_bias[v_ax1] + lv80[v_ax0, v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def add5(p_m_transformer_h_0_mlp_c_fc_bias: T.Buffer((T.int64(3072),), "float32"), lv86: T.Buffer((T.int64(128), T.int64(3072)), "float32"), T_add: T.Buffer((T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(128), T.int64(3072)):
            with T.sblock("T_add"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(p_m_transformer_h_0_mlp_c_fc_bias[v_ax1], lv86[v_ax0, v_ax1])
                T.writes(T_add[v_ax0, v_ax1])
                T_add[v_ax0, v_ax1] = p_m_transformer_h_0_mlp_c_fc_bias[v_ax1] + lv86[v_ax0, v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def add6(lv88: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32"), lv91: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(3072)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv88[v_ax0, v_ax1, v_ax2], lv91[v_ax0, v_ax1, v_ax2])
                T.writes(T_add[v_ax0, v_ax1, v_ax2])
                T_add[v_ax0, v_ax1, v_ax2] = lv88[v_ax0, v_ax1, v_ax2] + lv91[v_ax0, v_ax1, v_ax2]

    @T.prim_func(private=True, s_tir=True)
    def add7(lv94: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(3072)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv94[v_ax0, v_ax1, v_ax2])
                T.writes(T_add[v_ax0, v_ax1, v_ax2])
                T_add[v_ax0, v_ax1, v_ax2] = lv94[v_ax0, v_ax1, v_ax2] + T.float32(1.0)

    @T.prim_func(private=True, s_tir=True)
    def bitwise_and(lv35: T.Buffer((), "bool"), lv36: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "bool"), T_bitwise_and: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "bool")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(128), T.int64(128)):
            with T.sblock("T_bitwise_and"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv35[()], lv36[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_bitwise_and[v_ax0, v_ax1, v_ax2, v_ax3])
                T_bitwise_and[v_ax0, v_ax1, v_ax2, v_ax3] = T.bitwise_and(lv35[()], lv36[v_ax0, v_ax1, v_ax2, v_ax3])

    @T.prim_func(private=True, s_tir=True)
    def bitwise_and1(lv37: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "bool"), lv40: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "bool"), T_bitwise_and: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "bool")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(128), T.int64(128)):
            with T.sblock("T_bitwise_and"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv37[v_ax0, v_ax1, v_ax2, v_ax3], lv40[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_bitwise_and[v_ax0, v_ax1, v_ax2, v_ax3])
                T_bitwise_and[v_ax0, v_ax1, v_ax2, v_ax3] = T.bitwise_and(lv37[v_ax0, v_ax1, v_ax2, v_ax3], lv40[v_ax0, v_ax1, v_ax2, v_ax3])

    @T.prim_func(private=True, s_tir=True)
    def broadcast_to(lv41: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "bool"), T_broadcast_to: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "bool")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(128), T.int64(128)):
            with T.sblock("T_broadcast_to"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv41[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3])
                T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3] = lv41[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True, s_tir=True)
    def broadcast_to1(lv60: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(64)), "float32"), T_broadcast_to: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(64)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(12), T.int64(128), T.int64(64)):
            with T.sblock("T_broadcast_to"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv60[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3])
                T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3] = lv60[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True, s_tir=True)
    def broadcast_to2(lv61: T.Buffer((T.int64(1), T.int64(12), T.int64(64), T.int64(128)), "float32"), T_broadcast_to: T.Buffer((T.int64(1), T.int64(12), T.int64(64), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(12), T.int64(64), T.int64(128)):
            with T.sblock("T_broadcast_to"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv61[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3])
                T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3] = lv61[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True, s_tir=True)
    def broadcast_to3(lv70: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(128)), "float32"), T_broadcast_to: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(12), T.int64(128), T.int64(128)):
            with T.sblock("T_broadcast_to"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv70[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3])
                T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3] = lv70[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True, s_tir=True)
    def cast(lv: T.Buffer((T.int64(1), T.int64(128)), "int64"), compute: T.Buffer((T.int64(1), T.int64(128)), "int32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1 in T.grid(T.int64(1), T.int64(128)):
            with T.sblock("compute"):
                v_i0, v_i1 = T.axis.remap("SS", [i0, i1])
                T.reads(lv[v_i0, v_i1])
                T.writes(compute[v_i0, v_i1])
                compute[v_i0, v_i1] = T.Cast("int32", lv[v_i0, v_i1])

    @T.prim_func(private=True, s_tir=True)
    def concatenate(lv14: T.Buffer((T.int64(1), T.int64(1)), "int64"), lv7: T.Buffer((T.int64(1), T.int64(128)), "int64"), T_concat: T.Buffer((T.int64(1), T.int64(129)), "int64")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(1), T.int64(129)):
            with T.sblock("T_concat"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv7[v_ax0, v_ax1 - T.int64(1)], lv14[v_ax0, v_ax1])
                T.writes(T_concat[v_ax0, v_ax1])
                T_concat[v_ax0, v_ax1] = T.if_then_else(T.int64(1) <= v_ax1, lv7[v_ax0, v_ax1 - T.int64(1)], lv14[v_ax0, v_ax1])

    @T.prim_func(private=True, s_tir=True)
    def equal(lv38: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(1)), "bool"), lv39: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(128)), "bool"), T_equal: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "bool")):
        T.func_attr({"op_pattern": 1, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(128), T.int64(128)):
            with T.sblock("T_equal"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv38[v_ax0, v_ax1, v_ax2, T.int64(0)], lv39[v_ax0, v_ax1, T.int64(0), v_ax3])
                T.writes(T_equal[v_ax0, v_ax1, v_ax2, v_ax3])
                T_equal[v_ax0, v_ax1, v_ax2, v_ax3] = lv38[v_ax0, v_ax1, v_ax2, T.int64(0)] == lv39[v_ax0, v_ax1, T.int64(0), v_ax3]

    @T.prim_func(private=True, s_tir=True)
    def expand_dims(lv6: T.Buffer((T.int64(128),), "int64"), expand_dims: T.Buffer((T.int64(1), T.int64(128)), "int64")):
        T.func_attr({"op_pattern": 1, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1 in T.grid(T.int64(1), T.int64(128)):
            with T.sblock("expand_dims"):
                v_i0, v_i1 = T.axis.remap("SS", [i0, i1])
                T.reads(lv6[v_i1])
                T.writes(expand_dims[v_i0, v_i1])
                expand_dims[v_i0, v_i1] = lv6[v_i1]

    @T.prim_func(private=True, s_tir=True)
    def expand_dims1(lv21: T.Buffer((T.int64(1),), "int64"), expand_dims: T.Buffer((T.int64(1), T.int64(1)), "int64")):
        T.func_attr({"op_pattern": 1, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1 in T.grid(T.int64(1), T.int64(1)):
            with T.sblock("expand_dims"):
                v_i0, v_i1 = T.axis.remap("SS", [i0, i1])
                T.reads(lv21[v_i0])
                T.writes(expand_dims[v_i0, v_i1])
                expand_dims[v_i0, v_i1] = lv21[v_i0]

    @T.prim_func(private=True, s_tir=True)
    def expand_dims2(lv26: T.Buffer((T.int64(1), T.int64(1)), "int64"), expand_dims: T.Buffer((T.int64(1), T.int64(1), T.int64(1)), "int64")):
        T.func_attr({"op_pattern": 1, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2 in T.grid(T.int64(1), T.int64(1), T.int64(1)):
            with T.sblock("expand_dims"):
                v_i0, v_i1, v_i2 = T.axis.remap("SSS", [i0, i1, i2])
                T.reads(lv26[v_i0, v_i1])
                T.writes(expand_dims[v_i0, v_i1, v_i2])
                expand_dims[v_i0, v_i1, v_i2] = lv26[v_i0, v_i1]

    @T.prim_func(private=True, s_tir=True)
    def expand_dims3(lv27: T.Buffer((T.int64(1), T.int64(1), T.int64(1)), "int64"), expand_dims: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1)), "int64")):
        T.func_attr({"op_pattern": 1, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
            with T.sblock("expand_dims"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv27[v_i0, v_i1, v_i2])
                T.writes(expand_dims[v_i0, v_i1, v_i2, v_i3])
                expand_dims[v_i0, v_i1, v_i2, v_i3] = lv27[v_i0, v_i1, v_i2]

    @T.prim_func(private=True, s_tir=True)
    def expand_dims4(lv29: T.Buffer((T.int64(1), T.int64(128)), "int64"), expand_dims: T.Buffer((T.int64(1), T.int64(1), T.int64(128)), "int64")):
        T.func_attr({"op_pattern": 1, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2 in T.grid(T.int64(1), T.int64(1), T.int64(128)):
            with T.sblock("expand_dims"):
                v_i0, v_i1, v_i2 = T.axis.remap("SSS", [i0, i1, i2])
                T.reads(lv29[v_i0, v_i2])
                T.writes(expand_dims[v_i0, v_i1, v_i2])
                expand_dims[v_i0, v_i1, v_i2] = lv29[v_i0, v_i2]

    @T.prim_func(private=True, s_tir=True)
    def expand_dims5(lv30: T.Buffer((T.int64(1), T.int64(1), T.int64(128)), "int64"), expand_dims: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(1)), "int64")):
        T.func_attr({"op_pattern": 1, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1), T.int64(128), T.int64(1)):
            with T.sblock("expand_dims"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv30[v_i0, v_i1, v_i2])
                T.writes(expand_dims[v_i0, v_i1, v_i2, v_i3])
                expand_dims[v_i0, v_i1, v_i2, v_i3] = lv30[v_i0, v_i1, v_i2]

    @T.prim_func(private=True, s_tir=True)
    def expand_dims6(lv33: T.Buffer((T.int64(1), T.int64(1), T.int64(128)), "int64"), expand_dims: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(128)), "int64")):
        T.func_attr({"op_pattern": 1, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(128)):
            with T.sblock("expand_dims"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv33[v_i0, v_i1, v_i3])
                T.writes(expand_dims[v_i0, v_i1, v_i2, v_i3])
                expand_dims[v_i0, v_i1, v_i2, v_i3] = lv33[v_i0, v_i1, v_i3]

    @T.prim_func(private=True, s_tir=True)
    def full(T_full: T.Buffer((), "bool")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        with T.sblock("T_full"):
            vi = T.axis.spatial(1, T.int64(0))
            T.reads()
            T.writes(T_full[()])
            T_full[()] = T.bool(True)

    @T.prim_func(private=True, s_tir=True)
    def full1(T_full: T.Buffer((), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        with T.sblock("T_full"):
            vi = T.axis.spatial(1, T.int64(0))
            T.reads()
            T.writes(T_full[()])
            T_full[()] = T.float32(0.0)

    @T.prim_func(private=True, s_tir=True)
    def index_tensor(lv20: T.Buffer((T.int64(1), T.int64(128)), "bool"), lv: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1)), "int64"), lv1: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(1)), "int64"), advanced_index: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(1)), "bool")):
        T.func_attr({"op_pattern": 8, "tirx.noalias": True})
        # with T.sblock("root"):
        T_broadcast_to = T.sblock_alloc_buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(1)), "int64")
        T_broadcast_to_1 = T.sblock_alloc_buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(1)), "int64")
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(128), T.int64(1)):
            with T.sblock("T_broadcast_to"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv[v_ax0, v_ax1, T.int64(0), v_ax3])
                T.writes(T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3])
                T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3] = lv[v_ax0, v_ax1, T.int64(0), v_ax3]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(128), T.int64(1)):
            with T.sblock("T_broadcast_to_1"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv1[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_broadcast_to_1[v_ax0, v_ax1, v_ax2, v_ax3])
                T_broadcast_to_1[v_ax0, v_ax1, v_ax2, v_ax3] = lv1[v_ax0, v_ax1, v_ax2, v_ax3]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(128), T.int64(1)):
            with T.sblock("advanced_index"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv20[T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3], T_broadcast_to_1[v_ax0, v_ax1, v_ax2, v_ax3]], T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3], T_broadcast_to_1[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(advanced_index[v_ax0, v_ax1, v_ax2, v_ax3])
                advanced_index[v_ax0, v_ax1, v_ax2, v_ax3] = lv20[T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3], T_broadcast_to_1[v_ax0, v_ax1, v_ax2, v_ax3]]

    @T.prim_func(private=True, s_tir=True)
    def index_tensor1(lv20: T.Buffer((T.int64(1), T.int64(128)), "bool"), lv2: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1)), "int64"), lv3: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(128)), "int64"), advanced_index: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(128)), "bool")):
        T.func_attr({"op_pattern": 8, "tirx.noalias": True})
        # with T.sblock("root"):
        T_broadcast_to = T.sblock_alloc_buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(128)), "int64")
        T_broadcast_to_1 = T.sblock_alloc_buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(128)), "int64")
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(128)):
            with T.sblock("T_broadcast_to"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv2[v_ax0, v_ax1, v_ax2, T.int64(0)])
                T.writes(T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3])
                T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3] = lv2[v_ax0, v_ax1, v_ax2, T.int64(0)]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(128)):
            with T.sblock("T_broadcast_to_1"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv3[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_broadcast_to_1[v_ax0, v_ax1, v_ax2, v_ax3])
                T_broadcast_to_1[v_ax0, v_ax1, v_ax2, v_ax3] = lv3[v_ax0, v_ax1, v_ax2, v_ax3]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(128)):
            with T.sblock("advanced_index"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv20[T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3], T_broadcast_to_1[v_ax0, v_ax1, v_ax2, v_ax3]], T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3], T_broadcast_to_1[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(advanced_index[v_ax0, v_ax1, v_ax2, v_ax3])
                advanced_index[v_ax0, v_ax1, v_ax2, v_ax3] = lv20[T_broadcast_to[v_ax0, v_ax1, v_ax2, v_ax3], T_broadcast_to_1[v_ax0, v_ax1, v_ax2, v_ax3]]

    @T.prim_func(private=True, s_tir=True)
    def layer_norm(lv12: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32"), p_m_transformer_h_0_ln_1_weight: T.Buffer((T.int64(768),), "float32"), p_m_transformer_h_0_ln_1_bias: T.Buffer((T.int64(768),), "float32"), T_layer_norm: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 4, "tirx.noalias": True})
        # with T.sblock("root"):
        lv12_sum = T.sblock_alloc_buffer((T.int64(1), T.int64(128)))
        lv12_mean = T.sblock_alloc_buffer((T.int64(1), T.int64(128)))
        lv12_var_sum = T.sblock_alloc_buffer((T.int64(1), T.int64(128)))
        for ax0, ax1, k2 in T.grid(T.int64(1), T.int64(128), T.int64(768)):
            with T.sblock("lv12_sum"):
                v_ax0, v_ax1, v_k2 = T.axis.remap("SSR", [ax0, ax1, k2])
                T.reads(lv12[v_ax0, v_ax1, v_k2])
                T.writes(lv12_sum[v_ax0, v_ax1])
                with T.init():
                    lv12_sum[v_ax0, v_ax1] = T.float32(0.0)
                lv12_sum[v_ax0, v_ax1] = lv12_sum[v_ax0, v_ax1] + lv12[v_ax0, v_ax1, v_k2]
        for ax0, ax1 in T.grid(T.int64(1), T.int64(128)):
            with T.sblock("lv12_mean"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv12_sum[v_ax0, v_ax1])
                T.writes(lv12_mean[v_ax0, v_ax1])
                lv12_mean[v_ax0, v_ax1] = lv12_sum[v_ax0, v_ax1] / T.float32(768.0)
        for ax0, ax1, k2 in T.grid(T.int64(1), T.int64(128), T.int64(768)):
            with T.sblock("lv12_var_sum"):
                v_ax0, v_ax1, v_k2 = T.axis.remap("SSR", [ax0, ax1, k2])
                T.reads(lv12[v_ax0, v_ax1, v_k2], lv12_mean[v_ax0, v_ax1])
                T.writes(lv12_var_sum[v_ax0, v_ax1])
                with T.init():
                    lv12_var_sum[v_ax0, v_ax1] = T.float32(0.0)
                lv12_var_sum[v_ax0, v_ax1] = lv12_var_sum[v_ax0, v_ax1] + (lv12[v_ax0, v_ax1, v_k2] - lv12_mean[v_ax0, v_ax1]) * (lv12[v_ax0, v_ax1, v_k2] - lv12_mean[v_ax0, v_ax1])
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(768)):
            with T.sblock("T_layer_norm"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv12[v_ax0, v_ax1, v_ax2], lv12_mean[v_ax0, v_ax1], lv12_var_sum[v_ax0, v_ax1], p_m_transformer_h_0_ln_1_weight[v_ax2], p_m_transformer_h_0_ln_1_bias[v_ax2])
                T.writes(T_layer_norm[v_ax0, v_ax1, v_ax2])
                T_layer_norm[v_ax0, v_ax1, v_ax2] = (lv12[v_ax0, v_ax1, v_ax2] - lv12_mean[v_ax0, v_ax1]) * T.rsqrt(lv12_var_sum[v_ax0, v_ax1] / T.float32(768.0) + T.float32(1.0000000000000001e-05)) * p_m_transformer_h_0_ln_1_weight[v_ax2] + p_m_transformer_h_0_ln_1_bias[v_ax2]

    @T.prim_func(private=True, s_tir=True)
    def less_equal(lv34: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(128)), "int64"), lv31: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(1)), "int64"), T_less_equal: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "bool")):
        T.func_attr({"op_pattern": 1, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(128), T.int64(128)):
            with T.sblock("T_less_equal"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv34[v_ax0, v_ax1, T.int64(0), v_ax3], lv31[v_ax0, v_ax1, v_ax2, T.int64(0)])
                T.writes(T_less_equal[v_ax0, v_ax1, v_ax2, v_ax3])
                T_less_equal[v_ax0, v_ax1, v_ax2, v_ax3] = lv34[v_ax0, v_ax1, T.int64(0), v_ax3] <= lv31[v_ax0, v_ax1, v_ax2, T.int64(0)]

    @T.prim_func(private=True, s_tir=True)
    def matmul(lv47: T.Buffer((T.int64(128), T.int64(768)), "float32"), p_m_transformer_h_0_attn_c_attn_weight: T.Buffer((T.int64(768), T.int64(2304)), "float32"), matmul: T.Buffer((T.int64(128), T.int64(2304)), "float32")):
        T.func_attr({"op_pattern": 4, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, k in T.grid(T.int64(128), T.int64(2304), T.int64(768)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_k = T.axis.remap("SSR", [i0, i1, k])
                T.reads(lv47[v_i0, v_k], p_m_transformer_h_0_attn_c_attn_weight[v_k, v_i1])
                T.writes(matmul[v_i0, v_i1])
                with T.init():
                    matmul[v_i0, v_i1] = T.float32(0.0)
                matmul[v_i0, v_i1] = matmul[v_i0, v_i1] + lv47[v_i0, v_k] * p_m_transformer_h_0_attn_c_attn_weight[v_k, v_i1]

    @T.prim_func(private=True, s_tir=True)
    def matmul1(lv63: T.Buffer((T.int64(12), T.int64(128), T.int64(64)), "float32"), lv65: T.Buffer((T.int64(12), T.int64(64), T.int64(128)), "float32"), matmul: T.Buffer((T.int64(12), T.int64(128), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 4, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, k in T.grid(T.int64(12), T.int64(128), T.int64(128), T.int64(64)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_i2, v_k = T.axis.remap("SSSR", [i0, i1, i2, k])
                T.reads(lv63[v_i0, v_i1, v_k], lv65[v_i0, v_k, v_i2])
                T.writes(matmul[v_i0, v_i1, v_i2])
                with T.init():
                    matmul[v_i0, v_i1, v_i2] = T.float32(0.0)
                matmul[v_i0, v_i1, v_i2] = matmul[v_i0, v_i1, v_i2] + lv63[v_i0, v_i1, v_k] * lv65[v_i0, v_k, v_i2]

    @T.prim_func(private=True, s_tir=True)
    def matmul2(lv72: T.Buffer((T.int64(12), T.int64(128), T.int64(128)), "float32"), lv74: T.Buffer((T.int64(12), T.int64(128), T.int64(64)), "float32"), matmul: T.Buffer((T.int64(12), T.int64(128), T.int64(64)), "float32")):
        T.func_attr({"op_pattern": 4, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, k in T.grid(T.int64(12), T.int64(128), T.int64(64), T.int64(128)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_i2, v_k = T.axis.remap("SSSR", [i0, i1, i2, k])
                T.reads(lv72[v_i0, v_i1, v_k], lv74[v_i0, v_k, v_i2])
                T.writes(matmul[v_i0, v_i1, v_i2])
                with T.init():
                    matmul[v_i0, v_i1, v_i2] = T.float32(0.0)
                matmul[v_i0, v_i1, v_i2] = matmul[v_i0, v_i1, v_i2] + lv72[v_i0, v_i1, v_k] * lv74[v_i0, v_k, v_i2]

    @T.prim_func(private=True, s_tir=True)
    def matmul3(lv79: T.Buffer((T.int64(128), T.int64(768)), "float32"), p_m_transformer_h_0_attn_c_proj_weight: T.Buffer((T.int64(768), T.int64(768)), "float32"), matmul: T.Buffer((T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 4, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, k in T.grid(T.int64(128), T.int64(768), T.int64(768)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_k = T.axis.remap("SSR", [i0, i1, k])
                T.reads(lv79[v_i0, v_k], p_m_transformer_h_0_attn_c_proj_weight[v_k, v_i1])
                T.writes(matmul[v_i0, v_i1])
                with T.init():
                    matmul[v_i0, v_i1] = T.float32(0.0)
                matmul[v_i0, v_i1] = matmul[v_i0, v_i1] + lv79[v_i0, v_k] * p_m_transformer_h_0_attn_c_proj_weight[v_k, v_i1]

    @T.prim_func(private=True, s_tir=True)
    def matmul4(lv85: T.Buffer((T.int64(128), T.int64(768)), "float32"), p_m_transformer_h_0_mlp_c_fc_weight: T.Buffer((T.int64(768), T.int64(3072)), "float32"), matmul: T.Buffer((T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 4, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, k in T.grid(T.int64(128), T.int64(3072), T.int64(768)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_k = T.axis.remap("SSR", [i0, i1, k])
                T.reads(lv85[v_i0, v_k], p_m_transformer_h_0_mlp_c_fc_weight[v_k, v_i1])
                T.writes(matmul[v_i0, v_i1])
                with T.init():
                    matmul[v_i0, v_i1] = T.float32(0.0)
                matmul[v_i0, v_i1] = matmul[v_i0, v_i1] + lv85[v_i0, v_k] * p_m_transformer_h_0_mlp_c_fc_weight[v_k, v_i1]

    @T.prim_func(private=True, s_tir=True)
    def matmul5(lv97: T.Buffer((T.int64(128), T.int64(3072)), "float32"), p_m_transformer_h_0_mlp_c_proj_weight: T.Buffer((T.int64(3072), T.int64(768)), "float32"), matmul: T.Buffer((T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 4, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, k in T.grid(T.int64(128), T.int64(768), T.int64(3072)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_k = T.axis.remap("SSR", [i0, i1, k])
                T.reads(lv97[v_i0, v_k], p_m_transformer_h_0_mlp_c_proj_weight[v_k, v_i1])
                T.writes(matmul[v_i0, v_i1])
                with T.init():
                    matmul[v_i0, v_i1] = T.float32(0.0)
                matmul[v_i0, v_i1] = matmul[v_i0, v_i1] + lv97[v_i0, v_k] * p_m_transformer_h_0_mlp_c_proj_weight[v_k, v_i1]

    @T.prim_func(private=True, s_tir=True)
    def matmul6(lv721: T.Buffer((T.int64(128), T.int64(768)), "float32"), lv720: T.Buffer((T.int64(768), T.int64(50257)), "float32"), matmul: T.Buffer((T.int64(128), T.int64(50257)), "float32")):
        T.func_attr({"op_pattern": 4, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, k in T.grid(T.int64(128), T.int64(50257), T.int64(768)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_k = T.axis.remap("SSR", [i0, i1, k])
                T.reads(lv721[v_i0, v_k], lv720[v_k, v_i1])
                T.writes(matmul[v_i0, v_i1])
                with T.init():
                    matmul[v_i0, v_i1] = T.float32(0.0)
                matmul[v_i0, v_i1] = matmul[v_i0, v_i1] + lv721[v_i0, v_k] * lv720[v_k, v_i1]

    @T.prim_func(private=True, s_tir=True)
    def multiply(lv67: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(128)), "float32"), T_multiply: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(12), T.int64(128), T.int64(128)):
            with T.sblock("T_multiply"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv67[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_multiply[v_ax0, v_ax1, v_ax2, v_ax3])
                T_multiply[v_ax0, v_ax1, v_ax2, v_ax3] = lv67[v_ax0, v_ax1, v_ax2, v_ax3] * T.float32(0.125)

    @T.prim_func(private=True, s_tir=True)
    def multiply1(lv88: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32"), T_multiply: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(3072)):
            with T.sblock("T_multiply"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv88[v_ax0, v_ax1, v_ax2])
                T.writes(T_multiply[v_ax0, v_ax1, v_ax2])
                T_multiply[v_ax0, v_ax1, v_ax2] = lv88[v_ax0, v_ax1, v_ax2] * T.float32(0.5)

    @T.prim_func(private=True, s_tir=True)
    def multiply2(lv90: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32"), T_multiply: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(3072)):
            with T.sblock("T_multiply"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv90[v_ax0, v_ax1, v_ax2])
                T.writes(T_multiply[v_ax0, v_ax1, v_ax2])
                T_multiply[v_ax0, v_ax1, v_ax2] = lv90[v_ax0, v_ax1, v_ax2] * T.float32(0.044714998453855515)

    @T.prim_func(private=True, s_tir=True)
    def multiply3(lv92: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32"), T_multiply: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(3072)):
            with T.sblock("T_multiply"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv92[v_ax0, v_ax1, v_ax2])
                T.writes(T_multiply[v_ax0, v_ax1, v_ax2])
                T_multiply[v_ax0, v_ax1, v_ax2] = lv92[v_ax0, v_ax1, v_ax2] * T.float32(0.79788458347320557)

    @T.prim_func(private=True, s_tir=True)
    def multiply4(lv89: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32"), lv95: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32"), T_multiply: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(3072)):
            with T.sblock("T_multiply"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv89[v_ax0, v_ax1, v_ax2], lv95[v_ax0, v_ax1, v_ax2])
                T.writes(T_multiply[v_ax0, v_ax1, v_ax2])
                T_multiply[v_ax0, v_ax1, v_ax2] = lv89[v_ax0, v_ax1, v_ax2] * lv95[v_ax0, v_ax1, v_ax2]

    @T.prim_func(private=True, s_tir=True)
    def not_equal(lv18: T.Buffer((T.int64(1), T.int64(128)), "int64"), T_not_equal: T.Buffer((T.int64(1), T.int64(128)), "bool")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(1), T.int64(128)):
            with T.sblock("T_not_equal"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv18[v_ax0, v_ax1])
                T.writes(T_not_equal[v_ax0, v_ax1])
                T_not_equal[v_ax0, v_ax1] = lv18[v_ax0, v_ax1] != T.int64(1)

    @T.prim_func(private=True, s_tir=True)
    def power(lv88: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32"), T_power: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(3072)):
            with T.sblock("T_power"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv88[v_ax0, v_ax1, v_ax2])
                T.writes(T_power[v_ax0, v_ax1, v_ax2])
                T_power[v_ax0, v_ax1, v_ax2] = T.pow(lv88[v_ax0, v_ax1, v_ax2], T.float32(3.0))

    @T.prim_func(private=True, s_tir=True)
    def reshape(input_ids: T.Buffer((T.int64(1), T.int64(128)), "int64"), T_reshape: T.Buffer((T.int64(1), T.int64(128)), "int64")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(1), T.int64(128)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(input_ids[T.int64(0), v_ax1 % T.int64(128)])
                T.writes(T_reshape[v_ax0, v_ax1])
                T_reshape[v_ax0, v_ax1] = input_ids[T.int64(0), v_ax1 % T.int64(128)]

    @T.prim_func(private=True, s_tir=True)
    def reshape1(lv1: T.Buffer((T.int64(1), T.int64(128)), "int32"), T_reshape: T.Buffer((T.int64(128),), "int32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0 in range(T.int64(128)):
            with T.sblock("T_reshape"):
                v_ax0 = T.axis.spatial(T.int64(128), ax0)
                T.reads(lv1[T.int64(0), v_ax0 % T.int64(128)])
                T.writes(T_reshape[v_ax0])
                T_reshape[v_ax0] = lv1[T.int64(0), v_ax0 % T.int64(128)]

    @T.prim_func(private=True, s_tir=True)
    def reshape10(lv75: T.Buffer((T.int64(12), T.int64(128), T.int64(64)), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(64)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(12), T.int64(128), T.int64(64)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv75[((v_ax3 // T.int64(64) + v_ax2) // T.int64(128) + v_ax1) % T.int64(12), (v_ax3 // T.int64(64) + v_ax2) % T.int64(128), v_ax3 % T.int64(64)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = lv75[((v_ax3 // T.int64(64) + v_ax2) // T.int64(128) + v_ax1) % T.int64(12), (v_ax3 // T.int64(64) + v_ax2) % T.int64(128), v_ax3 % T.int64(64)]

    @T.prim_func(private=True, s_tir=True)
    def reshape11(lv77: T.Buffer((T.int64(1), T.int64(128), T.int64(12), T.int64(64)), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(768)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv77[T.int64(0), (v_ax2 // T.int64(768) + v_ax1) % T.int64(128), v_ax2 % T.int64(768) // T.int64(64), v_ax2 % T.int64(64)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2])
                T_reshape[v_ax0, v_ax1, v_ax2] = lv77[T.int64(0), (v_ax2 // T.int64(768) + v_ax1) % T.int64(128), v_ax2 % T.int64(768) // T.int64(64), v_ax2 % T.int64(64)]

    @T.prim_func(private=True, s_tir=True)
    def reshape12(lv87: T.Buffer((T.int64(128), T.int64(3072)), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(3072)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv87[(v_ax2 // T.int64(3072) + v_ax1) % T.int64(128), v_ax2 % T.int64(3072)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2])
                T_reshape[v_ax0, v_ax1, v_ax2] = lv87[(v_ax2 // T.int64(3072) + v_ax1) % T.int64(128), v_ax2 % T.int64(3072)]

    @T.prim_func(private=True, s_tir=True)
    def reshape13(lv96: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32"), T_reshape: T.Buffer((T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(128), T.int64(3072)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv96[T.int64(0), (v_ax1 // T.int64(3072) + v_ax0) % T.int64(128), v_ax1 % T.int64(3072)])
                T.writes(T_reshape[v_ax0, v_ax1])
                T_reshape[v_ax0, v_ax1] = lv96[T.int64(0), (v_ax1 // T.int64(3072) + v_ax0) % T.int64(128), v_ax1 % T.int64(3072)]

    @T.prim_func(private=True, s_tir=True)
    def reshape14(lv718: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(768)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv718[T.int64(0), (v_ax2 // T.int64(768) + v_ax1) % T.int64(128), v_ax2 % T.int64(768)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2])
                T_reshape[v_ax0, v_ax1, v_ax2] = lv718[T.int64(0), (v_ax2 // T.int64(768) + v_ax1) % T.int64(128), v_ax2 % T.int64(768)]

    @T.prim_func(private=True, s_tir=True)
    def reshape15(lv722: T.Buffer((T.int64(128), T.int64(50257)), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(128), T.int64(50257)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(50257)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv722[(v_ax2 // T.int64(50257) + v_ax1) % T.int64(128), v_ax2 % T.int64(50257)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2])
                T_reshape[v_ax0, v_ax1, v_ax2] = lv722[(v_ax2 // T.int64(50257) + v_ax1) % T.int64(128), v_ax2 % T.int64(50257)]

    @T.prim_func(private=True, s_tir=True)
    def reshape2(lv3: T.Buffer((T.int64(128), T.int64(768)), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(768)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv3[(v_ax2 // T.int64(768) + v_ax1) % T.int64(128), v_ax2 % T.int64(768)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2])
                T_reshape[v_ax0, v_ax1, v_ax2] = lv3[(v_ax2 // T.int64(768) + v_ax1) % T.int64(128), v_ax2 % T.int64(768)]

    @T.prim_func(private=True, s_tir=True)
    def reshape3(lv46: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32"), T_reshape: T.Buffer((T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(128), T.int64(768)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv46[T.int64(0), (v_ax1 // T.int64(768) + v_ax0) % T.int64(128), v_ax1 % T.int64(768)])
                T.writes(T_reshape[v_ax0, v_ax1])
                T_reshape[v_ax0, v_ax1] = lv46[T.int64(0), (v_ax1 // T.int64(768) + v_ax0) % T.int64(128), v_ax1 % T.int64(768)]

    @T.prim_func(private=True, s_tir=True)
    def reshape4(lv49: T.Buffer((T.int64(128), T.int64(2304)), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(128), T.int64(2304)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(2304)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv49[(v_ax2 // T.int64(2304) + v_ax1) % T.int64(128), v_ax2 % T.int64(2304)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2])
                T_reshape[v_ax0, v_ax1, v_ax2] = lv49[(v_ax2 // T.int64(2304) + v_ax1) % T.int64(128), v_ax2 % T.int64(2304)]

    @T.prim_func(private=True, s_tir=True)
    def reshape5(lv53: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(128), T.int64(12), T.int64(64)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(128), T.int64(12), T.int64(64)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv53[T.int64(0), ((v_ax2 * T.int64(64) + v_ax3) // T.int64(768) + v_ax1) % T.int64(128), (v_ax2 * T.int64(64) + v_ax3) % T.int64(768)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = lv53[T.int64(0), ((v_ax2 * T.int64(64) + v_ax3) // T.int64(768) + v_ax1) % T.int64(128), (v_ax2 * T.int64(64) + v_ax3) % T.int64(768)]

    @T.prim_func(private=True, s_tir=True)
    def reshape6(lv62: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(64)), "float32"), T_reshape: T.Buffer((T.int64(12), T.int64(128), T.int64(64)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(12), T.int64(128), T.int64(64)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv62[T.int64(0), ((v_ax2 // T.int64(64) + v_ax1) // T.int64(128) + v_ax0) % T.int64(12), (v_ax2 // T.int64(64) + v_ax1) % T.int64(128), v_ax2 % T.int64(64)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2])
                T_reshape[v_ax0, v_ax1, v_ax2] = lv62[T.int64(0), ((v_ax2 // T.int64(64) + v_ax1) // T.int64(128) + v_ax0) % T.int64(12), (v_ax2 // T.int64(64) + v_ax1) % T.int64(128), v_ax2 % T.int64(64)]

    @T.prim_func(private=True, s_tir=True)
    def reshape7(lv64: T.Buffer((T.int64(1), T.int64(12), T.int64(64), T.int64(128)), "float32"), T_reshape: T.Buffer((T.int64(12), T.int64(64), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(12), T.int64(64), T.int64(128)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv64[T.int64(0), ((v_ax2 // T.int64(128) + v_ax1) // T.int64(64) + v_ax0) % T.int64(12), (v_ax2 // T.int64(128) + v_ax1) % T.int64(64), v_ax2 % T.int64(128)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2])
                T_reshape[v_ax0, v_ax1, v_ax2] = lv64[T.int64(0), ((v_ax2 // T.int64(128) + v_ax1) // T.int64(64) + v_ax0) % T.int64(12), (v_ax2 // T.int64(128) + v_ax1) % T.int64(64), v_ax2 % T.int64(128)]

    @T.prim_func(private=True, s_tir=True)
    def reshape8(lv66: T.Buffer((T.int64(12), T.int64(128), T.int64(128)), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(12), T.int64(128), T.int64(128)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv66[((v_ax3 // T.int64(128) + v_ax2) // T.int64(128) + v_ax1) % T.int64(12), (v_ax3 // T.int64(128) + v_ax2) % T.int64(128), v_ax3 % T.int64(128)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = lv66[((v_ax3 // T.int64(128) + v_ax2) // T.int64(128) + v_ax1) % T.int64(12), (v_ax3 // T.int64(128) + v_ax2) % T.int64(128), v_ax3 % T.int64(128)]

    @T.prim_func(private=True, s_tir=True)
    def reshape9(lv71: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(128)), "float32"), T_reshape: T.Buffer((T.int64(12), T.int64(128), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(12), T.int64(128), T.int64(128)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv71[T.int64(0), ((v_ax2 // T.int64(128) + v_ax1) // T.int64(128) + v_ax0) % T.int64(12), (v_ax2 // T.int64(128) + v_ax1) % T.int64(128), v_ax2 % T.int64(128)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2])
                T_reshape[v_ax0, v_ax1, v_ax2] = lv71[T.int64(0), ((v_ax2 // T.int64(128) + v_ax1) // T.int64(128) + v_ax0) % T.int64(12), (v_ax2 // T.int64(128) + v_ax1) % T.int64(128), v_ax2 % T.int64(128)]

    @T.prim_func(private=True, s_tir=True)
    def softmax(lv69: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(128)), "float32"), T_softmax_norm: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 4, "tirx.noalias": True})
        # with T.sblock("root"):
        T_softmax_maxelem = T.sblock_alloc_buffer((T.int64(1), T.int64(12), T.int64(128)))
        T_softmax_exp = T.sblock_alloc_buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(128)))
        T_softmax_expsum = T.sblock_alloc_buffer((T.int64(1), T.int64(12), T.int64(128)))
        for i0, i1, i2, k in T.grid(T.int64(1), T.int64(12), T.int64(128), T.int64(128)):
            with T.sblock("T_softmax_maxelem"):
                v_i0, v_i1, v_i2, v_k = T.axis.remap("SSSR", [i0, i1, i2, k])
                T.reads(lv69[v_i0, v_i1, v_i2, v_k])
                T.writes(T_softmax_maxelem[v_i0, v_i1, v_i2])
                with T.init():
                    T_softmax_maxelem[v_i0, v_i1, v_i2] = T.float32(-340282346638528859811704183484516925440.0)
                T_softmax_maxelem[v_i0, v_i1, v_i2] = T.max(T_softmax_maxelem[v_i0, v_i1, v_i2], lv69[v_i0, v_i1, v_i2, v_k])
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(12), T.int64(128), T.int64(128)):
            with T.sblock("T_softmax_exp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv69[v_i0, v_i1, v_i2, v_i3], T_softmax_maxelem[v_i0, v_i1, v_i2])
                T.writes(T_softmax_exp[v_i0, v_i1, v_i2, v_i3])
                T_softmax_exp[v_i0, v_i1, v_i2, v_i3] = T.exp(lv69[v_i0, v_i1, v_i2, v_i3] - T_softmax_maxelem[v_i0, v_i1, v_i2])
        for i0, i1, i2, k in T.grid(T.int64(1), T.int64(12), T.int64(128), T.int64(128)):
            with T.sblock("T_softmax_expsum"):
                v_i0, v_i1, v_i2, v_k = T.axis.remap("SSSR", [i0, i1, i2, k])
                T.reads(T_softmax_exp[v_i0, v_i1, v_i2, v_k])
                T.writes(T_softmax_expsum[v_i0, v_i1, v_i2])
                with T.init():
                    T_softmax_expsum[v_i0, v_i1, v_i2] = T.float32(0.0)
                T_softmax_expsum[v_i0, v_i1, v_i2] = T_softmax_expsum[v_i0, v_i1, v_i2] + T_softmax_exp[v_i0, v_i1, v_i2, v_k]
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(12), T.int64(128), T.int64(128)):
            with T.sblock("T_softmax_norm"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_softmax_exp[v_i0, v_i1, v_i2, v_i3], T_softmax_expsum[v_i0, v_i1, v_i2])
                T.writes(T_softmax_norm[v_i0, v_i1, v_i2, v_i3])
                T.sblock_attr({"axis": 3})
                T_softmax_norm[v_i0, v_i1, v_i2, v_i3] = T_softmax_exp[v_i0, v_i1, v_i2, v_i3] / T_softmax_expsum[v_i0, v_i1, v_i2]

    @T.prim_func(private=True, s_tir=True)
    def split(lv50: T.Buffer((T.int64(1), T.int64(128), T.int64(2304)), "float32"), T_split: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32"), T_split_1: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32"), T_split_2: T.Buffer((T.int64(1), T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(768)):
            with T.sblock("T_split"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv50[v_ax0, v_ax1, v_ax2])
                T.writes(T_split[v_ax0, v_ax1, v_ax2])
                T_split[v_ax0, v_ax1, v_ax2] = lv50[v_ax0, v_ax1, v_ax2]
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(768)):
            with T.sblock("T_split_1"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv50[v_ax0, v_ax1, v_ax2 + T.int64(768)])
                T.writes(T_split_1[v_ax0, v_ax1, v_ax2])
                T_split_1[v_ax0, v_ax1, v_ax2] = lv50[v_ax0, v_ax1, v_ax2 + T.int64(768)]
        for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(128), T.int64(768)):
            with T.sblock("T_split_2"):
                v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                T.reads(lv50[v_ax0, v_ax1, v_ax2 + T.int64(1536)])
                T.writes(T_split_2[v_ax0, v_ax1, v_ax2])
                T_split_2[v_ax0, v_ax1, v_ax2] = lv50[v_ax0, v_ax1, v_ax2 + T.int64(1536)]

    @T.prim_func(private=True, s_tir=True)
    def strided_slice(lv7: T.Buffer((T.int64(1), T.int64(128)), "int64"), T_strided_slice_with_axes: T.Buffer((T.int64(1), T.int64(1)), "int64")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(1), T.int64(1)):
            with T.sblock("T_strided_slice_with_axes"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv7[v_ax0, v_ax1])
                T.writes(T_strided_slice_with_axes[v_ax0, v_ax1])
                T_strided_slice_with_axes[v_ax0, v_ax1] = lv7[v_ax0, v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def strided_slice1(lv15: T.Buffer((T.int64(1), T.int64(129)), "int64"), T_strided_slice_with_axes: T.Buffer((T.int64(1), T.int64(128)), "int64")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(1), T.int64(128)):
            with T.sblock("T_strided_slice_with_axes"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv15[v_ax0, v_ax1])
                T.writes(T_strided_slice_with_axes[v_ax0, v_ax1])
                T_strided_slice_with_axes[v_ax0, v_ax1] = lv15[v_ax0, v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def strided_slice2(lv15: T.Buffer((T.int64(1), T.int64(129)), "int64"), T_strided_slice_with_axes: T.Buffer((T.int64(1), T.int64(128)), "int64")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(1), T.int64(128)):
            with T.sblock("T_strided_slice_with_axes"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv15[v_ax0, v_ax1 + T.int64(1)])
                T.writes(T_strided_slice_with_axes[v_ax0, v_ax1])
                T_strided_slice_with_axes[v_ax0, v_ax1] = lv15[v_ax0, v_ax1 + T.int64(1)]

    @T.prim_func(private=True, s_tir=True)
    def subtract(lv13: T.Buffer((T.int64(1), T.int64(1)), "int64"), T_subtract: T.Buffer((T.int64(1), T.int64(1)), "int64")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(1), T.int64(1)):
            with T.sblock("T_subtract"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv13[v_ax0, v_ax1])
                T.writes(T_subtract[v_ax0, v_ax1])
                T_subtract[v_ax0, v_ax1] = lv13[v_ax0, v_ax1] - T.int64(1)

    @T.prim_func(private=True, s_tir=True)
    def subtract1(lv17: T.Buffer((T.int64(1), T.int64(128)), "int64"), lv16: T.Buffer((T.int64(1), T.int64(128)), "int64"), T_subtract: T.Buffer((T.int64(1), T.int64(128)), "int64")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(1), T.int64(128)):
            with T.sblock("T_subtract"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv17[v_ax0, v_ax1], lv16[v_ax0, v_ax1])
                T.writes(T_subtract[v_ax0, v_ax1])
                T_subtract[v_ax0, v_ax1] = lv17[v_ax0, v_ax1] - lv16[v_ax0, v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def take(p_m_lm_head_weight: T.Buffer((T.int64(50257), T.int64(768)), "float32"), lv2: T.Buffer((T.int64(128),), "int32"), T_take: T.Buffer((T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 8, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(128), T.int64(768)):
            with T.sblock("T_take"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(p_m_lm_head_weight[lv2[v_ax0], v_ax1], lv2[v_ax0])
                T.writes(T_take[v_ax0, v_ax1])
                T_take[v_ax0, v_ax1] = p_m_lm_head_weight[lv2[v_ax0], v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def take1(p_m_transformer_wpe_weight: T.Buffer((T.int64(1024), T.int64(768)), "float32"), lv9: T.Buffer((T.int64(128),), "int32"), T_take: T.Buffer((T.int64(128), T.int64(768)), "float32")):
        T.func_attr({"op_pattern": 8, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(128), T.int64(768)):
            with T.sblock("T_take"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(p_m_transformer_wpe_weight[lv9[v_ax0], v_ax1], lv9[v_ax0])
                T.writes(T_take[v_ax0, v_ax1])
                T_take[v_ax0, v_ax1] = p_m_transformer_wpe_weight[lv9[v_ax0], v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def tir_tanh(lv93: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32"), compute: T.Buffer((T.int64(1), T.int64(128), T.int64(3072)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2 in T.grid(T.int64(1), T.int64(128), T.int64(3072)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2 = T.axis.remap("SSS", [i0, i1, i2])
                T.reads(lv93[v_i0, v_i1, v_i2])
                T.writes(compute[v_i0, v_i1, v_i2])
                compute[v_i0, v_i1, v_i2] = T.tanh(lv93[v_i0, v_i1, v_i2])

    @T.prim_func(private=True, s_tir=True)
    def transpose(lv55: T.Buffer((T.int64(1), T.int64(128), T.int64(12), T.int64(64)), "float32"), T_transpose: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(64)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(12), T.int64(128), T.int64(64)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv55[v_ax0, v_ax2, v_ax1, v_ax3])
                T.writes(T_transpose[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose[v_ax0, v_ax1, v_ax2, v_ax3] = lv55[v_ax0, v_ax2, v_ax1, v_ax3]

    @T.prim_func(private=True, s_tir=True)
    def transpose1(lv56: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(64)), "float32"), T_transpose: T.Buffer((T.int64(1), T.int64(12), T.int64(64), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(12), T.int64(64), T.int64(128)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv56[v_ax0, v_ax1, v_ax3, v_ax2])
                T.writes(T_transpose[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose[v_ax0, v_ax1, v_ax2, v_ax3] = lv56[v_ax0, v_ax1, v_ax3, v_ax2]

    @T.prim_func(private=True, s_tir=True)
    def transpose2(lv76: T.Buffer((T.int64(1), T.int64(12), T.int64(128), T.int64(64)), "float32"), T_transpose: T.Buffer((T.int64(1), T.int64(128), T.int64(12), T.int64(64)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(128), T.int64(12), T.int64(64)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv76[v_ax0, v_ax2, v_ax1, v_ax3])
                T.writes(T_transpose[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose[v_ax0, v_ax1, v_ax2, v_ax3] = lv76[v_ax0, v_ax2, v_ax1, v_ax3]

    @T.prim_func(private=True, s_tir=True)
    def transpose3(p_m_lm_head_weight: T.Buffer((T.int64(50257), T.int64(768)), "float32"), T_transpose: T.Buffer((T.int64(768), T.int64(50257)), "float32")):
        T.func_attr({"op_pattern": 2, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(768), T.int64(50257)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(p_m_lm_head_weight[v_ax1, v_ax0])
                T.writes(T_transpose[v_ax0, v_ax1])
                T_transpose[v_ax0, v_ax1] = p_m_lm_head_weight[v_ax1, v_ax0]

    @T.prim_func(private=True, s_tir=True)
    def where(lv42: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "bool"), lv43: T.Buffer((), "float32"), lv44: T.Buffer((), "float32"), T_where: T.Buffer((T.int64(1), T.int64(1), T.int64(128), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 0, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(128), T.int64(128)):
            with T.sblock("T_where"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv42[v_ax0, v_ax1, v_ax2, v_ax3], lv43[()], lv44[()])
                T.writes(T_where[v_ax0, v_ax1, v_ax2, v_ax3])
                T_where[v_ax0, v_ax1, v_ax2, v_ax3] = T.Select(T.int64(0) < T.Cast("int64", lv42[v_ax0, v_ax1, v_ax2, v_ax3]), lv43[()], lv44[()])

    @R.function
    def main(input_ids: R.Tensor((1, 128), dtype="int64"), p_m_transformer_wte_weight: R.Tensor((50257, 768), dtype="float32"), p_m_transformer_wpe_weight: R.Tensor((1024, 768), dtype="float32"), p_m_transformer_h_0_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_0_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_0_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_0_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_0_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_0_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_0_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_0_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_0_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_0_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_0_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_0_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_1_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_1_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_1_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_1_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_1_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_1_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_2_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_2_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_2_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_2_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_2_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_2_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_3_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_3_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_3_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_3_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_3_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_3_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_4_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_4_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_4_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_4_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_4_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_4_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_5_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_5_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_5_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_5_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_5_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_5_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_6_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_6_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_6_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_6_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_6_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_6_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_7_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_7_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_7_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_7_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_7_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_7_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_8_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_8_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_8_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_8_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_8_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_8_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_9_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_9_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_9_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_9_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_9_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_9_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_10_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_10_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_10_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_10_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_10_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_10_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_11_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_11_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_11_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_11_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_11_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_11_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_ln_f_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_ln_f_bias: R.Tensor((768,), dtype="float32"), p_m_lm_head_weight: R.Tensor((50257, 768), dtype="float32")) -> R.Tuple(R.Tensor((1, 128, 50257), dtype="float32")):
        R.func_attr({"num_input": 1})
        cls = Module
        with R.dataflow():
            lv = R.call_tir(cls.reshape, (input_ids,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv1 = R.call_tir(cls.cast, (lv,), out_sinfo=R.Tensor((1, 128), dtype="int32"))
            lv2 = R.call_tir(cls.reshape1, (lv1,), out_sinfo=R.Tensor((128,), dtype="int32"))
            lv3 = R.call_tir(cls.take, (p_m_lm_head_weight, lv2), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv4 = R.call_tir(cls.reshape2, (lv3,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv5: R.Tensor((128,), dtype="int64") = metadata["relax.expr.Constant"][0]
            lv6 = R.call_tir(cls.add, (lv5,), out_sinfo=R.Tensor((128,), dtype="int64"))
            lv7 = R.call_tir(cls.expand_dims, (lv6,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv8 = R.call_tir(cls.cast, (lv7,), out_sinfo=R.Tensor((1, 128), dtype="int32"))
            lv9 = R.call_tir(cls.reshape1, (lv8,), out_sinfo=R.Tensor((128,), dtype="int32"))
            lv10 = R.call_tir(cls.take1, (p_m_transformer_wpe_weight, lv9), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv11 = R.call_tir(cls.reshape2, (lv10,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv12 = R.call_tir(cls.add1, (lv4, lv11), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv13 = R.call_tir(cls.strided_slice, (lv7,), out_sinfo=R.Tensor((1, 1), dtype="int64"))
            lv14 = R.call_tir(cls.subtract, (lv13,), out_sinfo=R.Tensor((1, 1), dtype="int64"))
            lv15 = R.call_tir(cls.concatenate, (lv14, lv7), out_sinfo=R.Tensor((1, 129), dtype="int64"))
            lv16 = R.call_tir(cls.strided_slice1, (lv15,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv17 = R.call_tir(cls.strided_slice2, (lv15,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv18 = R.call_tir(cls.subtract1, (lv17, lv16), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv19 = R.call_tir(cls.not_equal, (lv18,), out_sinfo=R.Tensor((1, 128), dtype="bool"))
            lv20: R.Tensor((1, 128), dtype="bool") = R.cumsum(lv19, axis=-1, dtype="void", exclusive=False)
            lv21: R.Tensor((1,), dtype="int64") = metadata["relax.expr.Constant"][1]
            lv22: R.Tensor((128,), dtype="int64") = metadata["relax.expr.Constant"][2]
            lv23 = R.call_tir(cls.add, (lv22,), out_sinfo=R.Tensor((128,), dtype="int64"))
            lv24: R.Tensor((128,), dtype="int64") = metadata["relax.expr.Constant"][3]
            lv25 = R.call_tir(cls.add, (lv24,), out_sinfo=R.Tensor((128,), dtype="int64"))
            lv26 = R.call_tir(cls.expand_dims1, (lv21,), out_sinfo=R.Tensor((1, 1), dtype="int64"))
            lv27 = R.call_tir(cls.expand_dims2, (lv26,), out_sinfo=R.Tensor((1, 1, 1), dtype="int64"))
            lv28 = R.call_tir(cls.expand_dims3, (lv27,), out_sinfo=R.Tensor((1, 1, 1, 1), dtype="int64"))
            lv29 = R.call_tir(cls.expand_dims, (lv23,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv30 = R.call_tir(cls.expand_dims4, (lv29,), out_sinfo=R.Tensor((1, 1, 128), dtype="int64"))
            lv31 = R.call_tir(cls.expand_dims5, (lv30,), out_sinfo=R.Tensor((1, 1, 128, 1), dtype="int64"))
            lv32 = R.call_tir(cls.expand_dims, (lv25,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv33 = R.call_tir(cls.expand_dims4, (lv32,), out_sinfo=R.Tensor((1, 1, 128), dtype="int64"))
            lv34 = R.call_tir(cls.expand_dims6, (lv33,), out_sinfo=R.Tensor((1, 1, 1, 128), dtype="int64"))
            lv35 = R.call_tir(cls.full, R.tuple(), out_sinfo=R.Tensor((), dtype="bool"))
            lv36 = R.call_tir(cls.less_equal, (lv34, lv31), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="bool"))
            lv37 = R.call_tir(cls.bitwise_and, (lv35, lv36), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="bool"))
            lv_1: R.Tensor((1, 1, 1, 1), dtype="int64") = (lv28, lv31)[0]
            lv1_1: R.Tensor((1, 1, 128, 1), dtype="int64") = (lv28, lv31)[1]
            lv38 = R.call_tir(cls.index_tensor, (lv20, lv_1, lv1_1), out_sinfo=R.Tensor((1, 1, 128, 1), dtype="bool"))
            lv2_1: R.Tensor((1, 1, 1, 1), dtype="int64") = (lv28, lv34)[0]
            lv3_1: R.Tensor((1, 1, 1, 128), dtype="int64") = (lv28, lv34)[1]
            lv39 = R.call_tir(cls.index_tensor1, (lv20, lv2_1, lv3_1), out_sinfo=R.Tensor((1, 1, 1, 128), dtype="bool"))
            lv40 = R.call_tir(cls.equal, (lv38, lv39), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="bool"))
            lv41 = R.call_tir(cls.bitwise_and1, (lv37, lv40), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="bool"))
            lv42 = R.call_tir(cls.broadcast_to, (lv41,), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="bool"))
            lv43 = R.call_tir(cls.full1, R.tuple(), out_sinfo=R.Tensor((), dtype="float32"))
            lv44: R.Tensor((), dtype="float32") = R.const(-340282346638528859811704183484516925440.0, "float32")
            lv45 = R.call_tir(cls.where, (lv42, lv43, lv44), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="float32"))
            lv46 = R.call_tir(cls.layer_norm, (lv12, p_m_transformer_h_0_ln_1_weight, p_m_transformer_h_0_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv47 = R.call_tir(cls.reshape3, (lv46,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv48 = R.call_tir(cls.matmul, (lv47, p_m_transformer_h_0_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv49 = R.call_tir(cls.add2, (p_m_transformer_h_0_attn_c_attn_bias, lv48), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv50 = R.call_tir(cls.reshape4, (lv49,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv51 = R.call_tir(cls.split, (lv50,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv52: R.Tensor((1, 128, 768), dtype="float32") = lv51[0]
            lv53: R.Tensor((1, 128, 768), dtype="float32") = lv51[1]
            lv54: R.Tensor((1, 128, 768), dtype="float32") = lv51[2]
            lv55 = R.call_tir(cls.reshape5, (lv53,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv56 = R.call_tir(cls.transpose, (lv55,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv57 = R.call_tir(cls.reshape5, (lv54,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv58 = R.call_tir(cls.transpose, (lv57,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv59 = R.call_tir(cls.reshape5, (lv52,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv60 = R.call_tir(cls.transpose, (lv59,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv61 = R.call_tir(cls.transpose1, (lv56,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv62 = R.call_tir(cls.broadcast_to1, (lv60,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv63 = R.call_tir(cls.reshape6, (lv62,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv64 = R.call_tir(cls.broadcast_to2, (lv61,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv65 = R.call_tir(cls.reshape7, (lv64,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv66 = R.call_tir(cls.matmul1, (lv63, lv65), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv67 = R.call_tir(cls.reshape8, (lv66,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv68 = R.call_tir(cls.multiply, (lv67,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv69 = R.call_tir(cls.add3, (lv68, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv70 = R.call_tir(cls.softmax, (lv69,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv71 = R.call_tir(cls.broadcast_to3, (lv70,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv72 = R.call_tir(cls.reshape9, (lv71,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv73 = R.call_tir(cls.broadcast_to1, (lv58,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv74 = R.call_tir(cls.reshape6, (lv73,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv75 = R.call_tir(cls.matmul2, (lv72, lv74), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv76 = R.call_tir(cls.reshape10, (lv75,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv77 = R.call_tir(cls.transpose2, (lv76,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv78 = R.call_tir(cls.reshape11, (lv77,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv79 = R.call_tir(cls.reshape3, (lv78,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv80 = R.call_tir(cls.matmul3, (lv79, p_m_transformer_h_0_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv81 = R.call_tir(cls.add4, (p_m_transformer_h_0_attn_c_proj_bias, lv80), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv82 = R.call_tir(cls.reshape2, (lv81,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv83 = R.call_tir(cls.add1, (lv82, lv12), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv84 = R.call_tir(cls.layer_norm, (lv83, p_m_transformer_h_0_ln_2_weight, p_m_transformer_h_0_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv85 = R.call_tir(cls.reshape3, (lv84,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv86 = R.call_tir(cls.matmul4, (lv85, p_m_transformer_h_0_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv87 = R.call_tir(cls.add5, (p_m_transformer_h_0_mlp_c_fc_bias, lv86), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv88 = R.call_tir(cls.reshape12, (lv87,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv89 = R.call_tir(cls.multiply1, (lv88,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv90 = R.call_tir(cls.power, (lv88,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv91 = R.call_tir(cls.multiply2, (lv90,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv92 = R.call_tir(cls.add6, (lv88, lv91), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv93 = R.call_tir(cls.multiply3, (lv92,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv94 = R.call_tir(cls.tir_tanh, (lv93,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv95 = R.call_tir(cls.add7, (lv94,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv96 = R.call_tir(cls.multiply4, (lv89, lv95), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv97 = R.call_tir(cls.reshape13, (lv96,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv98 = R.call_tir(cls.matmul5, (lv97, p_m_transformer_h_0_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv99 = R.call_tir(cls.add4, (p_m_transformer_h_0_mlp_c_proj_bias, lv98), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv100 = R.call_tir(cls.reshape2, (lv99,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv101 = R.call_tir(cls.add1, (lv83, lv100), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv102 = R.call_tir(cls.layer_norm, (lv101, p_m_transformer_h_1_ln_1_weight, p_m_transformer_h_1_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv103 = R.call_tir(cls.reshape3, (lv102,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv104 = R.call_tir(cls.matmul, (lv103, p_m_transformer_h_1_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv105 = R.call_tir(cls.add2, (p_m_transformer_h_1_attn_c_attn_bias, lv104), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv106 = R.call_tir(cls.reshape4, (lv105,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv107 = R.call_tir(cls.split, (lv106,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv108: R.Tensor((1, 128, 768), dtype="float32") = lv107[0]
            lv109: R.Tensor((1, 128, 768), dtype="float32") = lv107[1]
            lv110: R.Tensor((1, 128, 768), dtype="float32") = lv107[2]
            lv111 = R.call_tir(cls.reshape5, (lv109,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv112 = R.call_tir(cls.transpose, (lv111,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv113 = R.call_tir(cls.reshape5, (lv110,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv114 = R.call_tir(cls.transpose, (lv113,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv115 = R.call_tir(cls.reshape5, (lv108,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv116 = R.call_tir(cls.transpose, (lv115,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv117 = R.call_tir(cls.transpose1, (lv112,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv118 = R.call_tir(cls.broadcast_to1, (lv116,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv119 = R.call_tir(cls.reshape6, (lv118,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv120 = R.call_tir(cls.broadcast_to2, (lv117,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv121 = R.call_tir(cls.reshape7, (lv120,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv122 = R.call_tir(cls.matmul1, (lv119, lv121), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv123 = R.call_tir(cls.reshape8, (lv122,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv124 = R.call_tir(cls.multiply, (lv123,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv125 = R.call_tir(cls.add3, (lv124, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv126 = R.call_tir(cls.softmax, (lv125,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv127 = R.call_tir(cls.broadcast_to3, (lv126,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv128 = R.call_tir(cls.reshape9, (lv127,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv129 = R.call_tir(cls.broadcast_to1, (lv114,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv130 = R.call_tir(cls.reshape6, (lv129,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv131 = R.call_tir(cls.matmul2, (lv128, lv130), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv132 = R.call_tir(cls.reshape10, (lv131,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv133 = R.call_tir(cls.transpose2, (lv132,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv134 = R.call_tir(cls.reshape11, (lv133,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv135 = R.call_tir(cls.reshape3, (lv134,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv136 = R.call_tir(cls.matmul3, (lv135, p_m_transformer_h_1_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv137 = R.call_tir(cls.add4, (p_m_transformer_h_1_attn_c_proj_bias, lv136), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv138 = R.call_tir(cls.reshape2, (lv137,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv139 = R.call_tir(cls.add1, (lv138, lv101), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv140 = R.call_tir(cls.layer_norm, (lv139, p_m_transformer_h_1_ln_2_weight, p_m_transformer_h_1_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv141 = R.call_tir(cls.reshape3, (lv140,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv142 = R.call_tir(cls.matmul4, (lv141, p_m_transformer_h_1_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv143 = R.call_tir(cls.add5, (p_m_transformer_h_1_mlp_c_fc_bias, lv142), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv144 = R.call_tir(cls.reshape12, (lv143,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv145 = R.call_tir(cls.multiply1, (lv144,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv146 = R.call_tir(cls.power, (lv144,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv147 = R.call_tir(cls.multiply2, (lv146,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv148 = R.call_tir(cls.add6, (lv144, lv147), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv149 = R.call_tir(cls.multiply3, (lv148,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv150 = R.call_tir(cls.tir_tanh, (lv149,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv151 = R.call_tir(cls.add7, (lv150,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv152 = R.call_tir(cls.multiply4, (lv145, lv151), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv153 = R.call_tir(cls.reshape13, (lv152,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv154 = R.call_tir(cls.matmul5, (lv153, p_m_transformer_h_1_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv155 = R.call_tir(cls.add4, (p_m_transformer_h_1_mlp_c_proj_bias, lv154), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv156 = R.call_tir(cls.reshape2, (lv155,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv157 = R.call_tir(cls.add1, (lv139, lv156), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv158 = R.call_tir(cls.layer_norm, (lv157, p_m_transformer_h_2_ln_1_weight, p_m_transformer_h_2_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv159 = R.call_tir(cls.reshape3, (lv158,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv160 = R.call_tir(cls.matmul, (lv159, p_m_transformer_h_2_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv161 = R.call_tir(cls.add2, (p_m_transformer_h_2_attn_c_attn_bias, lv160), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv162 = R.call_tir(cls.reshape4, (lv161,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv163 = R.call_tir(cls.split, (lv162,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv164: R.Tensor((1, 128, 768), dtype="float32") = lv163[0]
            lv165: R.Tensor((1, 128, 768), dtype="float32") = lv163[1]
            lv166: R.Tensor((1, 128, 768), dtype="float32") = lv163[2]
            lv167 = R.call_tir(cls.reshape5, (lv165,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv168 = R.call_tir(cls.transpose, (lv167,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv169 = R.call_tir(cls.reshape5, (lv166,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv170 = R.call_tir(cls.transpose, (lv169,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv171 = R.call_tir(cls.reshape5, (lv164,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv172 = R.call_tir(cls.transpose, (lv171,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv173 = R.call_tir(cls.transpose1, (lv168,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv174 = R.call_tir(cls.broadcast_to1, (lv172,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv175 = R.call_tir(cls.reshape6, (lv174,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv176 = R.call_tir(cls.broadcast_to2, (lv173,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv177 = R.call_tir(cls.reshape7, (lv176,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv178 = R.call_tir(cls.matmul1, (lv175, lv177), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv179 = R.call_tir(cls.reshape8, (lv178,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv180 = R.call_tir(cls.multiply, (lv179,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv181 = R.call_tir(cls.add3, (lv180, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv182 = R.call_tir(cls.softmax, (lv181,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv183 = R.call_tir(cls.broadcast_to3, (lv182,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv184 = R.call_tir(cls.reshape9, (lv183,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv185 = R.call_tir(cls.broadcast_to1, (lv170,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv186 = R.call_tir(cls.reshape6, (lv185,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv187 = R.call_tir(cls.matmul2, (lv184, lv186), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv188 = R.call_tir(cls.reshape10, (lv187,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv189 = R.call_tir(cls.transpose2, (lv188,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv190 = R.call_tir(cls.reshape11, (lv189,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv191 = R.call_tir(cls.reshape3, (lv190,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv192 = R.call_tir(cls.matmul3, (lv191, p_m_transformer_h_2_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv193 = R.call_tir(cls.add4, (p_m_transformer_h_2_attn_c_proj_bias, lv192), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv194 = R.call_tir(cls.reshape2, (lv193,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv195 = R.call_tir(cls.add1, (lv194, lv157), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv196 = R.call_tir(cls.layer_norm, (lv195, p_m_transformer_h_2_ln_2_weight, p_m_transformer_h_2_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv197 = R.call_tir(cls.reshape3, (lv196,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv198 = R.call_tir(cls.matmul4, (lv197, p_m_transformer_h_2_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv199 = R.call_tir(cls.add5, (p_m_transformer_h_2_mlp_c_fc_bias, lv198), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv200 = R.call_tir(cls.reshape12, (lv199,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv201 = R.call_tir(cls.multiply1, (lv200,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv202 = R.call_tir(cls.power, (lv200,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv203 = R.call_tir(cls.multiply2, (lv202,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv204 = R.call_tir(cls.add6, (lv200, lv203), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv205 = R.call_tir(cls.multiply3, (lv204,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv206 = R.call_tir(cls.tir_tanh, (lv205,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv207 = R.call_tir(cls.add7, (lv206,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv208 = R.call_tir(cls.multiply4, (lv201, lv207), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv209 = R.call_tir(cls.reshape13, (lv208,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv210 = R.call_tir(cls.matmul5, (lv209, p_m_transformer_h_2_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv211 = R.call_tir(cls.add4, (p_m_transformer_h_2_mlp_c_proj_bias, lv210), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv212 = R.call_tir(cls.reshape2, (lv211,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv213 = R.call_tir(cls.add1, (lv195, lv212), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv214 = R.call_tir(cls.layer_norm, (lv213, p_m_transformer_h_3_ln_1_weight, p_m_transformer_h_3_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv215 = R.call_tir(cls.reshape3, (lv214,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv216 = R.call_tir(cls.matmul, (lv215, p_m_transformer_h_3_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv217 = R.call_tir(cls.add2, (p_m_transformer_h_3_attn_c_attn_bias, lv216), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv218 = R.call_tir(cls.reshape4, (lv217,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv219 = R.call_tir(cls.split, (lv218,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv220: R.Tensor((1, 128, 768), dtype="float32") = lv219[0]
            lv221: R.Tensor((1, 128, 768), dtype="float32") = lv219[1]
            lv222: R.Tensor((1, 128, 768), dtype="float32") = lv219[2]
            lv223 = R.call_tir(cls.reshape5, (lv221,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv224 = R.call_tir(cls.transpose, (lv223,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv225 = R.call_tir(cls.reshape5, (lv222,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv226 = R.call_tir(cls.transpose, (lv225,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv227 = R.call_tir(cls.reshape5, (lv220,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv228 = R.call_tir(cls.transpose, (lv227,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv229 = R.call_tir(cls.transpose1, (lv224,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv230 = R.call_tir(cls.broadcast_to1, (lv228,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv231 = R.call_tir(cls.reshape6, (lv230,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv232 = R.call_tir(cls.broadcast_to2, (lv229,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv233 = R.call_tir(cls.reshape7, (lv232,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv234 = R.call_tir(cls.matmul1, (lv231, lv233), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv235 = R.call_tir(cls.reshape8, (lv234,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv236 = R.call_tir(cls.multiply, (lv235,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv237 = R.call_tir(cls.add3, (lv236, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv238 = R.call_tir(cls.softmax, (lv237,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv239 = R.call_tir(cls.broadcast_to3, (lv238,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv240 = R.call_tir(cls.reshape9, (lv239,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv241 = R.call_tir(cls.broadcast_to1, (lv226,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv242 = R.call_tir(cls.reshape6, (lv241,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv243 = R.call_tir(cls.matmul2, (lv240, lv242), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv244 = R.call_tir(cls.reshape10, (lv243,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv245 = R.call_tir(cls.transpose2, (lv244,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv246 = R.call_tir(cls.reshape11, (lv245,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv247 = R.call_tir(cls.reshape3, (lv246,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv248 = R.call_tir(cls.matmul3, (lv247, p_m_transformer_h_3_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv249 = R.call_tir(cls.add4, (p_m_transformer_h_3_attn_c_proj_bias, lv248), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv250 = R.call_tir(cls.reshape2, (lv249,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv251 = R.call_tir(cls.add1, (lv250, lv213), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv252 = R.call_tir(cls.layer_norm, (lv251, p_m_transformer_h_3_ln_2_weight, p_m_transformer_h_3_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv253 = R.call_tir(cls.reshape3, (lv252,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv254 = R.call_tir(cls.matmul4, (lv253, p_m_transformer_h_3_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv255 = R.call_tir(cls.add5, (p_m_transformer_h_3_mlp_c_fc_bias, lv254), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv256 = R.call_tir(cls.reshape12, (lv255,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv257 = R.call_tir(cls.multiply1, (lv256,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv258 = R.call_tir(cls.power, (lv256,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv259 = R.call_tir(cls.multiply2, (lv258,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv260 = R.call_tir(cls.add6, (lv256, lv259), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv261 = R.call_tir(cls.multiply3, (lv260,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv262 = R.call_tir(cls.tir_tanh, (lv261,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv263 = R.call_tir(cls.add7, (lv262,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv264 = R.call_tir(cls.multiply4, (lv257, lv263), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv265 = R.call_tir(cls.reshape13, (lv264,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv266 = R.call_tir(cls.matmul5, (lv265, p_m_transformer_h_3_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv267 = R.call_tir(cls.add4, (p_m_transformer_h_3_mlp_c_proj_bias, lv266), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv268 = R.call_tir(cls.reshape2, (lv267,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv269 = R.call_tir(cls.add1, (lv251, lv268), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv270 = R.call_tir(cls.layer_norm, (lv269, p_m_transformer_h_4_ln_1_weight, p_m_transformer_h_4_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv271 = R.call_tir(cls.reshape3, (lv270,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv272 = R.call_tir(cls.matmul, (lv271, p_m_transformer_h_4_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv273 = R.call_tir(cls.add2, (p_m_transformer_h_4_attn_c_attn_bias, lv272), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv274 = R.call_tir(cls.reshape4, (lv273,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv275 = R.call_tir(cls.split, (lv274,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv276: R.Tensor((1, 128, 768), dtype="float32") = lv275[0]
            lv277: R.Tensor((1, 128, 768), dtype="float32") = lv275[1]
            lv278: R.Tensor((1, 128, 768), dtype="float32") = lv275[2]
            lv279 = R.call_tir(cls.reshape5, (lv277,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv280 = R.call_tir(cls.transpose, (lv279,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv281 = R.call_tir(cls.reshape5, (lv278,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv282 = R.call_tir(cls.transpose, (lv281,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv283 = R.call_tir(cls.reshape5, (lv276,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv284 = R.call_tir(cls.transpose, (lv283,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv285 = R.call_tir(cls.transpose1, (lv280,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv286 = R.call_tir(cls.broadcast_to1, (lv284,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv287 = R.call_tir(cls.reshape6, (lv286,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv288 = R.call_tir(cls.broadcast_to2, (lv285,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv289 = R.call_tir(cls.reshape7, (lv288,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv290 = R.call_tir(cls.matmul1, (lv287, lv289), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv291 = R.call_tir(cls.reshape8, (lv290,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv292 = R.call_tir(cls.multiply, (lv291,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv293 = R.call_tir(cls.add3, (lv292, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv294 = R.call_tir(cls.softmax, (lv293,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv295 = R.call_tir(cls.broadcast_to3, (lv294,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv296 = R.call_tir(cls.reshape9, (lv295,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv297 = R.call_tir(cls.broadcast_to1, (lv282,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv298 = R.call_tir(cls.reshape6, (lv297,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv299 = R.call_tir(cls.matmul2, (lv296, lv298), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv300 = R.call_tir(cls.reshape10, (lv299,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv301 = R.call_tir(cls.transpose2, (lv300,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv302 = R.call_tir(cls.reshape11, (lv301,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv303 = R.call_tir(cls.reshape3, (lv302,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv304 = R.call_tir(cls.matmul3, (lv303, p_m_transformer_h_4_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv305 = R.call_tir(cls.add4, (p_m_transformer_h_4_attn_c_proj_bias, lv304), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv306 = R.call_tir(cls.reshape2, (lv305,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv307 = R.call_tir(cls.add1, (lv306, lv269), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv308 = R.call_tir(cls.layer_norm, (lv307, p_m_transformer_h_4_ln_2_weight, p_m_transformer_h_4_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv309 = R.call_tir(cls.reshape3, (lv308,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv310 = R.call_tir(cls.matmul4, (lv309, p_m_transformer_h_4_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv311 = R.call_tir(cls.add5, (p_m_transformer_h_4_mlp_c_fc_bias, lv310), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv312 = R.call_tir(cls.reshape12, (lv311,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv313 = R.call_tir(cls.multiply1, (lv312,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv314 = R.call_tir(cls.power, (lv312,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv315 = R.call_tir(cls.multiply2, (lv314,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv316 = R.call_tir(cls.add6, (lv312, lv315), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv317 = R.call_tir(cls.multiply3, (lv316,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv318 = R.call_tir(cls.tir_tanh, (lv317,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv319 = R.call_tir(cls.add7, (lv318,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv320 = R.call_tir(cls.multiply4, (lv313, lv319), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv321 = R.call_tir(cls.reshape13, (lv320,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv322 = R.call_tir(cls.matmul5, (lv321, p_m_transformer_h_4_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv323 = R.call_tir(cls.add4, (p_m_transformer_h_4_mlp_c_proj_bias, lv322), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv324 = R.call_tir(cls.reshape2, (lv323,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv325 = R.call_tir(cls.add1, (lv307, lv324), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv326 = R.call_tir(cls.layer_norm, (lv325, p_m_transformer_h_5_ln_1_weight, p_m_transformer_h_5_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv327 = R.call_tir(cls.reshape3, (lv326,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv328 = R.call_tir(cls.matmul, (lv327, p_m_transformer_h_5_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv329 = R.call_tir(cls.add2, (p_m_transformer_h_5_attn_c_attn_bias, lv328), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv330 = R.call_tir(cls.reshape4, (lv329,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv331 = R.call_tir(cls.split, (lv330,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv332: R.Tensor((1, 128, 768), dtype="float32") = lv331[0]
            lv333: R.Tensor((1, 128, 768), dtype="float32") = lv331[1]
            lv334: R.Tensor((1, 128, 768), dtype="float32") = lv331[2]
            lv335 = R.call_tir(cls.reshape5, (lv333,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv336 = R.call_tir(cls.transpose, (lv335,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv337 = R.call_tir(cls.reshape5, (lv334,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv338 = R.call_tir(cls.transpose, (lv337,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv339 = R.call_tir(cls.reshape5, (lv332,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv340 = R.call_tir(cls.transpose, (lv339,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv341 = R.call_tir(cls.transpose1, (lv336,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv342 = R.call_tir(cls.broadcast_to1, (lv340,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv343 = R.call_tir(cls.reshape6, (lv342,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv344 = R.call_tir(cls.broadcast_to2, (lv341,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv345 = R.call_tir(cls.reshape7, (lv344,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv346 = R.call_tir(cls.matmul1, (lv343, lv345), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv347 = R.call_tir(cls.reshape8, (lv346,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv348 = R.call_tir(cls.multiply, (lv347,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv349 = R.call_tir(cls.add3, (lv348, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv350 = R.call_tir(cls.softmax, (lv349,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv351 = R.call_tir(cls.broadcast_to3, (lv350,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv352 = R.call_tir(cls.reshape9, (lv351,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv353 = R.call_tir(cls.broadcast_to1, (lv338,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv354 = R.call_tir(cls.reshape6, (lv353,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv355 = R.call_tir(cls.matmul2, (lv352, lv354), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv356 = R.call_tir(cls.reshape10, (lv355,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv357 = R.call_tir(cls.transpose2, (lv356,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv358 = R.call_tir(cls.reshape11, (lv357,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv359 = R.call_tir(cls.reshape3, (lv358,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv360 = R.call_tir(cls.matmul3, (lv359, p_m_transformer_h_5_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv361 = R.call_tir(cls.add4, (p_m_transformer_h_5_attn_c_proj_bias, lv360), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv362 = R.call_tir(cls.reshape2, (lv361,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv363 = R.call_tir(cls.add1, (lv362, lv325), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv364 = R.call_tir(cls.layer_norm, (lv363, p_m_transformer_h_5_ln_2_weight, p_m_transformer_h_5_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv365 = R.call_tir(cls.reshape3, (lv364,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv366 = R.call_tir(cls.matmul4, (lv365, p_m_transformer_h_5_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv367 = R.call_tir(cls.add5, (p_m_transformer_h_5_mlp_c_fc_bias, lv366), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv368 = R.call_tir(cls.reshape12, (lv367,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv369 = R.call_tir(cls.multiply1, (lv368,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv370 = R.call_tir(cls.power, (lv368,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv371 = R.call_tir(cls.multiply2, (lv370,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv372 = R.call_tir(cls.add6, (lv368, lv371), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv373 = R.call_tir(cls.multiply3, (lv372,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv374 = R.call_tir(cls.tir_tanh, (lv373,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv375 = R.call_tir(cls.add7, (lv374,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv376 = R.call_tir(cls.multiply4, (lv369, lv375), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv377 = R.call_tir(cls.reshape13, (lv376,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv378 = R.call_tir(cls.matmul5, (lv377, p_m_transformer_h_5_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv379 = R.call_tir(cls.add4, (p_m_transformer_h_5_mlp_c_proj_bias, lv378), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv380 = R.call_tir(cls.reshape2, (lv379,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv381 = R.call_tir(cls.add1, (lv363, lv380), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv382 = R.call_tir(cls.layer_norm, (lv381, p_m_transformer_h_6_ln_1_weight, p_m_transformer_h_6_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv383 = R.call_tir(cls.reshape3, (lv382,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv384 = R.call_tir(cls.matmul, (lv383, p_m_transformer_h_6_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv385 = R.call_tir(cls.add2, (p_m_transformer_h_6_attn_c_attn_bias, lv384), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv386 = R.call_tir(cls.reshape4, (lv385,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv387 = R.call_tir(cls.split, (lv386,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv388: R.Tensor((1, 128, 768), dtype="float32") = lv387[0]
            lv389: R.Tensor((1, 128, 768), dtype="float32") = lv387[1]
            lv390: R.Tensor((1, 128, 768), dtype="float32") = lv387[2]
            lv391 = R.call_tir(cls.reshape5, (lv389,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv392 = R.call_tir(cls.transpose, (lv391,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv393 = R.call_tir(cls.reshape5, (lv390,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv394 = R.call_tir(cls.transpose, (lv393,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv395 = R.call_tir(cls.reshape5, (lv388,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv396 = R.call_tir(cls.transpose, (lv395,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv397 = R.call_tir(cls.transpose1, (lv392,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv398 = R.call_tir(cls.broadcast_to1, (lv396,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv399 = R.call_tir(cls.reshape6, (lv398,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv400 = R.call_tir(cls.broadcast_to2, (lv397,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv401 = R.call_tir(cls.reshape7, (lv400,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv402 = R.call_tir(cls.matmul1, (lv399, lv401), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv403 = R.call_tir(cls.reshape8, (lv402,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv404 = R.call_tir(cls.multiply, (lv403,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv405 = R.call_tir(cls.add3, (lv404, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv406 = R.call_tir(cls.softmax, (lv405,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv407 = R.call_tir(cls.broadcast_to3, (lv406,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv408 = R.call_tir(cls.reshape9, (lv407,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv409 = R.call_tir(cls.broadcast_to1, (lv394,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv410 = R.call_tir(cls.reshape6, (lv409,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv411 = R.call_tir(cls.matmul2, (lv408, lv410), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv412 = R.call_tir(cls.reshape10, (lv411,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv413 = R.call_tir(cls.transpose2, (lv412,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv414 = R.call_tir(cls.reshape11, (lv413,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv415 = R.call_tir(cls.reshape3, (lv414,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv416 = R.call_tir(cls.matmul3, (lv415, p_m_transformer_h_6_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv417 = R.call_tir(cls.add4, (p_m_transformer_h_6_attn_c_proj_bias, lv416), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv418 = R.call_tir(cls.reshape2, (lv417,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv419 = R.call_tir(cls.add1, (lv418, lv381), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv420 = R.call_tir(cls.layer_norm, (lv419, p_m_transformer_h_6_ln_2_weight, p_m_transformer_h_6_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv421 = R.call_tir(cls.reshape3, (lv420,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv422 = R.call_tir(cls.matmul4, (lv421, p_m_transformer_h_6_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv423 = R.call_tir(cls.add5, (p_m_transformer_h_6_mlp_c_fc_bias, lv422), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv424 = R.call_tir(cls.reshape12, (lv423,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv425 = R.call_tir(cls.multiply1, (lv424,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv426 = R.call_tir(cls.power, (lv424,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv427 = R.call_tir(cls.multiply2, (lv426,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv428 = R.call_tir(cls.add6, (lv424, lv427), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv429 = R.call_tir(cls.multiply3, (lv428,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv430 = R.call_tir(cls.tir_tanh, (lv429,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv431 = R.call_tir(cls.add7, (lv430,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv432 = R.call_tir(cls.multiply4, (lv425, lv431), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv433 = R.call_tir(cls.reshape13, (lv432,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv434 = R.call_tir(cls.matmul5, (lv433, p_m_transformer_h_6_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv435 = R.call_tir(cls.add4, (p_m_transformer_h_6_mlp_c_proj_bias, lv434), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv436 = R.call_tir(cls.reshape2, (lv435,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv437 = R.call_tir(cls.add1, (lv419, lv436), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv438 = R.call_tir(cls.layer_norm, (lv437, p_m_transformer_h_7_ln_1_weight, p_m_transformer_h_7_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv439 = R.call_tir(cls.reshape3, (lv438,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv440 = R.call_tir(cls.matmul, (lv439, p_m_transformer_h_7_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv441 = R.call_tir(cls.add2, (p_m_transformer_h_7_attn_c_attn_bias, lv440), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv442 = R.call_tir(cls.reshape4, (lv441,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv443 = R.call_tir(cls.split, (lv442,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv444: R.Tensor((1, 128, 768), dtype="float32") = lv443[0]
            lv445: R.Tensor((1, 128, 768), dtype="float32") = lv443[1]
            lv446: R.Tensor((1, 128, 768), dtype="float32") = lv443[2]
            lv447 = R.call_tir(cls.reshape5, (lv445,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv448 = R.call_tir(cls.transpose, (lv447,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv449 = R.call_tir(cls.reshape5, (lv446,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv450 = R.call_tir(cls.transpose, (lv449,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv451 = R.call_tir(cls.reshape5, (lv444,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv452 = R.call_tir(cls.transpose, (lv451,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv453 = R.call_tir(cls.transpose1, (lv448,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv454 = R.call_tir(cls.broadcast_to1, (lv452,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv455 = R.call_tir(cls.reshape6, (lv454,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv456 = R.call_tir(cls.broadcast_to2, (lv453,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv457 = R.call_tir(cls.reshape7, (lv456,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv458 = R.call_tir(cls.matmul1, (lv455, lv457), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv459 = R.call_tir(cls.reshape8, (lv458,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv460 = R.call_tir(cls.multiply, (lv459,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv461 = R.call_tir(cls.add3, (lv460, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv462 = R.call_tir(cls.softmax, (lv461,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv463 = R.call_tir(cls.broadcast_to3, (lv462,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv464 = R.call_tir(cls.reshape9, (lv463,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv465 = R.call_tir(cls.broadcast_to1, (lv450,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv466 = R.call_tir(cls.reshape6, (lv465,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv467 = R.call_tir(cls.matmul2, (lv464, lv466), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv468 = R.call_tir(cls.reshape10, (lv467,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv469 = R.call_tir(cls.transpose2, (lv468,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv470 = R.call_tir(cls.reshape11, (lv469,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv471 = R.call_tir(cls.reshape3, (lv470,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv472 = R.call_tir(cls.matmul3, (lv471, p_m_transformer_h_7_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv473 = R.call_tir(cls.add4, (p_m_transformer_h_7_attn_c_proj_bias, lv472), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv474 = R.call_tir(cls.reshape2, (lv473,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv475 = R.call_tir(cls.add1, (lv474, lv437), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv476 = R.call_tir(cls.layer_norm, (lv475, p_m_transformer_h_7_ln_2_weight, p_m_transformer_h_7_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv477 = R.call_tir(cls.reshape3, (lv476,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv478 = R.call_tir(cls.matmul4, (lv477, p_m_transformer_h_7_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv479 = R.call_tir(cls.add5, (p_m_transformer_h_7_mlp_c_fc_bias, lv478), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv480 = R.call_tir(cls.reshape12, (lv479,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv481 = R.call_tir(cls.multiply1, (lv480,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv482 = R.call_tir(cls.power, (lv480,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv483 = R.call_tir(cls.multiply2, (lv482,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv484 = R.call_tir(cls.add6, (lv480, lv483), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv485 = R.call_tir(cls.multiply3, (lv484,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv486 = R.call_tir(cls.tir_tanh, (lv485,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv487 = R.call_tir(cls.add7, (lv486,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv488 = R.call_tir(cls.multiply4, (lv481, lv487), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv489 = R.call_tir(cls.reshape13, (lv488,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv490 = R.call_tir(cls.matmul5, (lv489, p_m_transformer_h_7_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv491 = R.call_tir(cls.add4, (p_m_transformer_h_7_mlp_c_proj_bias, lv490), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv492 = R.call_tir(cls.reshape2, (lv491,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv493 = R.call_tir(cls.add1, (lv475, lv492), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv494 = R.call_tir(cls.layer_norm, (lv493, p_m_transformer_h_8_ln_1_weight, p_m_transformer_h_8_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv495 = R.call_tir(cls.reshape3, (lv494,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv496 = R.call_tir(cls.matmul, (lv495, p_m_transformer_h_8_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv497 = R.call_tir(cls.add2, (p_m_transformer_h_8_attn_c_attn_bias, lv496), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv498 = R.call_tir(cls.reshape4, (lv497,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv499 = R.call_tir(cls.split, (lv498,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv500: R.Tensor((1, 128, 768), dtype="float32") = lv499[0]
            lv501: R.Tensor((1, 128, 768), dtype="float32") = lv499[1]
            lv502: R.Tensor((1, 128, 768), dtype="float32") = lv499[2]
            lv503 = R.call_tir(cls.reshape5, (lv501,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv504 = R.call_tir(cls.transpose, (lv503,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv505 = R.call_tir(cls.reshape5, (lv502,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv506 = R.call_tir(cls.transpose, (lv505,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv507 = R.call_tir(cls.reshape5, (lv500,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv508 = R.call_tir(cls.transpose, (lv507,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv509 = R.call_tir(cls.transpose1, (lv504,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv510 = R.call_tir(cls.broadcast_to1, (lv508,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv511 = R.call_tir(cls.reshape6, (lv510,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv512 = R.call_tir(cls.broadcast_to2, (lv509,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv513 = R.call_tir(cls.reshape7, (lv512,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv514 = R.call_tir(cls.matmul1, (lv511, lv513), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv515 = R.call_tir(cls.reshape8, (lv514,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv516 = R.call_tir(cls.multiply, (lv515,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv517 = R.call_tir(cls.add3, (lv516, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv518 = R.call_tir(cls.softmax, (lv517,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv519 = R.call_tir(cls.broadcast_to3, (lv518,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv520 = R.call_tir(cls.reshape9, (lv519,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv521 = R.call_tir(cls.broadcast_to1, (lv506,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv522 = R.call_tir(cls.reshape6, (lv521,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv523 = R.call_tir(cls.matmul2, (lv520, lv522), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv524 = R.call_tir(cls.reshape10, (lv523,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv525 = R.call_tir(cls.transpose2, (lv524,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv526 = R.call_tir(cls.reshape11, (lv525,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv527 = R.call_tir(cls.reshape3, (lv526,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv528 = R.call_tir(cls.matmul3, (lv527, p_m_transformer_h_8_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv529 = R.call_tir(cls.add4, (p_m_transformer_h_8_attn_c_proj_bias, lv528), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv530 = R.call_tir(cls.reshape2, (lv529,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv531 = R.call_tir(cls.add1, (lv530, lv493), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv532 = R.call_tir(cls.layer_norm, (lv531, p_m_transformer_h_8_ln_2_weight, p_m_transformer_h_8_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv533 = R.call_tir(cls.reshape3, (lv532,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv534 = R.call_tir(cls.matmul4, (lv533, p_m_transformer_h_8_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv535 = R.call_tir(cls.add5, (p_m_transformer_h_8_mlp_c_fc_bias, lv534), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv536 = R.call_tir(cls.reshape12, (lv535,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv537 = R.call_tir(cls.multiply1, (lv536,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv538 = R.call_tir(cls.power, (lv536,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv539 = R.call_tir(cls.multiply2, (lv538,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv540 = R.call_tir(cls.add6, (lv536, lv539), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv541 = R.call_tir(cls.multiply3, (lv540,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv542 = R.call_tir(cls.tir_tanh, (lv541,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv543 = R.call_tir(cls.add7, (lv542,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv544 = R.call_tir(cls.multiply4, (lv537, lv543), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv545 = R.call_tir(cls.reshape13, (lv544,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv546 = R.call_tir(cls.matmul5, (lv545, p_m_transformer_h_8_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv547 = R.call_tir(cls.add4, (p_m_transformer_h_8_mlp_c_proj_bias, lv546), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv548 = R.call_tir(cls.reshape2, (lv547,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv549 = R.call_tir(cls.add1, (lv531, lv548), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv550 = R.call_tir(cls.layer_norm, (lv549, p_m_transformer_h_9_ln_1_weight, p_m_transformer_h_9_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv551 = R.call_tir(cls.reshape3, (lv550,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv552 = R.call_tir(cls.matmul, (lv551, p_m_transformer_h_9_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv553 = R.call_tir(cls.add2, (p_m_transformer_h_9_attn_c_attn_bias, lv552), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv554 = R.call_tir(cls.reshape4, (lv553,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv555 = R.call_tir(cls.split, (lv554,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv556: R.Tensor((1, 128, 768), dtype="float32") = lv555[0]
            lv557: R.Tensor((1, 128, 768), dtype="float32") = lv555[1]
            lv558: R.Tensor((1, 128, 768), dtype="float32") = lv555[2]
            lv559 = R.call_tir(cls.reshape5, (lv557,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv560 = R.call_tir(cls.transpose, (lv559,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv561 = R.call_tir(cls.reshape5, (lv558,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv562 = R.call_tir(cls.transpose, (lv561,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv563 = R.call_tir(cls.reshape5, (lv556,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv564 = R.call_tir(cls.transpose, (lv563,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv565 = R.call_tir(cls.transpose1, (lv560,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv566 = R.call_tir(cls.broadcast_to1, (lv564,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv567 = R.call_tir(cls.reshape6, (lv566,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv568 = R.call_tir(cls.broadcast_to2, (lv565,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv569 = R.call_tir(cls.reshape7, (lv568,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv570 = R.call_tir(cls.matmul1, (lv567, lv569), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv571 = R.call_tir(cls.reshape8, (lv570,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv572 = R.call_tir(cls.multiply, (lv571,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv573 = R.call_tir(cls.add3, (lv572, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv574 = R.call_tir(cls.softmax, (lv573,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv575 = R.call_tir(cls.broadcast_to3, (lv574,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv576 = R.call_tir(cls.reshape9, (lv575,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv577 = R.call_tir(cls.broadcast_to1, (lv562,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv578 = R.call_tir(cls.reshape6, (lv577,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv579 = R.call_tir(cls.matmul2, (lv576, lv578), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv580 = R.call_tir(cls.reshape10, (lv579,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv581 = R.call_tir(cls.transpose2, (lv580,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv582 = R.call_tir(cls.reshape11, (lv581,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv583 = R.call_tir(cls.reshape3, (lv582,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv584 = R.call_tir(cls.matmul3, (lv583, p_m_transformer_h_9_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv585 = R.call_tir(cls.add4, (p_m_transformer_h_9_attn_c_proj_bias, lv584), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv586 = R.call_tir(cls.reshape2, (lv585,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv587 = R.call_tir(cls.add1, (lv586, lv549), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv588 = R.call_tir(cls.layer_norm, (lv587, p_m_transformer_h_9_ln_2_weight, p_m_transformer_h_9_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv589 = R.call_tir(cls.reshape3, (lv588,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv590 = R.call_tir(cls.matmul4, (lv589, p_m_transformer_h_9_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv591 = R.call_tir(cls.add5, (p_m_transformer_h_9_mlp_c_fc_bias, lv590), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv592 = R.call_tir(cls.reshape12, (lv591,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv593 = R.call_tir(cls.multiply1, (lv592,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv594 = R.call_tir(cls.power, (lv592,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv595 = R.call_tir(cls.multiply2, (lv594,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv596 = R.call_tir(cls.add6, (lv592, lv595), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv597 = R.call_tir(cls.multiply3, (lv596,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv598 = R.call_tir(cls.tir_tanh, (lv597,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv599 = R.call_tir(cls.add7, (lv598,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv600 = R.call_tir(cls.multiply4, (lv593, lv599), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv601 = R.call_tir(cls.reshape13, (lv600,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv602 = R.call_tir(cls.matmul5, (lv601, p_m_transformer_h_9_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv603 = R.call_tir(cls.add4, (p_m_transformer_h_9_mlp_c_proj_bias, lv602), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv604 = R.call_tir(cls.reshape2, (lv603,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv605 = R.call_tir(cls.add1, (lv587, lv604), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv606 = R.call_tir(cls.layer_norm, (lv605, p_m_transformer_h_10_ln_1_weight, p_m_transformer_h_10_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv607 = R.call_tir(cls.reshape3, (lv606,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv608 = R.call_tir(cls.matmul, (lv607, p_m_transformer_h_10_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv609 = R.call_tir(cls.add2, (p_m_transformer_h_10_attn_c_attn_bias, lv608), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv610 = R.call_tir(cls.reshape4, (lv609,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv611 = R.call_tir(cls.split, (lv610,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv612: R.Tensor((1, 128, 768), dtype="float32") = lv611[0]
            lv613: R.Tensor((1, 128, 768), dtype="float32") = lv611[1]
            lv614: R.Tensor((1, 128, 768), dtype="float32") = lv611[2]
            lv615 = R.call_tir(cls.reshape5, (lv613,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv616 = R.call_tir(cls.transpose, (lv615,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv617 = R.call_tir(cls.reshape5, (lv614,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv618 = R.call_tir(cls.transpose, (lv617,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv619 = R.call_tir(cls.reshape5, (lv612,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv620 = R.call_tir(cls.transpose, (lv619,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv621 = R.call_tir(cls.transpose1, (lv616,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv622 = R.call_tir(cls.broadcast_to1, (lv620,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv623 = R.call_tir(cls.reshape6, (lv622,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv624 = R.call_tir(cls.broadcast_to2, (lv621,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv625 = R.call_tir(cls.reshape7, (lv624,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv626 = R.call_tir(cls.matmul1, (lv623, lv625), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv627 = R.call_tir(cls.reshape8, (lv626,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv628 = R.call_tir(cls.multiply, (lv627,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv629 = R.call_tir(cls.add3, (lv628, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv630 = R.call_tir(cls.softmax, (lv629,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv631 = R.call_tir(cls.broadcast_to3, (lv630,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv632 = R.call_tir(cls.reshape9, (lv631,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv633 = R.call_tir(cls.broadcast_to1, (lv618,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv634 = R.call_tir(cls.reshape6, (lv633,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv635 = R.call_tir(cls.matmul2, (lv632, lv634), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv636 = R.call_tir(cls.reshape10, (lv635,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv637 = R.call_tir(cls.transpose2, (lv636,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv638 = R.call_tir(cls.reshape11, (lv637,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv639 = R.call_tir(cls.reshape3, (lv638,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv640 = R.call_tir(cls.matmul3, (lv639, p_m_transformer_h_10_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv641 = R.call_tir(cls.add4, (p_m_transformer_h_10_attn_c_proj_bias, lv640), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv642 = R.call_tir(cls.reshape2, (lv641,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv643 = R.call_tir(cls.add1, (lv642, lv605), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv644 = R.call_tir(cls.layer_norm, (lv643, p_m_transformer_h_10_ln_2_weight, p_m_transformer_h_10_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv645 = R.call_tir(cls.reshape3, (lv644,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv646 = R.call_tir(cls.matmul4, (lv645, p_m_transformer_h_10_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv647 = R.call_tir(cls.add5, (p_m_transformer_h_10_mlp_c_fc_bias, lv646), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv648 = R.call_tir(cls.reshape12, (lv647,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv649 = R.call_tir(cls.multiply1, (lv648,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv650 = R.call_tir(cls.power, (lv648,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv651 = R.call_tir(cls.multiply2, (lv650,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv652 = R.call_tir(cls.add6, (lv648, lv651), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv653 = R.call_tir(cls.multiply3, (lv652,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv654 = R.call_tir(cls.tir_tanh, (lv653,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv655 = R.call_tir(cls.add7, (lv654,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv656 = R.call_tir(cls.multiply4, (lv649, lv655), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv657 = R.call_tir(cls.reshape13, (lv656,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv658 = R.call_tir(cls.matmul5, (lv657, p_m_transformer_h_10_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv659 = R.call_tir(cls.add4, (p_m_transformer_h_10_mlp_c_proj_bias, lv658), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv660 = R.call_tir(cls.reshape2, (lv659,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv661 = R.call_tir(cls.add1, (lv643, lv660), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv662 = R.call_tir(cls.layer_norm, (lv661, p_m_transformer_h_11_ln_1_weight, p_m_transformer_h_11_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv663 = R.call_tir(cls.reshape3, (lv662,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv664 = R.call_tir(cls.matmul, (lv663, p_m_transformer_h_11_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv665 = R.call_tir(cls.add2, (p_m_transformer_h_11_attn_c_attn_bias, lv664), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            lv666 = R.call_tir(cls.reshape4, (lv665,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            lv667 = R.call_tir(cls.split, (lv666,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            lv668: R.Tensor((1, 128, 768), dtype="float32") = lv667[0]
            lv669: R.Tensor((1, 128, 768), dtype="float32") = lv667[1]
            lv670: R.Tensor((1, 128, 768), dtype="float32") = lv667[2]
            lv671 = R.call_tir(cls.reshape5, (lv669,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv672 = R.call_tir(cls.transpose, (lv671,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv673 = R.call_tir(cls.reshape5, (lv670,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv674 = R.call_tir(cls.transpose, (lv673,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv675 = R.call_tir(cls.reshape5, (lv668,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv676 = R.call_tir(cls.transpose, (lv675,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv677 = R.call_tir(cls.transpose1, (lv672,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv678 = R.call_tir(cls.broadcast_to1, (lv676,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv679 = R.call_tir(cls.reshape6, (lv678,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv680 = R.call_tir(cls.broadcast_to2, (lv677,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv681 = R.call_tir(cls.reshape7, (lv680,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            lv682 = R.call_tir(cls.matmul1, (lv679, lv681), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv683 = R.call_tir(cls.reshape8, (lv682,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv684 = R.call_tir(cls.multiply, (lv683,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv685 = R.call_tir(cls.add3, (lv684, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv686 = R.call_tir(cls.softmax, (lv685,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv687 = R.call_tir(cls.broadcast_to3, (lv686,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv688 = R.call_tir(cls.reshape9, (lv687,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv689 = R.call_tir(cls.broadcast_to1, (lv674,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv690 = R.call_tir(cls.reshape6, (lv689,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv691 = R.call_tir(cls.matmul2, (lv688, lv690), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv692 = R.call_tir(cls.reshape10, (lv691,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv693 = R.call_tir(cls.transpose2, (lv692,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv694 = R.call_tir(cls.reshape11, (lv693,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv695 = R.call_tir(cls.reshape3, (lv694,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv696 = R.call_tir(cls.matmul3, (lv695, p_m_transformer_h_11_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv697 = R.call_tir(cls.add4, (p_m_transformer_h_11_attn_c_proj_bias, lv696), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv698 = R.call_tir(cls.reshape2, (lv697,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv699 = R.call_tir(cls.add1, (lv698, lv661), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv700 = R.call_tir(cls.layer_norm, (lv699, p_m_transformer_h_11_ln_2_weight, p_m_transformer_h_11_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv701 = R.call_tir(cls.reshape3, (lv700,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv702 = R.call_tir(cls.matmul4, (lv701, p_m_transformer_h_11_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv703 = R.call_tir(cls.add5, (p_m_transformer_h_11_mlp_c_fc_bias, lv702), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv704 = R.call_tir(cls.reshape12, (lv703,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv705 = R.call_tir(cls.multiply1, (lv704,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv706 = R.call_tir(cls.power, (lv704,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv707 = R.call_tir(cls.multiply2, (lv706,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv708 = R.call_tir(cls.add6, (lv704, lv707), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv709 = R.call_tir(cls.multiply3, (lv708,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv710 = R.call_tir(cls.tir_tanh, (lv709,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv711 = R.call_tir(cls.add7, (lv710,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv712 = R.call_tir(cls.multiply4, (lv705, lv711), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv713 = R.call_tir(cls.reshape13, (lv712,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            lv714 = R.call_tir(cls.matmul5, (lv713, p_m_transformer_h_11_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv715 = R.call_tir(cls.add4, (p_m_transformer_h_11_mlp_c_proj_bias, lv714), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv716 = R.call_tir(cls.reshape2, (lv715,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv717 = R.call_tir(cls.add1, (lv699, lv716), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv718 = R.call_tir(cls.layer_norm, (lv717, p_m_transformer_ln_f_weight, p_m_transformer_ln_f_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv719 = R.call_tir(cls.reshape14, (lv718,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv720 = R.call_tir(cls.transpose3, (p_m_lm_head_weight,), out_sinfo=R.Tensor((768, 50257), dtype="float32"))
            lv721 = R.call_tir(cls.reshape3, (lv719,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv722 = R.call_tir(cls.matmul6, (lv721, lv720), out_sinfo=R.Tensor((128, 50257), dtype="float32"))
            lv723 = R.call_tir(cls.reshape15, (lv722,), out_sinfo=R.Tensor((1, 128, 50257), dtype="float32"))
            gv: R.Tuple(R.Tensor((1, 128, 50257), dtype="float32")) = (lv723,)
            R.output(gv)
        return gv

# Metadata omitted. Use show_meta=True in script() method to show it.