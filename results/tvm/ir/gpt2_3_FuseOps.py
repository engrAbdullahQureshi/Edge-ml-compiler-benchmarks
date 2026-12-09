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

    @R.function(private=True)
    def fused_add_expand_dims(lv5: R.Tensor((128,), dtype="int64")) -> R.Tensor((1, 128), dtype="int64"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv6 = R.call_tir(cls.add, (lv5,), out_sinfo=R.Tensor((128,), dtype="int64"))
            gv = R.call_tir(cls.expand_dims, (lv6,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_add_expand_dims_expand_dims4_expand_dims5(lv22: R.Tensor((128,), dtype="int64")) -> R.Tensor((1, 1, 128, 1), dtype="int64"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv23 = R.call_tir(cls.add, (lv22,), out_sinfo=R.Tensor((128,), dtype="int64"))
            lv29 = R.call_tir(cls.expand_dims, (lv23,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv30 = R.call_tir(cls.expand_dims4, (lv29,), out_sinfo=R.Tensor((1, 1, 128), dtype="int64"))
            gv = R.call_tir(cls.expand_dims5, (lv30,), out_sinfo=R.Tensor((1, 1, 128, 1), dtype="int64"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_add_expand_dims_expand_dims4_expand_dims6(lv24: R.Tensor((128,), dtype="int64")) -> R.Tensor((1, 1, 1, 128), dtype="int64"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv25 = R.call_tir(cls.add, (lv24,), out_sinfo=R.Tensor((128,), dtype="int64"))
            lv32 = R.call_tir(cls.expand_dims, (lv25,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv33 = R.call_tir(cls.expand_dims4, (lv32,), out_sinfo=R.Tensor((1, 1, 128), dtype="int64"))
            gv = R.call_tir(cls.expand_dims6, (lv33,), out_sinfo=R.Tensor((1, 1, 1, 128), dtype="int64"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_cast_reshape1(lv7: R.Tensor((1, 128), dtype="int64")) -> R.Tensor((128,), dtype="int32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv8 = R.call_tir(cls.cast, (lv7,), out_sinfo=R.Tensor((1, 128), dtype="int32"))
            gv = R.call_tir(cls.reshape1, (lv8,), out_sinfo=R.Tensor((128,), dtype="int32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_expand_dims1_expand_dims2_expand_dims3(lv21: R.Tensor((1,), dtype="int64")) -> R.Tensor((1, 1, 1, 1), dtype="int64"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv26 = R.call_tir(cls.expand_dims1, (lv21,), out_sinfo=R.Tensor((1, 1), dtype="int64"))
            lv27 = R.call_tir(cls.expand_dims2, (lv26,), out_sinfo=R.Tensor((1, 1, 1), dtype="int64"))
            gv = R.call_tir(cls.expand_dims3, (lv27,), out_sinfo=R.Tensor((1, 1, 1, 1), dtype="int64"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_full_less_equal_bitwise_and_equal_bitwise_and1_broadcast_to_full1_where(lv34: R.Tensor((1, 1, 1, 128), dtype="int64"), lv31: R.Tensor((1, 1, 128, 1), dtype="int64"), lv38: R.Tensor((1, 1, 128, 1), dtype="bool"), lv39: R.Tensor((1, 1, 1, 128), dtype="bool"), lv44: R.Tensor((), dtype="float32")) -> R.Tensor((1, 1, 128, 128), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv35 = R.call_tir(cls.full, R.tuple(), out_sinfo=R.Tensor((), dtype="bool"))
            lv36 = R.call_tir(cls.less_equal, (lv34, lv31), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="bool"))
            lv37 = R.call_tir(cls.bitwise_and, (lv35, lv36), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="bool"))
            lv40 = R.call_tir(cls.equal, (lv38, lv39), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="bool"))
            lv41 = R.call_tir(cls.bitwise_and1, (lv37, lv40), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="bool"))
            lv42 = R.call_tir(cls.broadcast_to, (lv41,), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="bool"))
            lv43 = R.call_tir(cls.full1, R.tuple(), out_sinfo=R.Tensor((), dtype="float32"))
            gv = R.call_tir(cls.where, (lv42, lv43, lv44), out_sinfo=R.Tensor((1, 1, 128, 128), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_matmul3_add4(lv79: R.Tensor((128, 768), dtype="float32"), p_m_transformer_h_0_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_0_attn_c_proj_bias: R.Tensor((768,), dtype="float32")) -> R.Tensor((128, 768), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv80 = R.call_tir(cls.matmul3, (lv79, p_m_transformer_h_0_attn_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            gv = R.call_tir(cls.add4, (p_m_transformer_h_0_attn_c_proj_bias, lv80), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_matmul4_add5(lv85: R.Tensor((128, 768), dtype="float32"), p_m_transformer_h_0_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_0_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32")) -> R.Tensor((128, 3072), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv86 = R.call_tir(cls.matmul4, (lv85, p_m_transformer_h_0_mlp_c_fc_weight), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            gv = R.call_tir(cls.add5, (p_m_transformer_h_0_mlp_c_fc_bias, lv86), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_matmul5_add4(lv97: R.Tensor((128, 3072), dtype="float32"), p_m_transformer_h_0_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_0_mlp_c_proj_bias: R.Tensor((768,), dtype="float32")) -> R.Tensor((128, 768), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv98 = R.call_tir(cls.matmul5, (lv97, p_m_transformer_h_0_mlp_c_proj_weight), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            gv = R.call_tir(cls.add4, (p_m_transformer_h_0_mlp_c_proj_bias, lv98), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_matmul_add2(lv47: R.Tensor((128, 768), dtype="float32"), p_m_transformer_h_0_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_0_attn_c_attn_bias: R.Tensor((2304,), dtype="float32")) -> R.Tensor((128, 2304), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv48 = R.call_tir(cls.matmul, (lv47, p_m_transformer_h_0_attn_c_attn_weight), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            gv = R.call_tir(cls.add2, (p_m_transformer_h_0_attn_c_attn_bias, lv48), out_sinfo=R.Tensor((128, 2304), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_reshape10_transpose2_reshape11_reshape3(lv75: R.Tensor((12, 128, 64), dtype="float32")) -> R.Tensor((128, 768), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv76 = R.call_tir(cls.reshape10, (lv75,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv77 = R.call_tir(cls.transpose2, (lv76,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv78 = R.call_tir(cls.reshape11, (lv77,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            gv = R.call_tir(cls.reshape3, (lv78,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv87: R.Tensor((128, 3072), dtype="float32")) -> R.Tensor((128, 3072), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv88 = R.call_tir(cls.reshape12, (lv87,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv89 = R.call_tir(cls.multiply1, (lv88,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv90 = R.call_tir(cls.power, (lv88,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv91 = R.call_tir(cls.multiply2, (lv90,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv92 = R.call_tir(cls.add6, (lv88, lv91), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv93 = R.call_tir(cls.multiply3, (lv92,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv94 = R.call_tir(cls.tir_tanh, (lv93,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv95 = R.call_tir(cls.add7, (lv94,), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            lv96 = R.call_tir(cls.multiply4, (lv89, lv95), out_sinfo=R.Tensor((1, 128, 3072), dtype="float32"))
            gv = R.call_tir(cls.reshape13, (lv96,), out_sinfo=R.Tensor((128, 3072), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_reshape14_reshape3(lv718: R.Tensor((1, 128, 768), dtype="float32")) -> R.Tensor((128, 768), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv719 = R.call_tir(cls.reshape14, (lv718,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            gv = R.call_tir(cls.reshape3, (lv719,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_reshape2_add1(lv81: R.Tensor((128, 768), dtype="float32"), lv12: R.Tensor((1, 128, 768), dtype="float32")) -> R.Tensor((1, 128, 768), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv82 = R.call_tir(cls.reshape2, (lv81,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            gv = R.call_tir(cls.add1, (lv82, lv12), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_reshape2_add11(lv99: R.Tensor((128, 768), dtype="float32"), lv83: R.Tensor((1, 128, 768), dtype="float32")) -> R.Tensor((1, 128, 768), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv100 = R.call_tir(cls.reshape2, (lv99,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            gv = R.call_tir(cls.add1, (lv83, lv100), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_reshape2_reshape2_add1(lv3: R.Tensor((128, 768), dtype="float32"), lv10: R.Tensor((128, 768), dtype="float32")) -> R.Tensor((1, 128, 768), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv4 = R.call_tir(cls.reshape2, (lv3,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv11 = R.call_tir(cls.reshape2, (lv10,), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            gv = R.call_tir(cls.add1, (lv4, lv11), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_reshape4_split(lv49: R.Tensor((128, 2304), dtype="float32")) -> R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv50 = R.call_tir(cls.reshape4, (lv49,), out_sinfo=R.Tensor((1, 128, 2304), dtype="float32"))
            gv = R.call_tir(cls.split, (lv50,), out_sinfo=[R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")])
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_reshape5_transpose_broadcast_to1_reshape6(lv51_0: R.Tensor((1, 128, 768), dtype="float32")) -> R.Tensor((12, 128, 64), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv59 = R.call_tir(cls.reshape5, (lv51_0,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv60 = R.call_tir(cls.transpose, (lv59,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv62 = R.call_tir(cls.broadcast_to1, (lv60,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            gv = R.call_tir(cls.reshape6, (lv62,), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv51_1: R.Tensor((1, 128, 768), dtype="float32")) -> R.Tensor((12, 64, 128), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv55 = R.call_tir(cls.reshape5, (lv51_1,), out_sinfo=R.Tensor((1, 128, 12, 64), dtype="float32"))
            lv56 = R.call_tir(cls.transpose, (lv55,), out_sinfo=R.Tensor((1, 12, 128, 64), dtype="float32"))
            lv61 = R.call_tir(cls.transpose1, (lv56,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            lv64 = R.call_tir(cls.broadcast_to2, (lv61,), out_sinfo=R.Tensor((1, 12, 64, 128), dtype="float32"))
            gv = R.call_tir(cls.reshape7, (lv64,), out_sinfo=R.Tensor((12, 64, 128), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_reshape8_multiply_add3(lv66: R.Tensor((12, 128, 128), dtype="float32"), lv45: R.Tensor((1, 1, 128, 128), dtype="float32")) -> R.Tensor((1, 12, 128, 128), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv67 = R.call_tir(cls.reshape8, (lv66,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            lv68 = R.call_tir(cls.multiply, (lv67,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            gv = R.call_tir(cls.add3, (lv68, lv45), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_reshape_cast_reshape1(input_ids: R.Tensor((1, 128), dtype="int64")) -> R.Tensor((128,), dtype="int32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv = R.call_tir(cls.reshape, (input_ids,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv1 = R.call_tir(cls.cast, (lv,), out_sinfo=R.Tensor((1, 128), dtype="int32"))
            gv = R.call_tir(cls.reshape1, (lv1,), out_sinfo=R.Tensor((128,), dtype="int32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_softmax_broadcast_to3(lv69: R.Tensor((1, 12, 128, 128), dtype="float32")) -> R.Tensor((1, 12, 128, 128), dtype="float32"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv70 = R.call_tir(cls.softmax, (lv69,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            gv = R.call_tir(cls.broadcast_to3, (lv70,), out_sinfo=R.Tensor((1, 12, 128, 128), dtype="float32"))
            R.output(gv)
        return gv

    @R.function(private=True)
    def fused_strided_slice_subtract_concatenate_strided_slice1_strided_slice2_subtract1_not_equal(lv7: R.Tensor((1, 128), dtype="int64")) -> R.Tensor((1, 128), dtype="bool"):
        R.func_attr({"Primitive": True})
        cls = Module
        with R.dataflow():
            lv13 = R.call_tir(cls.strided_slice, (lv7,), out_sinfo=R.Tensor((1, 1), dtype="int64"))
            lv14 = R.call_tir(cls.subtract, (lv13,), out_sinfo=R.Tensor((1, 1), dtype="int64"))
            lv15 = R.call_tir(cls.concatenate, (lv14, lv7), out_sinfo=R.Tensor((1, 129), dtype="int64"))
            lv16 = R.call_tir(cls.strided_slice1, (lv15,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv17 = R.call_tir(cls.strided_slice2, (lv15,), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            lv18 = R.call_tir(cls.subtract1, (lv17, lv16), out_sinfo=R.Tensor((1, 128), dtype="int64"))
            gv = R.call_tir(cls.not_equal, (lv18,), out_sinfo=R.Tensor((1, 128), dtype="bool"))
            R.output(gv)
        return gv

    @R.function
    def main(input_ids: R.Tensor((1, 128), dtype="int64"), p_m_transformer_wte_weight: R.Tensor((50257, 768), dtype="float32"), p_m_transformer_wpe_weight: R.Tensor((1024, 768), dtype="float32"), p_m_transformer_h_0_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_0_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_0_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_0_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_0_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_0_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_0_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_0_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_0_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_0_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_0_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_0_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_1_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_1_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_1_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_1_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_1_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_1_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_1_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_2_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_2_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_2_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_2_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_2_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_2_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_2_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_3_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_3_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_3_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_3_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_3_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_3_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_3_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_4_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_4_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_4_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_4_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_4_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_4_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_4_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_5_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_5_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_5_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_5_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_5_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_5_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_5_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_6_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_6_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_6_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_6_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_6_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_6_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_6_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_7_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_7_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_7_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_7_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_7_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_7_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_7_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_8_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_8_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_8_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_8_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_8_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_8_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_8_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_9_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_9_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_9_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_9_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_9_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_9_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_9_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_10_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_10_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_10_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_10_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_10_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_10_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_10_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_ln_1_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_ln_1_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_attn_c_attn_weight: R.Tensor((768, 2304), dtype="float32"), p_m_transformer_h_11_attn_c_attn_bias: R.Tensor((2304,), dtype="float32"), p_m_transformer_h_11_attn_c_proj_weight: R.Tensor((768, 768), dtype="float32"), p_m_transformer_h_11_attn_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_ln_2_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_ln_2_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_h_11_mlp_c_fc_weight: R.Tensor((768, 3072), dtype="float32"), p_m_transformer_h_11_mlp_c_fc_bias: R.Tensor((3072,), dtype="float32"), p_m_transformer_h_11_mlp_c_proj_weight: R.Tensor((3072, 768), dtype="float32"), p_m_transformer_h_11_mlp_c_proj_bias: R.Tensor((768,), dtype="float32"), p_m_transformer_ln_f_weight: R.Tensor((768,), dtype="float32"), p_m_transformer_ln_f_bias: R.Tensor((768,), dtype="float32"), p_m_lm_head_weight: R.Tensor((50257, 768), dtype="float32")) -> R.Tuple(R.Tensor((1, 128, 50257), dtype="float32")):
        R.func_attr({"num_input": 1})
        cls = Module
        with R.dataflow():
            lv: R.Tensor((128,), dtype="int32") = cls.fused_reshape_cast_reshape1(input_ids)
            lv3 = R.call_tir(cls.take, (p_m_lm_head_weight, lv), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv5: R.Tensor((128,), dtype="int64") = metadata["relax.expr.Constant"][0]
            lv1: R.Tensor((1, 128), dtype="int64") = cls.fused_add_expand_dims(lv5)
            lv2: R.Tensor((128,), dtype="int32") = cls.fused_cast_reshape1(lv1)
            lv10 = R.call_tir(cls.take1, (p_m_transformer_wpe_weight, lv2), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv3_1: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_reshape2_add1(lv3, lv10)
            lv4: R.Tensor((1, 128), dtype="bool") = cls.fused_strided_slice_subtract_concatenate_strided_slice1_strided_slice2_subtract1_not_equal(lv1)
            lv20: R.Tensor((1, 128), dtype="bool") = R.cumsum(lv4, axis=-1, dtype="void", exclusive=False)
            lv21: R.Tensor((1,), dtype="int64") = metadata["relax.expr.Constant"][1]
            lv22: R.Tensor((128,), dtype="int64") = metadata["relax.expr.Constant"][2]
            lv5_1: R.Tensor((1, 1, 128, 1), dtype="int64") = cls.fused_add_expand_dims_expand_dims4_expand_dims5(lv22)
            lv24: R.Tensor((128,), dtype="int64") = metadata["relax.expr.Constant"][3]
            lv6: R.Tensor((1, 1, 1, 128), dtype="int64") = cls.fused_add_expand_dims_expand_dims4_expand_dims6(lv24)
            lv7: R.Tensor((1, 1, 1, 1), dtype="int64") = cls.fused_expand_dims1_expand_dims2_expand_dims3(lv21)
            lv_1: R.Tensor((1, 1, 1, 1), dtype="int64") = (lv7, lv5_1)[0]
            lv1_1: R.Tensor((1, 1, 128, 1), dtype="int64") = (lv7, lv5_1)[1]
            lv38 = R.call_tir(cls.index_tensor, (lv20, lv_1, lv1_1), out_sinfo=R.Tensor((1, 1, 128, 1), dtype="bool"))
            lv2_1: R.Tensor((1, 1, 1, 1), dtype="int64") = (lv7, lv6)[0]
            lv3_2: R.Tensor((1, 1, 1, 128), dtype="int64") = (lv7, lv6)[1]
            lv39 = R.call_tir(cls.index_tensor1, (lv20, lv2_1, lv3_2), out_sinfo=R.Tensor((1, 1, 1, 128), dtype="bool"))
            lv44: R.Tensor((), dtype="float32") = R.const(-340282346638528859811704183484516925440.0, "float32")
            lv8: R.Tensor((1, 1, 128, 128), dtype="float32") = cls.fused_full_less_equal_bitwise_and_equal_bitwise_and1_broadcast_to_full1_where(lv6, lv5_1, lv38, lv39, lv44)
            lv46 = R.call_tir(cls.layer_norm, (lv3_1, p_m_transformer_h_0_ln_1_weight, p_m_transformer_h_0_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv47 = R.call_tir(cls.reshape3, (lv46,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv9: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv47, p_m_transformer_h_0_attn_c_attn_weight, p_m_transformer_h_0_attn_c_attn_bias)
            lv10_1: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv9)
            lv11: R.Tensor((1, 128, 768), dtype="float32") = lv10_1[0]
            lv12: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv11)
            lv13: R.Tensor((1, 128, 768), dtype="float32") = lv10_1[1]
            lv14: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv13)
            lv15: R.Tensor((1, 128, 768), dtype="float32") = lv10_1[2]
            lv16: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv15)
            lv66 = R.call_tir(cls.matmul1, (lv12, lv14), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv17: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv66, lv8)
            lv18: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv17)
            lv72 = R.call_tir(cls.reshape9, (lv18,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv75 = R.call_tir(cls.matmul2, (lv72, lv16), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv19: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv75)
            lv20_1: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv19, p_m_transformer_h_0_attn_c_proj_weight, p_m_transformer_h_0_attn_c_proj_bias)
            lv21_1: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv20_1, lv3_1)
            lv84 = R.call_tir(cls.layer_norm, (lv21_1, p_m_transformer_h_0_ln_2_weight, p_m_transformer_h_0_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv85 = R.call_tir(cls.reshape3, (lv84,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv22_1: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv85, p_m_transformer_h_0_mlp_c_fc_weight, p_m_transformer_h_0_mlp_c_fc_bias)
            lv23: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv22_1)
            lv24_1: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv23, p_m_transformer_h_0_mlp_c_proj_weight, p_m_transformer_h_0_mlp_c_proj_bias)
            lv25: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv24_1, lv21_1)
            lv102 = R.call_tir(cls.layer_norm, (lv25, p_m_transformer_h_1_ln_1_weight, p_m_transformer_h_1_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv103 = R.call_tir(cls.reshape3, (lv102,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv26: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv103, p_m_transformer_h_1_attn_c_attn_weight, p_m_transformer_h_1_attn_c_attn_bias)
            lv27: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv26)
            lv28: R.Tensor((1, 128, 768), dtype="float32") = lv27[0]
            lv29: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv28)
            lv30: R.Tensor((1, 128, 768), dtype="float32") = lv27[1]
            lv31: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv30)
            lv32: R.Tensor((1, 128, 768), dtype="float32") = lv27[2]
            lv33: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv32)
            lv122 = R.call_tir(cls.matmul1, (lv29, lv31), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv34: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv122, lv8)
            lv35: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv34)
            lv128 = R.call_tir(cls.reshape9, (lv35,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv131 = R.call_tir(cls.matmul2, (lv128, lv33), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv36: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv131)
            lv37: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv36, p_m_transformer_h_1_attn_c_proj_weight, p_m_transformer_h_1_attn_c_proj_bias)
            lv38_1: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv37, lv25)
            lv140 = R.call_tir(cls.layer_norm, (lv38_1, p_m_transformer_h_1_ln_2_weight, p_m_transformer_h_1_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv141 = R.call_tir(cls.reshape3, (lv140,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv39_1: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv141, p_m_transformer_h_1_mlp_c_fc_weight, p_m_transformer_h_1_mlp_c_fc_bias)
            lv40: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv39_1)
            lv41: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv40, p_m_transformer_h_1_mlp_c_proj_weight, p_m_transformer_h_1_mlp_c_proj_bias)
            lv42: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv41, lv38_1)
            lv158 = R.call_tir(cls.layer_norm, (lv42, p_m_transformer_h_2_ln_1_weight, p_m_transformer_h_2_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv159 = R.call_tir(cls.reshape3, (lv158,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv43: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv159, p_m_transformer_h_2_attn_c_attn_weight, p_m_transformer_h_2_attn_c_attn_bias)
            lv44_1: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv43)
            lv45: R.Tensor((1, 128, 768), dtype="float32") = lv44_1[0]
            lv46_1: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv45)
            lv47_1: R.Tensor((1, 128, 768), dtype="float32") = lv44_1[1]
            lv48: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv47_1)
            lv49: R.Tensor((1, 128, 768), dtype="float32") = lv44_1[2]
            lv50: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv49)
            lv178 = R.call_tir(cls.matmul1, (lv46_1, lv48), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv51: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv178, lv8)
            lv52: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv51)
            lv184 = R.call_tir(cls.reshape9, (lv52,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv187 = R.call_tir(cls.matmul2, (lv184, lv50), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv53: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv187)
            lv54: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv53, p_m_transformer_h_2_attn_c_proj_weight, p_m_transformer_h_2_attn_c_proj_bias)
            lv55: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv54, lv42)
            lv196 = R.call_tir(cls.layer_norm, (lv55, p_m_transformer_h_2_ln_2_weight, p_m_transformer_h_2_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv197 = R.call_tir(cls.reshape3, (lv196,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv56: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv197, p_m_transformer_h_2_mlp_c_fc_weight, p_m_transformer_h_2_mlp_c_fc_bias)
            lv57: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv56)
            lv58: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv57, p_m_transformer_h_2_mlp_c_proj_weight, p_m_transformer_h_2_mlp_c_proj_bias)
            lv59: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv58, lv55)
            lv214 = R.call_tir(cls.layer_norm, (lv59, p_m_transformer_h_3_ln_1_weight, p_m_transformer_h_3_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv215 = R.call_tir(cls.reshape3, (lv214,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv60: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv215, p_m_transformer_h_3_attn_c_attn_weight, p_m_transformer_h_3_attn_c_attn_bias)
            lv61: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv60)
            lv62: R.Tensor((1, 128, 768), dtype="float32") = lv61[0]
            lv63: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv62)
            lv64: R.Tensor((1, 128, 768), dtype="float32") = lv61[1]
            lv65: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv64)
            lv66_1: R.Tensor((1, 128, 768), dtype="float32") = lv61[2]
            lv67: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv66_1)
            lv234 = R.call_tir(cls.matmul1, (lv63, lv65), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv68: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv234, lv8)
            lv69: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv68)
            lv240 = R.call_tir(cls.reshape9, (lv69,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv243 = R.call_tir(cls.matmul2, (lv240, lv67), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv70: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv243)
            lv71: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv70, p_m_transformer_h_3_attn_c_proj_weight, p_m_transformer_h_3_attn_c_proj_bias)
            lv72_1: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv71, lv59)
            lv252 = R.call_tir(cls.layer_norm, (lv72_1, p_m_transformer_h_3_ln_2_weight, p_m_transformer_h_3_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv253 = R.call_tir(cls.reshape3, (lv252,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv73: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv253, p_m_transformer_h_3_mlp_c_fc_weight, p_m_transformer_h_3_mlp_c_fc_bias)
            lv74: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv73)
            lv75_1: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv74, p_m_transformer_h_3_mlp_c_proj_weight, p_m_transformer_h_3_mlp_c_proj_bias)
            lv76: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv75_1, lv72_1)
            lv270 = R.call_tir(cls.layer_norm, (lv76, p_m_transformer_h_4_ln_1_weight, p_m_transformer_h_4_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv271 = R.call_tir(cls.reshape3, (lv270,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv77: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv271, p_m_transformer_h_4_attn_c_attn_weight, p_m_transformer_h_4_attn_c_attn_bias)
            lv78: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv77)
            lv79: R.Tensor((1, 128, 768), dtype="float32") = lv78[0]
            lv80: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv79)
            lv81: R.Tensor((1, 128, 768), dtype="float32") = lv78[1]
            lv82: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv81)
            lv83: R.Tensor((1, 128, 768), dtype="float32") = lv78[2]
            lv84_1: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv83)
            lv290 = R.call_tir(cls.matmul1, (lv80, lv82), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv85_1: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv290, lv8)
            lv86: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv85_1)
            lv296 = R.call_tir(cls.reshape9, (lv86,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv299 = R.call_tir(cls.matmul2, (lv296, lv84_1), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv87: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv299)
            lv88: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv87, p_m_transformer_h_4_attn_c_proj_weight, p_m_transformer_h_4_attn_c_proj_bias)
            lv89: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv88, lv76)
            lv308 = R.call_tir(cls.layer_norm, (lv89, p_m_transformer_h_4_ln_2_weight, p_m_transformer_h_4_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv309 = R.call_tir(cls.reshape3, (lv308,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv90: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv309, p_m_transformer_h_4_mlp_c_fc_weight, p_m_transformer_h_4_mlp_c_fc_bias)
            lv91: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv90)
            lv92: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv91, p_m_transformer_h_4_mlp_c_proj_weight, p_m_transformer_h_4_mlp_c_proj_bias)
            lv93: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv92, lv89)
            lv326 = R.call_tir(cls.layer_norm, (lv93, p_m_transformer_h_5_ln_1_weight, p_m_transformer_h_5_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv327 = R.call_tir(cls.reshape3, (lv326,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv94: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv327, p_m_transformer_h_5_attn_c_attn_weight, p_m_transformer_h_5_attn_c_attn_bias)
            lv95: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv94)
            lv96: R.Tensor((1, 128, 768), dtype="float32") = lv95[0]
            lv97: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv96)
            lv98: R.Tensor((1, 128, 768), dtype="float32") = lv95[1]
            lv99: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv98)
            lv100: R.Tensor((1, 128, 768), dtype="float32") = lv95[2]
            lv101: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv100)
            lv346 = R.call_tir(cls.matmul1, (lv97, lv99), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv102_1: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv346, lv8)
            lv103_1: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv102_1)
            lv352 = R.call_tir(cls.reshape9, (lv103_1,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv355 = R.call_tir(cls.matmul2, (lv352, lv101), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv104: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv355)
            lv105: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv104, p_m_transformer_h_5_attn_c_proj_weight, p_m_transformer_h_5_attn_c_proj_bias)
            lv106: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv105, lv93)
            lv364 = R.call_tir(cls.layer_norm, (lv106, p_m_transformer_h_5_ln_2_weight, p_m_transformer_h_5_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv365 = R.call_tir(cls.reshape3, (lv364,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv107: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv365, p_m_transformer_h_5_mlp_c_fc_weight, p_m_transformer_h_5_mlp_c_fc_bias)
            lv108: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv107)
            lv109: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv108, p_m_transformer_h_5_mlp_c_proj_weight, p_m_transformer_h_5_mlp_c_proj_bias)
            lv110: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv109, lv106)
            lv382 = R.call_tir(cls.layer_norm, (lv110, p_m_transformer_h_6_ln_1_weight, p_m_transformer_h_6_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv383 = R.call_tir(cls.reshape3, (lv382,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv111: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv383, p_m_transformer_h_6_attn_c_attn_weight, p_m_transformer_h_6_attn_c_attn_bias)
            lv112: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv111)
            lv113: R.Tensor((1, 128, 768), dtype="float32") = lv112[0]
            lv114: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv113)
            lv115: R.Tensor((1, 128, 768), dtype="float32") = lv112[1]
            lv116: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv115)
            lv117: R.Tensor((1, 128, 768), dtype="float32") = lv112[2]
            lv118: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv117)
            lv402 = R.call_tir(cls.matmul1, (lv114, lv116), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv119: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv402, lv8)
            lv120: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv119)
            lv408 = R.call_tir(cls.reshape9, (lv120,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv411 = R.call_tir(cls.matmul2, (lv408, lv118), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv121: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv411)
            lv122_1: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv121, p_m_transformer_h_6_attn_c_proj_weight, p_m_transformer_h_6_attn_c_proj_bias)
            lv123: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv122_1, lv110)
            lv420 = R.call_tir(cls.layer_norm, (lv123, p_m_transformer_h_6_ln_2_weight, p_m_transformer_h_6_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv421 = R.call_tir(cls.reshape3, (lv420,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv124: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv421, p_m_transformer_h_6_mlp_c_fc_weight, p_m_transformer_h_6_mlp_c_fc_bias)
            lv125: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv124)
            lv126: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv125, p_m_transformer_h_6_mlp_c_proj_weight, p_m_transformer_h_6_mlp_c_proj_bias)
            lv127: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv126, lv123)
            lv438 = R.call_tir(cls.layer_norm, (lv127, p_m_transformer_h_7_ln_1_weight, p_m_transformer_h_7_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv439 = R.call_tir(cls.reshape3, (lv438,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv128_1: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv439, p_m_transformer_h_7_attn_c_attn_weight, p_m_transformer_h_7_attn_c_attn_bias)
            lv129: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv128_1)
            lv130: R.Tensor((1, 128, 768), dtype="float32") = lv129[0]
            lv131_1: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv130)
            lv132: R.Tensor((1, 128, 768), dtype="float32") = lv129[1]
            lv133: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv132)
            lv134: R.Tensor((1, 128, 768), dtype="float32") = lv129[2]
            lv135: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv134)
            lv458 = R.call_tir(cls.matmul1, (lv131_1, lv133), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv136: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv458, lv8)
            lv137: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv136)
            lv464 = R.call_tir(cls.reshape9, (lv137,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv467 = R.call_tir(cls.matmul2, (lv464, lv135), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv138: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv467)
            lv139: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv138, p_m_transformer_h_7_attn_c_proj_weight, p_m_transformer_h_7_attn_c_proj_bias)
            lv140_1: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv139, lv127)
            lv476 = R.call_tir(cls.layer_norm, (lv140_1, p_m_transformer_h_7_ln_2_weight, p_m_transformer_h_7_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv477 = R.call_tir(cls.reshape3, (lv476,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv141_1: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv477, p_m_transformer_h_7_mlp_c_fc_weight, p_m_transformer_h_7_mlp_c_fc_bias)
            lv142: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv141_1)
            lv143: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv142, p_m_transformer_h_7_mlp_c_proj_weight, p_m_transformer_h_7_mlp_c_proj_bias)
            lv144: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv143, lv140_1)
            lv494 = R.call_tir(cls.layer_norm, (lv144, p_m_transformer_h_8_ln_1_weight, p_m_transformer_h_8_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv495 = R.call_tir(cls.reshape3, (lv494,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv145: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv495, p_m_transformer_h_8_attn_c_attn_weight, p_m_transformer_h_8_attn_c_attn_bias)
            lv146: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv145)
            lv147: R.Tensor((1, 128, 768), dtype="float32") = lv146[0]
            lv148: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv147)
            lv149: R.Tensor((1, 128, 768), dtype="float32") = lv146[1]
            lv150: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv149)
            lv151: R.Tensor((1, 128, 768), dtype="float32") = lv146[2]
            lv152: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv151)
            lv514 = R.call_tir(cls.matmul1, (lv148, lv150), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv153: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv514, lv8)
            lv154: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv153)
            lv520 = R.call_tir(cls.reshape9, (lv154,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv523 = R.call_tir(cls.matmul2, (lv520, lv152), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv155: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv523)
            lv156: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv155, p_m_transformer_h_8_attn_c_proj_weight, p_m_transformer_h_8_attn_c_proj_bias)
            lv157: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv156, lv144)
            lv532 = R.call_tir(cls.layer_norm, (lv157, p_m_transformer_h_8_ln_2_weight, p_m_transformer_h_8_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv533 = R.call_tir(cls.reshape3, (lv532,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv158_1: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv533, p_m_transformer_h_8_mlp_c_fc_weight, p_m_transformer_h_8_mlp_c_fc_bias)
            lv159_1: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv158_1)
            lv160: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv159_1, p_m_transformer_h_8_mlp_c_proj_weight, p_m_transformer_h_8_mlp_c_proj_bias)
            lv161: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv160, lv157)
            lv550 = R.call_tir(cls.layer_norm, (lv161, p_m_transformer_h_9_ln_1_weight, p_m_transformer_h_9_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv551 = R.call_tir(cls.reshape3, (lv550,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv162: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv551, p_m_transformer_h_9_attn_c_attn_weight, p_m_transformer_h_9_attn_c_attn_bias)
            lv163: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv162)
            lv164: R.Tensor((1, 128, 768), dtype="float32") = lv163[0]
            lv165: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv164)
            lv166: R.Tensor((1, 128, 768), dtype="float32") = lv163[1]
            lv167: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv166)
            lv168: R.Tensor((1, 128, 768), dtype="float32") = lv163[2]
            lv169: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv168)
            lv570 = R.call_tir(cls.matmul1, (lv165, lv167), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv170: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv570, lv8)
            lv171: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv170)
            lv576 = R.call_tir(cls.reshape9, (lv171,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv579 = R.call_tir(cls.matmul2, (lv576, lv169), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv172: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv579)
            lv173: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv172, p_m_transformer_h_9_attn_c_proj_weight, p_m_transformer_h_9_attn_c_proj_bias)
            lv174: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv173, lv161)
            lv588 = R.call_tir(cls.layer_norm, (lv174, p_m_transformer_h_9_ln_2_weight, p_m_transformer_h_9_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv589 = R.call_tir(cls.reshape3, (lv588,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv175: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv589, p_m_transformer_h_9_mlp_c_fc_weight, p_m_transformer_h_9_mlp_c_fc_bias)
            lv176: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv175)
            lv177: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv176, p_m_transformer_h_9_mlp_c_proj_weight, p_m_transformer_h_9_mlp_c_proj_bias)
            lv178_1: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv177, lv174)
            lv606 = R.call_tir(cls.layer_norm, (lv178_1, p_m_transformer_h_10_ln_1_weight, p_m_transformer_h_10_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv607 = R.call_tir(cls.reshape3, (lv606,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv179: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv607, p_m_transformer_h_10_attn_c_attn_weight, p_m_transformer_h_10_attn_c_attn_bias)
            lv180: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv179)
            lv181: R.Tensor((1, 128, 768), dtype="float32") = lv180[0]
            lv182: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv181)
            lv183: R.Tensor((1, 128, 768), dtype="float32") = lv180[1]
            lv184_1: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv183)
            lv185: R.Tensor((1, 128, 768), dtype="float32") = lv180[2]
            lv186: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv185)
            lv626 = R.call_tir(cls.matmul1, (lv182, lv184_1), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv187_1: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv626, lv8)
            lv188: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv187_1)
            lv632 = R.call_tir(cls.reshape9, (lv188,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv635 = R.call_tir(cls.matmul2, (lv632, lv186), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv189: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv635)
            lv190: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv189, p_m_transformer_h_10_attn_c_proj_weight, p_m_transformer_h_10_attn_c_proj_bias)
            lv191: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv190, lv178_1)
            lv644 = R.call_tir(cls.layer_norm, (lv191, p_m_transformer_h_10_ln_2_weight, p_m_transformer_h_10_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv645 = R.call_tir(cls.reshape3, (lv644,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv192: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv645, p_m_transformer_h_10_mlp_c_fc_weight, p_m_transformer_h_10_mlp_c_fc_bias)
            lv193: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv192)
            lv194: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv193, p_m_transformer_h_10_mlp_c_proj_weight, p_m_transformer_h_10_mlp_c_proj_bias)
            lv195: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv194, lv191)
            lv662 = R.call_tir(cls.layer_norm, (lv195, p_m_transformer_h_11_ln_1_weight, p_m_transformer_h_11_ln_1_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv663 = R.call_tir(cls.reshape3, (lv662,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv196_1: R.Tensor((128, 2304), dtype="float32") = cls.fused_matmul_add2(lv663, p_m_transformer_h_11_attn_c_attn_weight, p_m_transformer_h_11_attn_c_attn_bias)
            lv197_1: R.Tuple(R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32"), R.Tensor((1, 128, 768), dtype="float32")) = cls.fused_reshape4_split(lv196_1)
            lv198: R.Tensor((1, 128, 768), dtype="float32") = lv197_1[0]
            lv199: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv198)
            lv200: R.Tensor((1, 128, 768), dtype="float32") = lv197_1[1]
            lv201: R.Tensor((12, 64, 128), dtype="float32") = cls.fused_reshape5_transpose_transpose1_broadcast_to2_reshape7(lv200)
            lv202: R.Tensor((1, 128, 768), dtype="float32") = lv197_1[2]
            lv203: R.Tensor((12, 128, 64), dtype="float32") = cls.fused_reshape5_transpose_broadcast_to1_reshape6(lv202)
            lv682 = R.call_tir(cls.matmul1, (lv199, lv201), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv204: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_reshape8_multiply_add3(lv682, lv8)
            lv205: R.Tensor((1, 12, 128, 128), dtype="float32") = cls.fused_softmax_broadcast_to3(lv204)
            lv688 = R.call_tir(cls.reshape9, (lv205,), out_sinfo=R.Tensor((12, 128, 128), dtype="float32"))
            lv691 = R.call_tir(cls.matmul2, (lv688, lv203), out_sinfo=R.Tensor((12, 128, 64), dtype="float32"))
            lv206: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape10_transpose2_reshape11_reshape3(lv691)
            lv207: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul3_add4(lv206, p_m_transformer_h_11_attn_c_proj_weight, p_m_transformer_h_11_attn_c_proj_bias)
            lv208: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add1(lv207, lv195)
            lv700 = R.call_tir(cls.layer_norm, (lv208, p_m_transformer_h_11_ln_2_weight, p_m_transformer_h_11_ln_2_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv701 = R.call_tir(cls.reshape3, (lv700,), out_sinfo=R.Tensor((128, 768), dtype="float32"))
            lv209: R.Tensor((128, 3072), dtype="float32") = cls.fused_matmul4_add5(lv701, p_m_transformer_h_11_mlp_c_fc_weight, p_m_transformer_h_11_mlp_c_fc_bias)
            lv210: R.Tensor((128, 3072), dtype="float32") = cls.fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh_add7_multiply4_reshape13(lv209)
            lv211: R.Tensor((128, 768), dtype="float32") = cls.fused_matmul5_add4(lv210, p_m_transformer_h_11_mlp_c_proj_weight, p_m_transformer_h_11_mlp_c_proj_bias)
            lv212: R.Tensor((1, 128, 768), dtype="float32") = cls.fused_reshape2_add11(lv211, lv208)
            lv718 = R.call_tir(cls.layer_norm, (lv212, p_m_transformer_ln_f_weight, p_m_transformer_ln_f_bias), out_sinfo=R.Tensor((1, 128, 768), dtype="float32"))
            lv213: R.Tensor((128, 768), dtype="float32") = cls.fused_reshape14_reshape3(lv718)
            lv720 = R.call_tir(cls.transpose3, (p_m_lm_head_weight,), out_sinfo=R.Tensor((768, 50257), dtype="float32"))
            lv722 = R.call_tir(cls.matmul6, (lv213, lv720), out_sinfo=R.Tensor((128, 50257), dtype="float32"))
            lv723 = R.call_tir(cls.reshape15, (lv722,), out_sinfo=R.Tensor((1, 128, 50257), dtype="float32"))
            gv: R.Tuple(R.Tensor((1, 128, 50257), dtype="float32")) = (lv723,)
            R.output(gv)
        return gv

# Metadata omitted. Use show_meta=True in script() method to show it.