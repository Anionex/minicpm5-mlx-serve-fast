const c = @import("mlx_c");
const A = c.mlx_array;
pub const Kernel = struct {
    handle: c.mlx_fast_metal_kernel,
    cfg: c.mlx_fast_metal_kernel_config,

    pub fn init(comptime pair: bool) !Kernel {
        const names = if (pair) [_][*:0]const u8{ "x", "gw", "gs", "gb", "uw", "us", "ub", "ids", "sgw", "sgs", "sgb", "tab" } else [_][*:0]const u8{ "x", "dw", "ds", "db", "ids", "scores", "sw", "ss", "sb" };
        const ins = c.mlx_vector_string_new_data(@ptrCast(@constCast(&names)), names.len);
        defer _ = c.mlx_vector_string_free(ins);
        const outs = c.mlx_vector_string_new_data(@ptrCast(@constCast(&[_][*:0]const u8{"y"})), 1);
        defer _ = c.mlx_vector_string_free(outs);
        const handle = c.mlx_fast_metal_kernel_new(if (pair) "minicpm5_expert_gateup" else "minicpm5_expert_down", ins, outs, if (pair) @embedFile("paired.metal") else @embedFile("down.metal"), @embedFile("affine.metal"), true, false);
        errdefer c.mlx_fast_metal_kernel_free(handle);
        const cfg = c.mlx_fast_metal_kernel_config_new();
        errdefer c.mlx_fast_metal_kernel_config_free(cfg);
        const w = if (pair) 512 else 2048;
        const shape = if (pair) [_]c_int{ 17, 512 } else [_]c_int{ 1, 1, 2048 };
        if (c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", w) != 0 or c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", if (pair) 2048 else 512) != 0 or c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", 4) != 0 or c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, shape.len, if (pair) c.MLX_FLOAT32 else c.MLX_BFLOAT16) != 0 or c.mlx_fast_metal_kernel_config_set_grid(cfg, 32, w / 4, if (pair) 17 else 16) != 0 or c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, if (pair) 4 else 1, if (pair) 1 else 16) != 0) return error.KernelConfig;
        return .{ .handle = handle, .cfg = cfg };
    }
    pub fn apply(self: Kernel, input: []const A, s: c.mlx_stream) !A {
        const ins = c.mlx_vector_array_new_data(input.ptr, input.len);
        defer _ = c.mlx_vector_array_free(ins);
        var out = c.mlx_vector_array_new();
        defer _ = c.mlx_vector_array_free(out);
        if (c.mlx_fast_metal_kernel_apply(&out, self.handle, ins, self.cfg, s) != 0) return error.KernelApply;
        var y = c.mlx_array_new();
        if (c.mlx_vector_array_get(&y, out, 0) != 0) return error.KernelResult;
        return y;
    }
    pub fn deinit(self: Kernel) void {
        c.mlx_fast_metal_kernel_free(self.handle);
        c.mlx_fast_metal_kernel_config_free(self.cfg);
    }
};
