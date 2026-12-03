const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
pub const model_types = [_][]const u8{"minicpm5_greedy"};
pub const claims = kit.sdk.claimsByType(&model_types);
const alloc = std.heap.c_allocator;
const Quant = struct { bits: u8, group_size: u16, mode: []const u8 = "affine" };
pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    max_position_embeddings: u64,
    n_routed_experts: u32,
    n_shared_experts: u32,
    num_experts_per_tok: u32,
    first_k_dense_replace: u32,
    moe_intermediate_size: u32,
    routed_scaling_factor: f32,
    use_gated_attention: bool,
    tie_word_embeddings: bool,
    bos_token_id: u32,
    eos_token_id: []const u32,
    quantization: ?Quant = null,
    n_group: u32 = 1,
    topk_group: u32 = 1,
    norm_topk_prob: bool = true,
    attention_bias: bool = false,
    mlp_bias: bool = false,
};
pub fn parse(dir: *const abi.PackDir, text: abi.Str, _: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    if (span != null) return abi.Verdict.refuse(.unsupported, "MiniCPM5 requires a full layer span");
    const parsed = std.json.parseFromSlice(Config, alloc, text.slice(), .{ .ignore_unknown_fields = true }) catch return abi.Verdict.refuse(.failed, "Invalid MiniCPM5 MoE config");
    defer parsed.deinit();
    const c = parsed.value;
    if (c.n_shared_experts != 1 or c.n_group != 1 or c.topk_group != 1 or !c.norm_topk_prob or !c.use_gated_attention or c.tie_word_embeddings or c.attention_bias or c.mlp_bias)
        return abi.Verdict.refuse(.unsupported, "Unsupported MiniCPM5 attention or routing configuration");
    if (c.num_hidden_layers == 0 or c.num_hidden_layers > 256 or c.hidden_size == 0 or c.hidden_size > 16384 or c.num_attention_heads == 0 or c.num_attention_heads > 256 or c.num_key_value_heads == 0 or c.num_attention_heads % c.num_key_value_heads != 0 or c.head_dim == 0 or c.head_dim > 512 or c.head_dim % 2 != 0 or c.num_experts_per_tok == 0 or c.num_experts_per_tok > c.n_routed_experts or c.n_routed_experts > 4096 or c.first_k_dense_replace > c.num_hidden_layers or c.eos_token_id.len > abi.max_eos)
        return abi.Verdict.refuse(.failed, "Invalid MiniCPM5 geometry");
    var p: abi.Parsed = .{ .caps = .{ .batches_decode = false, .moe = true, .owns_decode_state = true, .slot_state = true, .prefix_cache = false } };
    if (c.hidden_size == 2048 and c.vocab_size == 130560) p.spec = .{ .native_stages = 1, .native_block = 1 };
    p.shell = .{ .vocab_size = c.vocab_size, .hidden_size = c.hidden_size, .intermediate_size = c.intermediate_size, .num_hidden_layers = c.num_hidden_layers, .num_attention_heads = c.num_attention_heads, .num_key_value_heads = c.num_key_value_heads, .head_dim = c.head_dim, .num_experts_per_tok = c.num_experts_per_tok, .moe_intermediate_size = c.moe_intermediate_size, .max_position_embeddings = c.max_position_embeddings, .context_cap = c.max_position_embeddings, .act_dtype = .bf16, .model_type = abi.Str.of(model_types[0]), .bos = c.bos_token_id, .eos_count = @intCast(c.eos_token_id.len) };
    @memcpy(p.shell.eos[0..c.eos_token_id.len], c.eos_token_id);
    if (c.quantization) |q| {
        if ((q.bits != 4 and q.bits != 8) or q.group_size != 128 or !std.mem.eql(u8, q.mode, "affine")) return abi.Verdict.refuse(.unsupported, "Expected MLX affine 4/8-bit group 128");
        p.shell.quant = .{ .bits = q.bits, .group_size = @intCast(q.group_size), .mode = .affine };
    }
    if (!stub) kit.generation.apply(dir, &p.shell);
    const cfg = alloc.create(Config) catch return abi.Verdict.refuse(.failed, "Out of memory");
    cfg.* = c;
    cfg.eos_token_id = &.{};
    if (cfg.quantization) |*q| q.mode = "affine";
    p.private = cfg;
    out.* = p;
    return .ok;
}
pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}
pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |value| alloc.destroy(@as(*Config, @ptrCast(@alignCast(value))));
    p.private = null;
}
