//! Amazon Ergo 1.1T CUDA family root module.
pub const config = @import("config.zig");
pub const weights = @import("weights.zig");
pub const kernels = @import("kernels.zig");
pub const forward = @import("forward.zig");
pub const backend = @import("backend.zig");
pub const tail = @import("tail.zig");
pub const native = @import("native.zig");

test {
    _ = config;
}
