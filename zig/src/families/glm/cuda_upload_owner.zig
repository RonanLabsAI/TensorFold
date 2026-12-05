//! Transfer a GLM device upload and its label together, or free both before returning an allocation failure.
const std = @import("std");
const cuda = @import("cuda");

pub fn keep(L: anytype, buffer: cuda.DeviceBuffer, comptime fmt: []const u8, args: anytype) !u64 {
    var b = buffer;
    errdefer b.free();
    const name = try std.fmt.allocPrint(L.gpa, fmt, args);
    errdefer L.gpa.free(name);
    try L.w.buffers.ensureUnusedCapacity(L.gpa, 1);
    try L.w.named.ensureUnusedCapacity(L.gpa, 1);
    L.w.buffers.appendAssumeCapacity(b);
    L.w.named.appendAssumeCapacity(.{ .name = name, .ptr = b.ptr, .len = b.len });
    return b.ptr;
}

/// Transfer a mapped pinned host buffer and its label together, or free both before returning any error.
pub fn keepHost(L: anytype, buffer: cuda.HostBuffer, comptime fmt: []const u8, args: anytype) !u64 {
    var b = buffer;
    errdefer b.free();
    const ptr = try b.device();
    const name = try std.fmt.allocPrint(L.gpa, fmt, args);
    errdefer L.gpa.free(name);
    try L.w.host_buffers.ensureUnusedCapacity(L.gpa, 1);
    try L.w.named.ensureUnusedCapacity(L.gpa, 1);
    L.w.host_buffers.appendAssumeCapacity(b);
    L.w.named.appendAssumeCapacity(.{ .name = name, .ptr = ptr, .len = b.bytes.len });
    return ptr;
}

test "a GLM upload and its label have one owner through every registration allocation failure" {
    const F = struct {
        var frees: usize = 0;
        fn alloc(p: *u64, _: usize) callconv(.c) cuda.abi.Result {
            p.* = 256;
            return cuda.abi.success;
        }
        fn free(_: u64) callconv(.c) cuda.abi.Result {
            frees += 1;
            return cuda.abi.success;
        }
        const Named = struct { name: []u8, ptr: u64, len: usize };
        const W = struct {
            buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
            named: std.ArrayList(Named) = .empty,
        };
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuMemAlloc_v2 = F.alloc;
    driver.api.cuMemFree_v2 = F.free;
    var at: usize = 0;
    while (true) : (at += 1) {
        F.frees = 0;
        var fail = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = at });
        const gpa = fail.allocator();
        var w: F.W = .{};
        defer w.buffers.deinit(gpa);
        defer w.named.deinit(gpa);
        var loader = .{ .gpa = gpa, .w = &w };
        const buffer = try cuda.DeviceBuffer.alloc(&driver, 1);
        const result = keep(&loader, buffer, "upload.{d}", .{at});
        defer if (F.frees == 0 and w.buffers.items.len == 0) {
            var orphan = buffer;
            orphan.free();
        };
        if (fail.has_induced_failure) {
            try std.testing.expectError(error.OutOfMemory, result);
            try std.testing.expectEqual(@as(usize, 0), w.buffers.items.len);
            try std.testing.expectEqual(@as(usize, 0), w.named.items.len);
            try std.testing.expectEqual(@as(usize, 1), F.frees);
        } else {
            _ = try result;
            try std.testing.expectEqual(@as(usize, 1), w.buffers.items.len);
            try std.testing.expectEqual(@as(usize, 1), w.named.items.len);
            try std.testing.expectEqual(@as(usize, 0), F.frees);
            w.buffers.items[0].free();
            gpa.free(w.named.items[0].name);
            try std.testing.expectEqual(@as(usize, 1), F.frees);
            break;
        }
    }
    try std.testing.expect(at >= 3);
}

test "a GLM mapped host upload and its label have one owner through every registration allocation failure" {
    const F = struct {
        var frees: usize = 0;
        var storage: [64]u8 align(16) = undefined;
        fn allocHost(p: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
            p.* = &storage;
            return cuda.abi.success;
        }
        fn freeHost(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
            frees += 1;
            return cuda.abi.success;
        }
        fn getDevPtr(p: *cuda.abi.DevicePtr, _: ?*anyopaque, _: c_uint) callconv(.c) cuda.abi.Result {
            p.* = 0x1000;
            return cuda.abi.success;
        }
        const Named = struct { name: []u8, ptr: u64, len: usize };
        const W = struct {
            host_buffers: std.ArrayList(cuda.HostBuffer) = .empty,
            named: std.ArrayList(Named) = .empty,
        };
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuMemHostAlloc = F.allocHost;
    driver.api.cuMemFreeHost = F.freeHost;
    driver.api.cuMemHostGetDevicePointer_v2 = F.getDevPtr;
    var at: usize = 0;
    while (true) : (at += 1) {
        F.frees = 0;
        var fail = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = at });
        const gpa = fail.allocator();
        var w: F.W = .{};
        defer w.host_buffers.deinit(gpa);
        defer w.named.deinit(gpa);
        var loader = .{ .gpa = gpa, .w = &w };
        const buffer = try cuda.HostBuffer.allocMapped(&driver, 16);
        const result = keepHost(&loader, buffer, "host_upload.{d}", .{at});
        defer if (F.frees == 0 and w.host_buffers.items.len == 0) {
            var orphan = buffer;
            orphan.free();
        };
        if (fail.has_induced_failure) {
            try std.testing.expectError(error.OutOfMemory, result);
            try std.testing.expectEqual(@as(usize, 0), w.host_buffers.items.len);
            try std.testing.expectEqual(@as(usize, 0), w.named.items.len);
            try std.testing.expectEqual(@as(usize, 1), F.frees);
        } else {
            const ptr = try result;
            try std.testing.expectEqual(@as(u64, 0x1000), ptr);
            try std.testing.expectEqual(@as(usize, 1), w.host_buffers.items.len);
            try std.testing.expectEqual(@as(usize, 1), w.named.items.len);
            try std.testing.expectEqual(@as(usize, 0), F.frees);
            w.host_buffers.items[0].free();
            gpa.free(w.named.items[0].name);
            try std.testing.expectEqual(@as(usize, 1), F.frees);
            break;
        }
    }
    try std.testing.expect(at >= 3);
}
