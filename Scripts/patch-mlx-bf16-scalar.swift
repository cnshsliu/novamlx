#!/usr/bin/env swift
// Build bfloat16 scalars from their bits instead of float32 + astype.
//
// mlx-swift's MLXArray(bfloat16:) makes a float32 scalar and calls mlx_astype.
// Every op that mixes a Swift scalar with a bfloat16 array (x * 0.5, x + 1)
// promotes the scalar through that initializer, so each evaluation runs one
// extra AsType kernel per scalar. Python MLX builds the bf16 scalar directly.
//
// Upstream PR: https://github.com/ml-explore/mlx-swift/pull/534
// Drop this script once that PR is in the vendored mlx-swift (the script then
// prints "upstream fix present"). No-op when vendors is absent or already
// patched. Run from repo root.

import Foundation

let marker = "NOVAMLX_BF16_SCALAR"
let file = "vendors/mlx-swift/Source/MLX/MLXArray+Init.swift"
let old = """
    public convenience init(bfloat16 value: Float32) {
        let stream = StreamOrDevice.default
        let v_mlx = mlx_array_new_float(Float32(value))
        defer { mlx_array_free(v_mlx) }
        var v_bfloat = mlx_array_new()
        mlx_astype(&v_bfloat, v_mlx, DType.bfloat16.cmlxDtype, stream.ctx)
        self.init(v_bfloat)
    }
"""
let new = """
    public convenience init(bfloat16 value: Float32) {
        // \(marker): build the scalar from its bfloat16 bits; an astype from
        // float32 leaves an AsType node in every graph that uses the scalar.
        // Upstream PR https://github.com/ml-explore/mlx-swift/pull/534
        var bits = Self.bfloat16Bits(value)
        self.init(
            withUnsafePointer(to: &bits) { ptr in
                mlx_array_new_data(ptr, [], 0, DType.bfloat16.cmlxDtype)
            })
    }

    /// Round-to-nearest-even float32 -> bfloat16 conversion, matching
    /// `_MLX_BFloat16(const float&)` in `mlx/types/bf16.h`.
    static func bfloat16Bits(_ value: Float32) -> UInt16 {
        if value.isNaN { return 0x7FC0 }
        var u = value.bitPattern
        u &+= ((u >> 16) & 1) &+ 0x7FFF
        return UInt16(truncatingIfNeeded: u >> 16)
    }
"""

let fm = FileManager.default
guard fm.fileExists(atPath: file) else {
    print("  \(file) not found")
    exit(0)
}
let text = try String(contentsOfFile: file, encoding: .utf8)
if text.contains(marker) {
    print("  \(file) already patched")
    exit(0)
}
if text.contains("static func bfloat16Bits") || !text.contains("mlx_astype(&v_bfloat") {
    print("  \(file): upstream fix present (PR #534 merged?); this patch can be removed")
    exit(0)
}
guard text.contains(old) else {
    print("  WARNING: \(file): init(bfloat16:) changed upstream; leaving untouched")
    exit(0)
}
try fm.setAttributes([.posixPermissions: 0o644], ofItemAtPath: file)
try text.replacingOccurrences(of: old, with: new).write(toFile: file, atomically: false, encoding: .utf8)
print("  \(file): bfloat16 scalars no longer go through astype")
