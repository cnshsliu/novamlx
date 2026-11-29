#!/usr/bin/env swift
// Make MLX's compiled-function cache process-global instead of thread-local.
//
// mlx::core::detail::compile_cache() is `static thread_local`, and a compiled
// trace keeps every array it captured (the model weights) alive until its cache
// entry is erased. The erase runs in mlx-swift's CompiledFunction.deinit, i.e.
// on whichever thread drops the last reference. When a model is traced on the
// MLX executor thread but released from another thread (an unload), the erase
// lands in that other thread's empty cache and the weights stay resident: a
// 68 GB Ling-3.2-air kept 65 GB in the worker after unloading. CompilerCache
// already serializes erase/clear with its own mutex and shares entries through
// shared_ptr for exactly this cross-thread case; the thread_local defeats it.
//
// Upstream keeps the thread_local; we only drop the storage qualifier. No-op
// when the file is absent or already patched. Run from repo root.

import Foundation

let marker = "NOVAMLX_COMPILE_CACHE_GLOBAL"
let file = "vendors/mlx-swift/Source/Cmlx/mlx/mlx/compile.cpp"
let old = "static thread_local auto cache = std::make_shared<CompileCache>();"
let new = """
// NOVAMLX_COMPILE_CACHE_GLOBAL: process-wide, not thread_local, so a
// CompiledFunction released on another thread still erases its trace
// (and frees the weights it captured).
static auto cache = std::make_shared<CompileCache>();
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
guard text.contains(old) else {
    print("  \(file): thread_local cache line not found; leaving untouched")
    exit(0)
}
try fm.setAttributes([.posixPermissions: 0o644], ofItemAtPath: file)
try text.replacingOccurrences(of: old, with: new).write(toFile: file, atomically: false, encoding: .utf8)
print("  \(file): compile cache is now process-global")
