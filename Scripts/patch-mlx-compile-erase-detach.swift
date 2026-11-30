#!/usr/bin/env swift
// Detach a compiled trace's arrays when its compile-cache entry is erased.
//
// A compiled function's trace (CompilerCache::CacheEntry::tape, inputs,
// outputs) is a graph of tracer arrays whose leaves are the model weights.
// The entry is erased in mlx-swift's CompiledFunction.deinit (unload), but
// the tracer arrays can outlive the entry: the fused `Compiled` primitives
// hold them (inputs_, outputs_, tape_) and the compiled outputs hold the
// primitives back, and Metal command-buffer bookkeeping can keep references
// to arrays it encoded. Any such lingering reference kept the whole trace —
// and through it a Ling-3.2-air segment's weights, 9936 MiB per compiled
// segment (2026-11-30) — resident after an unload, with the compile cache
// itself empty.
//
// Erasing an entry means nobody can use the trace any more, so detach every
// array in it first: detach() drops the array's primitive, inputs and
// siblings, which releases the Compiled primitives and the weights they
// referenced. A lingering reference then retains an empty descriptor.
//
// Upstream erases the entry as is; we only add the detach pass. No-op when the
// file is absent or already patched. Run from repo root.

import Foundation

let marker = "NOVAMLX_COMPILE_ERASE_DETACH"
let file = "vendors/mlx-swift/Source/Cmlx/mlx/mlx/compile.cpp"
let old = """
  void erase(std::uintptr_t fun_id) {
    std::unique_lock lock(mutex_);
    cache_.erase(fun_id);
  }

  void clear() {
    std::unique_lock lock(mutex_);
    cache_.clear();
  }
"""
let new = """
  // NOVAMLX_COMPILE_ERASE_DETACH: the entry is going away, so nothing can use
  // its trace any more. Detach every array in it (drops primitive, inputs and
  // siblings) so that references to these arrays that outlive the entry —
  // from the Compiled primitives of the trace or from Metal command buffers —
  // no longer pin the Compiled primitives or the weights they captured.
  static void hollow_entries(std::vector<CacheEntry>& entries) {
    for (auto& entry : entries) {
      for (auto* vec : {&entry.tape, &entry.outputs, &entry.inputs}) {
        for (auto& a : *vec) {
          if (a.has_primitive() || !a.inputs().empty() || !a.siblings().empty()) {
            a.detach();
          }
        }
      }
    }
  }

  void erase(std::uintptr_t fun_id) {
    std::unique_lock lock(mutex_);
    if (auto it = cache_.find(fun_id); it != cache_.end() && it->second) {
      hollow_entries(*it->second);
    }
    cache_.erase(fun_id);
  }

  void clear() {
    std::unique_lock lock(mutex_);
    for (auto& [_, entries] : cache_) {
      if (entries) {
        hollow_entries(*entries);
      }
    }
    cache_.clear();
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
guard text.components(separatedBy: old).count == 2 else {
    print("  \(file): CompileCache::erase/clear not found; leaving untouched")
    exit(0)
}
try fm.setAttributes([.posixPermissions: 0o644], ofItemAtPath: file)
try text.replacingOccurrences(of: old, with: new).write(toFile: file, atomically: false, encoding: .utf8)
print("  \(file): erasing a compile-cache entry detaches its trace")
