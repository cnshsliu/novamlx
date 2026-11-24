#!/usr/bin/env swift
// Give swift-mlx-profiler the same mlx-swift as the rest of NovaMLX.
//
// Flux 2 pulls https://github.com/VincentGourbin/swift-mlx-profiler, and that
// package depends on https://github.com/ml-explore/mlx-swift. NovaMLX already
// depends on vendors/mlx-swift. Both identities are `mlx-swift`, so SwiftPM
// warns and will later refuse the graph.
//
// The checkout manifest is mode 0444, so this copies the profiler next to
// vendors/mlx-swift and points both manifests at that path. Run from repo root.

import Foundation

let fm = FileManager.default
let checkout = ".build/checkouts/swift-mlx-profiler"
let vendor = "vendors/swift-mlx-profiler"
let fluxManifest = "vendors/flux-2-swift-mlx/Package.swift"
let marker = "NOVAMLX_PROFILER_MLX_PATH"
let fluxOld = #".package(url: "https://github.com/VincentGourbin/swift-mlx-profiler", from: "1.4.0"),"#
let fluxNew = #".package(name: "swift-mlx-profiler", path: "../swift-mlx-profiler"),  // "# + marker
let mlxOld = #".package(url: "https://github.com/ml-explore/mlx-swift", from: "0.31.3"),"#
let mlxNew = #".package(name: "mlx-swift", path: "../mlx-swift"),  // "# + marker

func read(_ path: String) -> String? { try? String(contentsOfFile: path, encoding: .utf8) }
func write(_ path: String, _ text: String) throws {
    try fm.setAttributes([.posixPermissions: 0o644], ofItemAtPath: path)
    try text.write(toFile: path, atomically: false, encoding: .utf8)
}
func replacingFirst(_ s: String, _ old: String, _ new: String) -> String {
    guard let r = s.range(of: old) else { return s }
    return s.replacingCharacters(in: r, with: new)
}

func copyCheckout() throws {
    try fm.createDirectory(atPath: vendor, withIntermediateDirectories: true)
    for name in try fm.contentsOfDirectory(atPath: checkout) where name != ".git" && name != ".build" {
        try fm.copyItem(atPath: "\(checkout)/\(name)", toPath: "\(vendor)/\(name)")
    }
    guard let walker = fm.enumerator(atPath: vendor) else { return }
    try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: vendor)
    for case let rel as String in walker {
        let p = "\(vendor)/\(rel)"
        var d: ObjCBool = false
        fm.fileExists(atPath: p, isDirectory: &d)
        try fm.setAttributes([.posixPermissions: d.boolValue ? 0o755 : 0o644], ofItemAtPath: p)
    }
    print("  Copied swift-mlx-profiler to \(vendor)")
}

func main() throws {
    guard fm.fileExists(atPath: checkout) else {
        print("  \(checkout) not found")
        return
    }
    if !fm.fileExists(atPath: vendor) { try copyCheckout() }

    let manifest = "\(vendor)/Package.swift"
    var content = read(manifest) ?? ""
    if !content.contains(marker) {
        guard content.contains(mlxOld) else {
            print("  WARNING: profiler mlx-swift dependency line changed. Skipping.")
            return
        }
        content = replacingFirst(content, mlxOld, mlxNew)
        try write(manifest, content)
        print("  Pointed local swift-mlx-profiler at vendors/mlx-swift")
    }

    for (relative, old, new) in [
        ("Sources/MLXProfiler/LLMProfiling.swift",
         "private nonisolated(unsafe) static let llmLock = NSLock()",
         "private static let llmLock = NSLock()"),
        ("Sources/MLXProfiler/TTSProfiling.swift",
         "private nonisolated(unsafe) static let ttsLock = NSLock()",
         "private static let ttsLock = NSLock()"),
    ] {
        let path = "\(vendor)/\(relative)"
        guard let source = read(path), source.contains(old) else { continue }
        try write(path, replacingFirst(source, old, new))
        print("  Dropped unnecessary nonisolated(unsafe) in \(relative)")
    }

    guard let flux = read(fluxManifest) else {
        print("  \(fluxManifest) not found")
        return
    }
    if flux.contains(marker) {
        print("  Flux 2 already uses the local profiler")
        return
    }
    guard flux.contains(fluxOld) else {
        print("  WARNING: Flux 2 profiler dependency line changed. Skipping.")
        return
    }
    try write(fluxManifest, replacingFirst(flux, fluxOld, fluxNew))
    print("  Pointed Flux 2 at vendors/swift-mlx-profiler")
}

do { try main() } catch {
    FileHandle.standardError.write(Data("patch-mlx-profiler-identity: \(error)\n".utf8))
    exit(1)
}
