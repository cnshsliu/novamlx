#!/usr/bin/env swift
// Install DFlash target hooks into mlx-swift-lm.
//
// NovaMLX compiles against upstream ml-explore/mlx-swift-lm (no DFlash types)
// and against the local fork (DFlash already on the text model). This script:
//
// - adds `protocol DFlashTarget` when upstream does not have it, so NovaMLX's
//   typealias compiles;
// - adds `novamlxDFlashVerify` / embedding / lm_head on Qwen3.5 text and VLM.
//
// Hook bodies live in Scripts/dflash-hooks/*.swift.in. Idempotent: files that
// already contain NOVAMLX_DFLASH_HOOK are left alone.
//
// Usage: swift Scripts/install-dflash-hooks.swift [mlx-swift-lm]

import Foundation

let marker = "NOVAMLX_DFLASH_HOOK"
let fm = FileManager.default
let hooksDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("dflash-hooks")

func hook(_ name: String) -> String {
    let url = hooksDir.appendingPathComponent("\(name).swift.in")
    guard let text = try? String(contentsOf: url, encoding: .utf8) else {
        FileHandle.standardError.write(Data("missing hook template \(url.path)\n".utf8))
        exit(1)
    }
    return text
}

func isDir(_ url: URL) -> Bool {
    var d: ObjCBool = false
    return fm.fileExists(atPath: url.path, isDirectory: &d) && d.boolValue
}

func appendOnce(_ url: URL, _ body: String) throws {
    var text = try String(contentsOf: url, encoding: .utf8)
    if text.contains(marker) {
        print("→ \(url.relativePath) already has \(marker)")
        return
    }
    if !text.hasSuffix("\n") { text += "\n" }
    try (text + "\n" + body).write(to: url, atomically: false, encoding: .utf8)
    print("→ installed DFlash hook in \(url.relativePath)")
}

func ensureProtocol(_ root: URL) throws {
    let common = root.appendingPathComponent("Libraries/MLXLMCommon")
    guard isDir(common) else { return }
    let files = (try? fm.contentsOfDirectory(at: common, includingPropertiesForKeys: nil)) ?? []
    for f in files where f.pathExtension == "swift" {
        if let t = try? String(contentsOf: f, encoding: .utf8), t.contains("protocol DFlashTarget") {
            print("→ DFlashTarget already in \(f.lastPathComponent)")
            return
        }
    }
    let dest = common.appendingPathComponent("NovamlxDFlashTarget.swift")
    try hook("Protocol").write(to: dest, atomically: false, encoding: .utf8)
    print("→ wrote \(dest.relativePath)")
}

let args = CommandLine.arguments.dropFirst()
let root = URL(fileURLWithPath: args.first ?? "mlx-swift-lm")
guard isDir(root) else {
    print("mlx-swift-lm not found at \(root.relativePath), skipping DFlash hooks")
    exit(0)
}
do {
    try ensureProtocol(root)
    let text = root.appendingPathComponent("Libraries/MLXLLM/Models/Qwen35.swift")
    let vision = root.appendingPathComponent("Libraries/MLXVLM/Models/Qwen35.swift")
    if let source = try? String(contentsOf: text, encoding: .utf8) {
        try appendOnce(text, hook(source.contains("func dflashVerify") ? "TextDelegate" : "TextUpstream"))
    }
    if let source = try? String(contentsOf: vision, encoding: .utf8) {
        try appendOnce(vision, hook(source.contains("let faIdx: Int?") ? "VLMUpstream" : "VLMFork"))
    }
} catch {
    FileHandle.standardError.write(Data("install-dflash-hooks: \(error)\n".utf8))
    exit(1)
}
