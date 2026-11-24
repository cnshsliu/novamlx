#!/usr/bin/env swift
// Register a missing Metal command encoder on the evaluating thread.
//
// MLX keeps GPU command encoders in a thread-local map. `new_stream` inserts
// the encoder only on the creating pthread. A later `async_eval` on the worker
// MLX thread then throws `There is no Stream(gpu, N) in current thread` even
// when that thread's `Stream.gpu` is index 0. Installing an encoder for that
// index on the thread that is evaluating lets the eval proceed. This only runs
// when the lookup would have thrown. See PATCHES.md.
//
// Idempotent. Exits 0 when vendors/mlx-swift is absent. Exits 1 when the throw
// is present but the patch cannot be applied.

import Foundation

let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
let marker = "NOVAMLX_STREAM_PATCH"
let fm = FileManager.default

func regex(_ pattern: String) -> NSRegularExpression {
    try! NSRegularExpression(pattern: pattern, options: [.dotMatchesLineSeparators])
}

let throwRE = regex(
    #"throw\s+std::runtime_error\s*\(\s*fmt::format\s*\(\s*"There is no Stream\(gpu, \{\}\) in current thread\."\s*,\s*s\.index\s*\)\s*\)\s*;"#)
let emplaceRE = regex(#"void\s+new_stream\s*\(\s*Stream\s+\w+\s*\)\s*\{.*?encoders\.try_emplace\s*\((.*?)\)\s*;"#)

func rel(_ url: URL) -> String {
    String(url.path.dropFirst(root.path.count + 1))
}

func emplaceArgs(_ evalCpp: String) -> String? {
    let ns = evalCpp as NSString
    guard let m = emplaceRE.firstMatch(in: evalCpp, range: NSRange(location: 0, length: ns.length)) else {
        return nil
    }
    let args = ns.substring(with: m.range(at: 1))
        .split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    return regex(#"\bd\b"#).stringByReplacingMatches(
        in: args, range: NSRange(location: 0, length: (args as NSString).length),
        withTemplate: "novamlx_device")
}

func replacement(_ args: String) -> String {
    "{\n"
        + "        // \(marker): this stream index was created on another pthread.\n"
        + "        // Evaluate on this thread by installing a local encoder.\n"
        + "        auto& novamlx_device = device(s.device);\n"
        + "        it = encoders.try_emplace(\(args)).first;\n"
        + "      }"
}

enum Status { case patched, already, noThrow, shape }

func patchDevice(_ deviceCpp: URL, args: String) throws -> Status {
    let text = try String(contentsOf: deviceCpp, encoding: .utf8)
    if text.contains(marker) { return .already }
    if !text.contains("There is no Stream(gpu,") { return .noThrow }
    let ns = text as NSString
    guard let m = throwRE.firstMatch(in: text, range: NSRange(location: 0, length: ns.length)) else {
        return .shape
    }
    let patched = ns.replacingCharacters(in: m.range, with: replacement(args))
    try fm.setAttributes([.posixPermissions: 0o644], ofItemAtPath: deviceCpp.path)
    try patched.write(to: deviceCpp, atomically: false, encoding: .utf8)
    return .patched
}

let roots = ["vendors/mlx-swift", ".build/checkouts/mlx-swift"]
    .map { root.appendingPathComponent($0) }
    .filter { var d: ObjCBool = false; return fm.fileExists(atPath: $0.path, isDirectory: &d) && d.boolValue }
if roots.isEmpty {
    print("mlx-swift checkout not present; stream patch skipped")
    exit(0)
}

var failures = 0
func fail(_ message: String) {
    FileHandle.standardError.write(Data("  ERROR: \(message)\n".utf8))
    failures += 1
}

for r in roots {
    let metal = r.appendingPathComponent("Source/Cmlx/mlx/mlx/backend/metal")
    let deviceCpp = metal.appendingPathComponent("device.cpp")
    let evalCpp = metal.appendingPathComponent("eval.cpp")
    guard fm.fileExists(atPath: deviceCpp.path) else { print("  no \(rel(deviceCpp))"); continue }
    guard let evalText = try? String(contentsOf: evalCpp, encoding: .utf8) else {
        fail("\(rel(evalCpp)) missing"); continue
    }
    guard let args = emplaceArgs(evalText) else {
        fail("new_stream try_emplace not found in \(rel(evalCpp))"); continue
    }
    switch try patchDevice(deviceCpp, args: args) {
    case .patched: print("  patched \(rel(deviceCpp)) (\(args))")
    case .already: print("  \(rel(deviceCpp)) already patched")
    case .noThrow: print("  \(rel(deviceCpp)) has no thread-local stream throw; left unchanged")
    case .shape: fail("throw shape not recognized in \(rel(deviceCpp))")
    }
}
exit(failures == 0 ? 0 : 1)
