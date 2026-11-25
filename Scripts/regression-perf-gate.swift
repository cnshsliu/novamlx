#!/usr/bin/env swift
// Mac-local regression + performance gate for NovaMLX.
//
// Drives Scripts/regression-suite.json against a running NovaMLX: health →
// unload → load → ready → warm → measure → correctness → unload. Checks
// correctness and compares decode_tps against Scripts/regression-baselines.json.
//
// Unload uses GET /admin/models with loaded:true (resident only after the
// companionReady API split). Companion draft ids are still skipped as a
// belt-and-suspenders filter. Pinned unload-400 models are logged once.
//
// Readiness waits on truthful admin `loaded` for the target plus
// /health.loadedModels >= 1. companionReady is never chat-ready. Warm and
// correctness prefer non-stream chat; measure uses stream for decode_tps with
// a non-stream fallback. Retries log 404 bodies and abort if /health dies.
//
// LLM chat sends enable_thinking=false by default.
//
// Exit non-zero on correctness failure or a decode_tps regression beyond
// tolerance (default −8%; --strict → −5%). Improvements always pass. OCR
// models gate on correctness only.
//
// --seed-baseline skips suspiciously low decode_tps when a suite entry sets
// min_seed_decode_tps or the measured tps is far below an existing baseline.
// Do not commit machine-local baselines from a contended gate run.
//
//     swift Scripts/regression-perf-gate.swift --suite core [--strict] [--seed-baseline]

import Foundation
import SQLite3

setvbuf(stdout, nil, _IOLBF, 0)

let repoRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
let suitePathDefault = repoRoot.appendingPathComponent("Scripts/regression-suite.json").path
let baselinePathDefault = repoRoot.appendingPathComponent("Scripts/regression-baselines.json").path
let homeDir = URL(fileURLWithPath: ProcessInfo.processInfo.environment["HOME"].flatMap { $0.isEmpty ? nil : $0 } ?? NSHomeDirectory())
let resultsDir = homeDir
    .appendingPathComponent(".nova/regression")
// Contention guard vs prior baseline (ratio). Absolute floors are per-model
// via suite `min_seed_decode_tps`. Refuse to overwrite a baseline with a >40% drop.
let seedContentionRatio = 0.60
let retryCodes: Set<Int> = [404, 408, 429, 502, 503, 504]

func die(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

// MARK: - Ordered JSON value
// Keeps key order on output so result and baseline files read like the suite.

indirect enum J {
    case null, bool(Bool), int(Int), double(Double), string(String)
    case array([J]), object([(String, J)])

    subscript(_ key: String) -> J? {
        if case .object(let kv) = self { return kv.first { $0.0 == key }?.1 }
        return nil
    }
    var isNull: Bool { if case .null = self { return true }; return false }
    var str: String? { if case .string(let s) = self { return s }; return nil }
    var list: [J]? { if case .array(let a) = self { return a }; return nil }
    var num: Double? {
        switch self {
        case .int(let i): return Double(i)
        case .double(let d): return d
        case .string(let s): return Double(s.trimmingCharacters(in: .whitespaces))
        case .bool(let b): return b ? 1 : 0
        default: return nil
        }
    }
    /// Python truthiness.
    var truthy: Bool {
        switch self {
        case .null: return false
        case .bool(let b): return b
        case .int(let i): return i != 0
        case .double(let d): return d != 0
        case .string(let s): return !s.isEmpty
        case .array(let a): return !a.isEmpty
        case .object(let o): return !o.isEmpty
        }
    }
    /// `x or default` lookup: missing / null / falsy falls through.
    func or(_ key: String) -> J? { self[key].flatMap { $0.truthy ? $0 : nil } }

    init(any v: Any?) {
        guard let v, !(v is NSNull) else { self = .null; return }
        if let n = v as? NSNumber {
            if CFGetTypeID(n) == CFBooleanGetTypeID() { self = .bool(n.boolValue) }
            else if CFNumberIsFloatType(n) { self = .double(n.doubleValue) }
            else { self = .int(n.intValue) }
        } else if let s = v as? String { self = .string(s) }
        else if let a = v as? [Any] { self = .array(a.map { J(any: $0) }) }
        else if let d = v as? [String: Any] {
            self = .object(d.keys.sorted().map { ($0, J(any: d[$0])) })
        } else { self = .string("\(v)") }
    }
    static func parse(_ data: Data) -> J? {
        var p = JParser(bytes: Array(data))
        p.ws()
        guard let v = p.value() else { return nil }
        p.ws()
        return p.i == p.bytes.count ? v : nil
    }
}

struct JParser {
    let bytes: [UInt8]
    var i = 0
    init(bytes: [UInt8]) { self.bytes = bytes }

    mutating func ws() { while i < bytes.count, [0x20, 0x09, 0x0A, 0x0D].contains(bytes[i]) { i += 1 } }
    mutating func lit(_ s: String, _ v: J) -> J? {
        let b = Array(s.utf8)
        guard i + b.count <= bytes.count, Array(bytes[i..<i + b.count]) == b else { return nil }
        i += b.count
        return v
    }
    mutating func value() -> J? {
        guard i < bytes.count else { return nil }
        switch bytes[i] {
        case UInt8(ascii: "{"):
            i += 1; ws()
            var kv: [(String, J)] = []
            if i < bytes.count, bytes[i] == UInt8(ascii: "}") { i += 1; return .object(kv) }
            while true {
                ws()
                guard let k = string() else { return nil }
                ws()
                guard i < bytes.count, bytes[i] == UInt8(ascii: ":") else { return nil }
                i += 1; ws()
                guard let v = value() else { return nil }
                if let idx = kv.firstIndex(where: { $0.0 == k }) { kv[idx].1 = v } else { kv.append((k, v)) }
                ws()
                guard i < bytes.count else { return nil }
                if bytes[i] == UInt8(ascii: ",") { i += 1; continue }
                if bytes[i] == UInt8(ascii: "}") { i += 1; return .object(kv) }
                return nil
            }
        case UInt8(ascii: "["):
            i += 1; ws()
            var a: [J] = []
            if i < bytes.count, bytes[i] == UInt8(ascii: "]") { i += 1; return .array(a) }
            while true {
                ws()
                guard let v = value() else { return nil }
                a.append(v); ws()
                guard i < bytes.count else { return nil }
                if bytes[i] == UInt8(ascii: ",") { i += 1; continue }
                if bytes[i] == UInt8(ascii: "]") { i += 1; return .array(a) }
                return nil
            }
        case UInt8(ascii: "\""): return string().map { .string($0) }
        case UInt8(ascii: "t"): return lit("true", .bool(true))
        case UInt8(ascii: "f"): return lit("false", .bool(false))
        case UInt8(ascii: "n"): return lit("null", .null)
        default: return number()
        }
    }
    mutating func string() -> String? {
        guard i < bytes.count, bytes[i] == UInt8(ascii: "\"") else { return nil }
        let start = i
        i += 1
        while i < bytes.count, bytes[i] != UInt8(ascii: "\"") {
            i += bytes[i] == UInt8(ascii: "\\") ? 2 : 1
        }
        guard i < bytes.count else { return nil }
        i += 1
        // Let Foundation decode escapes (\uXXXX, surrogate pairs).
        let slice = Data(bytes[start..<i])
        return (try? JSONSerialization.jsonObject(with: slice, options: [.fragmentsAllowed])) as? String
    }
    mutating func number() -> J? {
        let start = i
        while i < bytes.count, "+-0123456789.eE".utf8.contains(bytes[i]) { i += 1 }
        let s = String(decoding: bytes[start..<i], as: UTF8.self)
        if !s.contains(where: { ".eE".contains($0) }), let n = Int(s) { return .int(n) }
        return Double(s).map { .double($0) }
    }
}

extension J {
    static func s(_ v: String?) -> J { v.map { .string($0) } ?? .null }
    static func d(_ v: Double?) -> J { v.map { .double($0) } ?? .null }
    static func b(_ v: Bool?) -> J { v.map { .bool($0) } ?? .null }

    /// Python json.dumps formatting (ensure_ascii, ", " / ": ", or indent).
    func dump(indent: Int? = nil, level: Int = 0) -> String {
        switch self {
        case .null: return "null"
        case .bool(let b): return b ? "true" : "false"
        case .int(let i): return String(i)
        case .double(let d):
            if d.isNaN { return "NaN" }
            if d.isInfinite { return d > 0 ? "Infinity" : "-Infinity" }
            return d == d.rounded() && abs(d) < 1e16 ? String(format: "%.1f", d) : "\(d)"
        case .string(let s): return J.quote(s)
        case .array(let a):
            if a.isEmpty { return "[]" }
            return J.wrap("[", "]", a.map { $0.dump(indent: indent, level: level + 1) }, indent, level)
        case .object(let o):
            if o.isEmpty { return "{}" }
            let sep = ": "
            return J.wrap("{", "}", o.map { J.quote($0.0) + sep + $0.1.dump(indent: indent, level: level + 1) },
                          indent, level)
        }
    }
    static func wrap(_ open: String, _ close: String, _ items: [String], _ indent: Int?, _ level: Int) -> String {
        guard let indent else { return open + items.joined(separator: ", ") + close }
        let inner = String(repeating: " ", count: indent * (level + 1))
        let outer = String(repeating: " ", count: indent * level)
        return open + "\n" + items.map { inner + $0 }.joined(separator: ",\n") + "\n" + outer + close
    }
    static func quote(_ s: String) -> String {
        var out = "\""
        for u in s.utf16 {
            switch u {
            case 0x22: out += "\\\""
            case 0x5C: out += "\\\\"
            case 0x0A: out += "\\n"
            case 0x0D: out += "\\r"
            case 0x09: out += "\\t"
            case 0x08: out += "\\b"
            case 0x0C: out += "\\f"
            case 0x20..<0x7F, 0x7F: out.unicodeScalars.append(Unicode.Scalar(u)!)
            default: out += String(format: "\\u%04x", u)
            }
        }
        return out + "\""
    }
}

extension J {
    /// Python repr() of the decoded value.
    var repr: String {
        switch self {
        case .null: return "None"
        case .bool(let b): return b ? "True" : "False"
        case .string(let s): return pyRepr(s)
        case .array(let a): return "[" + a.map(\.repr).joined(separator: ", ") + "]"
        case .object(let o): return "{" + o.map { pyRepr($0.0) + ": " + $0.1.repr }.joined(separator: ", ") + "}"
        default: return dump()
        }
    }
    /// Python str(): strings unquoted, everything else repr.
    var pystr: String { str ?? repr }
}

/// Python round(x, n) for display/JSON values.
func rnd(_ x: Double, _ places: Int) -> Double {
    let p = pow(10.0, Double(places))
    return (x * p).rounded(.toNearestOrEven) / p
}

// MARK: - OCR fixture PNG
// Black digits "391" on white, 5×7 glyphs at 4× scale with 4px padding.
// IDAT uses stored (uncompressed) deflate blocks so no zlib binding is needed.

func crc32(_ bytes: [UInt8]) -> UInt32 {
    var c: UInt32 = 0xFFFF_FFFF
    for b in bytes {
        c ^= UInt32(b)
        for _ in 0..<8 { c = (c & 1) != 0 ? (c >> 1) ^ 0xEDB8_8320 : c >> 1 }
    }
    return ~c
}

func be32(_ v: UInt32) -> [UInt8] { [UInt8(v >> 24), UInt8((v >> 16) & 0xFF), UInt8((v >> 8) & 0xFF), UInt8(v & 0xFF)] }

func zlibStored(_ raw: [UInt8]) -> [UInt8] {
    var out: [UInt8] = [0x78, 0x01]
    var off = 0
    repeat {
        let n = min(65535, raw.count - off)
        let final: UInt8 = off + n == raw.count ? 1 : 0
        out += [final, UInt8(n & 0xFF), UInt8(n >> 8), UInt8(~n & 0xFF), UInt8((~n >> 8) & 0xFF)]
        out += raw[off..<off + n]
        off += n
    } while off < raw.count
    var a: UInt32 = 1, b: UInt32 = 0
    for x in raw { a = (a + UInt32(x)) % 65521; b = (b + a) % 65521 }
    return out + be32((b << 16) | a)
}

func pngRGB(width: Int, height: Int, rows: [[UInt8]]) -> [UInt8] {
    func chunk(_ tag: String, _ data: [UInt8]) -> [UInt8] {
        let body = Array(tag.utf8) + data
        return be32(UInt32(data.count)) + body + be32(crc32(body))
    }
    let raw: [UInt8] = rows.flatMap { [UInt8(0)] + $0 }
    let ihdr = be32(UInt32(width)) + be32(UInt32(height)) + [8, 2, 0, 0, 0]
    return [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
        + chunk("IHDR", ihdr) + chunk("IDAT", zlibStored(raw)) + chunk("IEND", [])
}

let glyphs: [Character: [String]] = [
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "3": ["01110", "10001", "00001", "00110", "00001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "10001", "01110"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
]

func fixturePNG391() -> [UInt8] {
    let scale = 4, pad = 4, gw = 5, gh = 7
    let text = Array("391")
    var cols: [[[Character]]] = []
    for (i, ch) in text.enumerated() {
        cols.append(glyphs[ch]!.map(Array.init))
        if i + 1 < text.count { cols.append(glyphs[" "]!.map(Array.init)) }
    }
    let width = pad * 2 + gw * cols.count * scale
    let height = pad * 2 + gh * scale
    var rows: [[UInt8]] = []
    for y in 0..<height {
        var row: [UInt8] = []
        // Python floor division: (y - pad) // scale is negative above the pad.
        let gy = Int((Double(y - pad) / Double(scale)).rounded(.down))
        for x in 0..<width {
            var on = false
            if pad <= y, y < height - pad, pad <= x, x < width - pad {
                let gx = (x - pad) / scale
                let ci = gx / gw, cx = gx % gw
                if gy >= 0, gy < gh, ci < cols.count { on = cols[ci][gy][cx] == "1" }
            }
            row += on ? [0, 0, 0] : [255, 255, 255]
        }
        rows.append(row)
    }
    return pngRGB(width: width, height: height, rows: rows)
}

// MARK: - HTTP

enum GateError: Error, CustomStringConvertible {
    case http(Int, J)
    case transport(String, String)  // kind, message
    case fatal(String)

    var description: String {
        switch self {
        case .http(let code, let body): return "HTTP \(code): \(preview(body, 500))"
        case .transport(let kind, let msg): return "\(kind): \(msg)"
        case .fatal(let msg): return msg
        }
    }
}

func preview(_ body: J, _ n: Int) -> String {
    switch body {
    case .object, .array: return String(body.dump().prefix(n))
    case .string(let s): return String(s.prefix(n))
    default: return String(body.dump().prefix(n))
    }
}

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

func makeRequest(_ key: String, _ method: String, _ url: String, _ body: J?, _ timeout: Double) -> URLRequest {
    guard let u = URL(string: url) else { die("bad url \(url)") }
    var r = URLRequest(url: u, timeoutInterval: timeout)
    r.httpMethod = method
    r.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
    r.setValue("application/json", forHTTPHeaderField: "Content-Type")
    if let body { r.httpBody = Data(body.dump().utf8) }
    return r
}

let session: URLSession = {
    let c = URLSessionConfiguration.ephemeral
    c.timeoutIntervalForResource = 24 * 3600
    return URLSession(configuration: c)
}()

/// JSON request. Non-2xx returns (code, body); transport errors throw.
func req(_ key: String, _ method: String, _ url: String, _ body: J? = nil, timeout: Double = 600) throws -> (Int, J) {
    let done = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var res: (Data?, URLResponse?, Error?) = (nil, nil, nil)
    session.dataTask(with: makeRequest(key, method, url, body, timeout)) { d, r, e in
        res = (d, r, e); done.signal()
    }.resume()
    done.wait()
    if let e = res.2 as? URLError {
        throw GateError.transport(e.code == .timedOut ? "TimeoutError" : "URLError", e.localizedDescription)
    }
    if let e = res.2 { throw GateError.transport("OSError", e.localizedDescription) }
    let code = (res.1 as? HTTPURLResponse)?.statusCode ?? 0
    let data = res.0 ?? Data()
    if data.isEmpty { return (code, .null) }
    if let j = J.parse(data) { return (code, j) }
    if (200..<300).contains(code) { throw GateError.fatal("JSONDecodeError: non-JSON body from \(url)") }
    return (code, .object([("raw", .string(String(decoding: data, as: UTF8.self)))]))
}

// MARK: - Chat

final class SSEDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    let done = DispatchSemaphore(value: 0)
    var buffer = Data()
    var status = 0
    var errorBody = Data()
    var error: Error?
    var first: Double?
    var usage: J = .null
    var finish = ""
    var text = ""
    var sawDone = false

    func urlSession(_ s: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        status = (response as? HTTPURLResponse)?.statusCode ?? 0
        completionHandler(.allow)
    }
    func urlSession(_ s: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        if !(200..<300).contains(status) { errorBody.append(data); return }
        if sawDone { return }
        buffer.append(data)
        while let nl = buffer.firstIndex(of: 0x0A) {
            let line = String(decoding: buffer[buffer.startIndex..<nl], as: UTF8.self)
            buffer.removeSubrange(buffer.startIndex...nl)
            handle(line.trimmingCharacters(in: .whitespacesAndNewlines))
            if sawDone { dataTask.cancel(); return }
        }
    }
    func handle(_ line: String) {
        guard line.hasPrefix("data:") else { return }
        let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
        if payload == "[DONE]" { sawDone = true; return }
        guard let ev = J.parse(Data(payload.utf8)) else { return }
        if let u = ev.or("usage") { usage = u }
        guard let ch0 = ev.or("choices")?.list?.first else { return }
        if let f = ch0.or("finish_reason") { finish = f.str ?? f.dump() }
        let delta = ch0.or("delta") ?? .object([])
        let piece = delta.or("content")?.str ?? ""
        if !piece.isEmpty { text += piece }
        if (!piece.isEmpty || delta.or("reasoning_content") != nil) && first == nil { first = now() }
    }
    func urlSession(_ s: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if !sawDone, let e = error as? URLError, e.code != .cancelled { self.error = e }
        else if !sawDone, let e = error, (e as? URLError) == nil { self.error = e }
        // Trailing line without newline (Python iterates it too).
        if error == nil, !buffer.isEmpty, (200..<300).contains(status) {
            handle(String(decoding: buffer, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines))
        }
        done.signal()
    }
}

func chatBody(_ model: String, _ messages: J, _ maxTokens: Int, _ temperature: Double,
              _ thinking: Bool?, stream: Bool) -> J {
    var kv: [(String, J)] = [
        ("model", .string(model)), ("messages", messages),
        ("max_tokens", .int(maxTokens)), ("temperature", .double(temperature)),
        ("stream", .bool(stream)),
    ]
    if stream { kv.append(("stream_options", .object([("include_usage", .bool(true))]))) }
    // Disable CoT so max_tokens are not burned on reasoning before the answer.
    if let thinking {
        kv.append(("enable_thinking", .bool(thinking)))
        kv.append(("chat_template_kwargs", .object([("enable_thinking", .bool(thinking))])))
    }
    return .object(kv)
}

struct ChatResult {
    var ttftMs: Double?
    var e2eS: Double
    var promptTokens: Int
    var completionTokens: Int
    var decodeTps: Double?
    var decodeWallS: Double?
    var prefillTps: Double?
    var finish: String
    var text: String
    var stream: Bool

    func json(_ key: String) -> J {
        switch key {
        case "ttft_ms": return .d(ttftMs)
        case "e2e_s": return .double(e2eS)
        case "prompt_tokens": return .int(promptTokens)
        case "completion_tokens": return .int(completionTokens)
        case "decode_tps": return .d(decodeTps)
        case "decode_wall_s": return .d(decodeWallS)
        case "prefill_tps": return .d(prefillTps)
        case "finish": return .string(finish)
        case "stream": return .bool(stream)
        default: return .null
        }
    }
    func pick(_ keys: [String]) -> J { .object(keys.map { ($0, json($0)) }) }
    var isEmpty: Bool { completionTokens == 0 && text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
}

func intOf(_ j: J?) -> Int { j?.truthy == true ? Int(j?.num ?? 0) : 0 }

func streamChat(_ key: String, _ base: String, _ model: String, _ messages: J, _ maxTokens: Int,
                temperature: Double, timeout: Double, thinking: Bool?) throws -> ChatResult {
    let body = chatBody(model, messages, maxTokens, temperature, thinking, stream: true)
    let d = SSEDelegate()
    let s = URLSession(configuration: .ephemeral, delegate: d, delegateQueue: nil)
    defer { s.finishTasksAndInvalidate() }
    let t0 = now()
    s.dataTask(with: makeRequest(key, "POST", "\(base)/v1/chat/completions", body, timeout)).resume()
    d.done.wait()
    let t1 = now()
    if d.status != 0, !(200..<300).contains(d.status) {
        let j = J.parse(d.errorBody) ?? .object([("raw", .string(String(String(decoding: d.errorBody, as: UTF8.self).prefix(500))))])
        throw GateError.http(d.status, j)
    }
    if let e = d.error as? URLError {
        // A dropped connection after data arrived matches Python's swallowed IncompleteRead.
        if !(e.code == .networkConnectionLost && d.status != 0) {
            throw GateError.transport(e.code == .timedOut ? "TimeoutError" : "URLError", e.localizedDescription)
        }
    } else if let e = d.error {
        throw GateError.transport("OSError", e.localizedDescription)
    }
    let ttft = d.first.map { $0 - t0 } ?? (t1 - t0)
    let pt = intOf(d.usage["prompt_tokens"])
    let ct = intOf(d.usage["completion_tokens"])
    // Tiny decode walls produce absurd tok/s (esp. vendor OCR markup dumps).
    let wall = d.first.map { t1 - $0 } ?? 0
    var decode: Double?
    if ct > 1, d.first != nil, wall >= 0.05 { decode = Double(ct - 1) / wall }
    let prefill = pt != 0 ? Double(pt) / max(ttft, 1e-6) : 0
    return ChatResult(ttftMs: rnd(ttft * 1000, 1), e2eS: rnd(t1 - t0, 2), promptTokens: pt,
                      completionTokens: ct, decodeTps: decode.map { rnd($0, 2) },
                      decodeWallS: d.first != nil ? rnd(wall, 4) : nil, prefillTps: rnd(prefill, 2),
                      finish: d.finish, text: d.text, stream: true)
}

/// Non-stream chat: preferred for warm/correctness (Flint stream can empty/404/crash).
func nonstreamChat(_ key: String, _ base: String, _ model: String, _ messages: J, _ maxTokens: Int,
                   temperature: Double, timeout: Double, thinking: Bool?) throws -> ChatResult {
    let body = chatBody(model, messages, maxTokens, temperature, thinking, stream: false)
    let t0 = now()
    let (code, payload) = try req(key, "POST", "\(base)/v1/chat/completions", body, timeout: timeout)
    let t1 = now()
    if code >= 400 { throw GateError.http(code, payload) }
    let usage = payload.or("usage") ?? .object([])
    var text = "", finish = ""
    if let ch0 = payload.or("choices")?.list?.first {
        finish = ch0.or("finish_reason").map { $0.str ?? $0.dump() } ?? ""
        text = ch0.or("message")?.or("content").map { $0.str ?? $0.dump() } ?? ""
    }
    // Non-stream has no TTFT split; do not invent decode_tps for seeding/gating.
    return ChatResult(ttftMs: nil, e2eS: rnd(t1 - t0, 2), promptTokens: intOf(usage["prompt_tokens"]),
                      completionTokens: intOf(usage["completion_tokens"]), decodeTps: nil,
                      decodeWallS: nil, prefillTps: nil, finish: finish, text: text, stream: false)
}

// MARK: - Health / admin

func healthBody(_ key: String, _ base: String) -> J? {
    guard let (code, body) = try? req(key, "GET", "\(base)/health", timeout: 5),
          code == 200, case .object = body else { return nil }
    return body
}
func healthAlive(_ key: String, _ base: String) -> Bool { healthBody(key, base) != nil }
func healthLoadedCount(_ key: String, _ base: String) -> Int? {
    guard let b = healthBody(key, base) else { return nil }
    return Int(b.or("loadedModels")?.num ?? 0)
}

func waitHealth(_ key: String, _ base: String, seconds: Double = 180) {
    let t0 = now()
    while now() - t0 < seconds {
        for path in ["\(base)/health", "\(base)/v1/models"] {
            if let (code, _) = try? req(key, "GET", path, timeout: 5), code == 200 { return }
        }
        Thread.sleep(forTimeInterval: 2)
    }
    die("API did not come up at \(base)")
}

/// Mirror ResourceLimits.isCompanionDraftModelId (Types.swift). Admin `loaded`
/// is resident-only after the companionReady split; this guard keeps older
/// engines from re-poisoning unload-all.
func isCompanionDraftModelId(_ id: String) -> Bool {
    let name = (id.split(separator: "/", omittingEmptySubsequences: false).last.map(String.init) ?? id).uppercased()
    let isMTP = name.contains("-MTP-") || name.contains("-MTP_") || name.hasSuffix("-MTP")
    return isMTP || name.contains("DFLASH") || name.contains("DSPARK")
}

func adminRows(_ key: String, _ admin: String) -> [J] {
    guard let (code, body) = try? req(key, "GET", "\(admin)/admin/models", timeout: 30), code == 200 else { return [] }
    switch body {
    case .array(let a): return a
    case .object: return (body.or("models") ?? body.or("data"))?.list ?? []
    default: return []
    }
}

func rowId(_ m: J) -> String? {
    guard let v = m.or("id") ?? m.or("modelId") ?? m.or("model_id") else { return nil }
    return v.str ?? v.dump()
}

/// Ids with admin loaded:true (resident/serving).
func loadedIds(_ key: String, _ admin: String, includeCompanions: Bool = false) -> [String] {
    adminRows(key, admin).compactMap { m in
        guard case .object = m, m["loaded"]?.truthy == true, let id = rowId(m) else { return nil }
        return !includeCompanions && isCompanionDraftModelId(id) ? nil : id
    }
}

/// Ids with admin companionReady:true (on-disk draft companions, not chat).
func companionReadyIds(_ key: String, _ admin: String) -> [String] {
    adminRows(key, admin).compactMap { m in
        guard case .object = m, m["companionReady"]?.truthy == true else { return nil }
        return rowId(m)
    }
}

/// Target ready = admin loaded (resident) AND /health.loadedModels >= 1.
func waitModelReady(_ key: String, _ base: String, _ admin: String, _ mid: String, seconds: Double) -> Bool {
    let t0 = now()
    while now() - t0 < seconds {
        let ids = loadedIds(key, admin)
        if ids.contains(mid), let n = healthLoadedCount(key, base), n >= 1 { return true }
        Thread.sleep(forTimeInterval: 1)
    }
    return false
}

func pyList(_ a: [String]) -> String { "[" + a.map { "'\($0)'" }.joined(separator: ", ") + "]" }

/// Unload real loaded models only; skip companions and pinned (unload 400).
func unloadAll(_ key: String, _ admin: String) {
    let ids = loadedIds(key, admin)
    if ids.isEmpty {
        let ghosts = loadedIds(key, admin, includeCompanions: true).filter(isCompanionDraftModelId)
        if !ghosts.isEmpty {
            print("  unload-all: skip \(ghosts.count) companion draft(s) (legacy poisoned loaded:true; prefer companionReady)")
        }
        return
    }
    print("  unload-all (\(ids.count) non-companion loaded)")
    for mid in ids {
        print("  unload \(mid)")
        let code: Int, body: J
        do { (code, body) = try req(key, "POST", "\(admin)/admin/models/unload",
                                    .object([("modelId", .string(mid))]), timeout: 120) }
        catch { print("  unload warn \(mid): \(error)"); continue }
        if code == 400 {
            var detail = body.pystr
            if case .object = body {
                let err = body.or("error") ?? body
                if case .object = err { detail = (err.or("message") ?? err).pystr }
            }
            print("  unload pinned/refused \(mid): HTTP 400 \(detail.prefix(200))")
            continue
        }
        if code >= 400 { print("  unload warn \(mid): HTTP \(code) \(body.repr)") }
    }
    // Settle after eviction so the next load does not race a dying worker.
    Thread.sleep(forTimeInterval: 2)
}

/// Retry transient post-load failures (HTTP 404 / empty completion). Measure
/// may preferStream for decode_tps; an empty stream or 404 falls back to
/// non-stream (text only, decode_tps stays nil). Aborts if /health dies.
func chatWithRetry(_ key: String, _ base: String, _ model: String, _ messages: J, _ maxTokens: Int,
                   temperature: Double, timeout: Double, thinking: Bool?, attempts: Int = 5,
                   label: String, preferStream: Bool) throws -> ChatResult {
    var lastErr: Error?
    var lastEmpty: ChatResult?
    var useStream = preferStream
    for attempt in 1...attempts {
        if !healthAlive(key, base) {
            throw GateError.fatal("\(label): /health dead — abort retries (NovaMLX likely crashed)")
        }
        do {
            let result = useStream
                ? try streamChat(key, base, model, messages, maxTokens, temperature: temperature, timeout: timeout, thinking: thinking)
                : try nonstreamChat(key, base, model, messages, maxTokens, temperature: temperature, timeout: timeout, thinking: thinking)
            if result.isEmpty && attempt < attempts {
                print("  \(label): empty (ct=0, stream=\(useStream ? "True" : "False")) attempt \(attempt)/\(attempts); retry")
                lastEmpty = result
                if useStream {
                    print("  \(label): falling back to non-stream")
                    useStream = false
                }
                if !healthAlive(key, base) { throw GateError.fatal("\(label): /health dead after empty chat — abort") }
                Thread.sleep(forTimeInterval: 2)
                continue
            }
            return result
        } catch GateError.http(let code, let body) {
            lastErr = GateError.http(code, body)
            print("  \(label): HTTP \(code) body=\(preview(body, 400))")
            guard retryCodes.contains(code), attempt < attempts else { throw GateError.http(code, body) }
            if !healthAlive(key, base) { throw GateError.fatal("\(label): /health dead after HTTP \(code) — abort") }
            print("  \(label): retry attempt \(attempt)/\(attempts)")
            if useStream && code == 404 {
                useStream = false
                print("  \(label): switching to non-stream after 404")
            }
            Thread.sleep(forTimeInterval: 2)
        } catch GateError.transport(let kind, let msg) {
            lastErr = GateError.transport(kind, msg)
            if !healthAlive(key, base) { throw GateError.fatal("\(label): /health dead after \(kind) — abort") }
            guard attempt < attempts else { throw GateError.transport(kind, msg) }
            print("  \(label): \(kind) attempt \(attempt)/\(attempts); retry")
            if useStream {
                useStream = false
                print("  \(label): switching to non-stream after transport error")
            }
            Thread.sleep(forTimeInterval: 2)
        }
    }
    if let lastEmpty { return lastEmpty }
    if let lastErr { throw lastErr }
    throw GateError.fatal("\(label): exhausted retries")
}

/// Python repr of a str (single quotes unless the text has ' and no ").
func pyRepr(_ s: String) -> String {
    let q: Character = s.contains("'") && !s.contains("\"") ? "\"" : "'"
    var out = String(q)
    for ch in s {
        switch ch {
        case "\\": out += "\\\\"
        case "\n": out += "\\n"
        case "\r": out += "\\r"
        case "\t": out += "\\t"
        case q: out += "\\\(q)"
        default: out.append(ch)
        }
    }
    return out + String(q)
}

/// OCR models return PAGE/BLOCK markup; use expectNonempty / expectHasDigit for those.
func correctnessOK(_ text: String, _ expect: [String], nonempty: Bool, hasDigit: Bool) -> (Bool, String) {
    let stripped = text.trimmingCharacters(in: .whitespacesAndNewlines)
    let pv = String(stripped.prefix(200)).replacingOccurrences(of: "\n", with: "\\n")
    let missing = expect.filter { !text.contains($0) }
    let missingMsg = "missing [" + missing.map(pyRepr).joined(separator: ", ") + "] in \(pyRepr(pv))"
    if nonempty || hasDigit {
        if stripped.isEmpty { return (false, "empty response") }
        if hasDigit && !stripped.contains(where: { $0.isNumber }) { return (false, "no digit in markup \(pyRepr(pv))") }
        return missing.isEmpty ? (true, "ok") : (false, missingMsg)
    }
    if expect.isEmpty { return stripped.isEmpty ? (false, "empty response") : (true, "ok") }
    return missing.isEmpty ? (true, "ok") : (false, missingMsg)
}

// MARK: - Per-model run

func intCfg(_ j: J?, _ fallback: Int) -> Int { j.flatMap { $0.truthy ? $0.num : nil }.map { Int($0) } ?? fallback }

func runModel(_ key: String, _ base: String, _ admin: String, _ model: J, _ defaults: J, _ pngB64: String) -> [(String, J)] {
    let mid = model["id"]?.str ?? model["id"]?.dump() ?? "?"
    let kind = model.or("kind")?.str ?? "llm"
    let loadTimeout = intCfg(model.or("load_timeout_s") ?? defaults.or("load_timeout_s"), 3600)
    let chatTimeout = Double(intCfg(defaults.or("chat_timeout_s"), 600))
    let warmN = intCfg(defaults.or("warm_max_tokens"), 16)
    let measureN = intCfg(model.or("max_tokens") ?? defaults.or("measure_max_tokens"), 128)
    let measureRuns = intCfg(defaults.or("measure_runs"), 2)
    let temp = model["temperature"].flatMap { $0.isNull ? nil : $0.num } ?? 0
    let expect = (model.or("expect_contains")?.list ?? []).map { $0.str ?? $0.dump() }
    let expectNonempty = model["expect_nonempty"]?.truthy ?? false
    let expectHasDigit = model["expect_has_digit"]?.truthy ?? false
    // OCR default: skip decode_tps gate (markup dumps often have ~0 decode wall).
    let gateCfg = model["gate_decode_tps"]
    let gate = gateCfg == nil || gateCfg!.isNull ? kind != "ocr" : gateCfg!.truthy
    let thinking: Bool? = model["enable_thinking"].map { $0.truthy } ?? (kind == "ocr" ? nil : false)
    let path = model["path"]?.str

    var row: [(String, J)] = [
        ("id", .string(mid)), ("kind", .string(kind)), ("path", .s(path)), ("ok", .bool(false)),
        ("gate_decode_tps", .bool(gate)), ("enable_thinking", .b(thinking)),
    ]
    func set(_ k: String, _ v: J) {
        if let i = row.firstIndex(where: { $0.0 == k }) { row[i].1 = v } else { row.append((k, v)) }
    }
    if let ms = model["min_seed_decode_tps"], !ms.isNull, let v = ms.num { set("min_seed_decode_tps", .double(v)) }

    var isDir: ObjCBool = false
    if let path, !path.isEmpty, !(FileManager.default.fileExists(atPath: path, isDirectory: &isDir) && isDir.boolValue) {
        set("error", .string("path missing: \(path)"))
        return row
    }

    print("\n=== \(mid) (\(kind)) ===")
    unloadAll(key, admin)
    print("  load")
    let code: Int, body: J
    do { (code, body) = try req(key, "POST", "\(admin)/admin/models/load", .object([("modelId", .string(mid))]),
                                timeout: Double(loadTimeout)) }
    catch { set("error", .string("load failed: \(error)")); return row }
    print("  load → \(code)")
    if code >= 400 { set("error", .string("load failed \(code) \(body.repr)")); return row }

    // companionReady alone is never enough for a chat/OCR gate target.
    let readyBudget = Double(min(180, max(30, loadTimeout)))
    if !waitModelReady(key, base, admin, mid, seconds: readyBudget) {
        let n = healthLoadedCount(key, base).map(String.init) ?? "None"
        set("error", .string("load timeout (ready require health.loadedModels>=1 and admin loaded for \(mid); "
            + "health.loadedModels=\(n) admin_loaded=\(pyList(loadedIds(key, admin))) "
            + "companion_ready=\(pyList(companionReadyIds(key, admin))))"))
        unloadAll(key, admin)
        return row
    }
    // Brief settle so the chat worker accepts the first request.
    Thread.sleep(forTimeInterval: 2)

    let warmMessages: J, measureMessages: J
    if kind == "ocr" {
        let msg: J = .array([.object([("role", .string("user")), ("content", .array([
            .object([("type", .string("text")), ("text", .string(model.or("ocr_prompt")?.str ?? "document parsing."))]),
            .object([("type", .string("image_url")),
                     ("image_url", .object([("url", .string("data:image/png;base64,\(pngB64)"))]))]),
        ]))])])
        warmMessages = msg
        measureMessages = msg
    } else {
        let prompt = model.or("prompt")?.str ?? "Say hi in one word."
        measureMessages = .array([.object([("role", .string("user")), ("content", .string(prompt))])])
        warmMessages = .array([.object([("role", .string("user")), ("content", .string("Say hi in one word."))])])
    }
    print("  warm (non-stream)")
    do {
        let warm = try chatWithRetry(key, base, mid, warmMessages, warmN, temperature: temp, timeout: chatTimeout,
                                     thinking: thinking, label: "warm", preferStream: false)
        set("warm", warm.pick(["ttft_ms", "decode_tps", "completion_tokens", "finish", "stream"]))
    } catch {
        set("error", .string("warm failed: \(error)"))
        unloadAll(key, admin)
        return row
    }

    var measures: [ChatResult] = []
    for i in 0..<measureRuns {
        print("  measure \(i + 1)/\(measureRuns) (stream→non-stream fallback)")
        do {
            let m = try chatWithRetry(key, base, mid, measureMessages, measureN, temperature: temp,
                                      timeout: chatTimeout, thinking: thinking, label: "measure-\(i + 1)",
                                      preferStream: true)
            measures.append(m)
            print("    decode_tps=\(py(m.decodeTps)) wall=\(py(m.decodeWallS)) ct=\(m.completionTokens) "
                  + "e2e_s=\(py(m.e2eS)) ttft_ms=\(py(m.ttftMs))")
        } catch {
            set("error", .string("measure failed: \(error)"))
            unloadAll(key, admin)
            return row
        }
    }

    // Regressions are against the peak reliable decode_tps among runs.
    let best = measures.compactMap(\.decodeTps).max()
    let textForCheck = measures.map(\.text).joined(separator: "\n")
    let (ok, reason) = correctnessOK(textForCheck, expect, nonempty: expectNonempty, hasDigit: expectHasDigit)
    set("correctness", .object([("ok", .bool(ok)), ("detail", .string(reason))]))
    let keys = ["ttft_ms", "e2e_s", "prompt_tokens", "completion_tokens", "decode_tps", "decode_wall_s", "prefill_tps", "finish"]
    set("measures", .array(measures.map { $0.pick(keys) }))
    if let best, gate {
        set("decode_tps", .double(best))
    } else {
        // OCR / unreliable wall: do not seed or gate on decode_tps.
        set("decode_tps", .null)
        if !measures.isEmpty { set("e2e_s", .double(measures.map(\.e2eS).max()!)) }
    }
    set("text_preview", .string(String(textForCheck.prefix(300))))
    set("ok", .bool(ok))
    if !ok { set("error", .string("correctness: \(reason)")) }

    print("  unload")
    unloadAll(key, admin)
    return row
}

/// Python str() for optional numbers in log lines.
func py(_ v: Double?) -> String { v.map { J.double($0).dump() } ?? "None" }

// MARK: - Baselines

func compareTps(_ mid: String, _ measured: Double, _ baselines: J, _ tol: Double) -> J {
    let baseline = baselines.or("models")?.or(mid)?["decode_tps"].flatMap { $0.isNull ? nil : $0 }
    var r: [(String, J)] = [("measured_decode_tps", .double(measured)), ("baseline_decode_tps", baseline ?? .null),
                            ("tolerance", .double(tol)), ("status", .string("no_baseline"))]
    func status(_ s: String) { r[3].1 = .string(s) }
    guard let b = baseline?.num else { return .object(r) }
    if b <= 0 { status("bad_baseline"); return .object(r) }
    let ratio = measured / b, drop = 1 - ratio
    r.append(("ratio", .double(rnd(ratio, 4))))
    r.append(("drop", .double(rnd(drop, 4))))
    if measured >= b { status(measured > b ? "pass_improved" : "pass") }
    else if drop <= tol { status("pass_within_tol") }
    else { status("fail_regression") }
    return .object(r)
}

func strftime(_ fmt: String) -> String {
    var t = time(nil)
    var tmv = tm()
    localtime_r(&t, &tmv)
    var buf = [Int8](repeating: 0, count: 64)
    let n = Foundation.strftime(&buf, buf.count, fmt, &tmv)
    return String(decoding: buf[0..<n].map { UInt8(bitPattern: $0) }, as: UTF8.self)
}

func seedBaseline(_ baselines: J, _ results: [J]) -> J {
    var models: [(String, J)] = { if case .object(let kv) = baselines.or("models") ?? .null { return kv }; return [] }()
    for row in results {
        guard row["ok"]?.truthy == true else { continue }
        if let g = row["gate_decode_tps"], !g.truthy { continue }
        guard let mid = row["id"]?.str, let tps = row["decode_tps"]?.num, row["decode_tps"]?.isNull == false else { continue }
        let prev = models.first { $0.0 == mid }?.1 ?? .object([])
        if let pf = prev["decode_tps"]?.num, pf > 0, tps < pf * seedContentionRatio {
            print(String(format: "  WARN seed skip %@: measured %.2f tok/s is <%.0f%% of existing baseline %.2f (likely contention) — not overwriting",
                         mid, tps, seedContentionRatio * 100, pf))
            continue
        }
        // Per-model floor from the suite (`min_seed_decode_tps`) only.
        if let ms = row["min_seed_decode_tps"]?.num, tps < ms {
            print(String(format: "  WARN seed skip %@: measured %.2f tok/s below min_seed_decode_tps=%@ (contention artifact?) — not seeding",
                         mid, tps, J.double(ms).dump()))
            continue
        }
        var entry: [(String, J)] = [("decode_tps", .double(tps)), ("seeded_at", .string(strftime("%Y-%m-%dT%H:%M:%S%z"))),
                                    ("kind", row["kind"] ?? .null)]
        if let p = prev["decode_tps"] { entry.append(("previous_decode_tps", p)) }
        if let i = models.firstIndex(where: { $0.0 == mid }) { models[i].1 = .object(entry) }
        else { models.append((mid, .object(entry))) }
    }
    return .object([("version", .int(intCfg(baselines.or("version"), 1))), ("models", .object(models))])
}

// MARK: - Setup

func gitSha() -> String {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/git")
    p.arguments = ["rev-parse", "--short", "HEAD"]
    p.currentDirectoryURL = repoRoot
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = FileHandle.nullDevice
    guard (try? p.run()) != nil else { return "unknown" }
    let out = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
    p.waitUntilExit()
    let s = out.trimmingCharacters(in: .whitespacesAndNewlines)
    return p.terminationStatus == 0 && !s.isEmpty ? s : "unknown"
}

func apiKey(_ fallback: String) -> String {
    let env = (ProcessInfo.processInfo.environment["NOVA_API_KEY"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    if !env.isEmpty { return env }
    let db = homeDir.appendingPathComponent(".nova/nova_config.db").path
    if FileManager.default.fileExists(atPath: db) {
        var handle: OpaquePointer?
        if sqlite3_open_v2(db, &handle, SQLITE_OPEN_READONLY, nil) == SQLITE_OK {
            var stmt: OpaquePointer?
            let sql = "SELECT raw_key FROM api_keys WHERE name = 'primary' AND is_enabled = 1 LIMIT 1"
            if sqlite3_prepare_v2(handle, sql, -1, &stmt, nil) == SQLITE_OK, sqlite3_step(stmt) == SQLITE_ROW,
               let c = sqlite3_column_text(stmt, 0) {
                let k = String(cString: c)
                sqlite3_finalize(stmt); sqlite3_close(handle)
                if !k.isEmpty { return k }
            } else { sqlite3_finalize(stmt); sqlite3_close(handle) }
        }
    }
    if !fallback.isEmpty { return fallback }
    die("no API key (set NOVA_API_KEY)")
}

// MARK: - Main

let usage = """
usage: regression-perf-gate.swift [-h] [--suite {core,optional,all}] [--seed-baseline]
                                  [--suite-file SUITE_FILE] [--baseline-file BASELINE_FILE]
                                  [--strict] [--skip-missing-path]
"""
var suiteName = "core", seed = false, strict = false, skipMissing = false
var suiteFile = suitePathDefault, baselineFile = baselinePathDefault
var argv = Array(CommandLine.arguments.dropFirst())
while !argv.isEmpty {
    let a = argv.removeFirst()
    func val() -> String { if argv.isEmpty { die("\(usage)\nerror: \(a) expects a value") }; return argv.removeFirst() }
    switch a {
    case "-h", "--help": print(usage); exit(0)
    case "--suite": suiteName = val()
    case "--seed-baseline": seed = true
    case "--strict": strict = true
    case "--skip-missing-path": skipMissing = true
    case "--suite-file": suiteFile = val()
    case "--baseline-file": baselineFile = val()
    default:
        if a.hasPrefix("--suite=") { suiteName = String(a.dropFirst(8)) }
        else { die("\(usage)\nerror: unrecognized argument: \(a)") }
    }
}
guard ["core", "optional", "all"].contains(suiteName) else { die("\(usage)\nerror: invalid --suite \(suiteName)") }

guard let suiteData = FileManager.default.contents(atPath: suiteFile), let suite = J.parse(suiteData),
      case .object = suite else { die("bad suite: \(suiteFile)") }
let ports = suite.or("ports") ?? .object([])
let base = "http://127.0.0.1:\(intCfg(ports.or("inference"), 6590))"
let admin = "http://127.0.0.1:\(intCfg(ports.or("admin"), 6591))"
let fallback = suite.or("auth")?.or("fallback").map { $0.str ?? $0.dump() } ?? "abcd1234"
let tolCfg = suite.or("tolerance") ?? .object([])
let tolerance = (strict ? tolCfg["decode_tps_min"]?.num : (tolCfg.or("default") ?? tolCfg.or("decode_tps_max"))?.num) ?? 0.08
let defaults = suite.or("defaults") ?? .object([])

let key = apiKey(fallback)
let core = suite.or("core")?.list ?? [], optional = suite.or("optional")?.list ?? []
var models = suiteName == "core" ? core : suiteName == "optional" ? optional : core + optional
if skipMissing {
    models = models.filter { m in
        guard let p = m.or("path")?.str else { return true }
        var d: ObjCBool = false
        if FileManager.default.fileExists(atPath: p, isDirectory: &d), d.boolValue { return true }
        print("skip missing path \(m["id"]?.str ?? "None"): \(p)")
        return false
    }
}

print("wait health")
waitHealth(key, base)

let pngB64 = Data(fixturePNG391()).base64EncodedString()
let sha = gitSha()
let ts = strftime("%Y%m%d-%H%M%S")
try? FileManager.default.createDirectory(at: resultsDir, withIntermediateDirectories: true)

let results: [J] = models.map { .object(runModel(key, base, admin, $0, defaults, pngB64)) }

let baselines: J = FileManager.default.contents(atPath: baselineFile).flatMap(J.parse)
    ?? .object([("version", .int(1)), ("models", .object([]))])

var comparisons: [(String, J)] = []
var failed = false
for row in results {
    let mid = row["id"]?.str ?? "?"
    if row["ok"]?.truthy != true {
        failed = true
        comparisons.append((mid, .object([("status", .string("fail_correctness_or_error")), ("error", row["error"] ?? .null)])))
        continue
    }
    let gate = row["gate_decode_tps"]?.truthy ?? true
    guard gate, let tps = row["decode_tps"]?.num, row["decode_tps"]?.isNull == false else {
        comparisons.append((mid, .object([("status", .string("pass_skip_tps")),
                                          ("reason", .string("ocr_or_unreliable_decode_wall")), ("e2e_s", row["e2e_s"] ?? .null)])))
        continue
    }
    let c = compareTps(mid, tps, baselines, tolerance)
    comparisons.append((mid, c))
    if c["status"]?.str == "fail_regression" { failed = true }
    if c["status"]?.str == "no_baseline" && !seed { print("  WARN \(mid): no baseline yet (use --seed-baseline)") }
}

let payload: J = .object([
    ("when", .string(strftime("%Y-%m-%dT%H:%M:%S%z"))), ("git_sha", .string(sha)), ("suite", .string(suiteName)),
    ("tolerance", .double(tolerance)), ("ports", .object([("inference", .string(base)), ("admin", .string(admin))])),
    ("results", .array(results)), ("comparisons", .object(comparisons)),
])
let outPath = resultsDir.appendingPathComponent("results-\(sha)-\(ts).json")
do { try Data(payload.dump(indent: 2).utf8).write(to: outPath) } catch { die("write \(outPath.path): \(error)") }
print("\nwrote \(outPath.path)")

if seed {
    let seeded = seedBaseline(baselines, results)
    do { try Data((seeded.dump(indent: 2) + "\n").utf8).write(to: URL(fileURLWithPath: baselineFile)) }
    catch { die("write \(baselineFile): \(error)") }
    print("seeded baselines → \(baselineFile)")
    // After seeding, no_baseline is fine; only correctness/errors fail.
    failed = results.contains { $0["ok"]?.truthy != true }
}

print("\n=== summary ===")
for row in results {
    let mid = row["id"]?.str ?? "?"
    let status = comparisons.first { $0.0 == mid }?.1["status"]?.str ?? "None"
    let ok = row["ok"]?.truthy == true ? "True" : "False"
    print("  \(mid): ok=\(ok) decode_tps=\(row["decode_tps"]?.num.map { py($0) } ?? "None") gate=\(status)")
    if let e = row["error"]?.str { print("    error: \(e)") }
}
exit(failed ? 1 : 0)
