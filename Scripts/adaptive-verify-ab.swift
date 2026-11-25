#!/usr/bin/env swift
// A/B adaptive vs fixed verify for DFlash2 or DSpark on a running NovaMLX.
//
// The target and the companion must already be on disk. This script does not
// download weights. It sends the same greedy prompts twice and writes decode
// tok/s plus accept rate.
//
// Restart NovaMLX in the environment that should own the calibration file.
// A launch from Finder does not inherit shell variables.
//
//     export NOVAMLX_ADAPTIVE_VERIFY_CALIBRATION_PATH="$HOME/.nova/adaptive-verify-ab.json"
//     rm -f "$NOVAMLX_ADAPTIVE_VERIFY_CALIBRATION_PATH"
//     # then start NovaMLX and load the target
//
//     swift Scripts/adaptive-verify-ab.swift --model <target-id> --draft <dflash2-or-dspark-id>
//
// Warmup uses fixed verify so the online calibrator sees full-block labels
// before the measured adaptive arm. Read off adaptive decode tok/s versus
// fixed. The published DeepInfer band for that gap is about +4% to +7% at high
// concurrency; a one-sequence Mac run can differ. The JSON file is the
// measurement. Accept rate and decode tok/s come from usage.nova_speculation
// on POST /v1/chat/completions (stream false).

import Foundation

let defaultPrompts = [
    "Write a Python function that merges two sorted lists.",
    "Explain how a hash table handles collisions, in one paragraph.",
    "List three differences between TCP and UDP.",
    "Write a short function that returns the nth Fibonacci number.",
]
let home = FileManager.default.homeDirectoryForCurrentUser

func die(_ message: String, code: Int32 = 1) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(code)
}

func configServer() -> [String: Any] {
    let url = home.appendingPathComponent(".nova/config.json")
    guard let data = try? Data(contentsOf: url),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else { return [:] }
    return obj["server"] as? [String: Any] ?? [:]
}

func defaultBaseURL() -> String {
    let port = (configServer()["port"] as? Int) ?? 6590
    return "http://127.0.0.1:\(port)"
}

func defaultAPIKey() -> String {
    let env = (ProcessInfo.processInfo.environment["NOVA_API_KEY"] ?? "").trimmingCharacters(in: .whitespaces)
    if !env.isEmpty { return env }
    return (configServer()["apiKeys"] as? [Any])?.first as? String ?? ""
}

struct Args {
    var model = "", draft = "", baseURL = defaultBaseURL(), apiKey = defaultAPIKey()
    var promptsFile: String?
    var maxTokens = 128, warmup = 1, repeats = 1
    var timeout: Double = 600
    var out = home.appendingPathComponent(".nova/adaptive-verify-ab.json").path
}

func parseArgs() -> Args {
    var a = Args()
    var it = CommandLine.arguments.dropFirst().makeIterator()
    func value(_ flag: String) -> String {
        guard let v = it.next() else { die("error: \(flag) needs a value", code: 2) }
        return v
    }
    func int(_ flag: String) -> Int {
        guard let v = Int(value(flag)) else { die("error: \(flag) needs an integer", code: 2) }
        return v
    }
    while let flag = it.next() {
        switch flag {
        case "--model": a.model = value(flag)
        case "--draft": a.draft = value(flag)
        case "--base-url": a.baseURL = value(flag)
        case "--api-key": a.apiKey = value(flag)
        case "--prompts-file": a.promptsFile = value(flag)
        case "--max-tokens": a.maxTokens = int(flag)
        case "--warmup": a.warmup = int(flag)
        case "--repeats": a.repeats = int(flag)
        case "--timeout":
            guard let t = Double(value(flag)) else { die("error: --timeout needs a number", code: 2) }
            a.timeout = t
        case "--out": a.out = value(flag)
        case "-h", "--help":
            print("""
                usage: swift Scripts/adaptive-verify-ab.swift --model ID --draft ID [--base-url URL]
                       [--api-key KEY] [--prompts-file FILE] [--max-tokens 128] [--warmup 1]
                       [--repeats 1] [--timeout 600] [--out ~/.nova/adaptive-verify-ab.json]
                """)
            exit(0)
        default: die("error: unrecognized argument \(flag)", code: 2)
        }
    }
    if a.model.isEmpty || a.draft.isEmpty { die("error: --model and --draft are required", code: 2) }
    return a
}

func loadPrompts(_ path: String?) -> [String] {
    guard let path else { return defaultPrompts }
    guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { die("Cannot read \(path)") }
    let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        .map { $0.trimmingCharacters(in: .whitespaces) }
        .filter { !$0.isEmpty && !$0.hasPrefix("#") }
    if lines.isEmpty { die("No prompts in \(path)") }
    return lines
}

func postChat(_ a: Args, _ body: [String: Any]) -> ([String: Any], Double) {
    var base = a.baseURL
    while base.hasSuffix("/") { base.removeLast() }
    guard let url = URL(string: base + "/v1/chat/completions") else { die("Bad --base-url \(a.baseURL)") }
    var request = URLRequest(url: url, timeoutInterval: a.timeout)
    request.httpMethod = "POST"
    request.setValue("application/json", forHTTPHeaderField: "Content-Type")
    if !a.apiKey.isEmpty { request.setValue("Bearer \(a.apiKey)", forHTTPHeaderField: "Authorization") }
    request.httpBody = try? JSONSerialization.data(withJSONObject: body)

    let done = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var result: (Data?, URLResponse?, Error?) = (nil, nil, nil)
    let started = DispatchTime.now()
    URLSession.shared.dataTask(with: request) { d, r, e in result = (d, r, e); done.signal() }.resume()
    done.wait()
    let elapsed = Double(DispatchTime.now().uptimeNanoseconds - started.uptimeNanoseconds) / 1e9

    if let e = result.2 { die("Could not reach \(a.baseURL): \(e.localizedDescription)") }
    let data = result.0 ?? Data()
    if let http = result.1 as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
        die("HTTP \(http.statusCode) from chat completions:\n\(String(decoding: data, as: UTF8.self))")
    }
    guard let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
        die("Chat completions returned non-JSON:\n\(String(decoding: data, as: UTF8.self))")
    }
    return (payload, elapsed)
}

func round(_ x: Double, _ places: Int) -> Double {
    let p = pow(10.0, Double(places))
    return (x * p).rounded() / p
}

func num(_ v: Any?) -> Double? {
    guard let n = v as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else { return nil }
    return n.doubleValue
}

/// Rounded value that JSONSerialization writes in shortest form (0.7188, not 0.71879999…).
func jnum(_ x: Double) -> Any { Decimal(string: "\(x)") ?? x }
func jnum(_ x: Double?) -> Any { x.map { jnum($0) } ?? NSNull() }

struct Row {
    var mode: String, prompt: String
    var completionTokens: Int, elapsed: Double, e2e: Double, decode: Double?
    var verified: Int, accepted: Int, acceptRate: Double, temperatures: Any

    var json: [String: Any] {
        ["mode": mode, "prompt": prompt, "completion_tokens": completionTokens,
         "elapsed_s": jnum(elapsed), "e2e_tok_s": jnum(e2e), "decode_tok_s": jnum(decode),
         "verified": verified, "accepted": accepted, "accept_rate": jnum(acceptRate),
         "temperatures": temperatures]
    }
}

func pretty(_ obj: Any) -> String {
    let data = (try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys])) ?? Data()
    return String(decoding: data, as: UTF8.self)
}

func oneRequest(_ a: Args, prompt: String, mode: String) -> Row {
    let body: [String: Any] = [
        "model": a.model, "temperature": 0, "stream": false, "max_tokens": a.maxTokens,
        "enable_thinking": false, "thinking_budget": 0, "draft_model": a.draft,
        "adaptive_verify": mode, "messages": [["role": "user", "content": prompt]],
    ]
    let (payload, elapsed) = postChat(a, body)
    let usage = payload["usage"] as? [String: Any] ?? [:]
    let spec = usage["nova_speculation"] as? [String: Any] ?? [:]
    let completion = Int(num(usage["completion_tokens"]) ?? 0)
    guard let proposed = num(spec["proposed"]).map(Int.init), let accepted = num(spec["accepted"]).map(Int.init) else {
        die("""
            Response has no usage.nova_speculation. The draft did not verify tokens (companion missing, \
            temperature not 0, or this server is older than the adaptive-verify calibration build).
            \(pretty(usage))
            """)
    }
    let e2e = (elapsed > 0 && completion > 0) ? Double(completion) / elapsed : 0
    return Row(mode: mode, prompt: prompt, completionTokens: completion, elapsed: round(elapsed, 4),
               e2e: round(e2e, 3), decode: num(spec["decode_tokens_per_second"]).map { round($0, 3) },
               verified: proposed, accepted: accepted,
               acceptRate: proposed > 0 ? Double(accepted) / Double(proposed) : 0,
               temperatures: spec["temperatures"] ?? [Any]())
}

struct Arm {
    var rows: [Row]
    var completion: Int { rows.reduce(0) { $0 + $1.completionTokens } }
    var verified: Int { rows.reduce(0) { $0 + $1.verified } }
    var accepted: Int { rows.reduce(0) { $0 + $1.accepted } }
    var e2e: Double {
        let elapsed = rows.reduce(0) { $0 + $1.elapsed }
        return elapsed > 0 ? round(Double(completion) / elapsed, 3) : 0
    }
    var decode: Double? {
        var time = 0.0, tokens = 0
        for r in rows {
            if let d = r.decode, d != 0, r.completionTokens > 0 {
                time += Double(r.completionTokens) / d
                tokens += r.completionTokens
            }
        }
        return time > 0 ? round(Double(tokens) / time, 3) : nil
    }
    var acceptRate: Double { verified > 0 ? round(Double(accepted) / Double(verified), 4) : 0 }
    var json: [String: Any] {
        ["requests": rows.count, "completion_tokens": completion, "e2e_tok_s": jnum(e2e),
         "decode_tok_s": jnum(decode), "verified": verified, "accepted": accepted,
         "accept_rate": jnum(acceptRate), "rows": rows.map(\.json)]
    }
}

func ratio(_ x: Double?, _ y: Double?) -> Double? {
    guard let x, let y, y != 0 else { return nil }
    return round(x / y - 1, 4)
}

func printArm(_ name: String, _ arm: Arm) {
    let decode = arm.decode.map { String(format: "%.2f", $0) } ?? "n/a"
    let padded = name.padding(toLength: max(10, name.count), withPad: " ", startingAt: 0)
    print("\(padded)  decode_tok/s=\(decode.padding(toLength: max(8, decode.count), withPad: " ", startingAt: 0))  "
        + "e2e_tok/s=\(String(format: "%.2f", arm.e2e))  accept=\(String(format: "%.3f", arm.acceptRate))  "
        + "verified=\(arm.verified)  accepted=\(arm.accepted)  tokens=\(arm.completion)")
}

func pct(_ x: Double) -> String { String(format: "%+.2f%%", x * 100) }

let a = parseArgs()
if a.maxTokens < 1 || a.repeats < 1 || a.warmup < 0 {
    die("--max-tokens and --repeats must be >= 1, and --warmup must be >= 0")
}
if a.apiKey.isEmpty { die("Set NOVA_API_KEY or pass --api-key (the chat API requires a bearer token).") }

let prompts = loadPrompts(a.promptsFile)
let measured = Array((0..<a.repeats).map { _ in prompts }.joined())
print("base=\(a.baseURL) model=\(a.model) draft=\(a.draft)")
print("prompts=\(prompts.count) repeats=\(a.repeats) warmup_fixed=\(a.warmup) max_tokens=\(a.maxTokens)")

for i in 0..<a.warmup {
    let row = oneRequest(a, prompt: prompts[i % prompts.count], mode: "fixed")
    let temps = (row.temperatures as? [Any]).map { "[" + $0.map { "\($0)" }.joined(separator: ", ") + "]" } ?? "\(row.temperatures)"
    print("warmup fixed  tokens=\(row.completionTokens)  accept=\(String(format: "%.3f", row.acceptRate))  temps=\(temps)")
}

let adaptive = Arm(rows: measured.map { oneRequest(a, prompt: $0, mode: "adaptive") })
let fixed = Arm(rows: measured.map { oneRequest(a, prompt: $0, mode: "fixed") })
let decodeGap = ratio(adaptive.decode, fixed.decode)
let e2eGap = ratio(adaptive.e2e, fixed.e2e)

let summary: [String: Any] = [
    "model": a.model, "draft": a.draft, "max_tokens": a.maxTokens, "warmup_fixed_requests": a.warmup,
    "adaptive": adaptive.json, "fixed": fixed.json,
    "adaptive_vs_fixed_decode_tok_s": jnum(decodeGap),
    "adaptive_vs_fixed_e2e_tok_s": jnum(e2eGap),
    "note": "adaptive_vs_fixed_decode_tok_s is (adaptive / fixed) - 1. "
        + "The class of win to chase versus fixed verify is about +0.04 to +0.07 "
        + "decode tok/s, from DeepInfer's high-concurrency dynamic-versus-fixed estimate. "
        + "This file is the Mac measurement. proposed/verified counts drafts the target scored.",
]
let out = URL(fileURLWithPath: NSString(string: a.out).expandingTildeInPath)
try? FileManager.default.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)
do { try (pretty(summary) + "\n").write(to: out, atomically: true, encoding: .utf8) } catch {
    die("Cannot write \(out.path): \(error)")
}

print()
printArm("adaptive", adaptive)
printArm("fixed", fixed)
print(decodeGap.map { "adaptive vs fixed decode tok/s: \(pct($0))" } ?? "adaptive vs fixed decode tok/s: n/a (engine decode tok/s missing)")
print(e2eGap.map { "adaptive vs fixed e2e tok/s:    \(pct($0))" } ?? "")
print("wrote \(out.path)")
