#!/usr/bin/env swift
// NovaMLX macOS app signing + notarization + install automation.
//
// 模式：
//   默认                      完整流程（build + sign + notarize + staple + install）
//   --no-install              仅生成已签名并公证的 DMG
//   --only-install            跳过签名公证，直接安装已有公证 DMG
//   --no-reset-permissions    安装时不清理 TCC 权限
//   --github-release          公证后上传 DMG 到 GitHub Release（cnshsliu/novamlx）
//   --draft                   与 --github-release 配合，创建草稿
//   --release-notes "..."     自定义 Release Notes
//   --release-notes-file F    从文件读取 Release Notes
//
// 首次需要：xcrun notarytool store-credentials novamlx \
//   --apple-id … --team-id … --password <app-specific-password>
// Run from the repo root.

import CryptoKit
import Foundation

let bundleID = "com.novamlx.app"
let appName = "NovaMLX.app"
let keychainProfile = "novamlx"
let githubRepo = "cnshsliu/novamlx"
// NovaMLX needs Microphone (ASR/TTS/voice clone) + Accessibility (TCC watcher).
let tccServices = ["Microphone", "Accessibility"]
let normalMessageNotes: [(String, String)] = [
    ("does not satisfy its designated requirement", "（此信息正常）"),
    ("notarization skipped", "（此信息正常，公证由本脚本使用 keychain profile 方式单独执行）"),
    ("a sealed resource is missing or invalid", "（此信息正常，常见于带用户手册的 DMG）"),
]
let rule = String(repeating: "=", count: 72)
let fm = FileManager.default
let projectRoot = URL(fileURLWithPath: fm.currentDirectoryPath)
let distDir = projectRoot.appendingPathComponent("dist")

setvbuf(stdout, nil, _IOLBF, 0)

func die(_ message: String, code: Int32 = 1) -> Never {
    print(message)
    exit(code)
}

func annotate(_ line: String) -> String {
    let lower = line.lowercased()
    for (keyword, note) in normalMessageNotes where lower.contains(keyword) && !line.contains(note) {
        return line + "  " + note
    }
    return line
}

/// Resolve a bare command name through PATH.
func which(_ name: String) -> String {
    if name.contains("/") { return name }
    for dir in (ProcessInfo.processInfo.environment["PATH"] ?? "/usr/bin:/bin").split(separator: ":") {
        let p = "\(dir)/\(name)"
        if fm.isExecutableFile(atPath: p) { return p }
    }
    return "/usr/bin/\(name)"
}

func makeProcess(_ cmd: [String], env: [String: String]? = nil, cwd: URL? = nil) -> Process {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: which(cmd[0]))
    p.arguments = Array(cmd.dropFirst())
    if let env { p.environment = env }
    p.currentDirectoryURL = cwd ?? projectRoot
    return p
}

/// Run quietly, capturing stdout+stderr.
@discardableResult
func capture(_ cmd: [String]) -> (status: Int32, output: String) {
    let p = makeProcess(cmd)
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = pipe
    do { try p.run() } catch { return (127, "\(error)") }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    p.waitUntilExit()
    return (p.terminationStatus, String(decoding: data, as: UTF8.self))
}

/// Run with live, annotated output. Exits on failure when `check` is true.
@discardableResult
func runLive(_ cmd: [String], _ description: String,
             env: [String: String]? = nil, cwd: URL? = nil, check: Bool = true) -> Int32 {
    let time = DateFormatter()
    time.dateFormat = "HH:mm:ss"
    print("\n\(rule)\n▶️  \(description)\n   $ \(cmd.joined(separator: " "))\n   \(time.string(from: Date()))\n\(rule)")
    let p = makeProcess(cmd, env: env, cwd: cwd)
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = pipe
    do { try p.run() } catch { die("❌ 无法启动子进程：\(error)") }
    var pending = Data()
    let handle = pipe.fileHandleForReading
    while case let chunk = handle.availableData, !chunk.isEmpty {
        pending.append(chunk)
        while let nl = pending.firstIndex(of: 0x0A) {
            print(annotate(String(decoding: pending[pending.startIndex..<nl], as: UTF8.self)))
            pending.removeSubrange(pending.startIndex...nl)
        }
    }
    if !pending.isEmpty { print(annotate(String(decoding: pending, as: UTF8.self))) }
    p.waitUntilExit()
    if check && p.terminationStatus != 0 {
        die("\n❌ 该步骤失败（退出码 \(p.terminationStatus)）\n", code: p.terminationStatus)
    }
    print("\n✅ \(description) — 完成\n")
    return p.terminationStatus
}

func detectDeveloperID() -> String {
    let out = capture(["security", "find-identity", "-v", "-p", "codesigning"]).output
    let re = try! NSRegularExpression(pattern: #""(Developer ID Application: [^"]+)""#)
    let ns = out as NSString
    let matches = re.matches(in: out, range: NSRange(location: 0, length: ns.length))
        .map { ns.substring(with: $0.range(at: 1)) }
    guard let first = matches.first else { die("❌ 未在钥匙串中找到 Developer ID Application 证书。") }
    if matches.count > 1 { print("ℹ️  检测到多个 Developer ID 证书，默认使用第一个。") }
    return first
}

/// package.sh produces NovaMLX-<version>-arm64.dmg.
func findLatestDMG() -> URL {
    let items = (try? fm.contentsOfDirectory(at: distDir, includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
    let dmgs = items.filter { $0.lastPathComponent.hasPrefix("NovaMLX-") && $0.lastPathComponent.hasSuffix("-arm64.dmg") }
    func mtime(_ u: URL) -> Date {
        (try? u.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
    }
    guard let latest = dmgs.max(by: { mtime($0) < mtime($1) }) else {
        die("❌ 在 \(distDir.path) 目录下未找到 NovaMLX-*-arm64.dmg 文件")
    }
    return latest
}

func resetPermissions() {
    print("\n\(rule)\n🧹  正在清理旧的权限记录（因为 App 将安装到 /Applications）")
    print("   目的是避免之前从构建目录运行时授权的残留权限导致的问题。\n\(rule)")
    for service in tccServices {
        capture(["tccutil", "reset", service, bundleID])
        print("   已重置 \(service) 权限")
    }
    print("\n   提示：下次启动应用时会重新弹出授权请求，请点击「允许」。")
    print("✅ 权限记录已清理完成\n")
}

func killRunningApp() {
    print("\n\(rule)\n🛑  正在关闭当前正在运行的 NovaMLX 实例...\n\(rule)")
    var killed = false
    // Menu bar host first, then worker subprocesses.
    for pattern in ["NovaMLX.app", "NovaMLXWorker", "NovaMLX"] where capture(["pkill", "-f", pattern]).status == 0 {
        killed = true
        print("   已关闭匹配进程：\(pattern)")
    }
    if killed { Thread.sleep(forTimeInterval: 1.0) } else { print("   未发现正在运行的 NovaMLX 进程。") }
    print("✅ 进程清理完成\n")
}

func installDMG(_ dmg: URL) {
    print("\n\(rule)\n📥  正在将公证后的应用安装到 /Applications\n\(rule)")
    let attach = capture(["hdiutil", "attach", "-readonly", dmg.path])
    guard attach.status == 0 else { die("❌ 挂载 DMG 失败") }
    guard let line = attach.output.split(separator: "\n").reversed().first(where: { $0.contains("/Volumes/") }),
          let mount = line.split(separator: "\t").last.map({ $0.trimmingCharacters(in: .whitespaces) }),
          fm.fileExists(atPath: mount)
    else { die("❌ 无法识别 DMG 挂载点") }
    defer { runLive(["hdiutil", "detach", mount], "卸载 DMG", check: false) }
    print("   DMG 已挂载至：\(mount)")
    let src = "\(mount)/\(appName)"
    guard fm.fileExists(atPath: src) else { die("❌ DMG 内未找到 \(appName)") }
    let dest = "/Applications/\(appName)"
    if fm.fileExists(atPath: dest) {
        print("   检测到旧版本，正在删除：\(dest)")
        runLive(["rm", "-rf", dest], "删除旧版 NovaMLX.app")
    }
    print("   正在复制新版本到 /Applications ...")
    runLive(["cp", "-R", src, "/Applications/"], "安装新版 NovaMLX.app")
}

/// The DMG's stapled ticket does not travel with the copied .app, and macOS 26
/// needs the ticket on the app itself for TCC.
func stapleInstalledApp() {
    print("✅ 应用已成功安装到 /Applications\n")
    print("\n\(rule)\n📋  正在为已安装的应用打上公证票据（staple）\n\(rule)")
    runLive(["xcrun", "stapler", "staple", "/Applications/\(appName)"], "为 /Applications 中的应用打上公证票据")
    print("✅ 公证票据已打上\n")
}

func printTimestampTroubleshooting() {
    print("\n   Apple 代码签名必须访问此服务，否则签名将失败。")
    print("   可能原因：\n     • 代理/VPN 拦截或劫持了该域名\n     • 网络连接异常")
    print("   建议：\n     • 检查代理规则，将 timestamp.apple.com 设为直连\n     • 或暂时关闭代理后重试")
    print("\n❌ 预检失败，终止构建。\n")
}

/// codesign needs timestamp.apple.com. Fail fast before a long build if it is
/// unreachable. Apple's TSA answers a plain GET with an empty reply or a reset,
/// which still proves it is reachable.
func checkTimestampService() {
    let host = "timestamp.apple.com"
    print("\n\(rule)\n🔍  预检：Apple 代码签名时间戳服务 (\(host))\n\(rule)")
    var request = URLRequest(url: URL(string: "http://\(host)/ts01")!)
    request.timeoutInterval = 8
    let done = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var result: (code: Int?, error: URLError?) = (nil, nil)
    URLSession.shared.dataTask(with: request) { _, response, error in
        result = ((response as? HTTPURLResponse)?.statusCode, error as? URLError)
        done.signal()
    }.resume()
    done.wait()
    if let code = result.code {
        print("   ✅ \(host) 可达 (HTTP \(code))")
    } else if let e = result.error, [.networkConnectionLost, .badServerResponse, .zeroByteResource].contains(e.code) {
        print("   ✅ \(host) 可达 (TSA 正常拒绝 GET 请求)")
    } else {
        print("   ❌ 无法连接 \(host): \(result.error.map { $0.localizedDescription } ?? "unknown error")")
        printTimestampTroubleshooting()
        exit(1)
    }
    print("✅ 时间戳服务检查通过\n")
}

func versionFromDMG(_ dmg: URL) -> String {
    let name = dmg.lastPathComponent
    guard name.hasPrefix("NovaMLX-"), name.hasSuffix("-arm64.dmg") else {
        die("⚠️  无法从 DMG 文件名提取版本号: \(name)\n   DMG 文件名应符合格式：NovaMLX-X.Y.Z-arm64.dmg")
    }
    return String(name.dropFirst("NovaMLX-".count).dropLast("-arm64.dmg".count))
}

func sha256(_ url: URL) -> String {
    guard let handle = try? FileHandle(forReadingFrom: url) else { die("❌ 无法读取 \(url.path)") }
    var hasher = SHA256()
    while let chunk = try? handle.read(upToCount: 1 << 20), !chunk.isEmpty { hasher.update(data: chunk) }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

func createGitHubRelease(_ dmg: URL, draft: Bool, notes: String?) {
    let version = versionFromDMG(dmg)
    let tag = "v\(version)"
    let body = notes ?? """
        ## NovaMLX v\(version)

        **System Requirements:** macOS 15.0+ (Sequoia), Apple Silicon
        **Download:** `\(dmg.lastPathComponent)` — signed + notarized

        SHA-256: `\(sha256(dmg))`

        """
    print("\n\(rule)\n🐙  GitHub Release: \(githubRepo)\n   Tag: \(tag)\n   Title: \(tag)")
    print("   Asset: \(dmg.lastPathComponent)\n   Draft: \(draft ? "True" : "False")\n\(rule)")

    // Tag already released: delete and re-create.
    if capture(["gh", "release", "view", tag, "--repo", githubRepo]).status == 0 {
        print("\n⚠️  Release \(tag) 已存在于 \(githubRepo)\n   正在删除旧 Release 以便重新创建...")
        runLive(["gh", "release", "delete", tag, "--repo", githubRepo, "--yes"], "删除旧 Release \(tag)")
        runLive(["git", "tag", "-d", tag], "删除本地 tag \(tag)", check: false)
        runLive(["git", "push", "origin", "--delete", tag], "删除远程 tag \(tag)", check: false)
    }

    let notesFile = fm.temporaryDirectory.appendingPathComponent("release_notes_\(UUID().uuidString).md")
    do { try body.write(to: notesFile, atomically: true, encoding: .utf8) } catch { die("❌ 无法写入 \(notesFile.path)") }
    defer { try? fm.removeItem(at: notesFile) }
    var cmd = ["gh", "release", "create", tag, dmg.path, "--repo", githubRepo,
               "--title", tag, "--notes-file", notesFile.path]
    if draft { cmd.append("--draft") }
    runLive(cmd, "创建 GitHub Release \(tag) 并上传 \(dmg.lastPathComponent)")

    print("\n\(rule)\n✅  GitHub Release 创建成功！\n   仓库: \(githubRepo)\n   Tag: \(tag)")
    print("   Asset: \(dmg.lastPathComponent)\n   \(draft ? "（草稿）" : "（已发布）")")
    print("   链接: https://github.com/\(githubRepo)/releases/tag/\(tag)\n\(rule)\n")
}

struct Options {
    var noInstall = false, onlyInstall = false, noResetPermissions = false
    var githubRelease = false, draft = false
    var releaseNotes: String?, releaseNotesFile: String?
}

func parseArgs() -> Options {
    var o = Options()
    var it = CommandLine.arguments.dropFirst().makeIterator()
    func value(_ flag: String) -> String {
        guard let v = it.next() else { die("error: \(flag) needs a value", code: 2) }
        return v
    }
    while let a = it.next() {
        switch a {
        case "--no-install": o.noInstall = true
        case "--only-install": o.onlyInstall = true
        case "--no-reset-permissions": o.noResetPermissions = true
        case "--github-release": o.githubRelease = true
        case "--draft": o.draft = true
        case "--release-notes": o.releaseNotes = value(a)
        case "--release-notes-file": o.releaseNotesFile = value(a)
        case "-h", "--help":
            print("usage: swift Scripts/sign-and-notarize.swift [--no-install | --only-install] [--no-reset-permissions] [--github-release [--draft] [--release-notes TEXT | --release-notes-file FILE]]")
            exit(0)
        default: die("error: unrecognized argument \(a)", code: 2)
        }
    }
    return o
}

func installSteps(_ dmg: URL, _ o: Options) {
    killRunningApp()
    if !o.noResetPermissions { resetPermissions() }
    installDMG(dmg)
    stapleInstalledApp()
}

let opts = parseArgs()

if opts.onlyInstall {
    print("NovaMLX macOS -- install-only mode\n")
    let dmg = findLatestDMG()
    print("Using latest DMG: \(dmg.lastPathComponent)\n")
    installSteps(dmg, opts)
    print("\n\(rule)\nInstall complete. Permissions cleared.\nApp location: /Applications/\(appName)")
    print("Please launch manually to simulate fresh user experience.\n\(rule)\n")
    exit(0)
}

let mode = opts.noInstall ? "DMG only (no install)" : "Full (build + sign + notarize + clear perms + install)"
print("NovaMLX macOS release automation  [\(mode)]\n")
killRunningApp()
checkTimestampService()
let devID = detectDeveloperID()
print("Certificate: \(devID)\n")

// Scripts/package.sh reads DEVELOPER_ID from env and signs accordingly.
guard fm.fileExists(atPath: projectRoot.appendingPathComponent("Scripts/package.sh").path) else {
    die("❌ 未找到 \(projectRoot.path)/Scripts/package.sh")
}
var env = ProcessInfo.processInfo.environment
env["DEVELOPER_ID"] = devID
runLive(["./Scripts/package.sh"], "Running Scripts/package.sh (build + sign + DMG)", env: env)

let dmg = findLatestDMG()
print("Latest DMG: \(dmg.lastPathComponent)\n")
runLive(["xcrun", "notarytool", "submit", dmg.path, "--keychain-profile", keychainProfile, "--wait"],
        "Notarizing \(dmg.lastPathComponent)")
runLive(["xcrun", "stapler", "staple", dmg.path], "Stapling notarization ticket to DMG")
print("\n\(rule)\nNotarization complete!\nDMG: \(dmg.path)\n\(rule)\n")

if opts.githubRelease {
    var notes = opts.releaseNotes
    if notes == nil, let path = opts.releaseNotesFile {
        if let text = try? String(contentsOfFile: path, encoding: .utf8) {
            notes = text
        } else {
            print("⚠️  Release Notes 文件不存在: \(path)")
        }
    }
    createGitHubRelease(dmg, draft: opts.draft, notes: notes)
}

if opts.noInstall {
    print("Done (--no-install).\(opts.githubRelease ? " GitHub Release uploaded." : "") DMG ready for distribution.")
    print("Location: \(dmg.path)\n")
    exit(0)
}

installSteps(dmg, opts)
print("\n\(rule)\nAll done!\nPermissions cleared. Please launch manually to simulate fresh user experience.")
print("App location: /Applications/\(appName)\n\(rule)\n")
