// Sources/NovaMLXCore/EnvKeyFile.swift
//
// API-key values that may name an environment variable.
// Ported from tknet-peer (Sources/TknetPeer/EnvKeyFile.swift) so both
// products accept the same key-input convention.
//
// A stored key is an environment variable name when it starts with an
// uppercase letter and the rest is only uppercase letters, digits,
// underscores, or hyphens (`OPENROUTER_API_KEY`, `OPENAI-KEY`). Anything else
// — `sk-…`, mixed case, a leading underscore — is the key itself.
//
// A name is resolved from the `env` file beside the Nova config first
// (`~/.nova/env`, honoring NOVA_DIR). The same name in the process
// environment is used only when the file does not set it. A name present in
// the file wins even when `getenv` has a different value. An empty file
// value wins too, and resolves as unset.
import Foundation

public enum EnvKeyFile {
    /// Nova config directory (`~/.nova` by default; config file / NOVA_DIR
    /// overrides apply via NovaMLXPaths).
    public static var defaultDirectory: URL {
        NovaMLXPaths.baseDir
    }

    /// Default location of the env file.
    public static var defaultURL: URL {
        defaultDirectory.appendingPathComponent("env")
    }

    /// True when `value` is an environment variable name: an uppercase letter,
    /// then only uppercase letters, digits, underscores, or hyphens.
    public static func isReference(_ value: String) -> Bool {
        guard let first = value.unicodeScalars.first, ("A"..."Z").contains(first) else {
            return false
        }
        for scalar in value.unicodeScalars {
            switch scalar {
            case "A"..."Z", "0"..."9", "_", "-": continue
            default: return false
            }
        }
        return true
    }

    /// Parses `KEY=VALUE` text. A leading `export` is ignored. Later duplicates win.
    public static func parse(_ text: String) -> [String: String] {
        var map: [String: String] = [:]
        for rawLine in text.split(separator: "\n", omittingEmptySubsequences: true) {
            var line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }
            if line.hasPrefix("export ") {
                line = line.dropFirst("export ".count).trimmingCharacters(in: .whitespaces)
            }
            guard let eq = line.firstIndex(of: "=") else { continue }
            let name = String(line[..<eq]).trimmingCharacters(in: .whitespaces)
            guard !name.isEmpty else { continue }
            map[name] = stripQuotes(String(line[line.index(after: eq)...]).trimmingCharacters(in: .whitespaces))
        }
        return map
    }

    /// Reads and parses the env file. Missing or unreadable file is an empty
    /// map — a first run just has no references resolvable yet.
    public static func load(url: URL) -> [String: String] {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return [:] }
        return parse(text)
    }

    /// Where a resolved environment-variable name came from.
    public enum Origin: Equatable, Sendable {
        case file
        case process
    }

    public struct Hit: Equatable, Sendable {
        public var value: String
        public var origin: Origin
    }

    /// Resolves a stored key value. Literal keys pass through unchanged (nil
    /// when empty). A reference uses the env file, then the process environment.
    public static func resolve(_ value: String, fileURL: URL = defaultURL) -> String? {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        guard isReference(trimmed) else { return trimmed }
        return lookup(trimmed, fileURL: fileURL)?.value
    }

    /// Looks up one environment-variable name. A key that is present in the
    /// file is never taken from the process, including when the file value is
    /// empty. A name absent from the file falls through to `getenv`.
    public static func lookup(_ name: String, fileURL: URL = defaultURL) -> Hit? {
        let map = load(url: fileURL)
        if let raw = map[name] {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return nil }
            return Hit(value: trimmed, origin: .file)
        }
        guard let value = environmentValue(name) else { return nil }
        return Hit(value: value, origin: .process)
    }

    /// Live process environment. `getenv` sees variables set after launch,
    /// which `ProcessInfo.environment` does not.
    public static func environmentValue(_ name: String) -> String? {
        guard let raw = getenv(name) else { return nil }
        let value = String(cString: raw)
        return value.isEmpty ? nil : value
    }

    private static func stripQuotes(_ value: String) -> String {
        guard value.count >= 2 else { return value }
        let first = value.first, last = value.last
        if (first == "\"" && last == "\"") || (first == "'" && last == "'") {
            return String(value.dropFirst().dropLast())
        }
        return value
    }
}