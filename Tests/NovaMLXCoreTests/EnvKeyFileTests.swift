// Tests/NovaMLXCoreTests/EnvKeyFileTests.swift
//
// Ported from tknet-peer (Tests/TknetPeerTests/EnvKeyFileTests.swift).
// Same key-input convention: an all-uppercase stored value names an
// environment variable, resolved from the env file first, then the process.
import Foundation
import Testing
@testable import NovaMLXCore

@Suite struct EnvKeyFileTests {
    @Test func referenceDetection() {
        #expect(EnvKeyFile.isReference("OPENROUTER_KEY"))
        #expect(EnvKeyFile.isReference("A1_B2"))
        #expect(EnvKeyFile.isReference("WITH-DASH"))
        #expect(EnvKeyFile.isReference("B"))
        #expect(!EnvKeyFile.isReference("_FOO"))
        #expect(!EnvKeyFile.isReference("sk-abc123"))
        #expect(!EnvKeyFile.isReference("gsk_deadbeef"))
        #expect(!EnvKeyFile.isReference("MyKey"))
        #expect(!EnvKeyFile.isReference("12345"))
        #expect(!EnvKeyFile.isReference(""))
        #expect(!EnvKeyFile.isReference("HAS SPACE"))
        #expect(!EnvKeyFile.isReference("-LEADING"))
    }

    @Test func parseSkipsCommentsBlankAndMalformed() {
        let text = """
        # comment

        A=1
        B = spaced
        C="quoted"
        D='single'
        no-equals-line
        =novalue
        E=
        A=overrides
        export F=from-export
        """
        let map = EnvKeyFile.parse(text)
        #expect(map["A"] == "overrides")
        #expect(map["B"] == "spaced")
        #expect(map["C"] == "quoted")
        #expect(map["D"] == "single")
        #expect(map["E"] == "")
        #expect(map["F"] == "from-export")
        #expect(map.count == 6)
    }

    @Test func resolvePassesLiteralsThroughAndReadsEnvironment() {
        setenv("NOVA_TEST_LIVE_KEY", "sk-live-9", 1)
        unsetenv("NOVA_TEST_MISSING_KEY")
        defer { unsetenv("NOVA_TEST_LIVE_KEY") }
        let absent = FileManager.default.temporaryDirectory
            .appendingPathComponent("nova-env-\(UUID().uuidString)-absent/env")

        #expect(EnvKeyFile.resolve("sk-literal", fileURL: absent) == "sk-literal")
        #expect(EnvKeyFile.resolve("", fileURL: absent) == nil)
        #expect(EnvKeyFile.resolve("NOVA_TEST_LIVE_KEY", fileURL: absent) == "sk-live-9")
        #expect(EnvKeyFile.resolve("NOVA_TEST_MISSING_KEY", fileURL: absent) == nil)
        let hit = EnvKeyFile.lookup("NOVA_TEST_LIVE_KEY", fileURL: absent)
        #expect(hit?.origin == .process)
    }

    @Test func envFileWinsOverProcessEnvironment() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("nova-env-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent("env")
        try "NOVA_TEST_BOTH=from-file\nNOVA_TEST_FILE_ONLY=file-only\nNOVA_TEST_EMPTY=\n".write(to: url, atomically: true, encoding: .utf8)
        setenv("NOVA_TEST_BOTH", "from-process", 1)
        setenv("NOVA_TEST_EMPTY", "from-process-empty", 1)
        setenv("NOVA_TEST_PROC_ONLY", "from-process-only", 1)
        defer {
            unsetenv("NOVA_TEST_BOTH")
            unsetenv("NOVA_TEST_EMPTY")
            unsetenv("NOVA_TEST_PROC_ONLY")
            try? FileManager.default.removeItem(at: dir)
        }

        let both = EnvKeyFile.lookup("NOVA_TEST_BOTH", fileURL: url)
        #expect(both?.value == "from-file")
        #expect(both?.origin == .file)
        let only = EnvKeyFile.lookup("NOVA_TEST_FILE_ONLY", fileURL: url)
        #expect(only?.value == "file-only")
        #expect(only?.origin == .file)
        #expect(EnvKeyFile.lookup("NOVA_TEST_EMPTY", fileURL: url) == nil)
        let process = EnvKeyFile.lookup("NOVA_TEST_PROC_ONLY", fileURL: url)
        #expect(process?.value == "from-process-only")
        #expect(process?.origin == .process)
    }

    @Test func missingFileBehavesAsEmpty() {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("nova-env-\(UUID().uuidString)-nope/env")
        #expect(EnvKeyFile.load(url: url).isEmpty)
    }

    @Test func defaultURLLivesInNovaConfigDir() {
        #expect(EnvKeyFile.defaultURL == NovaMLXPaths.baseDir.appendingPathComponent("env"))
    }
}