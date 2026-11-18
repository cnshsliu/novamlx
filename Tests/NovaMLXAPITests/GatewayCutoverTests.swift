import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import Testing

/// Live-server checks. The API test bundle already requires NovaMLX on :6590.
/// TokenHub + Load Balancer dispatch was restored after the Peer cutover:
/// `lb:` and `tknet:` must be handled locally again, never the migration 404.
@Suite("TokenHub/LB dispatch restored")
struct GatewayCutoverTests {
    private var base: String {
        ProcessInfo.processInfo.environment["NOVA_API_URL"] ?? "http://127.0.0.1:6590"
    }

    /// The live server requires Bearer auth; without a key every request is
    /// 401 and the dispatch assertions below can never run.
    private var apiKey: String? {
        ProcessInfo.processInfo.environment["NOVA_API_KEY"]
    }

    private func postChat(model: String) async throws -> (Int, String) {
        var request = URLRequest(url: URL(string: "\(base)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let apiKey {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        request.httpBody = Data(#"{"model":"\#(model)","messages":[{"role":"user","content":"hi"}]}"#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        return (status, String(data: data, encoding: .utf8) ?? "")
    }

    @Test("lb: and tknet: models are dispatched locally, not the Peer migration 404")
    func movedModelsAreDispatchedLocally() async throws {
        guard apiKey != nil else {
            Issue.record("[SKIP] NOVA_API_KEY not set; the live server requires auth")
            return
        }
        let moved = "moved to Tknet Peer"

        // Unknown slug → LBProxy's own 404, not the migration message.
        let lb = try await postChat(model: "lb:definitely-not-a-real-slug")
        #expect(lb.0 == 404)
        #expect(lb.1.contains("Unknown load balancer"))
        #expect(!lb.1.contains(moved))

        // Unknown provider → passthrough's 400.
        let named = try await postChat(model: "tknet:definitely-not-a-real-provider")
        #expect(named.0 == 400)
        #expect(named.1.contains("Unknown tokenhub provider"))
        #expect(!named.1.contains(moved))

        // Bare tknet → 400 with the named-LB migration hint.
        let bare = try await postChat(model: "tknet")
        #expect(bare.0 == 400)
        #expect(bare.1.contains("lb:<slug>"))
        #expect(!bare.1.contains(moved))
    }

    @Test("a normal model id is not the Peer migration 404")
    func localModelIsNotTheMigrationError() async throws {
        let (status, body) = try await postChat(model: "definitely-not-a-pool")
        #expect(!body.contains("moved to Tknet Peer"))
        #expect(status != 404 || !body.contains("tknet-peer migrate-from-novamlx"))
    }
}
