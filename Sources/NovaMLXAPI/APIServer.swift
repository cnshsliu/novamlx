import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdRouter
import ImageIO
import Logging
import NovaMLXCore
import NovaMLXDB
import NovaMLXDistributed
import NovaMLXEngine
import NovaMLXInference
import NovaMLXMCP
import NovaMLXModelManager
import NovaMLXUtils

typealias AppContext = NovaRequestContext

/// Router context that also keeps the client address for the request log.
struct NovaRequestContext: RequestContext, RouterRequestContext {
    var coreContext: CoreRequestContextStorage
    var routerContext: RouterBuilderContext
    var clientAddress: String?

    init(source: ApplicationRequestContextSource) {
        self.coreContext = .init(source: source)
        self.routerContext = .init()
        self.clientAddress = source.channel.remoteAddress?.ipAddress
    }
}

final class LockedCounter: @unchecked Sendable {
    private var value = 0
    private let lock = NSLock()
    func increment() -> Int {
        lock.lock()
        defer { lock.unlock() }
        let v = value
        value += 1
        return v
    }
}

func flintToolChoice(_ choice: AnyCodable?) -> String? {
    guard let choice else { return nil }
    switch choice {
    case .string(let text):
        return text
    case .dictionary(let dict):
        if case .string(let type) = dict["type"] {
            return type
        }
        return "forced"
    default:
        return "forced"
    }
}

func unwrapAnyCodable(_ ac: AnyCodable) -> Any {
    switch ac {
    case .string(let s): return s
    case .int(let i): return i
    case .double(let d): return d
    case .bool(let b): return b
    case .null: return NSNull()
    case .array(let a): return a.map { unwrapAnyCodable($0) }
    case .dictionary(let d): return d.mapValues { unwrapAnyCodable($0) }
    }
}

private func anyToAnyCodable(_ value: Any) -> AnyCodable {
    switch value {
    case let s as String: return .string(s)
    case let i as Int: return .int(i)
    case let d as Double: return .double(d)
    case let b as Bool: return .bool(b)
    case let a as [Any]: return .array(a.map { anyToAnyCodable($0) })
    case let d as [String: Any]: return .dictionary(d.mapValues { anyToAnyCodable($0) })
    default: return .string("\(value)")
    }
}

struct NovaMLXErrorMiddleware: RouterMiddleware {
    typealias Context = AppContext

    func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        do {
            return try await next(request, context)
        } catch let error as NovaMLXError {
            let detail = OpenAIErrorDetail(
                message: error.errorDescription ?? "Unknown error",
                type: error.apiErrorType,
                code: error.apiErrorCode
            )
            var response = Self.jsonError(status: error.httpStatus, detail: detail)
            if let retryAfter = error.retryAfter {
                response.headers[.init("Retry-After")!] = "\(retryAfter)"
            }
            return response
        } catch let error as DecodingError {
            let detail = OpenAIErrorDetail(
                message: Self.decodingErrorMessage(error),
                type: "invalid_request_error",
                code: "invalid_json"
            )
            return Self.jsonError(status: .badRequest, detail: detail)
        } catch {
            // The router's "no route" is thrown as Hummingbird's HTTPError(.notFound).
            // Reported as a generic 500 ("Hummingbird.HTTPError error 1") it reads
            // like a server bug; keep the status the error carries.
            let status = Self.responseStatus(for: error) ?? .internalServerError
            let detail = OpenAIErrorDetail(
                message: status == .notFound ? "Not found: no such endpoint" : error.localizedDescription,
                type: status == .notFound ? "invalid_request_error" : "internal_error",
                code: status == .notFound ? "not_found" : "internal_error"
            )
            return Self.jsonError(status: status, detail: detail)
        }
    }

    /// The HTTP status an error carries (`HTTPResponseError`, e.g. the router's
    /// not-found), nil for anything else.
    static func responseStatus(for error: Error) -> HTTPResponse.Status? {
        (error as? any HTTPResponseError)?.status
    }

    static func jsonError(
        status: HTTPResponse.Status,
        detail: OpenAIErrorDetail
    ) -> Response {
        let body = OpenAIErrorResponse(error: detail)
        guard let data = try? JSONEncoder().encode(body) else {
            return Response(status: status, headers: [.contentType: "application/json"])
        }
        return Response(
            status: status,
            headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: data))
        )
    }

    private static func decodingErrorMessage(_ error: DecodingError) -> String {
        switch error {
        case .typeMismatch(let type, let ctx):
            let path = ctx.codingPath.map(\.stringValue).joined(separator: ".")
            return "Type mismatch for \(type) at \(path): \(ctx.debugDescription)"
        case .valueNotFound(let type, let ctx):
            let path = ctx.codingPath.map(\.stringValue).joined(separator: ".")
            return "Missing value for \(type) at \(path): \(ctx.debugDescription)"
        case .keyNotFound(let key, let ctx):
            let path = ctx.codingPath.map(\.stringValue).joined(separator: ".")
            return "Missing required field '\(key.stringValue)'" + (path.isEmpty ? "" : " at \(path)")
        case .dataCorrupted(let ctx):
            let path = ctx.codingPath.map(\.stringValue).joined(separator: ".")
            return "Corrupted data" + (path.isEmpty ? "" : " at \(path)") + ": \(ctx.debugDescription)"
        @unknown default:
            return "Invalid request body"
        }
    }
}

private struct AdminAuthMiddleware: RouterMiddleware {
    typealias Context = AppContext

    let config: NovaMLXConfiguration

    func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        let keys: [APIKey]
        do {
            keys = try NovaDB.shared.apiKeyStore.listAsAPIKey()
        } catch {
            // Fail closed: never fall through to open mode on a DB error.
            let detail = OpenAIErrorDetail(
                message: "Key store unavailable.",
                type: "server_error",
                code: "key_store_unavailable"
            )
            return NovaMLXErrorMiddleware.jsonError(status: .serviceUnavailable, detail: detail)
        }

        // No keys configured → open mode, no auth required
        if keys.isEmpty {
            return try await next(request, context)
        }

        let token = Self.extractToken(from: request)
        guard let token else {
            let detail = OpenAIErrorDetail(
                message: "Invalid or missing admin API key.",
                type: "authentication_error",
                code: "invalid_api_key"
            )
            return NovaMLXErrorMiddleware.jsonError(status: .unauthorized, detail: detail)
        }

        // Structured key lookup via SQLite store
        if let key = (try? NovaDB.shared.apiKeyStore.findAPIKeyByRawToken(token)) ?? nil {
            guard key.isActive else {
                let detail = OpenAIErrorDetail(
                    message: "API key is disabled or expired.",
                    type: "authentication_error",
                    code: "key_inactive"
                )
                return NovaMLXErrorMiddleware.jsonError(status: .unauthorized, detail: detail)
            }
            return try await next(request, context)
        }

        let detail = OpenAIErrorDetail(
            message: "Invalid or missing admin API key.",
            type: "authentication_error",
            code: "invalid_api_key"
        )
        return NovaMLXErrorMiddleware.jsonError(status: .unauthorized, detail: detail)
    }

    private static func extractToken(from request: Request) -> String? {
        let authHeader = request.headers[.authorization]
        if let authHeader, authHeader.hasPrefix("Bearer ") {
            return String(authHeader.dropFirst(7))
        }
        return request.headers[fields: HTTPField.Name("x-admin-key")!].first?.value
    }
}

private struct APIKeyAuthMiddleware: RouterMiddleware {
    typealias Context = AppContext

    let config: NovaMLXConfiguration

    private static let publicPaths: Set<String> = [
        "/health", "/v1/models", "/v1/stats",
        "/demo/laya", "/demo/qwen-image", "/demo/playground", "/demo/session", "/demo/logo.png",
        "/demo/chat", "/demo/vlm", "/demo/image", "/demo/audio", "/demo/decision", "/demo/embed", "/demo/keys",
    ]
    private static let publicPrefixes: Set<String> = ["/v1/chat/history", "/admin/"]

    func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        let keys: [APIKey]
        do {
            keys = try NovaDB.shared.apiKeyStore.listAsAPIKey()
        } catch {
            // Fail closed: never fall through to open mode on a DB error.
            let detail = OpenAIErrorDetail(
                message: "Key store unavailable.",
                type: "server_error",
                code: "key_store_unavailable"
            )
            return NovaMLXErrorMiddleware.jsonError(status: .serviceUnavailable, detail: detail)
        }

        // No keys at all — open mode
        if keys.isEmpty {
            return try await next(request, context)
        }

        let path = request.uri.path
        if path == "/demo" || path.hasPrefix("/demo/")
            || Self.publicPaths.contains(path)
            || Self.publicPrefixes.contains(where: { path.hasPrefix($0) })
        {
            return try await next(request, context)
        }

        let token = Self.extractToken(from: request)
        guard let token else {
            return Self.unauthorized("Invalid or missing API key.")
        }

        // Structured key lookup via SQLite store
        if let key = (try? NovaDB.shared.apiKeyStore.findAPIKeyByRawToken(token)) ?? nil {
            // Check active
            guard key.isActive else {
                return Self.unauthorized("API key is disabled or expired.")
            }

            // Check daily limits
            let withinLimits = NovaDB.shared.apiKeyStore.isWithinLimits(keyId: key.id)
            guard withinLimits else {
                let detail = OpenAIErrorDetail(
                    message: "Daily usage limit exceeded for this API key.",
                    type: "rate_limit_error",
                    code: "daily_limit_exceeded"
                )
                return NovaMLXErrorMiddleware.jsonError(status: .tooManyRequests, detail: detail)
            }

            // Check endpoint access
            if let allowedEndpoints = key.allowedEndpoints {
                let allowed = allowedEndpoints.contains { path.hasPrefix($0) }
                guard allowed else {
                    return Self.unauthorized("This API key does not have access to endpoint: \(path)")
                }
            }

            if let rps = key.rateLimitPerSecond {
                let allowed = ExplicitKeyRateLimits.shared.allow(
                    keyId: key.id,
                    requestsPerSecond: rps,
                    burst: key.rateLimitBurst ?? 20
                )
                guard allowed else {
                    let detail = OpenAIErrorDetail(
                        message: "Rate limit exceeded.",
                        type: "rate_limit_error",
                        code: "rate_limit_exceeded"
                    )
                    return NovaMLXErrorMiddleware.jsonError(status: .tooManyRequests, detail: detail)
                }
            }

            return try await next(request, context)
        }

        return Self.unauthorized("Invalid or missing API key.")
    }

    fileprivate static func extractToken(from request: Request) -> String? {
        let authHeader = request.headers[.authorization]
        if let authHeader, authHeader.hasPrefix("Bearer ") {
            return String(authHeader.dropFirst(7))
        }
        if let xApiKey = request.headers[HTTPField.Name("x-api-key")!] {
            return xApiKey
        }
        return nil
    }

    private static func unauthorized(_ message: String) -> Response {
        let detail = OpenAIErrorDetail(
            message: message,
            type: "authentication_error",
            code: "invalid_api_key"
        )
        return NovaMLXErrorMiddleware.jsonError(status: .unauthorized, detail: detail)
    }

    private static func extractBearerToken(from request: Request) -> String? {
        let authHeader = request.headers[.authorization]
        if let authHeader, authHeader.hasPrefix("Bearer ") {
            return String(authHeader.dropFirst(7))
        }
        return request.headers[HTTPField.Name("x-api-key")!]
    }
}

private struct CORSMiddleware: RouterMiddleware {
    typealias Context = AppContext

    let allowedOrigins: String

    func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        if request.method == .options {
            var headers = HTTPFields()
            headers[.accessControlAllowOrigin] = allowedOrigins
            headers[HTTPField.Name("Access-Control-Allow-Methods")!] = "GET, POST, PUT, DELETE, OPTIONS"
            headers[HTTPField.Name("Access-Control-Allow-Headers")!] = "Content-Type, Authorization, X-Admin-Key, X-Api-Key, Anthropic-Version"
            headers[HTTPField.Name("Access-Control-Max-Age")!] = "86400"
            return Response(status: .noContent, headers: headers)
        }

        var response = try await next(request, context)
        response.headers[.accessControlAllowOrigin] = allowedOrigins
        return response
    }
}

private struct RequestIDMiddleware: RouterMiddleware {
    typealias Context = AppContext
    private static let requestIDHeader = HTTPField.Name("x-request-id")!

    func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        let inboundID = request.headers[fields: Self.requestIDHeader].first?.value
        let requestID: String
        if let hdr = inboundID, !hdr.isEmpty {
            requestID = hdr
        } else {
            requestID = UUID().uuidString.prefix(8).description
        }
        // Propagate the resolved id ONTO the request before calling next so the
        // downstream log middleware and every handler read ONE consistent id.
        // Without this, RequestLogMiddleware generates its own UUID-B and the
        // handler reads the unmodified request (no header) -> nil, so the
        // streaming completion callback can't correlate to the log entry and
        // leaves it stuck in "active" forever.
        let propagated: Request
        if inboundID == nil {
            var head = request.head
            head.headerFields[Self.requestIDHeader] = requestID
            propagated = Request(head: head, body: request.body)
        } else {
            propagated = request
        }
        var response = try await next(propagated, context)
        response.headers[Self.requestIDHeader] = requestID
        return response
    }
}

/// Logs every inbound API request so the user-facing Requests page can show a
/// live scroll of what hit the server, which model handled it, which API key
/// was used, and how long it took. Records start on entry; for requests that
/// fail before reaching the inference layer (auth errors, bad route, etc.) it
/// finalizes here from the HTTP status. Successful inference is finalized by
/// the engine layer with model/kind/timing/token detail (see RequestLogStore).
private struct RequestLogMiddleware: RouterMiddleware {
    typealias Context = AppContext
    let store: RequestLogStore

    /// Hard cap on body capture. Anything larger than this (audio uploads,
    /// image generation payloads, etc.) gets a placeholder note instead.
    static let maxCaptureBytes: Int = 256 * 1024

    func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        let requestID: String
        if let hdr = request.headers[fields: HTTPField.Name("x-request-id")!].first?.value, !hdr.isEmpty {
            requestID = hdr
        } else {
            requestID = UUID().uuidString.prefix(8).description
        }

        let token = APIKeyAuthMiddleware.extractToken(from: request)
        let path = request.uri.path
        let method = request.method.rawValue

        // Filter noise: CORS preflight, UI polling, browser probes — these
        // drown out real user requests and always look like errors.
        if Self.shouldSkip(method: method, path: path) {
            return try await next(request, context)
        }

        // Decide whether to capture the request body. We only capture text/JSON
        // bodies under 256KB so audio uploads, image bytes etc. don't bloat
        // memory.
        let contentType = request.headers[fields: HTTPField.Name("content-type")!].first?.value ?? ""
        let contentLength = Int(request.headers[fields: HTTPField.Name("content-length")!].first?.value ?? "") ?? 0
        let shouldCaptureBody = method.uppercased() != "GET"
            && Self.isTextContentType(contentType)
            && contentLength <= Self.maxCaptureBytes

        var requestToForward = request
        var bodyData: Data? = nil
        var bodyNote: String? = nil

        if shouldCaptureBody {
            do {
                // collectBody collects the streaming body into a ByteBuffer and
                // stores it back on the request, so the downstream handler can
                // still call request.body.collect() and get the same bytes.
                let buffer = try await requestToForward.collectBody(upTo: Self.maxCaptureBytes)
                if buffer.readableBytes > 0 {
                    bodyData = Data(buffer: buffer)
                }
            } catch {
                // If collection fails (too large, client disconnect, etc.) fall
                // through to the handler with the original request and no body.
                requestToForward = request
                bodyNote = "body capture failed: \(error.localizedDescription)"
            }
        } else if method.uppercased() != "GET", !contentType.isEmpty {
            // Record why we skipped, so the UI can show "[audio/wav · 2.3 MB — body not captured]".
            let sizeLabel: String = contentLength > 0 ? ByteCountFormatter.string(fromByteCount: Int64(contentLength), countStyle: .file) : "unknown size"
            bodyNote = "[\(contentType) · \(sizeLabel) — body not captured]"
        }

        // Record the start. We don't always know the model at middleware time
        // (LB/modelfile resolution happens inside the handler) — inference
        // completion re-finalizes with the exact model.
        store.start(
            id: requestID,
            method: method,
            path: path,
            apiKeyToken: token,
            clientAddress: context.clientAddress,
            requestBody: bodyData,
            requestContentType: contentType.isEmpty ? nil : contentType,
            requestBodyNote: bodyNote
        )

        let start = Date()
        do {
            let response = try await next(requestToForward, context)
            let httpStatus = response.status
            let isSuccess = (200..<300).contains(httpStatus.code)
            store.recordResponse(id: requestID, status: httpStatus.code)
            if path.isInferenceEndpoint {
                // Wrap inference response bodies so the request-log entry is
                // finalized when the body is fully written — whether that's a
                // 50ms JSON response, a 30s SSE stream, or a stream that errors
                // mid-write (client disconnect, ChannelError, etc.).
                //
                // The engine's StreamTracker is supposed to fire `finish` for
                // local inference, but coverage is patchy: SSE handlers throw
                // on writer errors without finalizing, Tokenhub/LB proxies
                // never touch the engine, and `/v1/responses` doesn't even
                // thread the HTTP request id through. Wrapping the body here
                // covers ALL of them.
                //
                // Idempotent: if StreamTracker already moved the entry to
                // `recent`, this finishHTTP is a no-op.
                let capturedStore = store
                let capturedID = requestID
                let capturedStart = start
                let capturedCode = httpStatus.code
                let capturedIsSuccess = isSuccess
                let originalBody = response.body
                var wrappedResponse = response
                wrappedResponse.body = ResponseBody(contentLength: originalBody.contentLength) { writer in
                    do {
                        try await originalBody.write(writer)
                    } catch {
                        // Body write failed (client disconnect, channel error,
                        // upstream timeout). Finalize the entry before re-throwing
                        // so the log reflects the actual outcome rather than
                        // hanging in `active` until the stale prune.
                        capturedStore.finishHTTP(
                            id: capturedID,
                            status: .error,
                            error: "stream write failed: \(error.localizedDescription)",
                            durationMs: Date().timeIntervalSince(capturedStart) * 1000,
                            responseStatus: capturedCode)
                        throw error
                    }
                    // Body written cleanly. If the engine already finalized
                    // (typical for local non-streaming), this is a no-op.
                    // Otherwise (proxy paths, SSE that closed without engine
                    // callback), this is the actual finalization.
                    capturedStore.finishHTTP(
                        id: capturedID,
                        status: capturedIsSuccess ? .success : .error,
                        error: capturedIsSuccess ? nil : "HTTP \(capturedCode)",
                        durationMs: Date().timeIntervalSince(capturedStart) * 1000,
                        responseStatus: capturedCode)
                }
                return wrappedResponse
            } else {
                // Non-inference endpoints (models list, stats, etc.) — finalize
                // immediately on response return, no body wrapping needed.
                store.finishHTTP(
                    id: requestID,
                    status: isSuccess ? .success : .error,
                    error: isSuccess ? nil : "HTTP \(httpStatus.code)",
                    durationMs: Date().timeIntervalSince(start) * 1000,
                    responseStatus: httpStatus.code)
            }
            return response
        } catch {
            store.finishHTTP(
                id: requestID,
                status: .error,
                error: error.localizedDescription,
                durationMs: Date().timeIntervalSince(start) * 1000)
            throw error
        }
    }

    /// Filter CORS preflight, health polling, and browser auto-probes. These
    /// generate dozens of "error" rows in the log that aren't actionable.
    static func shouldSkip(method: String, path: String) -> Bool {
        if method.uppercased() == "OPTIONS" { return true }
        let skipExact: Set<String> = [
            "/health", "/ready",
            "/favicon.ico", "/robots.txt",
            "/v1/models", "/v1/stats",
            "/v1/images/progress",
            "/v1/images/models"
        ]
        if skipExact.contains(path) { return true }
        let skipPrefixes = [
            "/.well-known/",
            "/admin/api/metrics",
            "/admin/api/health",
            "/admin/api/hf/tasks",
            "/admin/api/spec-boost",
            // UI polling endpoints (cluster status, model status, discovery,
            // HF tasks). These fire every 2-10s and are pure infrastructure
            // noise — if logged, they bury real user requests.
            "/admin/api/cluster/",
            "/admin/api/hf/model",
            // Admin model/session listing endpoints polled by the UI menu bar
            // and various pages. GET only — POST to these is user-initiated
            // (model load, download, etc.) and still gets logged.
        ]
        if skipPrefixes.contains(where: { path.hasPrefix($0) }) { return true }
        // GET to /admin/models and /admin/sessions is always UI polling.
        if method.uppercased() == "GET" {
            if path == "/admin/models" || path.hasPrefix("/admin/sessions") {
                return true
            }
        }
        return false
    }

    /// True for content types whose body is human-readable text worth capturing
    /// (JSON, form data, plain text, XML). False for binary uploads.
    static func isTextContentType(_ contentType: String) -> Bool {
        let lower = contentType.lowercased()
        if lower.isEmpty { return false }
        if lower.contains("application/json") { return true }
        if lower.contains("text/") { return true }
        if lower.contains("xml") { return true }
        if lower.contains("application/x-www-form-urlencoded") { return true }
        // Audio, image, video, multipart → skip (binary or huge).
        return false
    }

    /// Detect `"stream": true` in a captured JSON request body, so the
    /// middleware knows to leave finalization to the engine (which fires
    /// store.finish at SSE stream end) rather than finalizing eagerly.
    /// Falls back to false when the body wasn't captured (e.g. audio upload).
    static func isStreamingRequest(bodyData: Data?, contentType: String) -> Bool {
        guard let data = bodyData, !data.isEmpty else { return false }
        // Cheap substring check — avoids a full JSON parse per request.
        // Match `"stream":true` and `"stream" : true` with arbitrary whitespace.
        guard let s = String(data: data, encoding: .utf8) else { return false }
        let compact = s.replacingOccurrences(of: " ", with: "")
        return compact.contains("\"stream\":true")
    }
}

enum HTTPHelpers {
    /// Pull the request id either from the `x-request-id` header or from the
    /// response `RequestIDMiddleware` will have stamped there. Returns nil when
    /// httpRequest is nil (non-HTTP contexts like internal playground calls).
    static func requestID(from httpRequest: Request?) -> String? {
        guard let httpRequest else { return nil }
        if let hdr = httpRequest.headers[fields: HTTPField.Name("x-request-id")!].first?.value, !hdr.isEmpty {
            return hdr
        }
        return nil
    }
}

private extension String {
    /// True for endpoints whose success path runs inference and is finalized by
    /// the engine layer rather than the HTTP status alone.
    var isInferenceEndpoint: Bool {
        self.hasPrefix("/v1/chat/completions")
            || self.hasPrefix("/v1/messages")
            || self.hasPrefix("/v1/audio/transcriptions")
            || self.hasPrefix("/v1/audio/speech")
            || self.hasPrefix("/v1/images/generations")
            || self.hasPrefix("/v1/images/matting")
            || self.hasPrefix("/v1/video/talking-head")
            || self.hasPrefix("/v1/videos")
            || self.hasPrefix("/v1/3d")
            || VendorOCRCatalog.matchesInferencePath(self)
    }
}

extension NovaMLXError {
    var httpStatus: HTTPResponse.Status {
        switch self {
        case .modelNotFound: .notFound
        case .modelLoadFailed: .serviceUnavailable
        case .inferenceFailed: .internalServerError
        case .configurationError: .internalServerError
        case .cacheError: .internalServerError
        case .apiError: .badRequest
        case .downloadFailed: .badGateway
        case .unsupportedModel: .badRequest
        case .contextWindowExceeded: .badRequest
        case .insufficientMemory: .serviceUnavailable
        case .modelNotLoaded: .notFound
        case .modelNotResident: .serviceUnavailable
        case .modelLoadInProgress: .serviceUnavailable
        case .mtpCompanionNotLoadable: .badRequest
        case .tieConversionFailed: .internalServerError
        case .tieLayoutIncomplete: .conflict
        case .tooManyRequests: .tooManyRequests
        case .modelAutoloadDisabled: .forbidden
        }
    }

    var apiErrorType: String {
        switch self {
        case .modelNotFound: "not_found_error"
        case .modelLoadFailed: "server_error"
        case .inferenceFailed: "server_error"
        case .configurationError: "server_error"
        case .cacheError: "server_error"
        case .apiError: "invalid_request_error"
        case .downloadFailed: "server_error"
        case .unsupportedModel: "invalid_request_error"
        case .contextWindowExceeded: "invalid_request_error"
        case .insufficientMemory: "server_error"
        case .modelNotLoaded: "not_found_error"
        case .modelNotResident: "server_error"
        case .modelLoadInProgress: "server_error"
        case .mtpCompanionNotLoadable: "invalid_request_error"
        case .tieConversionFailed: "server_error"
        case .tieLayoutIncomplete: "invalid_request_error"
        case .tooManyRequests: "rate_limit_error"
        case .modelAutoloadDisabled: "permission_error"
        }
    }

    var apiErrorCode: String {
        switch self {
        case .modelNotFound: "model_not_found"
        case .modelLoadFailed: "model_load_failed"
        case .inferenceFailed: "inference_error"
        case .configurationError: "configuration_error"
        case .cacheError: "cache_error"
        case .apiError: "api_error"
        case .downloadFailed: "download_failed"
        case .unsupportedModel: "unsupported_model"
        case .contextWindowExceeded: "context_window_exceeded"
        case .insufficientMemory: "insufficient_memory"
        case .modelNotLoaded: "model_not_loaded"
        case .modelNotResident: "model_not_resident"
        case .modelLoadInProgress: "model_load_in_progress"
        case .mtpCompanionNotLoadable: "mtp_companion_not_loadable"
        case .tieConversionFailed: "tie_conversion_failed"
        case .tieLayoutIncomplete: "tie_layout_incomplete"
        case .tooManyRequests: "too_many_requests"
        case .modelAutoloadDisabled: "model_autoload_disabled"
        }
    }
}

public final class NovaMLXAPIServer: @unchecked Sendable {
    private let inferenceService: InferenceService
    private let modelManager: ModelManager
    private let embeddingService: EmbeddingService
    private let rerankerService: RerankerService
    private let mcpManager: MCPManager
    private let benchmarkService: BenchmarkService
    private let perplexityService: PerplexityService
    private let updateChecker: UpdateChecker
    private let hfService: HuggingFaceService
    private let config: ServerConfig
    private let startTime = Date()
    private var coordinator: AutoLoadCoordinator?
    private let capabilitiesDetector = ModelCapabilitiesDetector()
    private let modelfileManager = ModelfileManager()

    public init(
        inferenceService: InferenceService,
        modelManager: ModelManager,
        embeddingService: EmbeddingService? = nil,
        rerankerService: RerankerService = RerankerService(),
        mcpManager: MCPManager = MCPManager(),
        config: ServerConfig = ServerConfig(),
        huggingfaceEndpoint: String? = nil
    ) {
        self.inferenceService = inferenceService
        self.modelManager = modelManager
        self.embeddingService = embeddingService ?? inferenceService.embeddingService
        self.rerankerService = rerankerService
        self.mcpManager = mcpManager
        self.benchmarkService = BenchmarkService(inferenceService: inferenceService)
        self.perplexityService = PerplexityService(inferenceService: inferenceService)
        self.updateChecker = UpdateChecker()
        self.hfService = HuggingFaceService(modelDirectory: modelManager.modelsDirectory, endpoint: huggingfaceEndpoint)
        self.config = config
        inferenceService.bindAcceleratorDownloads(modelManager)
        // When HF download completes, re-run discovery so model appears in registry
        self.hfService.onModelDownloaded = { [weak self] repoId in
            NovaMLXLog.info("[HF] Download completed for \(repoId), running model discovery...")
            self?.modelManager.discoverModels()
        }
    }

    public func start() async throws {
        let inference = self.inferenceService
        let models = self.modelManager
        let embeddings = self.embeddingService
        let reranker = self.rerankerService
        let mcp = self.mcpManager
        let benchmark = self.benchmarkService
        let perplexity = self.perplexityService
        let updater = self.updateChecker
        let cfg = self.config
        let hf = self.hfService
        let modelfileMgr = self.modelfileManager

        // Auto-load coordinator — lazy init
        let coordinator = AutoLoadCoordinator(
            inference: inference,
            embeddings: embeddings,
            models: models,
            settings: inference.settingsManager,
            defaultTTLSeconds: cfg.autoLoad.defaultTTLSecondsAfterAutoLoad.map { Int($0) }
        )
        self.coordinator = coordinator
        // A request can reach the worker just after another request's exclusive
        // load evicted its model. Reload once instead of failing (InferenceService).
        inference.evictedModelReloader = { modelId in
            try await coordinator.ensureLoaded(
                modelId,
                options: AutoLoadCoordinator.Options(
                    evictOnConflict: cfg.autoLoad.evictOnConflict,
                    allowDownload: cfg.autoLoad.allowDownload))
        }

        let securityHeaders = SecurityHeadersMiddleware()
        let requestSizeLimit = RequestSizeLimitMiddleware(maxMB: cfg.maxRequestSizeMB)

        let mainRouter = RouterBuilder(context: AppContext.self) {
            CORSMiddleware(allowedOrigins: "*")
            RequestIDMiddleware()
            RequestLogMiddleware(store: RequestLogStore.shared)
            securityHeaders
            requestSizeLimit
            APIKeyAuthMiddleware(config: NovaMLXConfiguration.shared)
            NovaMLXErrorMiddleware()
            Get("/v1/models") { request, context in
                let detector = self.capabilitiesDetector
                let modelList = models.downloadedModels()
                    .filter { inference.isModelLoaded($0.id) || embeddings.isLoaded($0.id) || inference.transcriptionService.isLoaded($0.id) || inference.ttsService.listLoadedModels().contains($0.id) || inference.imageGenerationService.isLoaded($0.id) }
                    .map { record -> OpenAIModel in
                        let caps = detector.capabilities(
                            for: record.id,
                            modelType: record.modelType,
                            localURL: record.localURL
                        )
                        return OpenAIModel(
                            id: record.id,
                            nova: OpenAIModelNova(
                                capabilities: caps,
                                type: record.modelType.rawValue,
                                autoload: inference.settingsManager.getSettings(record.id).allowsAutoLoad
                            )
                        )
                    }

                let response = OpenAIModelsResponse(data: modelList)
                return try Self.jsonResponse(response)
            }
            Get("/v1/models/{id}") { request, context in
                let modelId = try context.parameters.require("id")
                let models = self.modelManager.downloadedModels()
                guard let record = models.first(where: { $0.id == modelId }) else {
                    return try Self.jsonResponse(["error": ["message": "Model not found: \(modelId)", "type": "invalid_request_error"]], httpStatus: .notFound)
                }
                let detector = self.capabilitiesDetector
                let caps = detector.capabilities(
                    for: record.id,
                    modelType: record.modelType,
                    localURL: record.localURL
                )
                let model = OpenAIModel(
                    id: record.id,
                    nova: OpenAIModelNova(
                        capabilities: caps,
                        type: record.modelType.rawValue,
                        autoload: inference.settingsManager.getSettings(record.id).allowsAutoLoad
                    )
                )
                return try Self.jsonResponse(model)
            }
            Post("/v1/chat/completions") { request, context in
                let body = try await request.body.collect(upTo: .max)
                var openAIReq = try JSONDecoder().decode(OpenAIRequest.self, from: body)

                // Modelfile resolution: if model name matches a modelfile, swap to base model
                var modelfileName: String? = nil
                var modelfileSystemPrompt: String? = nil
                if let resolved = modelfileMgr.resolve(openAIReq.model) {
                    modelfileName = resolved.modelfileName
                    modelfileSystemPrompt = resolved.systemPrompt
                    let mfParams = resolved.parameters
                    // Merge tools: modelfile tools first, then request tools
                    var mergedTools = resolved.tools?.map { tool in
                        tool.mapValues { anyToAnyCodable($0.toAny()) }
                    } ?? []
                    if let reqTools = openAIReq.tools { mergedTools.append(contentsOf: reqTools) }
                    openAIReq = OpenAIRequest(
                        model: resolved.baseModel,
                        messages: openAIReq.messages,
                        tools: mergedTools.isEmpty ? nil : mergedTools,
                        toolChoice: openAIReq.toolChoice,
                        temperature: openAIReq.temperature ?? mfParams?.temperature,
                        topP: openAIReq.topP ?? mfParams?.topP,
                        topK: openAIReq.topK ?? mfParams?.topK,
                        minP: openAIReq.minP ?? mfParams?.minP,
                        maxTokens: openAIReq.maxTokens ?? mfParams?.maxTokens,
                        stream: openAIReq.stream,
                        streamOptions: openAIReq.streamOptions,
                        stop: openAIReq.stop ?? mfParams?.stop,
                        n: openAIReq.n,
                        frequencyPenalty: openAIReq.frequencyPenalty ?? mfParams?.frequencyPenalty,
                        presencePenalty: openAIReq.presencePenalty ?? mfParams?.presencePenalty,
                        repetitionPenalty: openAIReq.repetitionPenalty ?? mfParams?.repetitionPenalty,
                        seed: openAIReq.seed ?? mfParams?.seed,
                        sessionId: openAIReq.sessionId,
                        responseFormat: openAIReq.responseFormat,
                        thinkingBudget: openAIReq.thinkingBudget,
                        enableThinking: openAIReq.enableThinking,
                        preserveThinking: openAIReq.preserveThinking,
                        chatTemplateKwargs: openAIReq.chatTemplateKwargs,
                        reasoningEffort: openAIReq.reasoningEffort,
                        logprobs: openAIReq.logprobs,
                        topLogprobs: openAIReq.topLogprobs,
                        keepAlive: openAIReq.keepAlive,
                        tag: openAIReq.tag,
                        draftModel: openAIReq.draftModel,
                        numDraftTokens: openAIReq.numDraftTokens,
                        useMtp: openAIReq.useMtp,
                        adaptiveVerify: openAIReq.adaptiveVerify,
                        adaptiveVerifyMin: openAIReq.adaptiveVerifyMin,
                        adaptiveVerifyMax: openAIReq.adaptiveVerifyMax,
                        enforceToolSchemas: openAIReq.enforceToolSchemas,
                        parallelToolCalls: openAIReq.parallelToolCalls,
                        store: openAIReq.store,
                        grammar: openAIReq.grammar
                    )
                    NovaMLXLog.info("[API] Modelfile resolved: \(resolved.modelfileName) -> base=\(resolved.baseModel)")
                }

                var messages = mapOpenAIMessages(openAIReq.messages)

                // Modelfile system prompt injection
                if let sp = modelfileSystemPrompt {
                    messages.insert(ChatMessage(role: .system, content: sp), at: 0)
                }

                // OCR auto-optimization
                if OCROptimizer.isOCRModel(openAIReq.model) {
                    messages = OCROptimizer.applyPrompt(messages: messages, modelName: openAIReq.model)
                }

                // LB routing: model name is "lb:<slug>"
                if Self.isLBModel(openAIReq.model), let slug = Self.lbSlug(from: openAIReq.model) {
                    let proxy = Self.makeLBProxy(inference: inference)
                    // Snapshot Sendable values for capture by the @Sendable closure.
                    let lbTag = openAIReq.tag
                    let lbRequest = request
                    let outcome = await proxy.handle(
                        slug: slug, rawBody: Data(buffer: body), path: "chat/completions"
                    ) { member, memberBody, memberPath in
                        switch member.kind {
                        case .local:
                            // Rewrite model field and re-dispatch via local chat handler.
                            let rewritten = Self.rewriteModel(in: memberBody, to: member.ref)
                            return try await Self.dispatchLocalChat(
                                rawBody: rewritten, path: memberPath,
                                inference: inference, cfg: cfg,
                                clientType: ClientDetector.detect(request: lbRequest),
                                coordinator: coordinator
                            )
                        case .remote:
                            return try await Self.handleTokenhubPassthrough(
                                modelName: "tknet:" + member.ref,
                                rawBody: memberBody, path: memberPath,
                                inference: inference, tag: lbTag
                            )
                        }
                    }
                    if case .success(let resp) = outcome { return resp }
                    if let errResp = try Self.lbOutcomeToResponse(outcome, slug: slug) {
                        return errResp
                    }
                }

                // Tokenhub routing: model name is "tknet" or "tknet:<provider>"
                if TokenhubManager.shared.isTokenhubModel(openAIReq.model) {
                    return try await Self.handleTokenhubPassthrough(
                        modelName: openAIReq.model, rawBody: Data(buffer: body),
                        path: "chat/completions", inference: inference,
                        tag: openAIReq.tag
                    )
                }

                let loadOutcome = try await Self.ensureModelReady(
                    modelId: openAIReq.model, isStreaming: openAIReq.stream ?? false,
                    cfg: cfg, inference: inference, embeddings: embeddings,
                    coordinator: coordinator, request: request,
                    modelManager: self.modelManager
                )

                // Also ensure draft model is loaded if specified (speculative decoding).
                // Speculative companions (`qwen3_5_mtp` heads and friends) are not
                // chat models — ensureModelReady refuses them and the request 404s.
                // Their drafter store loads weights on demand at request time.
                if let draftModelId = openAIReq.draftModel, !draftModelId.isEmpty {
                    let draftDir = NovaMLXPaths.directory(forModelId: draftModelId)
                    // DSpark / DFlash / Qwen MTP heads are not chat models.
                    // ensureModelReady refuses them, so a draft_model request
                    // 404s before the engine's on-demand drafter store runs.
                    let draftIsCompanion = inference.isCompanionReady(draftModelId)
                        || NovaMLXEngine.isMtpDraftConfig(at: draftDir)
                        || NovaMLXEngine.isDSparkDraftConfig(at: draftDir)
                        || NovaMLXEngine.isDFlashDraftConfig(at: draftDir)
                        || FileManager.default.fileExists(
                            atPath: draftDir.appendingPathComponent("mtp.safetensors").path)
                    if !draftIsCompanion {
                        _ = try await Self.ensureModelReady(
                            modelId: draftModelId, isStreaming: openAIReq.stream ?? false,
                            cfg: cfg, inference: inference, embeddings: embeddings,
                            coordinator: coordinator, request: request
                        )
                    }
                }

                let clientType = ClientDetector.detect(request: request)
                // Agent-tool clients (OpenCode, Claude Code, …) resend their full
                // conversation history on every request and fire concurrent helper
                // requests (e.g. title generation) under the same session id. A
                // server-side ChatSession shared across those concurrent streams
                // cross-contaminates them — the agent reply comes back as the
                // helper's answer. Such clients get no server session; the normal
                // path already reuses the prompt prefix (see sessionClientHoldsHistory).
                let sessionId: String?
                if case .agentTool = clientType {
                    sessionId = nil
                } else {
                    sessionId = Self.extractSessionId(request: request, body: openAIReq.sessionId)
                }
                let responseFormat: ResponseFormat?
                var jsonSchemaDef: [String: Any]? = nil
                var regexPattern: String? = nil
                var gbnfGrammar: String? = nil
                if openAIReq.responseFormat?.type == "json_schema",
                   let schemaField = openAIReq.responseFormat?.jsonSchema,
                   let schemaDict = schemaField.schema {
                    responseFormat = .jsonObject
                    jsonSchemaDef = schemaDict.toDict()
                } else if openAIReq.responseFormat?.type == "json_object" {
                    responseFormat = .jsonObject
                } else if openAIReq.responseFormat?.type == "regex",
                          let pattern = openAIReq.responseFormat?.regex {
                    responseFormat = nil
                    regexPattern = pattern
                } else if openAIReq.responseFormat?.type == "gbnf",
                          let grammar = openAIReq.responseFormat?.gbnf {
                    responseFormat = nil
                    gbnfGrammar = grammar
                } else {
                    responseFormat = nil
                }

                var response: Response
                if openAIReq.stream ?? false {
                    response = try await Self.handleStreamChat(
                        openAIReq: openAIReq, messages: messages, inference: inference,
                        sessionId: sessionId, responseFormat: responseFormat, jsonSchemaDef: jsonSchemaDef,
                        regexPattern: regexPattern, gbnfGrammar: gbnfGrammar,
                        cfg: cfg, clientType: clientType,
                        coordinator: coordinator,
                        responseModelOverride: modelfileName,
                        httpRequest: request,
                        toolsJSON: FlintOrderedJSON.toolsJSON(in: Data(buffer: body))
                    )
                } else {
                    response = try await Self.handleChat(
                        openAIReq: openAIReq, messages: messages, inference: inference,
                        sessionId: sessionId, responseFormat: responseFormat, jsonSchemaDef: jsonSchemaDef,
                        regexPattern: regexPattern, gbnfGrammar: gbnfGrammar,
                        cfg: cfg, clientType: clientType,
                        responseModelOverride: modelfileName,
                        httpRequest: request,
                        toolsJSON: FlintOrderedJSON.toolsJSON(in: Data(buffer: body))
                    )
                    Self.applyKeepAlive(openAIReq.keepAlive, modelId: openAIReq.model, pool: inference.engine.pool)
                }
                if case .justLoaded(let ms) = loadOutcome {
                    response.headers[.init("X-Model-Cold-Load")!] = "true"
                    response.headers[.init("X-Model-Load-Time-Ms")!] = "\(ms)"
                }
                return response
            }
            Post("/v1/messages") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let httpRequest = request  // capture before shadowing
                let anthropicReq = try JSONDecoder().decode(AnthropicRequest.self, from: body)

                NovaMLXLog.info("[API] POST /v1/messages — model=\(anthropicReq.model), stream=\(anthropicReq.stream ?? false), maxTokens=\(anthropicReq.maxTokens), msgs=\(anthropicReq.messages.count)")

                var messages: [ChatMessage]
                do {
                    messages = try mapAnthropicMessages(anthropicReq.messages, system: anthropicReq.system)
                } catch let err as AnthropicMappingError {
                    throw NovaMLXError.apiError(String(describing: err))
                }

                // LB routing for Anthropic requests: model name is "lb:<slug>"
                if Self.isLBModel(anthropicReq.model), let slug = Self.lbSlug(from: anthropicReq.model) {
                    let proxy = Self.makeLBProxy(inference: inference)
                    let lbRequest = request
                    let outcome = await proxy.handle(
                        slug: slug, rawBody: Data(buffer: body), path: "messages"
                    ) { member, memberBody, memberPath in
                        switch member.kind {
                        case .local:
                            let rewritten = Self.rewriteModel(in: memberBody, to: member.ref)
                            return try await Self.dispatchLocalMessages(
                                rawBody: rewritten, path: memberPath,
                                inference: inference, cfg: cfg,
                                clientType: ClientDetector.detect(request: lbRequest),
                                coordinator: coordinator
                            )
                        case .remote:
                            let rawDict = try JSONSerialization.jsonObject(with: memberBody) as? [String: Any]
                            let tag = rawDict?["tag"] as? String
                            let (aVer, aBeta) = Self.extractAnthropicForwardHeaders(lbRequest)
                            return try await Self.handleTokenhubPassthrough(
                                modelName: "tknet:" + member.ref,
                                rawBody: memberBody, path: memberPath,
                                inference: inference, tag: tag,
                                anthropicVersion: aVer, anthropicBeta: aBeta
                            )
                        }
                    }
                    if case .success(let resp) = outcome { return resp }
                    if let errResp = try Self.lbOutcomeToResponse(outcome, slug: slug) {
                        return errResp
                    }
                }

                // Tokenhub routing for Anthropic requests
                if TokenhubManager.shared.isTokenhubModel(anthropicReq.model) {
                    let rawDict = try JSONSerialization.jsonObject(with: Data(buffer: body)) as? [String: Any]
                    let tag = rawDict?["tag"] as? String
                    let (aVer, aBeta) = Self.extractAnthropicForwardHeaders(request)
                    return try await Self.handleTokenhubPassthrough(
                        modelName: anthropicReq.model, rawBody: Data(buffer: body),
                        path: "messages", inference: inference,
                        tag: tag,
                        anthropicVersion: aVer, anthropicBeta: aBeta
                    )
                }

                let anthropicLoadOutcome = try await Self.ensureModelReady(
                    modelId: anthropicReq.model, isStreaming: anthropicReq.stream ?? false,
                    cfg: cfg, inference: inference, embeddings: embeddings,
                    coordinator: coordinator, request: request,
                    modelManager: self.modelManager
                )

                let anthropicClientType = ClientDetector.detect(request: request)
                if anthropicReq.stream ?? false {
                    var streamResp = try await Self.handleStreamAnthropic(
                        anthropicReq: anthropicReq, messages: messages, inference: inference,
                        cfg: cfg, clientType: anthropicClientType,
                        coordinator: coordinator,
                        httpRequest: httpRequest,
                        toolsJSON: FlintOrderedJSON.toolsJSON(in: Data(buffer: body))
                    )
                    if case .justLoaded(let ms) = anthropicLoadOutcome {
                        streamResp.headers[.init("X-Model-Cold-Load")!] = "true"
                        streamResp.headers[.init("X-Model-Load-Time-Ms")!] = "\(ms)"
                    }
                    return streamResp
                }

                let ocrSampling = OCROptimizer.samplingOverrides(
                    modelName: anthropicReq.model,
                    userTemperature: anthropicReq.temperature,
                    userMaxTokens: anthropicReq.maxTokens,
                    userRepetitionPenalty: nil
                )
                let ocrStop = OCROptimizer.applyStopSequences(anthropicReq.stopSequences, modelName: anthropicReq.model)

                let request = InferenceRequest(
                    model: anthropicReq.model, messages: messages,
                    tools: anthropicReq.tools?.map { tool in
                        var dict: [String: Any] = ["name": tool.name]
                        if let desc = tool.description { dict["description"] = desc }
                        dict["type"] = "function"
                        dict["function"] = [
                            "name": tool.name,
                            "description": tool.description ?? "",
                            "parameters": unwrapAnyCodable(tool.inputSchema)
                        ] as [String: Any]
                        return dict
                    },
                    temperature: ocrSampling.temperature,
                    maxTokens: ocrSampling.maxTokens,
                    topP: anthropicReq.topP, topK: anthropicReq.topK,
                    stream: false, stop: ocrStop,
                    thinkingBudget: anthropicReq.resolvedThinkingBudget,
                    enableThinking: anthropicReq.resolvedEnableThinking,
                    preserveThinking: anthropicReq.resolvedPreserveThinking,
                    httpRequestId: HTTPHelpers.requestID(from: request),
                    enforceToolSchemas: FlintAlignment.resolvedEnforceToolSchemas(
                        requestFlag: anthropicReq.enforceToolSchemas,
                        serverConfig: cfg.enforceToolSchemas),
                    toolChoice: flintToolChoice(anthropicReq.toolChoice),
                    flintGrammar: nil,
                    toolsJSON: FlintOrderedJSON.toolsJSON(in: Data(buffer: body))
                )

                CurrentInferenceModel.shared.modelID = request.model
                defer { CurrentInferenceModel.shared.modelID = nil }
                let result = try await inference.generate(request)
                let ctxWin = inference.getContextWindow(for: anthropicReq.model) ?? 0
                let scaledInput = anthropicClientType.shouldScaleContext
                    ? cfg.scaleTokenCount(result.promptTokens, modelContextWindow: ctxWin)
                    : result.promptTokens
                let scaledOutput = anthropicClientType.shouldScaleContext
                    ? cfg.scaleTokenCount(result.completionTokens, modelContextWindow: ctxWin)
                    : result.completionTokens

                var content: [AnthropicContentBlock] = []
                // Scrub control tokens and parse thinking
                let shouldParseThinking = anthropicReq.resolvedEnableThinking != false
                var scrubbedText = result.text
                if scrubbedText.contains("<|") || (!shouldParseThinking && scrubbedText.contains("<think")) {
                    if let regex = try? NSRegularExpression(pattern: shouldParseThinking ? "<\\|[a-zA-Z_/][a-zA-Z0-9_/]*(?:\\|>|>)" : "<(?:\\|[a-zA-Z_/][a-zA-Z0-9_/]*(?:\\|>|>)|/?think[^>]*)>") {
                        let nsRange = NSRange(scrubbedText.startIndex..., in: scrubbedText)
                        let matches = regex.matches(in: scrubbedText, range: nsRange)
                        for match in matches.reversed() {
                            if let range = Range(match.range, in: scrubbedText) {
                                if shouldParseThinking {
                                    let matched = String(scrubbedText[range])
                                    if matched.contains("think") || matched.contains("thinking") { continue }
                                }
                                scrubbedText.removeSubrange(range)
                            }
                        }
                    }
                }
                if shouldParseThinking {
                    let isAnthropicImplicit = ModelContainer.isImplicitThinkingModel(for: anthropicReq.model)
                    let thinkingParser = ThinkingParser(expectImplicitThinking: isAnthropicImplicit)
                    _ = thinkingParser.feed(scrubbedText)
                    let finalResult = thinkingParser.finalize()
                    // Truncate hallucinated role markers
                    var cleanThinking = finalResult.thinking
                    var cleanResponse = finalResult.response
                    let hallucPatterns = ["\nuser\n", "\nmodel\n", "\nassistant\n", "user\n", "model\n"]
                    for p in hallucPatterns {
                        if let range = cleanThinking.range(of: p) { cleanThinking = String(cleanThinking[..<range.lowerBound]) }
                        if let range = cleanResponse.range(of: p) { cleanResponse = String(cleanResponse[..<range.lowerBound]) }
                    }
                    if !cleanThinking.isEmpty {
                        content.append(AnthropicContentBlock(type: "thinking", thinking: cleanThinking))
                    }
                    if !cleanResponse.isEmpty {
                        content.append(AnthropicContentBlock(text: cleanResponse))
                    }
                } else {
                    // enable_thinking=false — all output is content, no thinking
                    if !scrubbedText.isEmpty {
                        content.append(AnthropicContentBlock(text: scrubbedText))
                    }
                }
                if let toolCalls = result.toolCalls {
                    for tc in toolCalls {
                        let inputCodable: AnyCodable
                        if let data = tc.arguments.data(using: .utf8),
                           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                            inputCodable = .dictionary(obj.mapValues { anyToAnyCodable($0) })
                        } else {
                            inputCodable = .dictionary([:])
                        }
                        content.append(AnthropicContentBlock(
                            type: "tool_use",
                            id: tc.id,
                            name: tc.functionName,
                            input: inputCodable
                        ))
                    }
                }
                if content.isEmpty { content.append(AnthropicContentBlock(text: "")) }

                let response = AnthropicResponse(
                    id: result.id.uuidString, model: result.model,
                    content: content,
                    stopReason: (result.toolCalls != nil && !result.toolCalls!.isEmpty) ? "tool_use" : result.finishReason.rawValue,
                    usage: AnthropicUsage(inputTokens: scaledInput, outputTokens: scaledOutput)
                )
                var httpResponse = try Self.jsonResponse(response)
                if case .justLoaded(let ms) = anthropicLoadOutcome {
                    httpResponse.headers[.init("X-Model-Cold-Load")!] = "true"
                    httpResponse.headers[.init("X-Model-Load-Time-Ms")!] = "\(ms)"
                }
                Self.applyKeepAlive(anthropicReq.keepAlive, modelId: anthropicReq.model, pool: inference.engine.pool)
                Self.recordTokenUsage(
                    request: httpRequest,
                    promptTokens: scaledInput,
                    completionTokens: scaledOutput,
                    model: anthropicReq.model,
                    endpoint: "/v1/messages"
                )
                return httpResponse
            }
            Post("/v1/messages/count_tokens") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let req = try JSONDecoder().decode(AnthropicTokenCountRequest.self, from: body)

                if !inference.isModelLoaded(req.model) {
                    throw NovaMLXError.modelNotFound(req.model)
                }

                let messages: [ChatMessage]
                do {
                    messages = try mapAnthropicMessages(req.messages, system: req.system)
                } catch let err as AnthropicMappingError {
                    throw NovaMLXError.apiError(String(describing: err))
                }

                guard let tokenCount = inference.countTokens(model: req.model, messages: messages) else {
                    throw NovaMLXError.inferenceFailed("Failed to count tokens: model tokenizer not available")
                }

                let ctClientType = ClientDetector.detect(request: request)
                let ctCtxWin = inference.getContextWindow(for: req.model) ?? 0
                let scaledCount = ctClientType.shouldScaleContext
                    ? cfg.scaleTokenCount(tokenCount, modelContextWindow: ctCtxWin) : tokenCount

                let response = AnthropicTokenCountResponse(inputTokens: scaledCount)
                return try Self.jsonResponse(response)
            }
            Post("/v1/completions") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let compReq = try JSONDecoder().decode(OpenAICompletionRequest.self, from: body)

                let compLoadOutcome = try await Self.ensureModelReady(
                    modelId: compReq.model, isStreaming: compReq.stream ?? false,
                    cfg: cfg, inference: inference, embeddings: embeddings,
                    coordinator: coordinator, request: request,
                    modelManager: self.modelManager
                )

                let compClientType = ClientDetector.detect(request: request)
                var compResponse: Response
                if compReq.stream ?? false {
                    compResponse = try await Self.handleStreamCompletion(
                        compReq: compReq, inference: inference,
                        cfg: cfg, clientType: compClientType,
                        coordinator: coordinator
                    )
                } else {
                    compResponse = try await Self.handleCompletion(
                        compReq: compReq, inference: inference,
                        cfg: cfg, clientType: compClientType
                    )
                    Self.applyKeepAlive(compReq.keepAlive, modelId: compReq.model, pool: inference.engine.pool)
                }
                if case .justLoaded(let ms) = compLoadOutcome {
                    compResponse.headers[.init("X-Model-Cold-Load")!] = "true"
                    compResponse.headers[.init("X-Model-Load-Time-Ms")!] = "\(ms)"
                }
                return compResponse
            }
            Post("/v1/embeddings") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let embReq = try JSONDecoder().decode(OpenAIEmbeddingRequest.self, from: body)

                let embLoadOutcome = try await Self.ensureModelReady(
                    modelId: embReq.model, isStreaming: false,
                    cfg: cfg, inference: inference, embeddings: embeddings,
                    coordinator: coordinator, request: request,
                    allowEmbedding: true
                )

                let texts = embReq.input.texts
                let result = try await embeddings.embed(model: embReq.model, inputs: texts)

                let clientType = ClientDetector.detect(request: request)
                let ctxWin = inference.getContextWindow(for: embReq.model) ?? 0
                let scaledPrompt = clientType.shouldScaleContext
                    ? cfg.scaleTokenCount(result.promptTokens, modelContextWindow: ctxWin) : result.promptTokens
                let scaledTotal = clientType.shouldScaleContext
                    ? cfg.scaleTokenCount(result.totalTokens, modelContextWindow: ctxWin) : result.totalTokens

                let data = result.embeddings.enumerated().map { idx, vec in
                    OpenAIEmbeddingData(index: idx, embedding: vec)
                }
                let response = OpenAIEmbeddingResponse(
                    model: result.model,
                    data: data,
                    usage: OpenAIEmbeddingUsage(
                        promptTokens: scaledPrompt,
                        totalTokens: scaledTotal
                    )
                )
                Self.recordTokenUsage(
                    request: request,
                    promptTokens: scaledPrompt,
                    completionTokens: max(0, scaledTotal - scaledPrompt),
                    model: embReq.model,
                    endpoint: "/v1/embeddings"
                )
                var embHttpResponse = try Self.jsonResponse(response)
                if case .justLoaded(let ms) = embLoadOutcome {
                    embHttpResponse.headers[.init("X-Model-Cold-Load")!] = "true"
                    embHttpResponse.headers[.init("X-Model-Load-Time-Ms")!] = "\(ms)"
                }
                Self.applyKeepAlive(embReq.keepAlive, modelId: embReq.model, pool: inference.engine.pool)
                return embHttpResponse
            }
            Post("/v1/decisions") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let raw = try JSONSerialization.jsonObject(with: Data(buffer: body)) as? [String: Any]
                guard let raw, let model = raw["model"] as? String, !model.isEmpty else {
                    throw NovaMLXError.apiError("decisions request needs model")
                }
                let state = try Self.decisionState(raw["state"])
                guard let questionsRaw = raw["questions"] as? [String: Any], !questionsRaw.isEmpty else {
                    throw NovaMLXError.apiError("decisions request needs questions")
                }
                let questions = try DecisionService.questions(from: questionsRaw)
                let outcome = try await Self.ensureModelReady(
                    modelId: model, isStreaming: false,
                    cfg: cfg, inference: inference, embeddings: embeddings,
                    coordinator: coordinator, request: request
                )
                let result = try inference.decisionService.predict(
                    modelId: model, state: state, questions: questions
                )
                var answers: [String: DecisionHTTPResponse.Answer] = [:]
                for (id, answer) in result.answers {
                    answers[id] = DecisionHTTPResponse.Answer(
                        type: answer.type,
                        confidence: answer.confidence,
                        choice: answer.choice,
                        score: answer.score,
                        noul: answer.noul,
                        probabilities: answer.probabilities,
                        legend: answer.legend,
                        action: DecisionHTTPResponse.Action(actProbability: answer.actProbability)
                    )
                }
                let response = DecisionHTTPResponse(
                    model: result.modelId,
                    answers: answers,
                    usage: DecisionHTTPResponse.Usage(
                        inputTokens: result.inputTokens, outputTokens: 0
                    )
                )
                Self.recordTokenUsage(
                    request: request,
                    promptTokens: result.inputTokens,
                    completionTokens: 0,
                    model: model,
                    endpoint: "/v1/decisions"
                )
                var http = try Self.jsonResponse(response)
                if case .justLoaded(let ms) = outcome {
                    http.headers[.init("X-Model-Cold-Load")!] = "true"
                    http.headers[.init("X-Model-Load-Time-Ms")!] = "\(ms)"
                }
                return http
            }
            Post("/v1/audio/transcriptions") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let contentType = request.headers[fields: HTTPField.Name("content-type")!].first?.value ?? ""

                let model: String
                let audioData: Data
                let language: String?
                let responseFormat: String
                let stream: Bool

                if contentType.lowercased().contains("multipart/form-data") {
                    let parts = try MultipartParser.parse(body: Data(body.readableBytesView), contentType: contentType)
                    guard let filePart = parts["file"] else {
                        throw NovaMLXError.apiError("Missing 'file' part in multipart upload")
                    }
                    audioData = filePart.body
                    model = parts["model"].flatMap { String(data: $0.body, encoding: .utf8) } ?? ""
                    language = parts["language"].flatMap { String(data: $0.body, encoding: .utf8) }
                    responseFormat = parts["response_format"].flatMap { String(data: $0.body, encoding: .utf8) } ?? "json"
                    stream = parts["stream"].flatMap { String(data: $0.body, encoding: .utf8) } == "true"
                } else {
                    let req = try JSONDecoder().decode(TranscriptionRequest.self, from: body)
                    guard let data = Data(base64Encoded: req.file) else {
                        throw NovaMLXError.apiError("Invalid base64 audio data in 'file' field")
                    }
                    audioData = data
                    model = req.model
                    language = req.language
                    responseFormat = req.resolvedResponseFormat
                    stream = req.stream ?? false
                }

                guard !audioData.isEmpty else {
                    throw NovaMLXError.apiError("Audio data is empty")
                }
                if audioData.count > 64 * 1024 * 1024 {
                    throw NovaMLXError.apiError("Audio is larger than 64 MB")
                }

                if stream {
                    let tokenStream = inference.transcriptionService.transcribeStream(
                        modelId: model,
                        audioData: audioData,
                        language: language
                    )
                    // Capture id + model synchronously so the body callback (which
                    // fires on completion, possibly after this closure returns) can
                    // finalize the exact log entry.
                    let rid = HTTPHelpers.requestID(from: request)
                    let modelCapture = model
                    let store = RequestLogStore.shared
                    return Response(
                        status: .ok,
                        headers: [.contentType: "text/event-stream", .cacheControl: "no-cache", .connection: "keep-alive"],
                        body: AudioSSEStream.body(from: tokenStream) { error in
                            store.finish(
                                model: modelCapture, kind: .asr,
                                status: error != nil ? .error : .success,
                                tps: 0, promptTokens: 0,
                                completionTokens: 0, durationMs: 0,
                                error: error?.localizedDescription, requestId: rid)
                        }
                    )
                }

                let result = try await inference.transcriptionService.transcribe(
                    modelId: model,
                    audioData: audioData,
                    language: language,
                    responseFormat: responseFormat
                )
                if let rid = HTTPHelpers.requestID(from: request) {
                    let ridDur = result.duration.map { $0 * 1000 } ?? 0
                    RequestLogStore.shared.finish(
                        model: model, kind: .asr, status: .success,
                        tps: 0, promptTokens: 0,
                        completionTokens: result.text.split(separator: " ").count,
                        durationMs: ridDur, requestId: rid)
                }

                switch responseFormat {
                case "text":
                    let textData = result.text.data(using: .utf8) ?? Data()
                    return Response(status: .ok, headers: [.contentType: "text/plain"],
                                    body: .init(byteBuffer: ByteBuffer(data: textData)))
                default:
                    let response = TranscriptionResponse(
                        text: result.text,
                        language: result.language,
                        duration: result.duration
                    )
                    return try Self.jsonResponse(response)
                }
            }

            // MARK: - Text-to-Speech
            Post("/v1/audio/speech") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let contentType = request.headers[fields: HTTPField.Name("content-type")!].first?.value ?? ""

                let input: String
                let model: String
                let voice: String
                let responseFormat: String
                let speed: Float
                var voiceProfile: VoiceProfile? = nil

                if contentType.lowercased().contains("multipart/form-data") {
                    let parts = try MultipartParser.parse(body: Data(body.readableBytesView), contentType: contentType)
                    guard let inputPart = parts["input"] else {
                        throw NovaMLXError.apiError("Missing 'input' part in multipart upload")
                    }
                    input = String(data: inputPart.body, encoding: .utf8) ?? ""
                    model = parts["model"].flatMap { String(data: $0.body, encoding: .utf8) } ?? "tts"
                    voice = parts["voice"].flatMap { String(data: $0.body, encoding: .utf8) } ?? "Tingting"
                    responseFormat = parts["response_format"].flatMap { String(data: $0.body, encoding: .utf8) } ?? "wav"
                    speed = parts["speed"].flatMap { Float(String(data: $0.body, encoding: .utf8) ?? "") } ?? 1.0
                } else {
                    let req = try JSONDecoder().decode(TTSRequest.self, from: body)
                    input = req.input
                    model = req.model
                    voice = req.voice ?? "Tingting"
                    responseFormat = req.resolvedResponseFormat
                    speed = req.speed ?? 1.0
                }

                guard !input.isEmpty else {
                    throw NovaMLXError.apiError("'input' is required and must be non-empty")
                }
                if input.count > 20_000 {
                    throw NovaMLXError.apiError("'input' is longer than 20000 characters")
                }

                // Resolve voice profile by name
                let profiles = VoiceProfileManager.shared.listProfiles()
                voiceProfile = profiles.first { $0.name.lowercased() == voice.lowercased() }

                guard speed.isFinite, speed > 0, speed <= 4 else {
                    throw NovaMLXError.apiError("'speed' must be a finite number from 0 to 4")
                }
                let rate = Int((175.0 * Double(speed)).rounded())

                let ttsStart = Date()
                let audioData = try await inference.ttsService.synthesize(
                    text: input,
                    voice: voice,
                    rate: rate,
                    engine: nil,
                    voiceProfile: voiceProfile
                )
                if let rid = HTTPHelpers.requestID(from: request) {
                    RequestLogStore.shared.finish(
                        model: model, kind: .tts, status: .success,
                        tps: 0, promptTokens: input.split(separator: " ").count,
                        completionTokens: 0,
                        durationMs: Date().timeIntervalSince(ttsStart) * 1000,
                        requestId: rid)
                }

                let mimeType = self.mimeType(forFormat: responseFormat)
                let headers: HTTPFields = [.contentType: mimeType]

                return Response(
                    status: .ok,
                    headers: headers,
                    body: .init(byteBuffer: ByteBuffer(data: audioData))
                )
            }

            Get("/v1/images/models") { _, _ in
                let rows: [[String: Any]] = models.downloadedModels()
                    .filter { $0.modelType == .image }
                    .map { record in
                        [
                            "id": record.id,
                            "loaded": inference.imageGenerationService.isLoaded(record.id),
                        ]
                    }
                let data = try JSONSerialization.data(withJSONObject: ["data": rows])
                return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
            }

            Get("/v1/images/progress") { _, _ in
                if let progress = inference.imageGenerationService.inFlight() {
                    let body: [String: Any] = [
                        "active": true,
                        "model": progress.modelId,
                        "step": progress.step,
                        "total": progress.total,
                    ]
                    let data = try JSONSerialization.data(withJSONObject: body)
                    return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                }
                let idle = try JSONSerialization.data(withJSONObject: ["active": false])
                return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: idle)))
            }

            Post("/v1/images/generations") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let req = try JSONDecoder().decode(ImageGenerationRequest.self, from: body)

                guard !req.prompt.isEmpty else {
                    throw NovaMLXError.apiError("'prompt' is required and must be non-empty")
                }

                let model = req.model
                if ImageModelSupport.isUnsupported(model) {
                    throw NovaMLXError.unsupportedModel(ImageModelSupport.refuseMessage(model))
                }
                let n = req.resolvedN
                let (width, height) = req.resolvedSize
                let format = req.resolvedResponseFormat

                // Auto-load check. X-No-Autoload fails before load or sampling.
                if !inference.imageGenerationService.isLoaded(model) {
                    if Self.wantsNoAutoload(request) {
                        throw NovaMLXError.modelNotResident
                    }
                    guard let record = models.downloadedModels().first(where: { $0.id == model }) else {
                        throw NovaMLXError.modelNotFound(model)
                    }
                    guard record.modelType == .image else {
                        throw NovaMLXError.unsupportedModel("Model '\(model)' is not an image generation model (type: \(record.modelType))")
                    }
                    let config = ModelConfig(identifier: ModelIdentifier(id: model, family: record.family), modelType: .image)
                    _ = try await inference.imageGenerationService.loadModel(
                        from: record.localURL, config: config)
                }

                if Self.wantsAsyncImage(request) {
                    let job = inference.imageTaskService.submit(
                        model: model,
                        prompt: req.prompt,
                        negativePrompt: req.negativePrompt ?? "",
                        n: n,
                        width: width,
                        height: height,
                        seed: req.seed.map { UInt64($0) },
                        steps: req.steps,
                        responseFormat: format
                    )
                    return try Self.jsonResponse(
                        MediaTaskResponse(image: job, progress: nil),
                        httpStatus: .accepted)
                }

                let tgenStart = Date()
                let result = try await inference.imageGenerationService.generate(
                    modelId: model,
                    prompt: req.prompt,
                    negativePrompt: req.negativePrompt ?? "",
                    n: n,
                    width: width,
                    height: height,
                    seed: req.seed.map { UInt64($0) },
                    steps: req.steps
                )
                if let rid = HTTPHelpers.requestID(from: request) {
                    RequestLogStore.shared.finish(
                        model: model, kind: .image, status: .success,
                        tps: 0, promptTokens: 0,
                        completionTokens: result.images.count,
                        durationMs: Date().timeIntervalSince(tgenStart) * 1000,
                        requestId: rid)
                }

                let imageData: [ImageData]
                switch format {
                case "url":
                    // Write to temp file and return URL
                    imageData = try result.images.enumerated().map { (i, b64) in
                        guard let data = Data(base64Encoded: b64) else {
                            throw NovaMLXError.apiError("Failed to decode generated image")
                        }
                        let tempDir = FileManager.default.temporaryDirectory
                        let url = tempDir.appendingPathComponent("novamlx_img_\(Int(Date().timeIntervalSince1970))_\(i).png")
                        try data.write(to: url)
                        return ImageData(b64Json: nil, url: url.absoluteString, revisedPrompt: req.prompt)
                    }
                default:
                    imageData = result.images.map { b64 in
                        ImageData(b64Json: b64, url: nil, revisedPrompt: req.prompt)
                    }
                }

                let response = ImageGenerationResponse(
                    created: Int(Date().timeIntervalSince1970),
                    data: imageData,
                    model: model,
                    usage: .billed(from: result, images: imageData.count)
                )
                return try Self.jsonResponse(response)
            }

            // MARK: - Image Matting

            Post("/v1/images/matting") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let req = try JSONDecoder().decode(ImageMattingRequest.self, from: body)

                guard !req.image.isEmpty else {
                    throw NovaMLXError.apiError("'image' is required and must be base64-encoded")
                }
                guard let imageData = Data(base64Encoded: req.image) else {
                    throw NovaMLXError.apiError("'image' is not valid base64")
                }

                let model = req.model
                let inputCGImage = try Self.decodedClientImage(imageData)
                if inputCGImage.width < 8 || inputCGImage.height < 8 {
                    throw NovaMLXError.apiError(
                        "Image is \(inputCGImage.width)x\(inputCGImage.height). Matting needs at least 8x8."
                    )
                }

                // Same gate as embeddings: a resident model still serves; an
                // unloaded model with auto-load off is 403 and is not loaded.
                let matteLoadOutcome = try await Self.ensureModelReady(
                    modelId: model, isStreaming: false,
                    cfg: cfg, inference: inference, embeddings: embeddings,
                    coordinator: coordinator, request: request
                )

                let tmatteStart = Date()
                let result = try await inference.imageGenerationService.matte(
                    modelId: model,
                    image: inputCGImage,
                    include: (mask: req.wantsMask, cutout: req.wantsCutout)
                )
                if let rid = HTTPHelpers.requestID(from: request) {
                    RequestLogStore.shared.finish(
                        model: model, kind: .image, status: .success,
                        tps: 0, promptTokens: 0, completionTokens: 1,
                        durationMs: Date().timeIntervalSince(tmatteStart) * 1000,
                        requestId: rid)
                }

                func encode(_ b64: String, _ kind: String, _ index: Int) throws -> ImageMattingResponse.Output {
                    guard !b64.isEmpty else {
                        return ImageMattingResponse.Output(kind: kind, b64Json: nil, url: nil)
                    }
                    if req.resolvedResponseFormat == "url" {
                        guard let data = Data(base64Encoded: b64) else {
                            throw NovaMLXError.apiError("Failed to encode matte output")
                        }
                        let url = FileManager.default.temporaryDirectory
                            .appendingPathComponent("novamlx_matte_\(Int(Date().timeIntervalSince1970))_\(index).png")
                        try data.write(to: url)
                        return ImageMattingResponse.Output(kind: kind, b64Json: nil, url: url.absoluteString)
                    }
                    return ImageMattingResponse.Output(kind: kind, b64Json: b64, url: nil)
                }

                var outputs: [ImageMattingResponse.Output] = []
                if req.wantsMask { outputs.append(try encode(result.mask, "mask", 0)) }
                if req.wantsCutout { outputs.append(try encode(result.cutout, "cutout", 1)) }

                let response = ImageMattingResponse(
                    created: Int(Date().timeIntervalSince1970),
                    data: outputs,
                    model: model
                )
                var http = try Self.jsonResponse(response)
                if case .justLoaded(let ms) = matteLoadOutcome {
                    http.headers[.init("X-Model-Cold-Load")!] = "true"
                    http.headers[.init("X-Model-Load-Time-Ms")!] = "\(ms)"
                }
                return http
            }

            // MARK: - Image Edit

            Post("/v1/images/edits") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let contentType = request.headers[fields: HTTPField.Name("content-type")!].first?.value ?? ""

                guard contentType.lowercased().contains("multipart/form-data") else {
                    throw NovaMLXError.apiError("Content-Type must be multipart/form-data for image edits")
                }

                let parts = try MultipartParser.parse(body: Data(body.readableBytesView), contentType: contentType)

                guard let imagePart = parts["image"] else {
                    throw NovaMLXError.apiError("Missing 'image' part in multipart upload")
                }
                guard let promptPart = parts["prompt"] else {
                    throw NovaMLXError.apiError("Missing 'prompt' part in multipart upload")
                }

                let imageData = imagePart.body
                let maskData = parts["mask"]?.body
                let prompt = String(data: promptPart.body, encoding: .utf8) ?? ""
                let model = parts["model"].flatMap { String(data: $0.body, encoding: .utf8) } ?? "sdxl-turbo"
                let n = Int(parts["n"].flatMap { String(data: $0.body, encoding: .utf8) } ?? "1") ?? 1
                let size = parts["size"].flatMap { String(data: $0.body, encoding: .utf8) }
                let responseFormat = parts["response_format"].flatMap { String(data: $0.body, encoding: .utf8) }
                let negativePrompt = parts["negative_prompt"].flatMap { String(data: $0.body, encoding: .utf8) } ?? ""
                let steps = parts["steps"].flatMap { Int(String(data: $0.body, encoding: .utf8) ?? "") }
                let seed = parts["seed"].flatMap { Int(String(data: $0.body, encoding: .utf8) ?? "") }
                let strength = parts["strength"].flatMap { Double(String(data: $0.body, encoding: .utf8) ?? "") }
                if let strength, !strength.isFinite || strength < 0 || strength > 1 {
                    throw NovaMLXError.apiError("'strength' must be a finite number from 0 to 1")
                }

                guard !prompt.isEmpty else {
                    throw NovaMLXError.apiError("'prompt' is required and must be non-empty")
                }

                // Reject a bad upload before loadModel. A 1×1 or non-image
                // must not pull a checkpoint into the host.
                let inputCGImage = try Self.clientImage(imageData)
                let maskCGImage: CGImage?
                if let maskData {
                    maskCGImage = try Self.clientImage(maskData)
                } else {
                    maskCGImage = nil
                }

                let (width, height) = ImageEditRequest(
                    image: imageData, mask: maskData, prompt: prompt, model: model,
                    n: n, size: size, responseFormat: responseFormat
                ).resolvedSize
                let format = responseFormat ?? "b64_json"
                let resolvedN = min(max(n, 1), 4)

                // Auto-load check. X-No-Autoload fails before load or sampling.
                if !inference.imageGenerationService.isLoaded(model) {
                    if Self.wantsNoAutoload(request) {
                        throw NovaMLXError.modelNotResident
                    }
                    guard let record = models.downloadedModels().first(where: { $0.id == model }) else {
                        throw NovaMLXError.modelNotFound(model)
                    }
                    guard record.modelType == .image else {
                        throw NovaMLXError.unsupportedModel("Model '\(model)' is not an image generation model")
                    }
                    let config = ModelConfig(identifier: ModelIdentifier(id: model, family: record.family), modelType: .image)
                    _ = try await inference.imageGenerationService.loadModel(from: record.localURL, config: config)
                }
                if let refusal = inference.imageGenerationService.editRefusal(modelId: model) {
                    throw NovaMLXError.apiError(refusal)
                }
                if Self.wantsAsyncImage(request) {
                    let job = inference.imageTaskService.submitEdit(
                        model: model,
                        prompt: prompt,
                        negativePrompt: negativePrompt,
                        n: resolvedN,
                        width: width,
                        height: height,
                        seed: seed.map { UInt64($0) },
                        steps: steps,
                        responseFormat: format,
                        imageData: imageData,
                        maskData: maskData,
                        strength: strength
                    )
                    return try Self.jsonResponse(
                        MediaTaskResponse(image: job, progress: nil),
                        httpStatus: .accepted)
                }

                let editStart = Date()
                let result = try await inference.imageGenerationService.edit(
                    modelId: model,
                    image: inputCGImage,
                    mask: maskCGImage,
                    prompt: prompt,
                    negativePrompt: negativePrompt,
                    n: resolvedN,
                    width: width,
                    height: height,
                    seed: seed.map { UInt64($0) },
                    steps: steps,
                    strength: strength
                )
                if let rid = HTTPHelpers.requestID(from: request) {
                    RequestLogStore.shared.finish(
                        model: model, kind: .image, status: .success,
                        tps: 0, promptTokens: 0, completionTokens: result.images.count,
                        durationMs: Date().timeIntervalSince(editStart) * 1000, requestId: rid)
                }

                let imageDataResp: [ImageData]
                switch format {
                case "url":
                    imageDataResp = try result.images.enumerated().map { (i, b64) in
                        guard let data = Data(base64Encoded: b64) else {
                            throw NovaMLXError.apiError("Failed to decode generated image")
                        }
                        let url = FileManager.default.temporaryDirectory
                            .appendingPathComponent("novamlx_edit_\(Int(Date().timeIntervalSince1970))_\(i).png")
                        try data.write(to: url)
                        return ImageData(b64Json: nil, url: url.absoluteString, revisedPrompt: prompt)
                    }
                default:
                    imageDataResp = result.images.map { b64 in
                        ImageData(b64Json: b64, url: nil, revisedPrompt: prompt)
                    }
                }

                let response = ImageGenerationResponse(
                    created: Int(Date().timeIntervalSince1970),
                    data: imageDataResp,
                    model: model,
                    usage: .billed(from: result, images: imageDataResp.count)
                )
                return try Self.jsonResponse(response)
            }

            // MARK: - Image Variation

            Post("/v1/images/variations") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let contentType = request.headers[fields: HTTPField.Name("content-type")!].first?.value ?? ""

                guard contentType.lowercased().contains("multipart/form-data") else {
                    throw NovaMLXError.apiError("Content-Type must be multipart/form-data for image variations")
                }

                let parts = try MultipartParser.parse(body: Data(body.readableBytesView), contentType: contentType)

                guard let imagePart = parts["image"] else {
                    throw NovaMLXError.apiError("Missing 'image' part in multipart upload")
                }

                let imageData = imagePart.body
                let model = parts["model"].flatMap { String(data: $0.body, encoding: .utf8) } ?? "sdxl-turbo"
                let n = Int(parts["n"].flatMap { String(data: $0.body, encoding: .utf8) } ?? "1") ?? 1
                let size = parts["size"].flatMap { String(data: $0.body, encoding: .utf8) }
                let responseFormat = parts["response_format"].flatMap { String(data: $0.body, encoding: .utf8) }
                let steps = parts["steps"].flatMap { Int(String(data: $0.body, encoding: .utf8) ?? "") }

                let (width, height) = ImageVariationRequest(
                    image: imageData, model: model, n: n, size: size, responseFormat: responseFormat
                ).resolvedSize
                let format = responseFormat ?? "b64_json"
                let resolvedN = min(max(n, 1), 4)

                let inputCGImage = try Self.clientImage(imageData)

                // Auto-load check. X-No-Autoload fails before load or sampling.
                if !inference.imageGenerationService.isLoaded(model) {
                    if Self.wantsNoAutoload(request) {
                        throw NovaMLXError.modelNotResident
                    }
                    guard let record = models.downloadedModels().first(where: { $0.id == model }) else {
                        throw NovaMLXError.modelNotFound(model)
                    }
                    guard record.modelType == .image else {
                        throw NovaMLXError.unsupportedModel("Model '\(model)' is not an image generation model")
                    }
                    let config = ModelConfig(identifier: ModelIdentifier(id: model, family: record.family), modelType: .image)
                    _ = try await inference.imageGenerationService.loadModel(from: record.localURL, config: config)
                }

                let varStart = Date()
                let result = try await inference.imageGenerationService.variation(
                    modelId: model,
                    image: inputCGImage,
                    n: resolvedN,
                    width: width,
                    height: height,
                    steps: steps
                )
                if let rid = HTTPHelpers.requestID(from: request) {
                    RequestLogStore.shared.finish(
                        model: model, kind: .image, status: .success,
                        tps: 0, promptTokens: 0, completionTokens: result.images.count,
                        durationMs: Date().timeIntervalSince(varStart) * 1000, requestId: rid)
                }

                let imageDataResp: [ImageData]
                switch format {
                case "url":
                    imageDataResp = try result.images.enumerated().map { (i, b64) in
                        guard let data = Data(base64Encoded: b64) else {
                            throw NovaMLXError.apiError("Failed to decode generated image")
                        }
                        let url = FileManager.default.temporaryDirectory
                            .appendingPathComponent("novamlx_var_\(Int(Date().timeIntervalSince1970))_\(i).png")
                        try data.write(to: url)
                        return ImageData(b64Json: nil, url: url.absoluteString, revisedPrompt: nil)
                    }
                default:
                    imageDataResp = result.images.map { b64 in
                        ImageData(b64Json: b64, url: nil, revisedPrompt: nil)
                    }
                }

                let response = ImageGenerationResponse(
                    created: Int(Date().timeIntervalSince1970),
                    data: imageDataResp,
                    model: model,
                    usage: .billed(from: result, images: imageDataResp.count)
                )
                return try Self.jsonResponse(response)
            }

            // MARK: - Talking-Head Video (audio-to-video)

            Get("/v1/video/progress") { _, _ in
                if let job = inference.talkingHeadService.inFlight() {
                    let body: [String: Any] = [
                        "active": true,
                        "model": job.modelId,
                        "segment": job.segment + 1,
                        "total_segments": job.totalSegments,
                        "elapsed_s": Date().timeIntervalSince(job.startedAt),
                    ]
                    let data = try JSONSerialization.data(withJSONObject: body)
                    return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                }
                let idle = try JSONSerialization.data(withJSONObject: ["active": false])
                return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: idle)))
            }

            Post("/v1/video/talking-head") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let contentType = request.headers[fields: HTTPField.Name("content-type")!].first?.value ?? ""

                // Inputs come either as a multipart upload (image + audio files)
                // or as JSON referencing local file paths.
                let imageURL: URL
                let audioURL: URL
                var prompt: String? = nil
                var width: Int? = nil
                var height: Int? = nil
                var frameRate: Int? = nil
                var seed: UInt64? = nil
                var distilled: Bool? = nil
                var responseFormat = "url"

                if contentType.lowercased().contains("multipart/form-data") {
                    let parts = try MultipartParser.parse(body: Data(body.readableBytesView), contentType: contentType)
                    let text = { (name: String) -> String? in
                        parts[name].flatMap { String(data: $0.body, encoding: .utf8) }
                    }
                    guard let imagePart = parts["image"], !imagePart.body.isEmpty else {
                        throw NovaMLXError.apiError("Missing 'image' file part in multipart upload")
                    }
                    guard let audioPart = parts["audio"], !audioPart.body.isEmpty else {
                        throw NovaMLXError.apiError("Missing 'audio' file part in multipart upload")
                    }
                    let stamp = Int(Date().timeIntervalSince1970)
                    let imgExt = imagePart.filename?.split(separator: ".").last.map(String.init) ?? "png"
                    let audExt = audioPart.filename?.split(separator: ".").last.map(String.init) ?? "wav"
                    let imgFile = FileManager.default.temporaryDirectory.appendingPathComponent("novamlx_th_img_\(stamp).\(imgExt)")
                    let audFile = FileManager.default.temporaryDirectory.appendingPathComponent("novamlx_th_aud_\(stamp).\(audExt)")
                    try imagePart.body.write(to: imgFile)
                    try audioPart.body.write(to: audFile)
                    imageURL = imgFile
                    audioURL = audFile

                    prompt = text("prompt")
                    width = text("width").flatMap(Int.init)
                    height = text("height").flatMap(Int.init)
                    frameRate = text("fps").flatMap(Int.init) ?? text("frame_rate").flatMap(Int.init)
                    seed = text("seed").flatMap(UInt64.init)
                    distilled = text("distilled").flatMap { $0 == "true" || $0 == "1" }
                    responseFormat = text("response_format") ?? "url"
                } else {
                    struct TalkingHeadRequest: Codable {
                        let prompt: String?
                        let imagePath: String?
                        let audioPath: String?
                        let width: Int?
                        let height: Int?
                        let fps: Int?
                        let frameRate: Int?
                        let seed: UInt64?
                        let distilled: Bool?
                        let responseFormat: String?

                        enum CodingKeys: String, CodingKey {
                            case prompt
                            case imagePath = "image_path"
                            case audioPath = "audio_path"
                            case width, height, fps
                            case frameRate = "frame_rate"
                            case seed, distilled
                            case responseFormat = "response_format"
                        }
                    }
                    let req = try JSONDecoder().decode(TalkingHeadRequest.self, from: body)
                    guard let img = req.imagePath, !img.isEmpty else {
                        throw NovaMLXError.apiError("'image_path' is required for JSON requests (or use multipart with an 'image' file part)")
                    }
                    guard let aud = req.audioPath, !aud.isEmpty else {
                        throw NovaMLXError.apiError("'audio_path' is required for JSON requests (or use multipart with an 'audio' file part)")
                    }
                    imageURL = URL(fileURLWithPath: NSString(string: img).expandingTildeInPath)
                    audioURL = URL(fileURLWithPath: NSString(string: aud).expandingTildeInPath)
                    prompt = req.prompt
                    width = req.width
                    height = req.height
                    frameRate = req.fps ?? req.frameRate
                    seed = req.seed
                    distilled = req.distilled
                    responseFormat = req.responseFormat ?? "url"
                }

                guard inference.talkingHeadService.isReady else {
                    throw NovaMLXError.configurationError(
                        "Talking-head pipeline is not configured: model pack '\(inference.talkingHeadService.config.modelDir)' missing"
                    )
                }

                let thStart = Date()
                let result = try await inference.talkingHeadService.generate(
                    image: imageURL,
                    audio: audioURL,
                    prompt: prompt,
                    width: width,
                    height: height,
                    frameRate: frameRate,
                    seed: seed,
                    distilled: distilled
                )
                if let rid = HTTPHelpers.requestID(from: request) {
                    RequestLogStore.shared.finish(
                        model: result.model, kind: .video, status: .success,
                        tps: 0, promptTokens: 0,
                        completionTokens: result.segments.count,
                        durationMs: Date().timeIntervalSince(thStart) * 1000,
                        requestId: rid)
                }

                // The mp4 lives in the temp dir; "url" returns its file URL,
                // "path" a plain path. Base64 video is not offered — a 10 s
                // clip is tens of MB.
                let response: [String: Any]
                switch responseFormat {
                case "path":
                    response = [
                        "path": result.outputURL.path,
                        "model": result.model,
                        "prompt": result.prompt,
                        "seed": result.seed,
                        "width": result.width,
                        "height": result.height,
                        "frame_rate": result.frameRate,
                        "audio_seconds": result.audioSeconds,
                        "elapsed_s": result.elapsed,
                        "segments": result.segments.map { [
                            "index": $0.index,
                            "audio_seconds": $0.audioSeconds,
                            "frames": $0.frames,
                            "elapsed_s": $0.elapsed,
                        ] },
                    ]
                default:
                    response = [
                        "url": result.outputURL.absoluteString,
                        "model": result.model,
                        "prompt": result.prompt,
                        "seed": result.seed,
                        "width": result.width,
                        "height": result.height,
                        "frame_rate": result.frameRate,
                        "audio_seconds": result.audioSeconds,
                        "elapsed_s": result.elapsed,
                        "segments": result.segments.map { [
                            "index": $0.index,
                            "audio_seconds": $0.audioSeconds,
                            "frames": $0.frames,
                            "elapsed_s": $0.elapsed,
                        ] },
                    ]
                }
                let data = try JSONSerialization.data(withJSONObject: response)
                return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
            }

            // Image and video share this query. Registered from its own
            // function: the router closure is already at the stack limit.
            Self.mediaTaskRoutes(inference: inference)

            // MARK: - Vendor OCR (Baidu / Aliyun / Tencent general OCR)
            //
            // Thin compatibility routes. Chat completions is not involved.

            VendorOCRMiddleware(
                inference: inference,
                cfg: cfg,
                embeddings: embeddings,
                coordinator: coordinator
            )

            // MARK: - Task-style 3D Generation (Hunyuan3D-2.1)

            Self.threeDRoutes(inference: inference, modelManager: modelManager)

            // MARK: - Async Video Generation (OpenRouter-compatible, h3.c backend)

            // Registered BEFORE "/v1/videos/{id}" so "models" isn't captured as an id.
            Get("/v1/videos/models") { _, _ in
                try Self.jsonResponse(VideoModelsResponse.h3)
            }

            Post("/v1/videos") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let req = try JSONDecoder().decode(VideoGenerationRequest.self, from: body)
                let job = try inference.h3VideoService.submit(req.toJobRequest())
                if let rid = HTTPHelpers.requestID(from: request) {
                    RequestLogStore.shared.finish(
                        model: job.model, kind: .video, status: .success,
                        tps: 0, promptTokens: 0, completionTokens: 0,
                        durationMs: 0, requestId: rid)
                }
                return try Self.jsonResponse(VideoJobResponse(job: job), httpStatus: .accepted)
            }

            Get("/v1/videos/{id}") { request, context in
                let jobId = try context.parameters.require("id")
                guard let job = inference.h3VideoService.job(id: jobId) else {
                    throw NovaMLXError.modelNotFound("video job '\(jobId)'")
                }
                return try Self.jsonResponse(
                    VideoJobResponse(job: job, progress: inference.h3VideoService.progress(id: jobId)))
            }

            Get("/v1/videos/{id}/content") { request, context in
                let jobId = try context.parameters.require("id")
                let index: Int = request.uri.query
                    .flatMap { query in
                        query.split(separator: "&")
                            .compactMap { param -> Int? in
                                let parts = param.split(separator: "=", maxSplits: 1)
                                guard parts.count == 2, parts[0] == "index" else { return nil }
                                return Int(parts[1])
                            }
                            .first
                    } ?? 0
                guard let fileURL = inference.h3VideoService.contentURL(id: jobId, index: index) else {
                    throw NovaMLXError.modelNotFound("video content for job '\(jobId)'")
                }
                let attrs = try FileManager.default.attributesOfItem(atPath: fileURL.path)
                let fileSize = (attrs[.size] as? NSNumber)?.intValue
                // Stream the mp4 in chunks — a 10 s clip is tens of MB, too
                // big to buffer whole into one ByteBuffer.
                let body = ResponseBody(contentLength: fileSize) { writer in
                    let handle = try FileHandle(forReadingFrom: fileURL)
                    while true {
                        let chunk = try handle.read(upToCount: 256 * 1024) ?? Data()
                        if chunk.isEmpty { break }
                        do { try await writer.write(ByteBuffer(data: chunk)) }
                        catch { break } // client went away
                    }
                    try? handle.close()
                    try await writer.finish(nil)
                }
                return Response(
                    status: .ok,
                    headers: [
                        .contentType: "video/mp4",
                        .contentDisposition: "attachment; filename=\"\(jobId).mp4\"",
                    ],
                    body: body
                )
            }

            Post("/v1/videos/{id}/cancel") { request, context in
                let jobId = try context.parameters.require("id")
                let job = try inference.h3VideoService.cancel(id: jobId)
                return try Self.jsonResponse(VideoJobResponse(job: job))
            }

            Post("/v1/responses") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let rawBody = Data(buffer: body)
                // DEBUG: dump raw body BEFORE decode to catch decode failures
                let debugPreURL = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("tokenhub_pre_decode.json")
                try? rawBody.write(to: debugPreURL)
                NovaMLXLog.info("[Tokenhub/Responses] PRE-DECODE dump to \(debugPreURL.path)")

                let req: OpenAIResponseRequest
                do {
                    req = try JSONDecoder().decode(OpenAIResponseRequest.self, from: body)
                } catch {
                    NovaMLXLog.error("[Tokenhub/Responses] DECODE FAILED: \(error)")
                    throw error
                }

                // LB routing: model name is "lb:<slug>"
                if Self.isLBModel(req.model), let slug = Self.lbSlug(from: req.model) {
                    let proxy = Self.makeLBProxy(inference: inference)
                    let lbRequest = request
                    let outcome = await proxy.handle(
                        slug: slug, rawBody: rawBody, path: "responses"
                    ) { member, memberBody, memberPath in
                        switch member.kind {
                        case .local:
                            let rewritten = Self.rewriteModel(in: memberBody, to: member.ref)
                            return try await Self.dispatchLocalResponses(
                                rawBody: rewritten, path: memberPath,
                                inference: inference, cfg: cfg,
                                clientType: ClientDetector.detect(request: lbRequest),
                                coordinator: coordinator
                            )
                        case .remote:
                            // Rewrite model to "tknet:<ref>" so the Responses
                            // passthrough's provider resolver can find it.
                            // (Matches the chat/messages LB dispatcher pattern
                            // above. Without this prefix, the resolver errors
                            // with "Unknown tokenhub provider: <ref>".)
                            let rewrittenMemberBody = Self.rewriteModel(in: memberBody, to: "tknet:" + member.ref)
                            let memberReq = try JSONDecoder().decode(OpenAIResponseRequest.self, from: rewrittenMemberBody)
                            return try await Self.handleTokenhubResponsesPassthrough(
                                req: memberReq, rawBody: rewrittenMemberBody, inference: inference
                            )
                        }
                    }
                    if case .success(let resp) = outcome { return resp }
                    if let errResp = try Self.lbOutcomeToResponse(outcome, slug: slug) {
                        return errResp
                    }
                }

                // Tokenhub passthrough: convert Responses API → Chat Completions, forward, convert back
                if TokenhubManager.shared.isTokenhubModel(req.model) {
                    return try await Self.handleTokenhubResponsesPassthrough(
                        req: req, rawBody: rawBody, inference: inference
                    )
                }

                let isStreaming = req.stream ?? false
                let respLoadOutcome = try await Self.ensureModelReady(
                    modelId: req.model, isStreaming: isStreaming,
                    cfg: cfg, inference: inference, embeddings: embeddings,
                    coordinator: coordinator, request: request,
                    modelManager: self.modelManager
                )

                let respClientType = ClientDetector.detect(request: request)
                if isStreaming {
                    var respResponse = try await Self.handleStreamResponses(
                        req: req, inference: inference, cfg: cfg,
                        clientType: respClientType, coordinator: coordinator
                    )
                    if case .justLoaded(let ms) = respLoadOutcome {
                        respResponse.headers[.init("X-Model-Cold-Load")!] = "true"
                        respResponse.headers[.init("X-Model-Load-Time-Ms")!] = "\(ms)"
                    }
                    return respResponse
                } else {
                    var respResponse = try await Self.handleResponsesRequest(
                        req: req, inference: inference, cfg: cfg,
                        clientType: respClientType, coordinator: coordinator
                    )
                    Self.applyKeepAlive(req.keepAlive, modelId: req.model, pool: inference.engine.pool)
                    if case .justLoaded(let ms) = respLoadOutcome {
                        respResponse.headers[.init("X-Model-Cold-Load")!] = "true"
                        respResponse.headers[.init("X-Model-Load-Time-Ms")!] = "\(ms)"
                    }
                    return respResponse
                }
            }
            Get("/v1/responses/{id}") { request, context in
                let responseId = try context.parameters.require("id")
                let store = ResponseStore.shared
                guard let response = store.get(responseId) else {
                    throw NovaMLXError.modelNotFound("Response \(responseId) not found")
                }
                return try Self.jsonResponse(response)
            }
            Delete("/v1/responses/{id}") { request, context in
                let responseId = try context.parameters.require("id")
                let store = ResponseStore.shared
                guard store.get(responseId) != nil else {
                    throw NovaMLXError.modelNotFound("Response \(responseId) not found")
                }
                store.delete(responseId)
                return Response(status: .ok, body: .init(byteBuffer: ByteBuffer(string: "{\"status\":\"deleted\"}")))
            }
            Post("/v1/responses/{id}/cancel") { request, context in
                let responseId = try context.parameters.require("id")
                guard ResponseStore.shared.get(responseId) != nil else {
                    throw NovaMLXError.modelNotFound("Response \(responseId) not found")
                }
                // Local inference doesn't have a cancel API yet; return success for spec compat
                let data = try JSONSerialization.data(withJSONObject: ["id": responseId, "status": "cancelled"])
                return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
            }
            Get("/v1/responses/{id}/input_items") { request, context in
                let responseId = try context.parameters.require("id")
                guard let response = ResponseStore.shared.get(responseId) else {
                    throw NovaMLXError.modelNotFound("Response \(responseId) not found")
                }
                // Extract user input items from stored response
                var items: [[String: Any]] = []
                for item in response.output {
                    if case .message(let msg) = item, msg.role == "user" {
                        for content in msg.content {
                            items.append(["type": "message", "role": "user", "content": content.text])
                        }
                    }
                }
                let body: [String: Any] = ["object": "list", "data": items]
                let data = try JSONSerialization.data(withJSONObject: body)
                return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
            }
            Post("/v1/responses/compact") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let req = try JSONDecoder().decode(CompactRequest.self, from: body)
                return try await Self.handleCompactRequest(req: req, inference: inference)
            }
            Post("/v1/responses/input_tokens") { request, context in
                let body = try await request.body.collect(upTo: .max)
                let req = try JSONDecoder().decode(InputTokensRequest.self, from: body)
                return try await Self.handleInputTokensRequest(req: req, inference: inference)
            }
            Get("/demo/logo.png") { _, _ in
                guard let url = Bundle.module.url(forResource: "logo", withExtension: "png", subdirectory: "Resources"),
                      let data = try? Data(contentsOf: url)
                else {
                    return Response(status: .notFound)
                }
                return Response(
                    status: .ok,
                    headers: [.contentType: "image/png"],
                    body: .init(byteBuffer: ByteBuffer(data: data))
                )
            }
            // One demo per model type, each with an in-page model switcher.
            // Legacy paths keep serving their pages.
            Get("/demo") { _, _ in Self.demoResponse("demo-index") }
            Get("/demo/") { _, _ in Self.demoResponse("demo-index") }
            Get("/demo/keys") { _, context in
                // Loopback only (same rule as /demo/session): raw keys unlock
                // the whole API — LAN clients keep using ?key=.
                let addr = context.clientAddress ?? ""
                let loopback = addr == "127.0.0.1" || addr == "::1" || addr.hasPrefix("fe80::1")
                guard loopback else {
                    let data = try JSONSerialization.data(withJSONObject: ["keys": [], "remote": true])
                    return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                }
                do {
                    guard let store = NovaDB.shared.apiKeyStore else { return Response(status: .serviceUnavailable) }
                    let keys = try store.list()
                    let rows: [[String: Any]] = keys.compactMap { record in
                        guard record.isEnabled else { return nil }
                        let raw = (try? store.getRawKey(id: record.id)) ?? record.rawKey
                        guard !raw.isEmpty else { return nil }
                        return ["name": record.name, "raw": raw, "prefix": record.keyPrefix, "suffix": record.keySuffix]
                    }
                    let data = try JSONSerialization.data(withJSONObject: ["keys": rows])
                    return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                } catch {
                    return Response(status: .serviceUnavailable)
                }
            }
            Get("/demo/chat") { _, _ in Self.demoResponse("playground") }
            Get("/demo/vlm") { _, _ in Self.demoResponse("playground") }
            Get("/demo/image") { _, _ in Self.demoResponse("qwen-image-demo") }
            Get("/demo/audio") { _, _ in Self.demoResponse("audio-demo") }
            Get("/demo/decision") { _, _ in Self.demoResponse("laya-demo") }
            Get("/demo/embed") { _, _ in Self.demoResponse("embed-demo") }
            Get("/demo/laya") { request, _ in
                var loc = "/demo/decision"
                if let q = request.uri.query, !q.isEmpty { loc += "?" + q }
                return Response(status: .found, headers: [.location: loc])
            }
            Get("/demo/qwen-image") { _, _ in Self.demoResponse("qwen-image-demo") }
            Get("/demo/playground") { _, _ in Self.demoResponse("playground") }
            /// Auto-provision the key for LOCAL demo pages: they should
            /// never ask the user to paste one. Loopback only — the key
            /// unlocks the whole API, so LAN clients keep using ?key=.
            /// Zero keys configured = open mode; the page needs no key.
            Get("/demo/session") { _, context in
                func json(_ body: [String: Any]) throws -> Response {
                    let data = try JSONSerialization.data(withJSONObject: body)
                    return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                }
                // Loopback only — the issued key unlocks the whole local API,
                // so LAN clients keep using ?key=.
                let addr = context.clientAddress ?? ""
                let loopback = addr == "127.0.0.1" || addr == "::1" || addr.hasPrefix("fe80::1")
                guard loopback else {
                    return try json(["key": NSNull(), "remote": true])
                }
                do {
                    guard let store = NovaDB.shared.apiKeyStore else { return Response(status: .serviceUnavailable) }
                    let keys = try store.list()
                    if keys.isEmpty {
                        return try json(["open": true, "key": NSNull()])  // open mode — no auth
                    }
                    if let demo = keys.first(where: { $0.name == "Web demo (auto-created)" }),
                       let raw = try? store.getRawKey(id: demo.id), !raw.isEmpty {
                        return try json(["key": raw])
                    }
                    let (_, raw) = try store.create(name: "Web demo (auto-created)")
                    return try json(["key": raw])
                } catch {
                    return Response(status: .serviceUnavailable)
                }
            }
            Get("/health") { _, _ in
                let stats = inference.stats
                let mcpStatuses = mcp.getServerStatuses()
                let uptime = Date().timeIntervalSince(self.startTime)
                let diskFree = (try? FileManager.default.attributesOfFileSystem(forPath: NSHomeDirectory())[.systemFreeSize] as? Int64) ?? 0
                let diskTotal = (try? FileManager.default.attributesOfFileSystem(forPath: NSHomeDirectory())[.systemSize] as? Int64) ?? 0
                // loadedModels = resident chat/host containers only.
                // companionReadyCount = on-disk speculative drafts (not chat-ready).
                let companionReadyCount = models.downloadedModels().filter {
                    inference.isCompanionReady($0.id)
                }.count
                let body: [String: Any] = [
                    "status": "ok",
                    "loadedModels": stats.loadedModels,
                    "companionReadyCount": companionReadyCount,
                    "gpuMemoryUsed": stats.gpuMemoryUsed,
                    "uptime": Int(uptime),
                    "diskUsage": diskTotal - diskFree,
                    "mcp": [
                        "connectedServers": mcp.connectedServerCount,
                        "totalServers": mcp.totalServerCount,
                        "servers": mcpStatuses.map { ["name": $0.name, "state": $0.state.rawValue, "toolsCount": $0.toolsCount] },
                    ],
                ]
                let data = try JSONSerialization.data(withJSONObject: body)
                return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
            }
            Get("/v1/chat/history") { _, _ in
                let summaries = ChatHistoryStore.shared.list()
                return try Self.jsonResponse(summaries)
            }
            Get("/v1/chat/history/{id}") { _, context in
                let id = try context.parameters.require("id")
                guard let record = ChatHistoryStore.shared.get(id: id) else {
                    throw HTTPError(.notFound, message: "Chat not found")
                }
                return try Self.jsonResponse(record)
            }
            Post("/v1/chat/history") { request, _ in
                let body = try await request.body.collect(upTo: .max)
                let record = try JSONDecoder().decode(ChatHistoryStore.ChatRecord.self, from: body)
                try ChatHistoryStore.shared.save(record)
                return Response(status: .ok)
            }
            Delete("/v1/chat/history/{id}") { _, context in
                let id = try context.parameters.require("id")
                try ChatHistoryStore.shared.delete(id: id)
                return Response(status: .ok)
            }
            Get("/v1/stats") { _, context in
                let stats = inference.stats
                let sessionMetrics = inference.engine.metrics
                let persistentMetrics = inference.engine.metricsStore.metrics
                let batchMetrics = inference.engine.batchScheduler.metrics
                let productionFused = inference.fusedSchedulerMetrics

                var memoryEnforcerInfo: [String: Any] = ["enabled": false]
                if let enforcer = inference.engine.memoryEnforcer {
                    let ms = await enforcer.status
                    memoryEnforcerInfo = [
                        "enabled": ms.enabled,
                        "softLimitBytes": ms.softLimitBytes,
                        "hardLimitBytes": ms.hardLimitBytes,
                        "currentBytes": ms.currentBytes,
                        "utilization": ms.utilization,
                        "totalEvictions": ms.totalEvictions,
                    ]
                }

                let sysStats = SystemMonitor.shared.currentStats(
                    activeRequests: stats.activeRequests,
                    tokensPerSecond: sessionMetrics.averageTokensPerSecond,
                    gpuMemoryUsed: stats.gpuMemoryUsed
                )
                let body: [String: Any] = [
                    "session": [
                        "loadedModels": stats.loadedModels,
                        "activeRequests": stats.activeRequests,
                        "gpuMemoryUsed": stats.gpuMemoryUsed,
                        "totalRequests": sessionMetrics.totalRequests,
                        "totalTokens": sessionMetrics.totalTokensGenerated,
                        "averageTokensPerSecond": sessionMetrics.averageTokensPerSecond,
                        "recentTokensPerSecond": inference.engine.metricsStore.recentTokensPerSecond,
                        "cpuUsage": sysStats.cpuUsage,
                        "memoryUsed": sysStats.memoryUsed,
                        "memoryTotal": sysStats.memoryTotal,
                    ],
                    "allTime": [
                        "totalRequests": persistentMetrics.totalRequestsAllTime,
                        "totalTokens": persistentMetrics.totalTokensAllTime,
                        "totalInferenceTime": persistentMetrics.totalInferenceTimeAllTime,
                        "averageTokensPerSecond": persistentMetrics.averageTokensPerSecond,
                        "modelsLoaded": persistentMetrics.modelsLoaded,
                        "modelsUnloaded": persistentMetrics.modelsUnloaded,
                        "evictions": persistentMetrics.evictions,
                        "ttlEvictions": persistentMetrics.ttlEvictions,
                        "memoryPressureEvictions": persistentMetrics.memoryPressureEvictions,
                        "cacheHits": persistentMetrics.cacheHits,
                        "cacheMisses": persistentMetrics.cacheMisses,
                        "cacheHitRate": persistentMetrics.cacheHitRate,
                    ],
                    "byModel": persistentMetrics.totalRequestsByModel,
                    "batcher": [
                        "activeRequests": inference.batcherMetrics.activeRequests,
                        "queueDepth": inference.batcherMetrics.queueDepth,
                        "totalQueued": inference.batcherMetrics.totalQueued,
                        "totalCompleted": inference.batcherMetrics.totalCompleted,
                        "totalPreempted": inference.batcherMetrics.totalPreempted,
                        "peakActiveCount": inference.batcherMetrics.peakActiveCount,
                        "averageQueueWaitTime": inference.batcherMetrics.averageQueueWaitTime,
                        "maxBatchSize": inference.batcherMetrics.maxBatchSize,
                    ],
                    "fusedBatch": [
                        "pendingCount": batchMetrics.pendingCount,
                        "activeSequences": batchMetrics.activeSequences,
                        "totalFusedSteps": batchMetrics.totalFusedSteps,
                        "totalTokensViaFused": batchMetrics.totalTokensViaFused,
                        "peakBatchWidth": batchMetrics.peakBatchWidth,
                        "totalBatches": batchMetrics.totalBatches,
                        "peakFusedForwardWidth": batchMetrics.peakFusedForwardWidth,
                        "totalFusedForwards": batchMetrics.totalFusedForwards,
                    ],
                    "fusedScheduler": [
                        "activeSequences": productionFused.activeSequences,
                        "queueDepth": productionFused.queueDepth,
                        "totalDecodeSteps": productionFused.totalDecodeSteps,
                        "totalTokensViaFused": productionFused.totalTokensViaFused,
                        "peakBatchWidth": productionFused.peakBatchWidth,
                        "peakFusedForwardWidth": productionFused.peakFusedForwardWidth,
                        "totalFusedForwards": productionFused.totalFusedForwards,
                        "totalPreemptions": productionFused.totalPreemptions,
                    ],
                    "memoryEnforcer": memoryEnforcerInfo,
                ]
                let data = try JSONSerialization.data(withJSONObject: body)
                return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
            }

            // Admin API proxy — forwards /admin/* to the admin server on localhost:{adminPort}
            // This lets the main API server reach admin endpoints without a second client.
            Get("/admin/**") { request, context in
                let path = "/admin/" + context.parameters.getCatchAll().joined(separator: "/")
                let query = request.uri.query ?? ""
                let fullPath = query.isEmpty ? path : path + "?" + query
                return try await Self.proxyAdminRequest(path: fullPath, method: "GET", body: nil, cfg: cfg)
            }
            Post("/admin/**") { request, context in
                let path = "/admin/" + context.parameters.getCatchAll().joined(separator: "/")
                let body = try await request.body.collect(upTo: .max)
                return try await Self.proxyAdminRequest(path: path, method: "POST", body: body, cfg: cfg)
            }
            Put("/admin/**") { request, context in
                let path = "/admin/" + context.parameters.getCatchAll().joined(separator: "/")
                let body = try await request.body.collect(upTo: .max)
                return try await Self.proxyAdminRequest(path: path, method: "PUT", body: body, cfg: cfg)
            }
            Delete("/admin/**") { request, context in
                let path = "/admin/" + context.parameters.getCatchAll().joined(separator: "/")
                let query = request.uri.query ?? ""
                let fullPath = query.isEmpty ? path : path + "?" + query
                return try await Self.proxyAdminRequest(path: fullPath, method: "DELETE", body: nil, cfg: cfg)
            }

            RouteGroup("v1") {
                Post("/rerank") { request, context in
                    let body = try await request.body.collect(upTo: .max)
                    let rerankReq = try JSONDecoder().decode(RerankRequest.self, from: body)

                    if !reranker.isLoaded(rerankReq.model) {
                        throw NovaMLXError.modelNotFound(rerankReq.model)
                    }

                    let docs = rerankReq.documents.map { $0.text }
                    let results = try await reranker.rerank(
                        model: rerankReq.model,
                        query: rerankReq.query,
                        documents: docs,
                        topN: rerankReq.topN
                    )

                    let rrClientType = ClientDetector.detect(request: request)
                    let rrCtxWin = inference.getContextWindow(for: rerankReq.model) ?? 0
                    let rawTotal = results.first?.totalTokens ?? 0
                    let scaledTotal = rrClientType.shouldScaleContext
                        ? cfg.scaleTokenCount(rawTotal, modelContextWindow: rrCtxWin) : rawTotal
                    let returnDocs = rerankReq.returnDocuments ?? true
                    let rerankResp = RerankResponse(
                        id: "rerank-\(UUID().uuidString.prefix(8))",
                        results: results.map { r in
                            let doc: RerankDocument? = returnDocs ? rerankReq.documents[r.index] : nil
                            return RerankResult(index: r.index, relevanceScore: r.score, document: doc)
                        },
                        model: rerankReq.model,
                        usage: RerankUsage(totalTokens: scaledTotal)
                    )
                    return try Self.jsonResponse(rerankResp)
                }
                Post("/mcp/execute") { request, context in
                    let body = try await request.body.collect(upTo: .max)
                    guard let json = try JSONSerialization.jsonObject(with: body) as? [String: Any],
                          let toolName = json["tool_name"] as? String else {
                        throw NovaMLXError.apiError("Invalid MCP execute request")
                    }
                    let mcpArgs = (json["arguments"] as? [String: Any]) ?? [:]
                    let mcpResult = try await mcp.executeTool(namespacedName: toolName, arguments: mcpArgs)

                    let respBody: [String: Any] = [
                        "tool_name": toolName,
                        "content": mcpResult.content,
                        "is_error": mcpResult.isError,
                        "error_message": mcpResult.errorMessage as Any
                    ]
                    let respData = try JSONSerialization.data(withJSONObject: respBody)
                    return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: respData)))
                }
                Post("/batch/completions") { request, _ in
                    struct BatchGenerateBody: Codable, Sendable {
                        let model: String
                        let messages: [ChatMessage]
                        let temperature: Double?
                        let maxTokens: Int?
                        let topP: Double?
                        let count: Int?
                    }
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(BatchGenerateBody.self, from: body)
                    let batchSize = req.count ?? 1
                    let results = try await withThrowingTaskGroup(of: InferenceResult.self) { group in
                        for _ in 0..<batchSize {
                            let inferReq = InferenceRequest(
                                id: UUID(),
                                model: req.model,
                                messages: req.messages,
                                temperature: req.temperature,
                                maxTokens: req.maxTokens,
                                topP: req.topP
                            )
                            group.addTask {
                                try await inference.engine.batchScheduler.submit(inferReq)
                            }
                        }
                        var collected: [InferenceResult] = []
                        for try await result in group {
                            collected.append(result)
                        }
                        return collected
                    }
                    return try Self.jsonResponse(["results": results])
                }
            }
        }

        let adminRouter = RouterBuilder(context: AppContext.self) {
            AdminAuthMiddleware(config: NovaMLXConfiguration.shared)
            securityHeaders
            requestSizeLimit
            NovaMLXErrorMiddleware()
            // MARK: - Speed Boost (Draft Model)
            // MARK: - Load Balancers
            // CRUD + member management for multi-provider routing. Handler
            // logic lives in APIServer+LoadBalancerAdmin.swift.

            // MARK: - Modelfiles

            // MARK: - Tokenhub Provider CRUD
            let tokenhubMgr = TokenhubManager.shared
            // Agent binary detection

            // MARK: - API Key Management








            // Config store read/write (backed by SQLite; JSON shape preserved for API compat)


            // MARK: - Cluster Admin

            // Shard plan: GET /admin/api/cluster/shard-plan?model=<modelId>

            // Worker registration: POST /admin/api/cluster/workers/register

            // Worker heartbeat: POST /admin/api/cluster/workers/heartbeat

            // Model download for workers: GET /admin/api/cluster/models/{id}/download

            // Cluster model activation: POST /admin/api/cluster/activate-model

            // Cluster model deactivation: POST /admin/api/cluster/deactivate-model

            // Cluster model status: GET /admin/api/cluster/model-status
            RouteGroup("admin/models") {
                Get("") { request, context in
                    let records = models.allRegisteredModels()
                    var statuses: [AdminModelStatus] = []
                    statuses.reserveCapacity(records.count)
                    for record in records {
                        let isDownloaded = models.isDownloaded(record.id)
                        let isCompanionReady = inference.isCompanionReady(record.id)
                        let isLoaded = inference.isModelLoaded(record.id) || embeddings.isLoaded(record.id) || inference.transcriptionService.isLoaded(record.id) || inference.imageGenerationService.isLoaded(record.id)
                        // Only check feasibility for downloaded, non-loaded, non-embedding,
                        // non-companion models (companions never enter the chat pool).
                        var feasibility: MemoryFeasibility? = nil
                        if isDownloaded && !isLoaded && !isCompanionReady && record.modelType != .embedding {
                            feasibility = await inference.checkMemoryFeasibility(
                                modelId: record.id, sizeBytes: record.sizeBytes, localURL: record.localURL
                            )
                        }

                        // SpecBoost status
                        var specBoost: SpecBoostInfo? = nil
                        if record.modelType == .llm {
                            let isHybrid: Bool
                            if isLoaded {
                                isHybrid = inference.isHybridModel(record.id)
                            } else {
                                isHybrid = false
                            }
                            let mtpOn = inference.isMtpEnabled(record.id)
                            let nativeOn = isLoaded && inference.hasNativeMtp(record.id)
                            let status = DraftModelRegistry.shared.boostStatus(
                                family: record.family,
                                isHybrid: isHybrid,
                                modelType: record.modelType,
                                modelId: record.id,
                                nativeMtp: nativeOn,
                                mtpEnabled: mtpOn,
                                draftModelLoaded: { id in inference.isDraftAvailable(id) },
                                draftModelOnDisk: { id in models.isDownloaded(id) }
                            )
                            switch status {
                            case .ineligible(let reason):
                                specBoost = SpecBoostInfo(status: "ineligible", reason: reason)
                            case .eligible(let candidate):
                                specBoost = SpecBoostInfo(
                                    status: "eligible",
                                    draftModelId: candidate.draftModelId,
                                    draftDisplayName: candidate.displayName,
                                    draftDownloaded: models.isDownloaded(candidate.draftModelId),
                                    draftLoaded: inference.engine.getContainer(for: candidate.draftModelId)?.isLoaded == true
                                )
                            case .active(let draftModelId):
                                specBoost = SpecBoostInfo(
                                    status: "active",
                                    draftModelId: draftModelId,
                                    draftLoaded: true
                                )
                            }
                        }

                        var tie = ExpertShardConverter.inspect(at: record.localURL)
                        if let live = await TieConversionBroker.shared.snapshot(modelId: record.id) {
                            tie = live
                        }
                        statuses.append(AdminModelStatus(
                            id: record.id,
                            family: record.family.rawValue,
                            downloaded: isDownloaded,
                            loaded: isLoaded,
                            sizeBytes: record.sizeBytes,
                            downloadedAt: record.downloadedAt,
                            companionReady: isCompanionReady,
                            memoryFeasibility: feasibility,
                            specBoost: specBoost,
                            tie: tie.status == .none ? nil : tie,
                            nativeMtpAvailable: inference.mtpSwitchAvailable(record.id),
                            // Effective value, so an opt-in head (Qwen4) reports off while unset.
                            nativeMtpEnabled: inference.isMtpEnabled(record.id)
                        ))
                    }
                    return try Self.jsonResponse(statuses)
                }
                Post("/download") { request, context in
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AdminDownloadRequest.self, from: body)

                    if let refused = await self.refuseUnlistedIfNeeded(id: req.modelId) { return refused }

                    await self.ensureRegisteredForAllowedDownload(id: req.modelId)

                    guard models.getRecord(req.modelId) != nil else {
                        throw NovaMLXError.modelNotFound(req.modelId)
                    }

                    if let status = models.getDownloadStatus(req.modelId), status.state == .downloading {
                        return try Self.jsonResponse(status, httpStatus: .accepted)
                    }

                    if models.isDownloaded(req.modelId) {
                        guard let record = models.getRecord(req.modelId) else {
                            throw NovaMLXError.modelNotFound(req.modelId)
                        }
                        return try Self.jsonResponse(AdminModelStatus(
                            id: req.modelId, family: record.family.rawValue,
                            downloaded: true, loaded: inference.isModelLoaded(req.modelId) || embeddings.isLoaded(req.modelId) || inference.transcriptionService.isLoaded(req.modelId) || inference.imageGenerationService.isLoaded(req.modelId),
                            sizeBytes: record.sizeBytes, downloadedAt: record.downloadedAt,
                            companionReady: inference.isCompanionReady(req.modelId)
                        ))
                    }

                    try models.startDownload(req.modelId)

                    let status = models.getDownloadStatus(req.modelId) ?? DownloadStatus(modelId: req.modelId, state: .downloading)
                    return try Self.jsonResponse(status, httpStatus: .accepted)
                }
                Post("/status") { request, context in
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AdminLoadRequest.self, from: body)

                    if let status = models.getDownloadStatus(req.modelId) {
                        return try Self.jsonResponse(status)
                    }
                    let state: DownloadState = models.isDownloaded(req.modelId) ? .downloaded : .notDownloaded
                    return try Self.jsonResponse(DownloadStatus(modelId: req.modelId, state: state))
                }
                Post("/load") { request, context in
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AdminLoadRequest.self, from: body)

                    guard models.isDownloaded(req.modelId) else {
                        throw NovaMLXError.modelNotFound(req.modelId)
                    }

                    // Companions stay out of the chat pool; surface companionReady only.
                    if ResourceLimits.isCompanionDraftModelId(req.modelId) || inference.isCompanionReady(req.modelId) {
                        throw NovaMLXError.apiError(
                            "Model '\(req.modelId)' is a speculative companion (companionReady). It cannot be loaded as a chat model; pass it as draft_model on a resident target."
                        )
                    }

                    if inference.isModelLoaded(req.modelId) || embeddings.isLoaded(req.modelId) || inference.transcriptionService.isLoaded(req.modelId) || inference.imageGenerationService.isLoaded(req.modelId) {
                        let record = models.getRecord(req.modelId)
                        return try Self.jsonResponse(AdminModelStatus(
                            id: req.modelId, family: record?.family.rawValue ?? "other",
                            downloaded: true, loaded: true,
                            sizeBytes: record?.sizeBytes ?? 0, downloadedAt: record?.downloadedAt,
                            companionReady: inference.isCompanionReady(req.modelId)
                        ))
                    }

                    guard let record = models.getRecord(req.modelId) else {
                        throw NovaMLXError.modelNotFound(req.modelId)
                    }

                    if record.modelType == .image,
                       ImageModelSupport.isUnsupported(req.modelId) {
                        throw NovaMLXError.unsupportedModel(
                            ImageModelSupport.refuseMessage(req.modelId)
                        )
                    }

                    var config = ModelConfig(
                        identifier: ModelIdentifier(id: req.modelId, family: record.family),
                        modelType: record.modelType
                    )

                    // Try every storage location in priority order; a corrupt
                    // copy on one disk falls through to the next root.
                    let candidates = models.candidateLoadURLs(for: req.modelId)
                    var lastLoadError: Error?
                    for (index, url) in candidates.enumerated() {
                        // Hunyuan3D: the disk layout is authoritative. A registry
                        // record written by an older build can carry a stale
                        // modelType, which routes the load into the LLM engine
                        // and dies on the missing config.json — re-sniff instead
                        // of trusting the record. Only this family is overridden;
                        // every other family keeps using the registry type.
                        if ModelDiscovery.isHunyuan3DDirectory(url) {
                            config = ModelConfig(
                                identifier: ModelIdentifier(id: req.modelId, family: .hunyuan3d),
                                modelType: .threed
                            )
                        }
                        if index > 0 {
                            NovaMLXLog.warning(
                                "[Admin] \(req.modelId): retrying load from fallback location \(url.path)")
                        }
                        do {
                            if record.modelType == .embedding {
                                try await inference.loadModel(at: url, config: config)
                            } else if record.modelType == .audio {
                                if record.family == .dotsTts || record.family == .qwen3Tts {
                                    try await inference.ttsService.loadModel(from: url)
                                } else {
                                    _ = try await inference.transcriptionService.loadModel(from: url, config: config)
                                }
                                inference.saveLoadedModelsList()
                            } else if record.modelType == .image {
                                _ = try await inference.imageGenerationService.loadModel(from: url, config: config)
                                inference.saveLoadedModelsList()
                            } else {
                                try await inference.loadModel(at: url, config: config)
                            }
                            lastLoadError = nil
                            break
                        } catch {
                            lastLoadError = error
                            NovaMLXLog.warning(
                                "[Admin] \(req.modelId): load from \(url.path) failed: \(error.localizedDescription)")
                        }
                    }
                    if let lastLoadError { throw lastLoadError }

                    return try Self.jsonResponse(AdminModelStatus(
                        id: req.modelId, family: record.family.rawValue,
                        downloaded: true, loaded: true,
                        sizeBytes: record.sizeBytes, downloadedAt: record.downloadedAt,
                        companionReady: inference.isCompanionReady(req.modelId),
                        acceleratorPrompt: Self.acceleratorPromptInfo(
                            inference.pendingAcceleratorPrompt(for: req.modelId))
                    ))
                }
                Post("/autoload") { request, context in
                    struct AutoLoadBody: Codable { let modelId: String; let enabled: Bool }
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AutoLoadBody.self, from: body)
                    guard models.getRecord(req.modelId) != nil else {
                        throw NovaMLXError.modelNotFound(req.modelId)
                    }
                    inference.setAutoLoad(req.modelId, enabled: req.enabled)
                    let settings = inference.settingsManager.getSettings(req.modelId)
                    return try Self.jsonResponse(
                        AdminModelSettingsResponse(modelId: req.modelId, settings: settings)
                    )
                }
                Post("/unload") { request, context in
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AdminLoadRequest.self, from: body)

                    let record = models.getRecord(req.modelId)
                    let isLoaded = inference.isModelLoaded(req.modelId)
                        || embeddings.isLoaded(req.modelId)
                    guard isLoaded else {
                        throw NovaMLXError.modelNotFound(req.modelId)
                    }
                    if let refusal = inference.pinnedUnloadRefusal(req.modelId) {
                        throw NovaMLXError.apiError(refusal)
                    }

                    if embeddings.isLoaded(req.modelId) {
                        embeddings.unloadModel(req.modelId)
                        inference.saveLoadedModelsList()
                    } else {
                        await inference.unloadModel(
                            ModelIdentifier(id: req.modelId, family: record?.family ?? .other)
                        )
                    }

                    return try Self.jsonResponse(AdminModelStatus(
                        id: req.modelId, family: record?.family.rawValue ?? "other",
                        downloaded: models.isDownloaded(req.modelId), loaded: false,
                        sizeBytes: record?.sizeBytes ?? 0, downloadedAt: record?.downloadedAt,
                        companionReady: inference.isCompanionReady(req.modelId)
                    ))
                }
                Delete("/{id}") { request, context in
                    let modelId = try context.parameters.require("id")

                    if let refusal = inference.pinnedUnloadRefusal(modelId) {
                        throw NovaMLXError.apiError(refusal)
                    }
                    if inference.isModelLoaded(modelId) {
                        await inference.unloadModel(ModelIdentifier(id: modelId, family: .other))
                    }

                    if embeddings.isLoaded(modelId) {
                        embeddings.unloadModel(modelId)
                        inference.saveLoadedModelsList()
                    }

                    try models.deleteModel(modelId)

                    return Response(status: .noContent)
                }
                Post("/accelerators/decide") { request, context in
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AcceleratorChoiceRequest.self, from: body)
                    guard let prompt = inference.pendingAcceleratorPrompt(for: req.modelId) else {
                        throw NovaMLXError.apiError("No accelerator choice is waiting for \(req.modelId)")
                    }
                    await inference.resolveAcceleratorPrompt(prompt, enabledIds: Set(req.enabledIds))
                    let record = models.getRecord(req.modelId)
                    return try Self.jsonResponse(AdminModelStatus(
                        id: req.modelId,
                        family: record?.family.rawValue ?? prompt.family.rawValue,
                        downloaded: true,
                        loaded: inference.isModelLoaded(req.modelId),
                        sizeBytes: record?.sizeBytes ?? 0,
                        downloadedAt: record?.downloadedAt,
                        companionReady: inference.isCompanionReady(req.modelId),
                        acceleratorPrompt: Self.acceleratorPromptInfo(
                            inference.pendingAcceleratorPrompt(for: req.modelId))
                    ))
                }
                Post("/boost/download") { request, context in
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AdminLoadRequest.self, from: body)
                    let modelId = req.modelId
                    guard let record = models.getRecord(modelId) else {
                        throw NovaMLXError.modelNotFound(modelId)
                    }
                    let isHybrid = inference.isModelLoaded(modelId) && inference.isHybridModel(modelId)
                    guard let candidate = DraftModelRegistry.shared.recommendation(
                        family: record.family, isHybrid: isHybrid
                    ) else {
                        throw NovaMLXError.apiError("No compatible draft model for \(modelId)")
                    }
                    if models.getRecord(candidate.draftModelId) == nil {
                        models.register(
                            id: candidate.draftModelId,
                            family: candidate.family,
                            modelType: .llm,
                            remoteURL: "https://huggingface.co/\(candidate.downloadRepo)",
                            sizeBytes: UInt64(candidate.estimatedSizeMB) * 1_000_000
                        )
                    }
                    if models.isDownloaded(candidate.draftModelId) {
                        return try Self.jsonResponse(SpecBoostInfo(
                            status: "eligible",
                            draftModelId: candidate.draftModelId,
                            draftDisplayName: candidate.displayName,
                            draftDownloaded: true,
                            draftLoaded: inference.engine.getContainer(for: candidate.draftModelId)?.isLoaded == true
                        ))
                    }
                    if let status = models.getDownloadStatus(candidate.draftModelId), status.state == .downloading {
                        return try Self.jsonResponse(status, httpStatus: .accepted)
                    }
                    try models.startDownload(candidate.draftModelId)
                    let status = models.getDownloadStatus(candidate.draftModelId)
                        ?? DownloadStatus(modelId: candidate.draftModelId, state: .downloading)
                    return try Self.jsonResponse(status, httpStatus: .accepted)
                }
                Post("/boost/load") { request, context in
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AdminLoadRequest.self, from: body)
                    let modelId = req.modelId
                    guard let record = models.getRecord(modelId) else {
                        throw NovaMLXError.modelNotFound(modelId)
                    }
                    let isHybrid = inference.isModelLoaded(modelId) && inference.isHybridModel(modelId)
                    guard let candidate = DraftModelRegistry.shared.recommendation(
                        family: record.family, isHybrid: isHybrid
                    ) else {
                        throw NovaMLXError.apiError("No compatible draft model for \(modelId)")
                    }
                    guard models.isDownloaded(candidate.draftModelId) else {
                        throw NovaMLXError.apiError("Draft model \(candidate.draftModelId) not downloaded yet")
                    }
                    if inference.engine.getContainer(for: candidate.draftModelId)?.isLoaded == true {
                        return try Self.jsonResponse(SpecBoostInfo(
                            status: "active",
                            draftModelId: candidate.draftModelId,
                            draftLoaded: true
                        ))
                    }
                    if models.getRecord(candidate.draftModelId) == nil {
                        models.register(
                            id: candidate.draftModelId,
                            family: candidate.family,
                            modelType: .llm,
                            remoteURL: "https://huggingface.co/\(candidate.downloadRepo)",
                            sizeBytes: UInt64(candidate.estimatedSizeMB) * 1_000_000
                        )
                    }
                    guard let draftRecord = models.getRecord(candidate.draftModelId) else {
                        throw NovaMLXError.modelNotFound(candidate.draftModelId)
                    }
                    let config = ModelConfig(
                        identifier: ModelIdentifier(id: candidate.draftModelId, family: candidate.family),
                        modelType: .llm
                    )
                    try await inference.loadModel(
                        at: draftRecord.localURL,
                        config: config,
                        asMtpCompanion: true
                    )
                    return try Self.jsonResponse(SpecBoostInfo(
                        status: "active",
                        draftModelId: candidate.draftModelId,
                        draftDisplayName: candidate.displayName,
                        draftLoaded: true
                    ))
                }
                Post("/tie/convert") { request, context in
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AdminLoadRequest.self, from: body)
                    guard let record = models.getRecord(req.modelId) else {
                        throw NovaMLXError.modelNotFound(req.modelId)
                    }
                    if inference.isModelLoaded(req.modelId) {
                        throw NovaMLXError.apiError(
                            "Unload '\(req.modelId)' before converting to TIE."
                        )
                    }
                    try await TieConversionBroker.shared.convert(
                        modelId: req.modelId, at: record.localURL
                    )
                    let tie = ExpertShardConverter.inspect(at: record.localURL)
                    return try Self.jsonResponse(tie)
                }
                Post("/tie/delete") { request, context in
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AdminLoadRequest.self, from: body)
                    guard let record = models.getRecord(req.modelId) else {
                        throw NovaMLXError.modelNotFound(req.modelId)
                    }
                    if inference.isModelLoaded(req.modelId) {
                        throw NovaMLXError.apiError(
                            "Unload '\(req.modelId)' before removing the TIE layout."
                        )
                    }
                    try ExpertShardConverter.removeLayout(at: record.localURL)
                    let tie = ExpertShardConverter.inspect(at: record.localURL)
                    return try Self.jsonResponse(tie)
                }
                Post("/discover") { request, context in
                    let discovered = models.discoverModels()
                    let items = discovered.map { model -> AdminDiscoveredModel in
                        AdminDiscoveredModel(
                            id: model.modelId,
                            type: model.modelType.rawValue,
                            family: model.family.rawValue,
                            path: model.modelPath.path
                        )
                    }
                    return try Self.jsonResponse(AdminDiscoverResponse(discovered: items))
                }
                Get("/{id}/settings") { request, context in
                    let modelId = try context.parameters.require("id")
                    let settings = inference.settingsManager.getSettings(modelId)
                    return try Self.jsonResponse(AdminModelSettingsResponse(modelId: modelId, settings: settings))
                }
                Put("/{id}/settings") { request, context in
                    let modelId = try context.parameters.require("id")
                    let body = try await request.body.collect(upTo: .max)
                    var settings = inference.settingsManager.getSettings(modelId)

                    if let update = try? JSONDecoder().decode(ModelSettingsUpdateRequest.self, from: body) {
                        if let v = update.maxContextWindow { settings.maxContextWindow = v }
                        if let v = update.maxTokens { settings.maxTokens = v }
                        if let v = update.temperature { settings.temperature = v }
                        if let v = update.topP { settings.topP = v }
                        if let v = update.topK { settings.topK = v }
                        if let v = update.minP { settings.minP = v }
                        if let v = update.repetitionPenalty { settings.repetitionPenalty = v }
                        if let v = update.presencePenalty { settings.presencePenalty = v }
                        if let v = update.frequencyPenalty { settings.frequencyPenalty = v }
                        if let v = update.ttlSeconds { settings.ttlSeconds = v }
                        if let v = update.modelAlias { settings.modelAlias = v }
                        if let v = update.isPinned { settings.isPinned = v }
                        if let v = update.isDefault { settings.isDefault = v }
                        if let v = update.displayName { settings.displayName = v }
                        if let v = update.description { settings.description = v }
                        if let v = update.thinkingBudget { settings.thinkingBudget = v }
                        if let v = update.kvBits { settings.kvBits = v }
                        if let v = update.kvGroupSize { settings.kvGroupSize = v }
                        if let v = update.kvMemoryBytesPerTokenOverride { settings.kvMemoryBytesPerTokenOverride = v }
                        if let v = update.nativeMtpEnabled { settings.nativeMtpEnabled = v }
                        if let v = update.autoLoadEnabled { settings.autoLoadEnabled = v }

                        inference.settingsManager.setSettings(modelId, settings)
                        if let v = update.nativeMtpEnabled {
                            await inference.setMtpEnabled(modelId, enabled: v)
                            settings = inference.settingsManager.getSettings(modelId)
                        }

                        if update.isPinned == true {
                            if inference.engine.getContainer(for: modelId) != nil {
                                inference.engine.pool.pin(modelId)
                            }
                        } else if update.isPinned == false {
                            inference.engine.pool.unpin(modelId)
                        }

                        if let container = inference.engine.getContainer(for: modelId) {
                            container.kvMemoryOverride = settings.kvMemoryBytesPerTokenOverride
                        }
                    }

                    return try Self.jsonResponse(AdminModelSettingsResponse(modelId: modelId, settings: settings))
                }
            }
            RouteGroup("admin/load-balancers") {
                Get("") { _, _ in
                    let dtos = try Self.lbAdminList()
                    return try Self.jsonResponse(dtos)
                }
                Post("") { request, _ in
                    let body = try await request.body.collect(upTo: .max)
                    let input = try JSONDecoder().decode(CreateLBInput.self, from: body)
                    let dto = try Self.lbAdminCreate(input: input)
                    return try Self.jsonResponse(dto, httpStatus: .created)
                }
                Get("/{id}") { _, context in
                    let id = try context.parameters.require("id", as: UUID.self)
                    let dto = try Self.lbAdminDetail(id: id)
                    return try Self.jsonResponse(dto)
                }
                Patch("/{id}") { request, context in
                    let id = try context.parameters.require("id", as: UUID.self)
                    let body = try await request.body.collect(upTo: .max)
                    let patch = try JSONDecoder().decode(PatchLBInput.self, from: body)
                    let dto = try Self.lbAdminUpdate(id: id, patch: patch)
                    return try Self.jsonResponse(dto)
                }
                Delete("/{id}") { _, context in
                    let id = try context.parameters.require("id", as: UUID.self)
                    try Self.lbAdminDelete(id: id)
                    return try Self.jsonResponse(["ok": true])
                }
                Post("/{id}/members") { request, context in
                    let id = try context.parameters.require("id", as: UUID.self)
                    let body = try await request.body.collect(upTo: .max)
                    let input = try JSONDecoder().decode(AddMemberInput.self, from: body)
                    let dto = try Self.lbAdminAddMember(lbId: id, input: input)
                    return try Self.jsonResponse(dto, httpStatus: .created)
                }
                Patch("/{id}/members/{memberId}") { request, context in
                    let memberId = try context.parameters.require("memberId", as: UUID.self)
                    let body = try await request.body.collect(upTo: .max)
                    let patch = try JSONDecoder().decode(PatchMemberInput.self, from: body)
                    let dto = try Self.lbAdminUpdateMember(memberId: memberId, patch: patch)
                    return try Self.jsonResponse(dto)
                }
                Delete("/{id}/members/{memberId}") { _, context in
                    let memberId = try context.parameters.require("memberId", as: UUID.self)
                    try Self.lbAdminDeleteMember(memberId: memberId)
                    return try Self.jsonResponse(["ok": true])
                }
                Post("/{id}/test") { _, context in
                    let id = try context.parameters.require("id", as: UUID.self)
                    let trace = try Self.lbAdminTest(id: id, inference: inference)
                    return try Self.jsonResponse(trace)
                }
            }
            RouteGroup("admin/sessions") {
                Get("") { request, context in
                    let sessions = inference.engine.sessionManager.listSessions()
                    return try Self.jsonResponse(sessions)
                }
                Delete("/{id}") { request, context in
                    let sessionId = try context.parameters.require("id")
                    inference.engine.sessionManager.remove(sessionId)
                    return Response(status: .noContent)
                }
                Delete("") { request, context in
                    let sessions = inference.engine.sessionManager.listSessions()
                    for session in sessions {
                        inference.engine.sessionManager.remove(session.sessionId)
                    }
                    return Response(status: .noContent)
                }
                Post("/{id}/save") { request, context in
                    let sessionId = try context.parameters.require("id")
                    do {
                        try await inference.engine.saveSession(sessionId)
                        return Response(status: .ok)
                    } catch {
                        throw NovaMLXError.cacheError("Failed to save session: \(error.localizedDescription)")
                    }
                }
                Post("/fork") { request, context in
                    let body = try await request.body.collect(upTo: 1024 * 1024)
                    let req = try JSONDecoder().decode(AdminSessionForkRequest.self, from: body)
                    do {
                        try await inference.forkSession(from: req.sourceId, into: req.targetId, modelId: req.modelId)
                        return Response(status: .ok)
                    } catch {
                        throw NovaMLXError.cacheError("Failed to fork session: \(error.localizedDescription)")
                    }
                }
            }
            RouteGroup("admin/cache") {
                Get("/{modelId}/stats") { request, context in
                    let modelId = try context.parameters.require("modelId")
                    if let stats = inference.engine.getPrefixCacheStats(for: modelId) {
                        let obj: [String: String] = [
                            "hits": String(stats.hits),
                            "misses": String(stats.misses),
                            "tokensSaved": String(stats.tokensSaved),
                            "evictions": String(stats.evictions),
                            "totalBlocks": String(stats.totalBlocks),
                            "allocatedBlocks": String(stats.allocatedBlocks),
                            "freeBlocks": String(stats.freeBlocks),
                            "sharedBlocks": String(stats.sharedBlocks),
                            "ssdBlockCount": String(stats.ssdBlockCount),
                            "ssdTotalSize": String(stats.ssdTotalSize),
                        ]
                        let data = try JSONEncoder().encode(obj)
                        return Response(status: .ok, body: ResponseBody(byteBuffer: ByteBuffer(data: data)))
                    }
                    return Response(status: .notFound)
                }
                Delete("/{modelId}") { request, context in
                    let modelId = try context.parameters.require("modelId")
                    inference.engine.clearPrefixCache(for: modelId)
                    return Response(status: .ok)
                }
            }
            RouteGroup("admin/api") {
                Get("/device-info") { _, _ in
                    let info = DeviceInfo.current()
                    return try Self.jsonResponse(info)
                }
                Get("/memory") { _, _ in
                    guard let enforcer = inference.engine.memoryEnforcer else {
                        let body: [String: Any] = [
                            "enabled": false,
                            "currentBytes": inference.engine.gpuActiveMemory
                        ]
                        let data = try JSONSerialization.data(withJSONObject: body)
                        return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                    }
                    let status = await enforcer.status
                    var body: [String: Any] = [
                        "enabled": status.enabled,
                        "softLimitBytes": status.softLimitBytes,
                        "hardLimitBytes": status.hardLimitBytes,
                        "currentBytes": status.currentBytes,
                        "utilization": status.utilization,
                        "totalEvictions": status.totalEvictions,
                        "physicalRAM": status.physicalRAM,
                    ]
                    if let model = status.lastEvictedModel { body["lastEvictedModel"] = model }
                    if let time = status.lastEvictionTime { body["lastEvictionTime"] = time.ISO8601Format() }
                    let data = try JSONSerialization.data(withJSONObject: body)
                    return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                }
                Get("/turboquant") { _, _ in
                    let configs = inference.engine.turboQuantService.allConfigs()
                    var result: [[String: Any]] = []
                    for (modelId, config) in configs {
                        var entry: [String: Any] = [
                            "model_id": modelId,
                            "bits": config.bits,
                            "group_size": config.groupSize,
                            "scheme": "affine",
                            "compression_ratio": config.estimatedCompressionRatio
                        ]
                        if let stats = inference.engine.turboQuantService.getStats(modelId: modelId) {
                            entry["compression_ratio"] = stats.compressionRatio
                        }
                        result.append(entry)
                    }
                    let jsonData = try JSONSerialization.data(withJSONObject: ["configs": result])
                    var headers = HTTPFields()
                    headers[.contentType] = "application/json"
                    return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(data: jsonData)))
                }
                Get("/model-family") { _, _ in
                    let overrides = ModelFamilyRegistry.shared.allOverrides()
                    var result: [[String: Any]] = []
                    for (modelId, opt) in overrides {
                        var entry: [String: Any] = [
                            "model_id": modelId,
                            "kv_group_size": opt.defaultKVGroupSize,
                            "prefill_step_size": opt.prefillStepSize,
                            "recommended_context_length": opt.recommendedContextLength,
                            "repeat_last_n": opt.repeatLastN
                        ]
                        if let bits = opt.defaultKVBits {
                            entry["kv_bits"] = bits
                        }
                        result.append(entry)
                    }
                    let jsonData = try JSONSerialization.data(withJSONObject: ["overrides": result])
                    var headers = HTTPFields()
                    headers[.contentType] = "application/json"
                    return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(data: jsonData)))
                }
                Get("/update-check") { _, _ in
                    do {
                        let info = try await updater.checkForUpdates()
                        return try Self.jsonResponse(info)
                    } catch {
                        return try Self.jsonResponse(["error": error.localizedDescription])
                    }
                }
                Get("/rate-limits") { _, _ in
                    let stats: [String: Any] = [
                        "enabled": false,
                        "requests_per_second": 0,
                        "burst_size": 0,
                        "note": "No global limit. A key is limited only when its own requests-per-second is set.",
                    ]
                    let data = try JSONSerialization.data(withJSONObject: stats)
                    return Response(
                        status: .ok,
                        headers: [.contentType: "application/json"],
                        body: .init(byteBuffer: ByteBuffer(data: data))
                    )
                }
                Get("/config") { _, _ in
                    let data: Data = await {
                        do { return try await NovaMLXConfiguration.shared.serializedConfigJSON() }
                        catch { return Data("{}".utf8) }
                    }()
                    return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                }
                Put("/config") { request, _ in
                    let body = try await request.body.collect(upTo: .max)
                    do {
                        try await NovaMLXConfiguration.shared.applySerializedConfigJSON(Data(body.readableBytesView))
                    } catch {
                        throw NovaMLXError.apiError("Invalid config JSON: \(error)")
                    }
                    return try Self.jsonResponse(["status": "ok", "message": "Config saved. Restart required."])
                }
                RouteGroup("models-dirs") {
                    // Ordered storage roots (index 0 = highest priority) with
                    // live mount/writability/free-space status.
                    Get("") { _, _ in
                        let statuses = NovaMLXPaths.modelDirStatuses()
                        let records = models.allRegisteredModels()
                        let rows: [[String: Any]] = statuses.map { status in
                            var row: [String: Any] = [
                                "path": status.path,
                                "priority": status.priority,
                                "isRemovable": status.isRemovable,
                                "mounted": status.mounted,
                                "exists": status.exists,
                                "writable": status.writable,
                            ]
                            if let free = status.freeBytes { row["freeBytes"] = free }
                            let prefix = status.path.hasSuffix("/") ? status.path : status.path + "/"
                            row["modelCount"] = records.filter {
                                $0.downloadedAt != nil && $0.localURL.path.hasPrefix(prefix)
                            }.count
                            return row
                        }
                        let data = try JSONSerialization.data(withJSONObject: ["directories": rows])
                        return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                    }
                    // Replace the ordered list wholesale. Applies immediately:
                    // writes ~/.config/novamlx/models-path and hot-updates the
                    // ModelManager (no restart required).
                    Put("") { request, _ in
                        struct ModelsDirsUpdateRequest: Codable {
                            let paths: [String]
                        }
                        let body = try await request.body.collect(upTo: .max)
                        let req = try JSONDecoder().decode(ModelsDirsUpdateRequest.self, from: body)
                        do {
                            try NovaMLXPaths.setModelsDirs(req.paths)
                        } catch let error as ModelStorageError {
                            throw NovaMLXError.apiError(error.errorDescription ?? "Invalid paths")
                        }
                        let ordered = NovaMLXPaths.configuredModelsDirs
                        if let primary = ordered.first {
                            models.updateDirectories(
                                primary: primary, extras: Array(ordered.dropFirst()))
                        }
                        let statuses = NovaMLXPaths.modelDirStatuses().map { status in
                            [
                                "path": status.path,
                                "priority": status.priority,
                                "mounted": status.mounted,
                                "exists": status.exists,
                                "writable": status.writable,
                            ] as [String: Any]
                        }
                        let data = try JSONSerialization.data(withJSONObject: [
                            "status": "ok",
                            "directories": statuses,
                        ])
                        return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                    }
                }
                Get("/log-level") { _, _ in
                    try Self.jsonResponse(["level": "\(NovaMLXLog.fileLogLevel.rawValue)"] as [String: String])
                }
                Put("/log-level") { request, _ in
                    let body = try await request.body.collect(upTo: .max)
                    guard let json = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
                          let level = json["level"] as? Int,
                          let logLevel = NovaMLXLog.LogLevel(rawValue: level) else {
                        return try Self.jsonResponse(["error": "Invalid level. Use 0=debug, 1=info, 2=warning, 3=error"], httpStatus: .badRequest)
                    }
                    NovaMLXLog.fileLogLevel = logLevel
                    NovaMLXLog.info("[Admin] Log level changed to \(logLevel)")
                    return try Self.jsonResponse(["level": logLevel.rawValue])
                }
                RouteGroup("agents") {
                    Get("/check") { _, _ in
                        let agentsToCheck = [
                            ("openclaw", "OpenClaw", "https://github.com/openclaw/openclaw"),
                            ("hermes", "Hermes Agent", "https://github.com/hermes-agent/hermes"),
                            ("opencode", "OpenCode", "https://github.com/opencode-ai/opencode"),
                        ]
                        let searchPaths = ["/usr/local/bin", "/opt/homebrew/bin", NSString(string: "~/").expandingTildeInPath + "/.local/bin"]
                        var results: [[String: Any]] = []
                        for (binary, name, installUrl) in agentsToCheck {
                            var found = false
                            var foundPath: String? = nil
                            // Try which (SafeProcess: bounded + drained, 2026-10-05)
                            if let path = SafeProcess.runForText("/usr/bin/which", arguments: [binary])?
                                .trimmingCharacters(in: .whitespacesAndNewlines), !path.isEmpty {
                                found = true
                                foundPath = path
                            }
                            if !found {
                                for dir in searchPaths {
                                    let p = dir + "/" + binary
                                    if FileManager.default.isExecutableFile(atPath: p) {
                                        found = true
                                        foundPath = p
                                        break
                                    }
                                }
                            }
                            results.append([
                                "id": binary,
                                "name": name,
                                "installed": found,
                                "path": foundPath as Any,
                                "installUrl": installUrl,
                            ])
                        }
                        let data = try JSONSerialization.data(withJSONObject: results)
                        return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                    }
                }
                RouteGroup("bench") {
                    Post("/start") { request, context in
                        let body = try await request.body.collect(upTo: .max)
                        let benchReq = try JSONDecoder().decode(BenchmarkRequest.self, from: body)
                        let run = try benchmark.startBenchmark(benchReq)
                        return try Self.jsonResponse(run, httpStatus: .accepted)
                    }
                    Get("/status") { _, _ in
                        if let run = benchmark.getActiveRun() {
                            return try Self.jsonResponse(run)
                        }
                        return try Self.jsonResponse(["status": "idle"])
                    }
                    Post("/cancel") { _, _ in
                        benchmark.cancelActiveRun()
                        return try Self.jsonResponse(["status": "cancelled"])
                    }
                }
                RouteGroup("chat-template") {
                    Get("/diagnose/{modelId}") { [modelManager] _, context in
                        // The {modelId} parameter is URL-encoded by the client (slashes
                        // become %2F); Hummingbird's parameter capture decodes that.
                        let modelId = try context.parameters.require("modelId")
                        // Look up the registered family for this model.
                        let family: NovaMLXCore.ModelFamily = modelManager.getRecord(modelId)?.family ?? .other
                        let report = ChatTemplateDiagnostics.diagnose(
                            modelId: modelId,
                            modelsDir: NovaMLXPaths.modelsDir,
                            family: family
                        )
                        return try Self.jsonResponse(report)
                    }
                }
                RouteGroup("cluster") {
                    Get("/status") { _, _ in
                        let body = ClusterAdminRoutes.shared.clusterStatus()
                        let data = try JSONSerialization.data(withJSONObject: body)
                        return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                    }
                    Get("/discovery-debug") { _, _ in
                        let body = ClusterAdminRoutes.shared.discoveryDebug()
                        let data = try JSONSerialization.data(withJSONObject: body)
                        return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                    }
                    Get("/shard-plan") { request, context in
                        let modelId = request.uri.query?.split(separator: "&")
                            .compactMap { param -> String? in
                                let parts = param.split(separator: "=", maxSplits: 1)
                                guard parts.count == 2, parts[0] == "model" else { return nil }
                                return String(parts[1])
                            }.first ?? ""
                        guard !modelId.isEmpty else {
                            let err = ["error": "missing ?model= parameter"]
                            let data = try JSONSerialization.data(withJSONObject: err)
                            return Response(status: .badRequest, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                        }
                        if let plan = ClusterAdminRoutes.shared.currentShardPlan(modelId: modelId) {
                            let data = try JSONSerialization.data(withJSONObject: plan)
                            return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                        } else {
                            let data = try JSONSerialization.data(withJSONObject: ["status": "no_plan"])
                            return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                        }
                    }
                    Post("/workers/register") { request, _ in
                        let body = try await request.body.collect(upTo: .max)
                        let spec = try JSONDecoder().decode(NodeSpec.self, from: body)
                        let info = ClusterManager.shared.registerWorker(spec: spec)
                        let data = try JSONEncoder().encode(["nodeId": info.nodeId, "status": info.status.rawValue])
                        return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                    }
                    Post("/workers/heartbeat") { request, _ in
                        let body = try await request.body.collect(upTo: .max)
                        struct HeartbeatPayload: Codable { let nodeId: String }
                        let payload = try JSONDecoder().decode(HeartbeatPayload.self, from: body)
                        ClusterManager.shared.updateHeartbeat(nodeId: payload.nodeId)
                        return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(string: "{\"ok\":true}")))
                    }
                    Get("/models/{id}/download") { _, context in
                        let modelId = try context.parameters.require("id")
                        guard let record = models.getRecord(modelId) else {
                            return Response(status: .notFound)
                        }
                        let modelDir = record.localURL.path
                        let fm = FileManager.default
                        guard fm.fileExists(atPath: modelDir) else {
                            return Response(status: .notFound)
                        }
                        // Stream the model directory as tar.gz (2026-10-05): the old
                        // shape buffered the WHOLE archive in RAM and — worse —
                        // deadlocked at the 64KB pipe buffer (wait-then-read
                        // before any drain). Now the child streams chunk by
                        // chunk into the response body; nothing accumulates.
                        let process = Process()
                        let pipe = Pipe()
                        process.executableURL = URL(fileURLWithPath: "/usr/bin/tar")
                        process.arguments = ["-czf", "-", "-C", modelDir, "."]
                        process.standardOutput = pipe
                        process.standardError = FileHandle.nullDevice
                        do { try process.run() } catch {
                            return Response(status: .internalServerError)
                        }
                        let fh = pipe.fileHandleForReading
                        fh.readabilityHandler = nil
                        let body = ResponseBody { writer in
                            // Drain as data arrives — this is the deadlock fix.
                            let readHandle = pipe.fileHandleForReading
                            while true {
                                let chunk = readHandle.availableData
                                if chunk.isEmpty { break } // EOF: child exited
                                do { try await writer.write(ByteBuffer(data: chunk)) }
                                catch { break } // client went away
                            }
                            try? readHandle.close()
                            process.waitUntilExit()
                            try await writer.finish(nil)
                        }
                        return Response(
                            status: .ok,
                            headers: [
                                .contentType: "application/gzip",
                                .contentDisposition: "attachment; filename=\"\(modelId.replacingOccurrences(of:"/",with:"-")).tar.gz\"",
                            ],
                            body: body
                        )
                    }
                    Post("/activate-model") { request, _ in
                        let body = try await request.body.collect(upTo: .max)
                        guard let json = try? JSONSerialization.jsonObject(with: Data(buffer: body)) as? [String: String],
                              let modelId = json["modelId"] else {
                            return Response(status: .badRequest, headers: [.contentType: "application/json"],
                                            body: .init(byteBuffer: ByteBuffer(string: "{\"error\":true,\"message\":\"modelId required\"}")))
                        }
                        let result = await ClusterAdminRoutes.shared.activateModel(modelId: modelId)
                        let data = try? JSONSerialization.data(withJSONObject: result)
                        let jsonStr = data.flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
                        return Response(status: .ok, headers: [.contentType: "application/json"],
                                        body: .init(byteBuffer: ByteBuffer(string: jsonStr)))
                    }
                    Post("/deactivate-model") { _, _ in
                        let result = await ClusterAdminRoutes.shared.deactivateModel()
                        let data = try? JSONSerialization.data(withJSONObject: result)
                        let jsonStr = data.flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
                        return Response(status: .ok, headers: [.contentType: "application/json"],
                                        body: .init(byteBuffer: ByteBuffer(string: jsonStr)))
                    }
                    Get("/model-status") { _, _ in
                        let result = ClusterAdminRoutes.shared.modelStatus()
                        let data = try? JSONSerialization.data(withJSONObject: result)
                        let jsonStr = data.flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
                        return Response(status: .ok, headers: [.contentType: "application/json"],
                                        body: .init(byteBuffer: ByteBuffer(string: jsonStr)))
                    }
                }
                RouteGroup("grammar") {
                    Post("/validate") { request, _ in
                        struct GrammarValidateRequest: Codable, Sendable {
                            let type: String
                            let value: String
                        }
                        let body = try await request.body.collect(upTo: .max)
                        let req = try JSONDecoder().decode(GrammarValidateRequest.self, from: body)
                        do {
                            switch req.type {
                            case "regex":
                                _ = try NSRegularExpression(pattern: req.value, options: [])
                                let jsonData = try JSONSerialization.data(withJSONObject: ["valid": true, "type": "regex"] as [String: Any])
                                var headers = HTTPFields()
                                headers[.contentType] = "application/json"
                                return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(data: jsonData)))
                            case "gbnf":
                                let rules = try GBNFParser.parse(req.value)
                                let result: [String: Any] = [
                                    "valid": true,
                                    "type": "gbnf",
                                    "rules": rules.map { ["name": $0.name, "alternatives": $0.alternatives.count] as [String: Any] }
                                ]
                                let jsonData = try JSONSerialization.data(withJSONObject: result)
                                var headers = HTTPFields()
                                headers[.contentType] = "application/json"
                                return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(data: jsonData)))
                            default:
                                let jsonData = try JSONSerialization.data(withJSONObject: ["valid": false, "error": "Unknown grammar type: \(req.type). Use 'regex' or 'gbnf'."] as [String: Any])
                                var headers = HTTPFields()
                                headers[.contentType] = "application/json"
                                return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(data: jsonData)))
                            }
                        } catch {
                            let jsonData = try JSONSerialization.data(withJSONObject: ["valid": false, "error": error.localizedDescription] as [String: Any])
                            var headers = HTTPFields()
                            headers[.contentType] = "application/json"
                            return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(data: jsonData)))
                        }
                    }
                }
                RouteGroup("hf") {
                    Get("/search") { request, _ in
                        do {
                            let query = request.uri.query ?? ""
                            let params = Self.parseQuery(query)
                            let q = params["q"] ?? ""
                            let limit = Int(params["limit"] ?? "50") ?? 50
                            let mlxOnly = params["mlx_only"] == "true"
                            let endpoint = params["endpoint"] ?? params["mirror"]
                            NovaMLXLog.info("[HF][Search] admin request q=\(q) endpoint=\(endpoint ?? "official") mlxOnly=\(mlxOnly) limit=\(limit)")

                            await self.modelManager.fetchCatalog()

                            if !(await self.catalogAllowUnlisted()) {
                                let catalog = self.catalogEntries()
                                let category = params["category"].flatMap(ModelType.init(rawValue:))
                                let localHits = ModelCatalogPolicy.search(
                                    catalog,
                                    query: q,
                                    category: category
                                ).filter { !ModelCatalogPolicy.isIdPattern($0.id) }

                                var models: [HFModelInfo] = localHits.map { entry in
                                    HFModelInfo(
                                        id: entry.id,
                                        author: entry.id.split(separator: "/").first.map(String.init),
                                        tags: entry.tags,
                                        pipelineTag: entry.category.rawValue
                                    )
                                }
                                var seen = Set(models.map(\.id))

                                // Family globs expand via Hub only when the query is about that
                                // family. Hub failures must not hide local catalog hits (e.g. Ornith).
                                if ModelCatalogPolicy.shouldExpandFamilyGlobs(query: q, catalog: catalog) {
                                    do {
                                        let searchService: HuggingFaceService = {
                                            if let ep = endpoint, !ep.isEmpty {
                                                return HuggingFaceService(
                                                    modelDirectory: self.modelManager.modelsDirectory,
                                                    endpoint: ep
                                                )
                                            }
                                            return hf
                                        }()
                                        let hub = try await searchService.searchModels(
                                            query: q,
                                            limit: max(limit, 100),
                                            mlxOnly: false
                                        )
                                        for info in hub.models {
                                            guard seen.insert(info.id).inserted else { continue }
                                            guard ModelCatalogPolicy.isDownloadAllowed(
                                                id: info.id,
                                                catalog: catalog,
                                                allowUnlisted: false
                                            ) else { continue }
                                            if let category,
                                               let match = ModelCatalogPolicy.entry(id: info.id, in: catalog),
                                               match.category != category {
                                                continue
                                            }
                                            models.append(info)
                                        }
                                    } catch {
                                        NovaMLXLog.error("[HF][Search] family glob expand failed: \(error)")
                                    }
                                }

                                let limited = Array(models.prefix(limit))
                                return try Self.jsonResponse(HFSearchResult(models: limited, total: models.count))
                            }

                            let searchService: HuggingFaceService = {
                                if let ep = endpoint, !ep.isEmpty {
                                    return HuggingFaceService(modelDirectory: self.modelManager.modelsDirectory, endpoint: ep)
                                }
                                return hf
                            }()

                            let result = try await searchService.searchModels(query: q, limit: limit, mlxOnly: mlxOnly)
                            // Allow-unlisted mode searches the whole Hub; badge
                            // which results are actually in the verified catalog
                            // so users don't waste downloads on unsupported repos.
                            let catalog = self.catalogEntries()
                            let verifiedIds = Set(
                                catalog.filter { $0.status != .unsupported }.map(\.id))
                            let tagged = HFSearchResult(
                                models: result.models.map { info in
                                    var info = info
                                    info.verified = verifiedIds.contains(info.id)
                                    return info
                                },
                                total: result.total)
                            return try Self.jsonResponse(tagged)
                        } catch {
                            NovaMLXLog.error("HF search failed: \(error)")
                            return try Self.jsonResponse(["error": error.localizedDescription])
                        }
                    }
                    Get("/model-info") { request, _ in
                        do {
                            let query = request.uri.query ?? ""
                            let params = Self.parseQuery(query)
                            guard let repoId = params["repo_id"] else {
                                return try Self.jsonResponse(["error": "repo_id required"], httpStatus: .badRequest)
                            }
                            let endpoint = params["endpoint"] ?? params["mirror"]

                            let infoService: HuggingFaceService = {
                                if let ep = endpoint, !ep.isEmpty {
                                    return HuggingFaceService(modelDirectory: self.modelManager.modelsDirectory, endpoint: ep)
                                }
                                return hf
                            }()

                            let detail = try await infoService.getModelDetail(repoId: repoId)
                            return try Self.jsonResponse(detail)
                        } catch {
                            return try Self.jsonResponse(["error": error.localizedDescription])
                        }
                    }
                    Post("/download") { request, _ in
                        do {
                            let body = try await request.body.collect(upTo: .max)
                            let json = try JSONSerialization.jsonObject(with: body) as? [String: Any] ?? [:]
                            let repoId = json["repo_id"] as? String ?? ""
                            let hfToken = json["hf_token"] as? String
                            let endpoint = json["endpoint"] as? String
                            let generation = (json["generation"] as? Int)
                                ?? (json["generation"] as? Double).map { Int($0) }
                            guard !repoId.isEmpty else {
                                return try Self.jsonResponse(["error": "repo_id required"], httpStatus: .badRequest)
                            }

                            if let refused = await self.refuseUnlistedIfNeeded(id: repoId) { return refused }

                            if let ep = endpoint, !ep.isEmpty {
                                NovaMLXLog.info("[HF] Download request for \(repoId) using custom endpoint: \(ep)")
                            }

                            // Always use the global hf instance so that the created HFDownloadTask
                            // ends up in the activeTasks that GET /admin/api/hf/tasks returns.
                            // The live mirrorEndpoint (if any) is passed down so ModelScope / custom
                            // mirrors still get the correct listing + resolve logic.
                            let catalog = self.catalogEntries()
                            let exact = catalog.first {
                                $0.id == repoId && !ModelCatalogPolicy.isIdPattern($0.id)
                            }
                            let dest: URL
                            do {
                                dest = try NovaMLXPaths.downloadRoot(estimatedBytes: exact?.sizeBytes ?? 0)
                            } catch let storageError as ModelStorageError {
                                NovaMLXLog.error("[HF] Download refused: \(storageError.errorDescription ?? "insufficient storage")")
                                return try Self.jsonResponse(
                                    ["error": storageError.errorDescription ?? "insufficient storage"],
                                    httpStatus: HTTPResponse.Status(code: 507))
                            }
                            let task = try await hf.startDownload(
                                repoId: repoId,
                                hfToken: hfToken,
                                mirrorEndpoint: endpoint,
                                revision: exact?.revision,
                                destinationDirectory: dest,
                                generation: generation
                            )
                            return try Self.jsonResponse(["success": "true", "task_id": task.id] as [String: String])
                        } catch {
                            return try Self.jsonResponse(["error": error.localizedDescription])
                        }
                    }
                    Get("/tasks") { _, _ in
                        let tasks = hf.getTasks()
                        return try Self.jsonResponse(["tasks": tasks])
                    }
                    Post("/cancel") { request, _ in
                        do {
                            let body = try await request.body.collect(upTo: .max)
                            let json = try JSONSerialization.jsonObject(with: body) as? [String: Any] ?? [:]
                            let taskId = json["task_id"] as? String ?? ""
                            let success = hf.cancelTask(id: taskId)
                            return try Self.jsonResponse(["success": success])
                        } catch {
                            return try Self.jsonResponse(["error": error.localizedDescription])
                        }
                    }
                }
                RouteGroup("model-family") {
                    Put("/{modelId}") { request, context in
                        let modelId = try context.parameters.require("modelId")
                        let body = try await request.body.collect(upTo: .max)
                        struct FamilyOverrideRequest: Codable, Sendable {
                            let defaultKVBits: Int?
                            let defaultKVGroupSize: Int?
                            let prefillStepSize: Int?
                            let recommendedContextLength: Int?
                            let repeatLastN: Int?
                        }
                        let req = try JSONDecoder().decode(FamilyOverrideRequest.self, from: body)
                        let opt = ModelFamilyOptimization(
                            defaultKVBits: req.defaultKVBits,
                            defaultKVGroupSize: req.defaultKVGroupSize ?? 64,
                            prefillStepSize: req.prefillStepSize ?? 512,
                            recommendedContextLength: req.recommendedContextLength ?? 4096,
                            repeatLastN: req.repeatLastN ?? 64
                        )
                        ModelFamilyRegistry.shared.setOverride(opt, forModel: modelId)
                        return try Self.jsonResponse(["status": "ok", "model_id": modelId])
                    }
                    Delete("/{modelId}") { request, context in
                        let modelId = try context.parameters.require("modelId")
                        ModelFamilyRegistry.shared.removeOverride(forModel: modelId)
                        return try Self.jsonResponse(["status": "removed", "model_id": modelId])
                    }
                }
                RouteGroup("models") {
                    Get("/{id}/cluster/sync-status") { _, context in
                        let modelId = try context.parameters.require("id")
                        let body = ClusterAdminRoutes.shared.modelSyncStatus(modelId: modelId)
                        let data = try JSONSerialization.data(withJSONObject: body)
                        return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                    }
                }
                RouteGroup("ppl") {
                    Post("/start") { request, context in
                        let body = try await request.body.collect(upTo: .max)
                        let pplReq = try JSONDecoder().decode(PerplexityRequest.self, from: body)
                        let run = try perplexity.startEvaluation(pplReq)
                        return try Self.jsonResponse(run, httpStatus: .accepted)
                    }
                    Get("/status") { _, _ in
                        if let run = perplexity.getActiveRun() {
                            return try Self.jsonResponse(run)
                        }
                        return try Self.jsonResponse(["status": "idle"])
                    }
                    Post("/cancel") { _, _ in
                        perplexity.cancelActiveRun()
                        return try Self.jsonResponse(["status": "cancelled"])
                    }
                }
                RouteGroup("stats") {
                    Post("/clear") { _, _ in
                        inference.engine.resetSessionMetrics()
                        return try Self.jsonResponse(["status": "cleared"])
                    }
                    Post("/clear-alltime") { _, _ in
                        inference.engine.metricsStore.clearAllTime()
                        return try Self.jsonResponse(["status": "cleared"])
                    }
                }
                RouteGroup("turboquant") {
                    Put("/{modelId}") { request, context in
                        let modelId = try context.parameters.require("modelId")
                        let body = try await request.body.collect(upTo: .max)
                        struct TurboQuantRequest: Codable, Sendable {
                            let enabled: Bool
                            let bits: Int?
                            let groupSize: Int?
                            let modelSizeGB: Double?
                            let contextLength: Int?
                            let availableMemoryGB: Double?
                        }
                        let req = try JSONDecoder().decode(TurboQuantRequest.self, from: body)
                        if req.enabled {
                            if let bits = req.bits {
                                let config = TurboQuantService.Config(bits: bits, groupSize: req.groupSize ?? 64)
                                inference.engine.turboQuantService.setConfig(config, forModel: modelId)
                            } else {
                                _ = inference.engine.turboQuantService.autoConfigure(
                                    modelId: modelId,
                                    modelSizeGB: req.modelSizeGB ?? 2.0,
                                    contextLength: req.contextLength ?? 4096,
                                    availableMemoryGB: req.availableMemoryGB ?? 16.0
                                )
                            }
                            return try Self.jsonResponse(["status": "enabled", "model_id": modelId])
                        } else {
                            inference.engine.turboQuantService.removeConfig(forModel: modelId)
                            return try Self.jsonResponse(["status": "disabled", "model_id": modelId])
                        }
                    }
                    Delete("/{modelId}") { request, context in
                        let modelId = try context.parameters.require("modelId")
                        inference.engine.turboQuantService.removeConfig(forModel: modelId)
                        return try Self.jsonResponse(["status": "disabled", "model_id": modelId])
                    }
                }
            }
            RouteGroup("admin/adapters") {
                Get("") { request, _ in
                    let modelId = request.uri.query.flatMap { url in
                        URLComponents(string: "/" + url)?.queryItems?.first(where: { $0.name == "model_id" })?.value
                    }
                    let adapters: [AdapterInfo]
                    if let modelId {
                        adapters = inference.engine.adapterService.listAdapters(for: modelId)
                    } else {
                        adapters = inference.engine.adapterService.listAdapters()
                    }
                    return try Self.jsonResponse(["adapters": adapters])
                }
                Post("/load") { request, _ in
                    struct AdapterLoadRequest: Codable, Sendable {
                        let modelId: String
                        let path: String
                        let name: String?
                    }
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AdapterLoadRequest.self, from: body)

                    guard let container = inference.engine.getContainer(for: req.modelId) else {
                        throw NovaMLXError.modelNotFound(req.modelId)
                    }

                    let adapterURL = URL(fileURLWithPath: req.path)
                    let info = try await inference.engine.adapterService.loadAdapter(
                        from: adapterURL,
                        into: container,
                        name: req.name
                    )
                    return try Self.jsonResponse(info)
                }
                Post("/unload") { request, _ in
                    struct AdapterUnloadRequest: Codable, Sendable {
                        let modelId: String
                        let name: String
                    }
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AdapterUnloadRequest.self, from: body)

                    guard let container = inference.engine.getContainer(for: req.modelId) else {
                        throw NovaMLXError.modelNotFound(req.modelId)
                    }

                    let info = try await inference.engine.adapterService.unloadAdapter(
                        name: req.name,
                        from: container
                    )
                    return try Self.jsonResponse(info)
                }
                Post("/fuse") { request, _ in
                    struct AdapterFuseRequest: Codable, Sendable {
                        let modelId: String
                        let name: String
                    }
                    let body = try await request.body.collect(upTo: .max)
                    let req = try JSONDecoder().decode(AdapterFuseRequest.self, from: body)

                    guard let container = inference.engine.getContainer(for: req.modelId) else {
                        throw NovaMLXError.modelNotFound(req.modelId)
                    }

                    let info = try await inference.engine.adapterService.fuseAdapter(
                        name: req.name,
                        into: container
                    )
                    return try Self.jsonResponse(info)
                }
                Get("/discover") { request, _ in
                    let dir: String? = request.uri.query.flatMap { url in
                        URLComponents(string: "/" + url)?.queryItems?.first(where: { $0.name == "directory" })?.value
                    }
                    let searchDir = dir.map { URL(fileURLWithPath: $0) }
                        ?? NovaMLXPaths.modelsDir
                    let adapters = inference.engine.adapterService.discoverAdapters(in: searchDir)
                    return try Self.jsonResponse(["adapters": adapters])
                }
            }
            RouteGroup("admin/modelfiles") {
                Get("") { _, _ in
                    let files = modelfileMgr.list()
                    return try Self.jsonResponse(files)
                }
                Get("/{name}") { request, context in
                    let name = try context.parameters.require("name")
                    guard let mf = modelfileMgr.get(name) else {
                        throw NovaMLXError.modelNotFound("Modelfile '\(name)' not found")
                    }
                    return try Self.jsonResponse(mf)
                }
                Post("") { request, _ in
                    let body = try await request.body.collect(upTo: .max)
                    let mf = try JSONDecoder().decode(Modelfile.self, from: body)
                    try modelfileMgr.create(mf)
                    return try Self.jsonResponse(mf, httpStatus: .created)
                }
                Put("/{name}") { request, context in
                    let name = try context.parameters.require("name")
                    let body = try await request.body.collect(upTo: .max)
                    var mf = try JSONDecoder().decode(Modelfile.self, from: body)
                    // Force name to match URL parameter to prevent mismatches
                    mf = Modelfile(
                        name: name, baseModel: mf.baseModel,
                        systemPrompt: mf.systemPrompt, parameters: mf.parameters,
                        tools: mf.tools, description: mf.description
                    )
                    try modelfileMgr.update(mf)
                    return try Self.jsonResponse(mf)
                }
                Delete("/{name}") { request, context in
                    let name = try context.parameters.require("name")
                    try modelfileMgr.delete(name)
                    return Response(status: .ok, body: .init(byteBuffer: ByteBuffer(string: "{\"status\":\"deleted\"}")))
                }
            }
            RouteGroup("admin/tokenhub") {
                Get("/providers") { _, _ in
                    let providers = tokenhubMgr.list()
                    return try Self.jsonResponse(providers)
                }
                Post("/providers") { request, _ in
                    let body = try await request.body.collect(upTo: .max)
                    var provider = try JSONDecoder().decode(TokenhubProvider.self, from: Data(buffer: body))
                    // Ensure id is derived from name
                    provider = TokenhubProvider(
                        name: provider.name,
                        endpoint: provider.endpoint,
                        apiKey: provider.apiKey,
                        remoteModel: provider.remoteModel,
                        isEnabled: provider.isEnabled,
                        tags: provider.tags,
                        isFree: provider.isFree
                    )
                    try tokenhubMgr.create(provider)
                    return try Self.jsonResponse(provider, httpStatus: .created)
                }
                Put("/providers/{name}") { request, context in
                    let name = try context.parameters.require("name")
                    let body = try await request.body.collect(upTo: .max)
                    var provider = try JSONDecoder().decode(TokenhubProvider.self, from: Data(buffer: body))
                    provider = TokenhubProvider(
                        name: name,
                        endpoint: provider.endpoint,
                        apiKey: provider.apiKey,
                        remoteModel: provider.remoteModel,
                        isEnabled: provider.isEnabled,
                        tags: provider.tags,
                        isFree: provider.isFree
                    )
                    try tokenhubMgr.update(provider)
                    return try Self.jsonResponse(provider)
                }
                Delete("/providers/{name}") { request, context in
                    let name = try context.parameters.require("name")
                    try tokenhubMgr.delete(name)
                    return Response(status: .ok, body: .init(byteBuffer: ByteBuffer(string: "{\"status\":\"deleted\"}")))
                }
                Post("/test") { request, _ in
                    let body = try await request.body.collect(upTo: .max)
                    var provider = try JSONDecoder().decode(TokenhubProvider.self, from: Data(buffer: body))
                    let backend = CloudBackend.shared
                    let ok = await backend.healthCheck(provider: provider)
                    if ok {
                        provider.lastTestedAt = Date()
                        provider.lastStatus = "ok"
                        if let existing = tokenhubMgr.get(provider.name) {
                            var updated = provider
                            updated = TokenhubProvider(
                                name: existing.name,
                                endpoint: updated.endpoint,
                                apiKey: updated.apiKey,
                                remoteModel: updated.remoteModel,
                                isEnabled: updated.isEnabled
                            )
                            // Preserve test result timestamps
                            _ = try? tokenhubMgr.update(updated)
                        }
                    }
                    struct TestResult: Encodable {
                        let success: Bool
                        let provider: String
                        let endpoint: String
                    }
                    return try Self.jsonResponse(TestResult(
                        success: ok, provider: provider.name, endpoint: provider.endpoint
                    ))
                }
            }
            RouteGroup("admin/keys") {
                Get("") { _, _ in
                    let keys = (try? NovaDB.shared.apiKeyStore.listAsAPIKey()) ?? []
                    let masked: [[String: Any]] = keys.map { key in
                        var usage: [String: Any] = [
                            "totalTokensUsed": key.usage.totalTokensUsed,
                            "totalRequests": key.usage.totalRequests,
                            "dailyTokens": key.usage.periodTokens,
                            "dailyRequests": key.usage.periodRequests,
                        ]
                        if let lastUsed = key.usage.lastUsedAt {
                            usage["lastUsedAt"] = ISO8601DateFormatter().string(from: lastUsed)
                        }
                        var dict: [String: Any] = [
                            "id": key.id,
                            "name": key.name,
                            "keyPrefix": key.keyPrefix,
                            "createdAt": ISO8601DateFormatter().string(from: key.createdAt),
                            "isEnabled": key.isEnabled,
                            "isExpired": key.isExpired,
                            "isActive": key.isActive,
                            "usage": usage,
                        ]
                        if let exp = key.expiresAt { dict["expiresAt"] = ISO8601DateFormatter().string(from: exp) }
                        if let rps = key.rateLimitPerSecond { dict["rateLimitPerSecond"] = rps }
                        if let burst = key.rateLimitBurst { dict["rateLimitBurst"] = burst }
                        if let models = key.allowedModels { dict["allowedModels"] = models }
                        if let endpoints = key.allowedEndpoints { dict["allowedEndpoints"] = endpoints }
                        if let maxTokens = key.maxTokensPerPeriod { dict["maxTokensPerPeriod"] = maxTokens }
                        if let maxRequests = key.maxRequestsPerPeriod { dict["maxRequestsPerPeriod"] = maxRequests }
                        return dict
                    }
                    let data = try JSONSerialization.data(withJSONObject: masked)
                    return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                }
                Post("") { request, _ in
                    let body = try await request.body.collect(upTo: .max)
                    struct CreateKeyRequest: Decodable {
                        let name: String?
                        let rateLimitPerSecond: Double?
                        let rateLimitBurst: Int?
                        let allowedModels: [String]?
                        let allowedEndpoints: [String]?
                        let maxTokensPerPeriod: Int64?
                        let maxRequestsPerPeriod: Int64?
                        let usageResetPeriod: String?
                    }
                    let req = try JSONDecoder().decode(CreateKeyRequest.self, from: body)
                    let name = req.name ?? "API Key"
                    let period: UsageResetPeriod = req.usageResetPeriod.flatMap { UsageResetPeriod(rawValue: $0) } ?? .daily
                    let (record, rawKey) = try NovaDB.shared.apiKeyStore.create(
                        name: name,
                        rateLimitPerSecond: req.rateLimitPerSecond,
                        rateLimitBurst: req.rateLimitBurst,
                        allowedModels: req.allowedModels,
                        allowedEndpoints: req.allowedEndpoints,
                        maxTokensPerPeriod: req.maxTokensPerPeriod,
                        maxRequestsPerPeriod: req.maxRequestsPerPeriod,
                        usageResetPeriod: period.rawValue
                    )
                    let resp: [String: String] = [
                        "id": record.id,
                        "name": record.name,
                        "key": rawKey,
                        "keyPrefix": record.keyPrefix,
                        "createdAt": ISO8601DateFormatter().string(from: record.createdAt),
                    ]
                    return try Self.jsonResponse(resp)
                }
                Get("usage/report") { request, _ in
                    let fromParam = request.uri.queryParameters.get("from")
                    let toParam = request.uri.queryParameters.get("to")
                    guard let (from, to) = Self.parseUsageWindow(from: fromParam, to: toParam) else {
                        throw NovaMLXError.apiError("Invalid usage window: 'from' must be before 'to'")
                    }
                    let report = try NovaDB.shared.apiKeyStore.usageReport(from: from, to: to)
                    return try Self.usageReportJSON(report)
                }
                Get("/{id}") { request, context in
                    guard let id = context.parameters.get("id", as: String.self) else {
                        throw NovaMLXError.apiError("Missing key ID")
                    }
                    guard let key = (try? NovaDB.shared.apiKeyStore.getAsAPIKey(id: id)) ?? nil else {
                        return try Self.jsonResponse(["error": "Key not found"], httpStatus: .notFound)
                    }
                    var usage: [String: Any] = [
                        "totalTokensUsed": key.usage.totalTokensUsed,
                        "totalRequests": key.usage.totalRequests,
                        "periodTokens": key.usage.periodTokens,
                        "periodRequests": key.usage.periodRequests,
                    ]
                    if let lastUsed = key.usage.lastUsedAt {
                        usage["lastUsedAt"] = ISO8601DateFormatter().string(from: lastUsed)
                    }
                    var dict: [String: Any] = [
                        "id": key.id,
                        "name": key.name,
                        "keyPrefix": key.keyPrefix,
                        "createdAt": ISO8601DateFormatter().string(from: key.createdAt),
                        "isEnabled": key.isEnabled,
                        "isExpired": key.isExpired,
                        "isActive": key.isActive,
                        "usage": usage,
                    ]
                    if let exp = key.expiresAt { dict["expiresAt"] = ISO8601DateFormatter().string(from: exp) }
                    if let rps = key.rateLimitPerSecond { dict["rateLimitPerSecond"] = rps }
                    if let burst = key.rateLimitBurst { dict["rateLimitBurst"] = burst }
                    if let models = key.allowedModels { dict["allowedModels"] = models }
                    if let endpoints = key.allowedEndpoints { dict["allowedEndpoints"] = endpoints }
                    if let maxTokens = key.maxTokensPerPeriod { dict["maxTokensPerPeriod"] = maxTokens }
                    if let maxRequests = key.maxRequestsPerPeriod { dict["maxRequestsPerPeriod"] = maxRequests }
                    let data = try JSONSerialization.data(withJSONObject: dict)
                    return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                }
                Put("/{id}") { request, context in
                    guard let id = context.parameters.get("id", as: String.self) else {
                        throw NovaMLXError.apiError("Missing key ID")
                    }
                    let body = try await request.body.collect(upTo: .max)
                    struct UpdateKeyRequest: Decodable {
                        let name: String?
                        let isEnabled: Bool?
                        let expiresAt: String?
                        let rateLimitPerSecond: Double?
                        let rateLimitBurst: Int?
                        let allowedModels: [String]?
                        let allowedEndpoints: [String]?
                        let maxTokensPerPeriod: Int64?
                        let maxRequestsPerPeriod: Int64?
                        let usageResetPeriod: String?
                    }
                    let req = try JSONDecoder().decode(UpdateKeyRequest.self, from: body)
                    try NovaDB.shared.apiKeyStore.update(id: id) { rec in
                        if let name = req.name { rec.name = name }
                        if let isEnabled = req.isEnabled { rec.isEnabled = isEnabled }
                        if let expiresAtStr = req.expiresAt {
                            rec.expiresAt = (expiresAtStr == "never") ? nil : ISO8601DateFormatter().date(from: expiresAtStr)
                        }
                        if let rps = req.rateLimitPerSecond { rec.rateLimitPerSecond = rps }
                        if let burst = req.rateLimitBurst { rec.rateLimitBurst = burst }
                        if let models = req.allowedModels {
                            rec.allowedModels = Self.encodeJSONField(models.isEmpty ? nil : models)
                        }
                        if let endpoints = req.allowedEndpoints {
                            rec.allowedEndpoints = Self.encodeJSONField(endpoints.isEmpty ? nil : endpoints)
                        }
                        if let maxTokens = req.maxTokensPerPeriod { rec.maxTokensPerPeriod = maxTokens }
                        if let maxRequests = req.maxRequestsPerPeriod { rec.maxRequestsPerPeriod = maxRequests }
                        if let periodStr = req.usageResetPeriod {
                            rec.usageResetPeriod = periodStr
                        }
                    }
                    return try Self.jsonResponse(["status": "ok"])
                }
                Delete("/{id}") { request, context in
                    guard let id = context.parameters.get("id", as: String.self) else {
                        throw NovaMLXError.apiError("Missing key ID")
                    }
                    try NovaDB.shared.apiKeyStore.delete(id: id)
                    return try Self.jsonResponse(["status": "ok"])
                }
                Post("/{id}/rotate") { request, context in
                    guard let id = context.parameters.get("id", as: String.self) else {
                        throw NovaMLXError.apiError("Missing key ID")
                    }
                    let (record, rawKey) = try NovaDB.shared.apiKeyStore.rotate(id: id)
                    let resp: [String: String] = [
                        "id": record.id,
                        "key": rawKey,
                        "keyPrefix": record.keyPrefix,
                    ]
                    return try Self.jsonResponse(resp)
                }
                Get("/{id}/usage") { request, context in
                    guard let id = context.parameters.get("id", as: String.self) else {
                        throw NovaMLXError.apiError("Missing key ID")
                    }
                    guard let key = (try? NovaDB.shared.apiKeyStore.getAsAPIKey(id: id)) ?? nil else {
                        return try Self.jsonResponse(["error": "Key not found"], httpStatus: .notFound)
                    }

                    let fromParam = request.uri.queryParameters.get("from")
                    let toParam = request.uri.queryParameters.get("to")

                    if fromParam != nil || toParam != nil {
                        guard let (from, to) = Self.parseUsageWindow(from: fromParam, to: toParam) else {
                            throw NovaMLXError.apiError("Invalid usage window: 'from' must be before 'to'")
                        }
                        let report = try NovaDB.shared.apiKeyStore.usageReport(keyId: id, from: from, to: to)
                        return try Self.usageReportJSON(report)
                    }

                    var usage: [String: Any] = [
                        "totalTokensUsed": key.usage.totalTokensUsed,
                        "totalRequests": key.usage.totalRequests,
                        "periodTokens": key.usage.periodTokens,
                        "periodRequests": key.usage.periodRequests,
                        "perModelTokens": key.usage.perModelTokens,
                    ]
                    if let lastUsed = key.usage.lastUsedAt {
                        usage["lastUsedAt"] = ISO8601DateFormatter().string(from: lastUsed)
                    }
                    let data = try JSONSerialization.data(withJSONObject: usage)
                    return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
                }
            }
        }

        var mainConfig = ApplicationConfiguration(address: .hostname(cfg.host, port: cfg.port))
        if let certPath = cfg.tlsCertPath {
            do {
                let identity = try TSTLSOptions.Identity.p12(filename: certPath, password: cfg.tlsKeyPassword ?? "")
                if let tlsOpts = TSTLSOptions.options(serverIdentity: identity) {
                    mainConfig = ApplicationConfiguration(
                        address: .hostname(cfg.host, port: cfg.port),
                        tlsOptions: tlsOpts
                    )
                    NovaMLXLog.info("TLS enabled for API server")
                }
            } catch {
                NovaMLXLog.error("Failed to load TLS certificate: \(error)")
            }
        }

        let mainApp = Application(
            router: mainRouter,
            configuration: mainConfig,
            logger: Logger(label: "NovaMLX.API")
        )

        // Workers bind admin API to all interfaces so Coordinator can reach them
        let adminHost = (cfg.cluster?.role == "worker") ? "0.0.0.0" : cfg.host
        let adminApp = Application(
            router: adminRouter,
            configuration: .init(address: .hostname(adminHost, port: cfg.adminPort)),
            logger: Logger(label: "NovaMLX.Admin")
        )

        NovaMLXLog.info("NovaMLX API server starting on \(cfg.host):\(cfg.port)\(cfg.isTLSEnabled ? " (TLS)" : "")")
        NovaMLXLog.info("NovaMLX Admin API starting on \(adminHost):\(cfg.adminPort)")

        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask { try await mainApp.run() }
            group.addTask { try await adminApp.run() }
            try await group.next()
            group.cancelAll()
        }
    }


    // MARK: - Per-Request keep_alive

    static func applyKeepAlive(_ keepAlive: KeepAliveValue?, modelId: String, pool: EnginePool) {
        guard let ka = keepAlive else { return }
        pool.applyKeepAlive(modelId: modelId, deadline: ka.deadline())
    }

    // MARK: - API Key Usage Tracking

    /// JSON-encode an optional Encodable value into a String for the store's
    /// JSON-string columns (`allowed_models`, `allowed_endpoints`). Returns nil
    /// for nil input or encode failures. Used by the admin key update route.
    private nonisolated static func encodeJSONField<T: Encodable>(_ value: T?) -> String? {
        guard let value else { return nil }
        guard let data = try? JSONEncoder().encode(value) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func recordTokenUsage(
        request: Request?,
        promptTokens: Int,
        completionTokens: Int,
        model: String? = nil,
        endpoint: String
    ) {
        let total = Int64(promptTokens) + Int64(completionTokens)
        guard total > 0 else { return }
        var keyId: String?
        if let request, let token = extractRequestToken(request),
           let key = (try? NovaDB.shared.apiKeyStore.findAPIKeyByRawToken(token)) ?? nil {
            keyId = key.id
        }
        Task {
            try? NovaDB.shared.apiKeyStore.recordUsage(
                keyId: keyId,
                promptTokens: Int64(promptTokens),
                completionTokens: Int64(completionTokens),
                model: model,
                endpoint: endpoint
            )
        }
    }

    private static func parseUsageWindow(from: String?, to: String?) -> (Date, Date)? {
        let end = APIKeyStore.parseUsageDate(to) ?? Date()
        let start = APIKeyStore.parseUsageDate(from, defaultOffsetDays: -30) ?? end.addingTimeInterval(-30 * 86400)
        guard start < end else { return nil }
        return (start, end)
    }

    private static func usageReportJSON(_ report: UsageReport) throws -> Response {
        let iso = ISO8601DateFormatter()
        var byKey: [[String: Any]] = []
        for entry in report.byKey {
            var item: [String: Any] = [
                "requests": entry.usage.requests,
                "promptTokens": entry.usage.promptTokens,
                "completionTokens": entry.usage.completionTokens,
                "totalTokens": entry.usage.totalTokens,
                "byModel": entry.byModel.map { m in
                    [
                        "model": m.model,
                        "requests": m.usage.requests,
                        "promptTokens": m.usage.promptTokens,
                        "completionTokens": m.usage.completionTokens,
                        "totalTokens": m.usage.totalTokens,
                    ] as [String: Any]
                },
            ]
            if let keyId = entry.keyId { item["keyId"] = keyId }
            if let keyName = entry.keyName { item["keyName"] = keyName }
            byKey.append(item)
        }

        let payload: [String: Any] = [
            "from": iso.string(from: report.from),
            "to": iso.string(from: report.to),
            "total": [
                "requests": report.total.requests,
                "promptTokens": report.total.promptTokens,
                "completionTokens": report.total.completionTokens,
                "totalTokens": report.total.totalTokens,
            ],
            "attributed": [
                "requests": report.attributed.requests,
                "promptTokens": report.attributed.promptTokens,
                "completionTokens": report.attributed.completionTokens,
                "totalTokens": report.attributed.totalTokens,
            ],
            "unattributed": [
                "requests": report.unattributed.requests,
                "promptTokens": report.unattributed.promptTokens,
                "completionTokens": report.unattributed.completionTokens,
                "totalTokens": report.unattributed.totalTokens,
            ],
            "byKey": byKey,
            "byModel": report.byModel.map { m in
                [
                    "model": m.model,
                    "requests": m.usage.requests,
                    "promptTokens": m.usage.promptTokens,
                    "completionTokens": m.usage.completionTokens,
                    "totalTokens": m.usage.totalTokens,
                ] as [String: Any]
            },
            "reconciliation": [
                "attributedTokens": report.attributed.totalTokens,
                "unattributedTokens": report.unattributed.totalTokens,
                "sumMatchesTotal": report.attributed.totalTokens + report.unattributed.totalTokens == report.total.totalTokens,
            ],
        ]
        let data = try JSONSerialization.data(withJSONObject: payload)
        return Response(status: .ok, headers: [.contentType: "application/json"], body: .init(byteBuffer: ByteBuffer(data: data)))
    }

    private func catalogAllowUnlisted() async -> Bool {
        await NovaMLXConfiguration.shared.serverConfig.allowUnlistedDownloads
    }

    private func catalogEntries() -> [CatalogEntry] {
        modelManager.catalogStore.models
    }

    private func refuseUnlistedIfNeeded(id: String) async -> Response? {
        await modelManager.fetchCatalog()
        let allowed = ModelCatalogPolicy.isDownloadAllowed(
            id: id,
            catalog: catalogEntries(),
            allowUnlisted: await catalogAllowUnlisted()
        )
        guard allowed else {
            return try? Self.jsonResponse(
                ["error": ModelCatalogPolicy.refuseMessage(id: id)],
                httpStatus: .forbidden
            )
        }
        return nil
    }

    /// Prefix-allowed (or Advanced) ids are not pre-registered from the catalog
    /// file — register them on first download so `/admin/models/download` works.
    private func ensureRegisteredForAllowedDownload(id: String) async {
        if modelManager.getRecord(id) != nil { return }
        let catalog = catalogEntries()
        guard ModelCatalogPolicy.isDownloadAllowed(
            id: id,
            catalog: catalog,
            allowUnlisted: await catalogAllowUnlisted()
        ) else { return }
        let match = ModelCatalogPolicy.entry(id: id, in: catalog)
        let remoteURL: String
        if let match, !ModelCatalogPolicy.isIdPattern(match.id) {
            remoteURL = match.url
        } else {
            remoteURL = "https://huggingface.co/\(id)"
        }
        modelManager.register(
            id: id,
            family: match?.family ?? .other,
            modelType: match?.category ?? .llm,
            remoteURL: remoteURL
        )
    }

    private static func extractRequestToken(_ request: Request) -> String? {
        let authHeader = request.headers[.authorization]
        if let authHeader, authHeader.hasPrefix("Bearer ") {
            return String(authHeader.dropFirst(7))
        }
        return request.headers[HTTPField.Name("x-api-key")!]
    }



    static func acceleratorPromptInfo(_ prompt: AcceleratorPrompt?) -> AcceleratorPromptInfo? {
        guard let prompt, !prompt.options.isEmpty else { return nil }
        return AcceleratorPromptInfo(
            mainModelId: prompt.mainModelId,
            options: prompt.options.map {
                AcceleratorPromptInfo.Option(
                    acceleratorId: $0.acceleratorId,
                    kind: $0.kind,
                    displayName: $0.displayName,
                    reason: $0.reason,
                    estimatedSizeMB: $0.estimatedSizeMB
                )
            },
            autoAttachedId: prompt.autoAttachedId
        )
    }

    static func jsonResponse<T: Encodable>(_ value: T) throws -> Response {
        try jsonResponse(value, httpStatus: .ok)
    }

    /// Convert a stream Token's logprob data to OpenAI response format.
    /// Populates `bytes` with UTF-8 byte values per OpenAI spec.
    static func tokenToLogprobEntry(_ token: Token) -> OpenAILogprobEntry? {
        guard let logprob = token.logprob else { return nil }
        let topEntries: [OpenAITopLogprob] = (token.topLogprobs ?? []).map { tp in
            OpenAITopLogprob(
                token: tp.tokenText,
                logprob: tp.logprob,
                bytes: tp.tokenText.utf8.map(Int.init)
            )
        }
        return OpenAILogprobEntry(
            token: token.text,
            logprob: logprob,
            bytes: token.text.utf8.map(Int.init),
            topLogprobs: topEntries
        )
    }

    /// Build `OpenAILogprobs` from a collection of tokens with logprob data.
    static func buildLogprobs(from tokens: [Token]) -> OpenAILogprobs? {
        let entries = tokens.compactMap { tokenToLogprobEntry($0) }
        guard !entries.isEmpty else { return nil }
        return OpenAILogprobs(content: entries)
    }

    static func jsonResponse<T: Encodable>(_ value: T, httpStatus: HTTPResponse.Status) throws -> Response {
        let data = try JSONEncoder().encode(value)
        return Response(
            status: httpStatus,
            headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: data))
        )
    }

}
