import Foundation
import Hummingbird
import NovaMLXCore
import Testing

@testable import NovaMLXAPI

/// An unknown route is thrown as `HTTPError(.notFound)`; it used to come back
/// as a 500 "Hummingbird.HTTPError error 1".
@Suite("Error middleware status")
struct ErrorStatusTests {
    @Test("A not-found route error keeps its 404")
    func notFound() {
        let status = NovaMLXErrorMiddleware.responseStatus(for: HTTPError(.notFound, message: "no route"))
        #expect(status == .notFound)
    }

    @Test("Other HTTP errors keep their status; plain errors have none")
    func otherStatuses() {
        #expect(NovaMLXErrorMiddleware.responseStatus(for: HTTPError(.badRequest)) == .badRequest)
        #expect(NovaMLXErrorMiddleware.responseStatus(for: NovaMLXError.inferenceFailed("x")) == nil)
    }
}
