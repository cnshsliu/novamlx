import XCTest
@testable import NovaMLXCore

/// The MTP switch as the UI and Spec Boost report it. Must agree with the
/// engine's request route (`Qwen4MtpRoutingTests`).
final class NativeMtpPolicyTests: XCTestCase {
    func testOrdinaryHeadIsOnWhileUnset() {
        XCTAssertTrue(NativeMtpPolicy.enabled(setting: nil, optIn: false))
        XCTAssertTrue(NativeMtpPolicy.enabled(setting: true, optIn: false))
        XCTAssertFalse(NativeMtpPolicy.enabled(setting: false, optIn: false))
    }

    func testOptInHeadIsOffWhileUnset() {
        XCTAssertFalse(NativeMtpPolicy.enabled(setting: nil, optIn: true))
        XCTAssertTrue(NativeMtpPolicy.enabled(setting: true, optIn: true))
        XCTAssertFalse(NativeMtpPolicy.enabled(setting: false, optIn: true))
    }
}
