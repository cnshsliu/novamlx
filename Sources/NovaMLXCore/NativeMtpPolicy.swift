import Foundation

/// Whether a model's native MTP head is used when the `native_mtp` switch is
/// unset.
public enum NativeMtpPolicy {
    /// The effective switch. Every model is on unless switched off, except
    /// opt-in heads (`optIn == true`), which are off unless switched on.
    ///
    /// An opt-in head's block verify costs ~2 decode steps per round and prose
    /// prompts accept too little to pay for it. Today that is Qwen4-35B-A3B with
    /// its `mtp.*` head: the engine marks the loaded container
    /// `nativeMtpOptIn`, and `Qwen4MtpRouting` sends only explicit
    /// `use_mtp` / `native_mtp: true` requests to the head. The UI switch and
    /// the Spec Boost status read the same rule through here, so they show
    /// "off" for that model while the switch is unset.
    public static func enabled(setting: Bool?, optIn: Bool) -> Bool {
        optIn ? setting == true : setting != false
    }
}
