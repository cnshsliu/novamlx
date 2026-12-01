import MLXNN

/// Callbacks MLXNN's Linear and SwitchLinear invoke on every call. This is the
/// same `TierHooks` the layers read: a separate NovaMLX declaration used to
/// shadow MLXNN's here, so the installer wrote hooks nothing ever called and
/// the lazy shard loads only ran where a model called the hook itself (DeepSeek
/// V4). Every other TIE model, Ling included, kept its random init.
public typealias TierHooks = MLXNN.TierHooks
