import SwiftUI
import NovaMLXCore
import NovaMLXEngine
import NovaMLXInference
import NovaMLXModelManager
import NovaMLXUtils

enum MemoryLimitMode: String, CaseIterable {
    case auto
    case disabled
    case percent
    case fixed
}

struct SettingsPageView: View {
    @ObservedObject var appState: MenuBarAppState
    let inferenceService: InferenceService
    let modelManager: ModelManager
    let memory: SettingsPageMemory
    @EnvironmentObject var l10n: L10n

    @State private var turboQuantConfigs: [String: TQConfig] = [:]
    @State private var sessions: [SessionInfo] = []
    @State private var cacheStats: [String: String] = [:]
    @State private var cliInstalled: Bool = false
    @State private var cliInstallMessage: String? = nil

    // tknet.ai
    @State private var tknetApiKey: String = ""
    @State private var tknetApiKeyVerified: Bool = false
    @State private var tknetVerifyMessage: String? = nil
    @State private var tknetVerifying: Bool = false
    @State private var tknetApiKeyVisible: Bool = false

    // Config editor state
    @State private var isEditing = false
    @State private var cfgHost = "127.0.0.1"
    @State private var cfgPort = 6590
    @State private var cfgAdminPort = 6591
    @State private var cfgApiKeys = ""
    @State private var cfgMaxConcurrent = 16
    @State private var cfgTimeout = 300
    @State private var cfgMaxBodyMB = 100.0
    @State private var cfgDefaultModel = ""
    @State private var cfgMaxProcessMemory = "auto"
    @State private var memoryLimitMode: MemoryLimitMode = .auto
    @State private var memoryLimitPercent: Double = 70
    @State private var memoryLimitValue: Double = 24
    @State private var memoryLimitUnit = "GB"
    @State private var cfgSaveMessage: String? = nil
    @State private var cfgHasUnsavedChanges = false

    // Cluster
    @State private var clusterEnabled = false
    @State private var clusterRole = "coordinator"
    @State private var clusterHost = ""
    @State private var clusterPort = 6591
    @State private var clusterStrategy = "minNodes"
    @State private var clusterMinLayers = 32
    @State private var clusterTransport = "tcp"
    @State private var clusterWorkers: [[String: Any]] = []


    var body: some View {
        ScrollView {
            VStack(spacing: 20) {
                serverConfigSection
                if clusterEnabled || appState.clusterEnabled {
                    clusterSection
                }
                cliSection
                tknetConfigSection
                languageSection
                turboQuantSection
                sessionsSection
                aboutSection
            }
            .padding(24)
        }
    }

    // MARK: - Server Config

    private var serverConfigSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionHeader(l10n.tr("settings.server"), icon: "server.rack")

            if isEditing {
                configEditorPanel
            } else {
                settingsRow(l10n.tr("settings.inferenceApi"), value: "http://127.0.0.1:\(String(appState.serverPort))")
                settingsRow(l10n.tr("settings.adminApi"), value: "http://127.0.0.1:\(String(appState.adminPort))")

                configPathRow
                resourceLimitSliders
                exclusiveAutoUnloadToggle
            }

            // Bottom action bar
            HStack {
                if isEditing {
                    if let msg = cfgSaveMessage {
                        Text(msg)
                            .font(.system(size: 11))
                            .foregroundColor(msg.contains("Error") ? .red : NovaTheme.Colors.statusOK)
                    }
                    Spacer()
                    Button(l10n.tr("settings.reset")) {
                        loadCurrentConfig()
                        cfgSaveMessage = nil
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button(l10n.tr("settings.cancel")) {
                        loadCurrentConfig()
                        isEditing = false
                        cfgSaveMessage = nil
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button(l10n.tr("settings.save")) {
                        saveConfig()
                        if cfgSaveMessage == nil || !cfgSaveMessage!.contains("Error") {
                            isEditing = false
                        }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button("Save & Restart") {
                        saveConfig()
                        restartApp()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                } else {
                    Spacer()

                    Button(l10n.tr("settings.openConfig")) {
                        NSWorkspace.shared.open(NovaMLXPaths.configFile)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button(l10n.tr("settings.editConfig")) {
                        loadCurrentConfig()
                        cfgSaveMessage = nil
                        withAnimation(.easeInOut(duration: 0.15)) { isEditing = true }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button("Restart") {
                        if cfgHasUnsavedChanges { saveConfig() }
                        restartApp()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }
        }
        .padding(16)
        .sectionCard()
        .task {
            if memory.captured && memory.isEditing {
                applyCapturedSettings()
            } else {
                loadCurrentConfig()
            }
            if memory.captured {
                tknetApiKey = memory.tknetApiKey
            } else {
                loadTknetApiKey()
            }
        }
        .onDisappear { captureSettings() }
    }

    private var configPathRow: some View {
        let configPath = NovaMLXPaths.configFile.path

        return VStack(spacing: 0) {
            HStack {
                Text(l10n.tr("settings.configFile")).font(.system(size: 13)).foregroundColor(.secondary)
                Spacer()
                Text(configPath)
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundColor(NovaTheme.Colors.accent)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .onTapGesture {
                        NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: NovaMLXPaths.configFile.deletingLastPathComponent().path)
                    }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)

            Divider().padding(.horizontal, 12)
            modelDirsEditor
            moveModelsPanelSection
        }
    }

    // MARK: - Model Storage Directories

    @State private var modelDirs: [String] = []
    @State private var modelDirsDirty = false
    @State private var modelDirsMessage: String?
    @State private var showMoveModelsSheet = false

    private var modelDirsEditor: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(l10n.tr("settings.modelsPath"))
                    .font(.system(size: 13)).foregroundColor(.secondary)
                Spacer()
                Button {
                    withAnimation { showMoveModelsSheet.toggle() }
                } label: {
                    Label(showMoveModelsSheet ? "Hide Move Models" : "Move Models…",
                          systemImage: "arrow.left.arrow.right")
                        .font(.system(size: 11))
                }
                .buttonStyle(.borderless)
                .help("Move models between storage directories")
                Button {
                    addModelDir()
                } label: {
                    Image(systemName: "plus.circle")
                }
                .buttonStyle(.borderless)
                .help("Add a storage directory")
            }
            .padding(.horizontal, 12)
            .padding(.top, 6)

            ForEach(Array(modelDirs.enumerated()), id: \.element) { index, path in
                HStack(spacing: 6) {
                    Text("\(index + 1).")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.secondary)
                        .frame(width: 18, alignment: .trailing)
                    Text(path)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundColor(NovaTheme.Colors.accent)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .onTapGesture {
                            NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: path)
                        }
                    Spacer()
                    if let status = modelDirStatuses.first(where: { $0.path == path }) {
                        Text(modelDirStatusLabel(status))
                            .font(.system(size: 10))
                            .foregroundColor(status.mounted && status.writable ? .secondary : .orange)
                    }
                    Button {
                        moveModelDir(index, by: -1)
                    } label: {
                        Image(systemName: "arrow.up")
                    }
                    .buttonStyle(.borderless)
                    .disabled(index == 0)
                    Button {
                        moveModelDir(index, by: 1)
                    } label: {
                        Image(systemName: "arrow.down")
                    }
                    .buttonStyle(.borderless)
                    .disabled(index == modelDirs.count - 1)
                    Button {
                        modelDirs.remove(at: index)
                        modelDirsDirty = true
                    } label: {
                        Image(systemName: "minus.circle")
                    }
                    .buttonStyle(.borderless)
                    .disabled(modelDirs.count <= 1)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 2)
            }

            HStack {
                if let msg = modelDirsMessage {
                    Text(msg)
                        .font(.system(size: 11))
                        .foregroundColor(msg.hasPrefix("Error") ? .red : NovaTheme.Colors.statusOK)
                }
                Spacer()
                if modelDirsDirty {
                    Button(l10n.tr("settings.cancel")) {
                        loadModelDirs()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    Button(l10n.tr("settings.save")) {
                        applyModelDirs()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(modelDirs.isEmpty)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 4)
        }
        .onAppear { loadModelDirs() }
    }

    /// Inline two-pane move/delete panel, expanded under the dirs list.
    @ViewBuilder private var moveModelsPanelSection: some View {
        if showMoveModelsSheet {
            MoveModelsPanel(
                modelManager: modelManager,
                isModelLoaded: { id in inferenceService.isModelLoaded(id) }
            )
        }
    }

    private var modelDirStatuses: [NovaMLXPaths.ModelDirStatus] {
        NovaMLXPaths.modelDirStatuses()
    }

    private func modelDirStatusLabel(_ status: NovaMLXPaths.ModelDirStatus) -> String {
        if !status.mounted { return "not mounted" }
        if !status.exists { return "not created" }
        if !status.writable { return "read-only" }
        guard let free = status.freeBytes else { return "" }
        let fmt = ByteCountFormatter.string(fromByteCount: Int64(free), countStyle: .file)
        return "\(fmt) free"
    }

    private func loadModelDirs() {
        modelDirs = NovaMLXPaths.configuredModelsDirs.map(\.path)
        modelDirsDirty = false
        modelDirsMessage = nil
    }

    private func moveModelDir(_ index: Int, by delta: Int) {
        let target = index + delta
        guard modelDirs.indices.contains(index), modelDirs.indices.contains(target) else { return }
        modelDirs.swapAt(index, target)
        modelDirsDirty = true
    }

    private func addModelDir() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Choose"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if !modelDirs.contains(url.path) {
            modelDirs.append(url.path)
            modelDirsDirty = true
        }
    }

    private func applyModelDirs() {
        do {
            try NovaMLXPaths.setModelsDirs(modelDirs)
            let ordered = NovaMLXPaths.configuredModelsDirs
            if let primary = ordered.first {
                modelManager.updateDirectories(primary: primary, extras: Array(ordered.dropFirst()))
            }
            Task { await modelManager.refreshModelCaches() }
            modelDirs = ordered.map(\.path)
            modelDirsDirty = false
            modelDirsMessage = "Saved."
        } catch {
            modelDirsMessage = "Error: \(error.localizedDescription)"
        }
    }

    private var resourceLimitSliders: some View {
        let phys = ProcessInfo.processInfo.physicalMemory
        let minGB = ResourceLimits.sliderMinGB()
        let maxGB = ResourceLimits.sliderMaxGB(physicalRAM: phys)
        let chatCount = appState.loadedModels.filter {
            !ResourceLimits.isCompanionDraftModelId($0) && !inferenceService.isHostSideLoaded($0)
        }.count
        return VStack(alignment: .leading, spacing: 10) {
            Divider().padding(.bottom, 4)

            resourceSliderRow(
                title: l10n.tr("settings.gpuLimit"),
                caption: l10n.tr("settings.gpuLimitCaption"),
                value: $appState.gpuLimitGB,
                isAuto: $appState.gpuLimitIsAuto,
                range: minGB...min(maxGB, appState.ramLimitGB)
            )

            resourceSliderRow(
                title: l10n.tr("settings.ramLimit"),
                caption: l10n.tr("settings.ramLimitCaption"),
                value: $appState.ramLimitGB,
                isAuto: $appState.ramLimitIsAuto,
                range: minGB...maxGB
            )

            Text(chatCount <= 1
                 ? l10n.tr("settings.resourceAutoExclusiveCaption")
                 : l10n.tr("settings.resourceSharedCaption"))
                .font(.system(size: 11))
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .onChange(of: appState.ramLimitGB) {
            if appState.gpuLimitGB > appState.ramLimitGB {
                appState.gpuLimitGB = appState.ramLimitGB
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    private var exclusiveAutoUnloadToggle: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle(isOn: $appState.exclusiveAutoUnload) {
                Text(l10n.tr("settings.exclusiveAutoUnload"))
                    .font(.system(size: 13))
            }
            .toggleStyle(.switch)
            .controlSize(.small)
            .onChange(of: appState.exclusiveAutoUnload) { _, enabled in
                Task { await appState.setExclusiveAutoUnload(enabled) }
            }
            Text(l10n.tr("settings.exclusiveAutoUnloadCaption"))
                .font(.system(size: 11))
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 4)
    }

    private func resourceSliderRow(
        title: String,
        caption: String,
        value: Binding<Double>,
        isAuto: Binding<Bool>,
        range: ClosedRange<Double>
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                    .font(.system(size: 13))
                Spacer()
                if isAuto.wrappedValue {
                    Text(l10n.tr("settings.resourceAuto"))
                        .font(.system(size: 11, weight: .medium))
                        .foregroundColor(.secondary)
                }
                Text("\(Int(value.wrappedValue.rounded())) GB")
                    .font(.system(size: 12).monospacedDigit())
                    .foregroundColor(.secondary)
            }
            Slider(value: value, in: range, step: 1) { editing in
                if editing {
                    isAuto.wrappedValue = false
                } else {
                    Task { await appState.persistSliderLimits(inferenceService: inferenceService) }
                }
            }
            HStack {
                Button(l10n.tr("settings.resourceAuto")) {
                    isAuto.wrappedValue = true
                    Task { await appState.persistSliderLimits(inferenceService: inferenceService) }
                }
                .buttonStyle(.borderless)
                .font(.system(size: 11))
                .disabled(isAuto.wrappedValue)
                Spacer()
            }
            Text(caption)
                .font(.system(size: 11))
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var configEditorPanel: some View {
        VStack(spacing: 10) {
            Text(l10n.tr("settings.serverConfig"))
                .font(.system(size: 12, weight: .semibold))
                .foregroundColor(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)

            HStack(spacing: 12) {
                configField(l10n.tr("settings.host"), text: $cfgHost, width: 140, placeholder: l10n.tr("settings.hostPlaceholder"))
                configFieldInt(l10n.tr("settings.port"), value: $cfgPort, width: 80, range: 1...65535)
                configFieldInt(l10n.tr("settings.adminPort"), value: $cfgAdminPort, width: 80, range: 1...65535)
            }

            HStack(spacing: 12) {
                configFieldInt(l10n.tr("settings.maxConcurrent"), value: $cfgMaxConcurrent, width: 80, range: 1...128)
                configFieldInt(l10n.tr("settings.timeout"), value: $cfgTimeout, width: 80, range: 10...3600)
                configFieldDouble(l10n.tr("settings.maxBody"), value: $cfgMaxBodyMB, width: 100, range: 1...1024)
            }

            HStack(spacing: 12) {
                configField(l10n.tr("settings.defaultModel"), text: $cfgDefaultModel, width: nil, placeholder: l10n.tr("settings.modelPlaceholder"))
            }
        }
    }


    private func configField(_ label: String, text: Binding<String>, width: CGFloat?, placeholder: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.system(size: 11)).foregroundColor(.secondary)
            TextField(placeholder, text: text)
                .textFieldStyle(.roundedBorder)
                .font(.system(size: 12))
                .frame(width: width)
        }
    }

    private func configFieldInt(_ label: String, value: Binding<Int>, width: CGFloat, range: ClosedRange<Int>) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.system(size: 11)).foregroundColor(.secondary)
            TextField("", value: value, format: .number)
                .textFieldStyle(.roundedBorder)
                .font(.system(size: 12))
                .frame(width: width)
        }
    }

    private func configFieldDouble(_ label: String, value: Binding<Double>, width: CGFloat, range: ClosedRange<Double>) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.system(size: 11)).foregroundColor(.secondary)
            TextField("", value: value, format: .number)
                .textFieldStyle(.roundedBorder)
                .font(.system(size: 12))
                .frame(width: width)
        }
    }

    private func parseMemoryLimitString(_ raw: String) {
        let trimmed = raw.trimmingCharacters(in: .whitespaces).lowercased()
        switch trimmed {
        case "auto":
            memoryLimitMode = .auto
        case "disabled", "none", "off":
            memoryLimitMode = .disabled
        default:
            if trimmed.hasSuffix("%"), let p = Double(trimmed.dropLast()) {
                memoryLimitMode = .percent
                memoryLimitPercent = min(max(p, 10), 90)
            } else if trimmed.hasSuffix("gb"), let v = Double(trimmed.dropLast(2)) {
                memoryLimitMode = .fixed
                memoryLimitValue = v
                memoryLimitUnit = "GB"
            } else if trimmed.hasSuffix("mb"), let v = Double(trimmed.dropLast(2)) {
                memoryLimitMode = .fixed
                memoryLimitValue = v
                memoryLimitUnit = "MB"
            } else {
                memoryLimitMode = .auto
            }
        }
    }

    private func restartApp() {
        guard let bundleURL = Bundle.main.executableURL?.deletingLastPathComponent().deletingLastPathComponent() else {
            // Fallback: just open the app bundle
            if let appURL = Bundle.main.bundleURL.path.hasSuffix(".app") ? URL(fileURLWithPath: Bundle.main.bundleURL.path) : nil {
                NSWorkspace.shared.open(appURL)
            }
            exit(0)
        }
        // Launch new instance from the app bundle
        let appPath: String
        if Bundle.main.bundleURL.path.hasSuffix(".app") {
            appPath = Bundle.main.bundleURL.path
        } else {
            // Running from CLI, just re-exec
            appPath = bundleURL.path
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        process.arguments = [appPath]
        try? process.run()
        exit(0)
    }

    // MARK: - tknet.ai

    private func verifyAndFetchTknetModels() async {
        tknetVerifying = true
        tknetVerifyMessage = nil
        tknetApiKeyVerified = false

        do {
            let trimmedApiKey = tknetApiKey.trimmingCharacters(in: .whitespacesAndNewlines)

            let isValid = await CloudBackend.shared.verifySettingsApiKey(apiKey: trimmedApiKey)
            if !isValid {
                tknetVerifyMessage = l10n.tr("settings.tknet.invalidKey")
                tknetVerifying = false
                return
            }

            let models = await CloudBackend.shared.fetchTknetModels(apiKey: trimmedApiKey)

            if models.isEmpty {
                tknetVerifyMessage = l10n.tr("settings.tknet.noModels")
                tknetVerifying = false
                return
            }

            try TokenhubManager.shared.provisionTknetProviders(remoteModels: models)
            try TokenhubManager.shared.saveTknetApiKey(trimmedApiKey)

            tknetApiKeyVerified = true
            tknetVerifyMessage = l10n.tr("settings.tknet.success", models.count)
        } catch {
            tknetVerifyMessage = "Error: \(error.localizedDescription)"
        }

        tknetVerifying = false
    }

    private func captureSettings() {
        memory.captured = true
        memory.isEditing = isEditing
        memory.cfgHost = cfgHost
        memory.cfgPort = cfgPort
        memory.cfgAdminPort = cfgAdminPort
        memory.cfgApiKeys = cfgApiKeys
        memory.cfgMaxConcurrent = cfgMaxConcurrent
        memory.cfgTimeout = cfgTimeout
        memory.cfgMaxBodyMB = cfgMaxBodyMB
        memory.cfgDefaultModel = cfgDefaultModel
        memory.cfgMaxProcessMemory = cfgMaxProcessMemory
        memory.memoryLimitMode = memoryLimitMode
        memory.memoryLimitPercent = memoryLimitPercent
        memory.memoryLimitValue = memoryLimitValue
        memory.memoryLimitUnit = memoryLimitUnit
        memory.cfgHasUnsavedChanges = cfgHasUnsavedChanges
        memory.clusterEnabled = clusterEnabled
        memory.clusterRole = clusterRole
        memory.clusterHost = clusterHost
        memory.clusterPort = clusterPort
        memory.clusterStrategy = clusterStrategy
        memory.clusterMinLayers = clusterMinLayers
        memory.clusterTransport = clusterTransport
        memory.tknetApiKey = tknetApiKey
    }

    private func applyCapturedSettings() {
        isEditing = memory.isEditing
        cfgHost = memory.cfgHost
        cfgPort = memory.cfgPort
        cfgAdminPort = memory.cfgAdminPort
        cfgApiKeys = memory.cfgApiKeys
        cfgMaxConcurrent = memory.cfgMaxConcurrent
        cfgTimeout = memory.cfgTimeout
        cfgMaxBodyMB = memory.cfgMaxBodyMB
        cfgDefaultModel = memory.cfgDefaultModel
        cfgMaxProcessMemory = memory.cfgMaxProcessMemory
        memoryLimitMode = memory.memoryLimitMode
        memoryLimitPercent = memory.memoryLimitPercent
        memoryLimitValue = memory.memoryLimitValue
        memoryLimitUnit = memory.memoryLimitUnit
        cfgHasUnsavedChanges = memory.cfgHasUnsavedChanges
        clusterEnabled = memory.clusterEnabled
        clusterRole = memory.clusterRole
        clusterHost = memory.clusterHost
        clusterPort = memory.clusterPort
        clusterStrategy = memory.clusterStrategy
        clusterMinLayers = memory.clusterMinLayers
        clusterTransport = memory.clusterTransport
    }

    private func loadTknetApiKey() {
        Task {
            let apiKey = TokenhubManager.shared.loadTknetApiKeyFromSettings()
            await MainActor.run {
                tknetApiKey = apiKey ?? ""
                tknetApiKeyVerified = (apiKey != nil && !apiKey!.isEmpty)
            }
        }
    }

    private func loadCurrentConfig() {
        let configPath = NovaMLXPaths.configFile

        guard let data = try? Data(contentsOf: configPath),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }

        if let server = json["server"] as? [String: Any] {
            cfgHost = server["host"] as? String ?? "127.0.0.1"
            cfgPort = server["port"] as? Int ?? 6590
            cfgAdminPort = server["adminPort"] as? Int ?? 6591
            cfgMaxConcurrent = server["maxConcurrentRequests"] as? Int ?? 16
            cfgTimeout = server["requestTimeout"] as? Int ?? 300
            cfgMaxBodyMB = server["maxRequestSizeMB"] as? Double ?? 100.0
            cfgMaxProcessMemory = server["maxProcessMemory"] as? String ?? "auto"
            parseMemoryLimitString(cfgMaxProcessMemory)
            if let keys = server["apiKeys"] as? [String] {
                cfgApiKeys = keys.joined(separator: "\n")
            }

            // Cluster settings — nested inside server dict
            if let cluster = server["cluster"] as? [String: Any] {
                clusterEnabled = true
                clusterRole = cluster["role"] as? String ?? "coordinator"
                clusterHost = cluster["coordinatorHost"] as? String ?? ""
                clusterPort = cluster["coordinatorPort"] as? Int ?? 6591
                clusterStrategy = cluster["strategy"] as? String ?? "minNodes"
                clusterMinLayers = cluster["minLayersPerShard"] as? Int ?? 32
                clusterTransport = cluster["transport"] as? String ?? "tcp"
            } else {
                clusterEnabled = false
            }
        }
        cfgDefaultModel = json["defaultModel"] as? String ?? ""
        if let rootKeys = json["apiKeys"] as? [String], !rootKeys.isEmpty {
        } else if let rootKeys = json["apiKeys"] as? [String] {
            cfgApiKeys = rootKeys.joined(separator: "\n")
        }

        cfgSaveMessage = nil
        cfgHasUnsavedChanges = false
    }

    private func saveConfig() {
        guard cfgPort > 0 && cfgPort <= 65535 else {
            cfgSaveMessage = l10n.tr("settings.portError")
            return
        }
        guard cfgAdminPort > 0 && cfgAdminPort <= 65535 else {
            cfgSaveMessage = l10n.tr("settings.adminPortError")
            return
        }
        guard cfgPort != cfgAdminPort else {
            cfgSaveMessage = l10n.tr("settings.portConflict")
            return
        }
        guard cfgMaxConcurrent > 0 else {
            cfgSaveMessage = l10n.tr("settings.concurrentError")
            return
        }

        var serverDict: [String: Any] = [
            "host": cfgHost,
            "port": cfgPort,
            "adminPort": cfgAdminPort,
            "maxConcurrentRequests": cfgMaxConcurrent,
            "requestTimeout": cfgTimeout,
            "maxRequestSizeMB": cfgMaxBodyMB,
            "maxProcessMemory": appState.ramLimitIsAuto ? "auto" : ResourceLimits.formatGB(appState.ramLimitGB),
            "maxGpuMemory": appState.gpuLimitIsAuto ? "auto" : ResourceLimits.formatGB(min(appState.gpuLimitGB, appState.ramLimitGB))
        ]

        // Cluster settings — nested inside server dict so ServerConfig.Codable can decode it
        if clusterEnabled {
            var clusterDict: [String: Any] = ["role": clusterRole]
            if clusterRole == "worker" && !clusterHost.isEmpty {
                clusterDict["coordinatorHost"] = clusterHost
            }
            clusterDict["coordinatorPort"] = clusterPort
            if clusterStrategy != "minNodes" {
                clusterDict["strategy"] = clusterStrategy
            }
            if clusterMinLayers != 32 {
                clusterDict["minLayersPerShard"] = clusterMinLayers
            }
            if clusterTransport != "tcp" {
                clusterDict["transport"] = clusterTransport
            }
            serverDict["cluster"] = clusterDict
        }

        var configDict: [String: Any] = ["server": serverDict]
        if !cfgDefaultModel.isEmpty {
            configDict["defaultModel"] = cfgDefaultModel
        }

        // Preserve existing keys we don't manage (modelsDirectory, huggingfaceEndpoint, etc.)
        let configPath = NovaMLXPaths.configFile
        if let existingData = try? Data(contentsOf: configPath),
           let existing = try? JSONSerialization.jsonObject(with: existingData) as? [String: Any] {
            for (key, value) in existing where configDict[key] == nil {
                configDict[key] = value
            }
        }

        do {
            let data = try JSONSerialization.data(withJSONObject: configDict, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: configPath, options: .atomic)
            cfgSaveMessage = l10n.tr("settings.savedRestart")
            cfgHasUnsavedChanges = false

            Task {
                let config = NovaMLXConfiguration.shared
                let current = await config.serverConfig
                let clusterSettings: ServerConfig.ClusterSettings? = clusterEnabled
                    ? ServerConfig.ClusterSettings(
                        role: clusterRole,
                        coordinatorHost: clusterRole == "worker" ? clusterHost : nil,
                        coordinatorPort: clusterPort,
                        strategy: clusterStrategy,
                        minLayersPerShard: clusterMinLayers
                    )
                    : nil
                let newServerConfig = ServerConfig(
                    host: cfgHost,
                    port: cfgPort,
                    adminPort: cfgAdminPort,
                    maxConcurrentRequests: cfgMaxConcurrent,
                    requestTimeout: TimeInterval(cfgTimeout),
                    contextScalingTarget: current.contextScalingTarget,
                    tlsCertPath: current.tlsCertPath,
                    tlsKeyPath: current.tlsKeyPath,
                    tlsKeyPassword: current.tlsKeyPassword,
                    maxRequestSizeMB: cfgMaxBodyMB,
                    maxProcessMemory: appState.ramLimitIsAuto ? "auto" : ResourceLimits.formatGB(appState.ramLimitGB),
                    maxGpuMemory: appState.gpuLimitIsAuto ? "auto" : ResourceLimits.formatGB(min(appState.gpuLimitGB, appState.ramLimitGB)),
                    prefixCacheEnabled: current.prefixCacheEnabled,
                    allowUnlistedDownloads: appState.allowUnlistedDownloads,
                    exclusiveAutoUnload: appState.exclusiveAutoUnload,
                    enforceToolSchemas: current.enforceToolSchemas,
                    autoLoad: current.autoLoad,
                    cluster: clusterSettings,
                    prefixCacheRoots: current.prefixCacheRoots,
                    prefixCacheTTLSeconds: current.prefixCacheTTLSeconds,
                    prefixCacheHotBytes: current.prefixCacheHotBytes,
                    prefixCacheMaxBytes: current.prefixCacheMaxBytes
                )
                await config.setServerConfig(newServerConfig)
                await config.setDefaultModel(cfgDefaultModel.isEmpty ? nil : cfgDefaultModel)
            }
        } catch {
            cfgSaveMessage = "Error: \(error.localizedDescription)"
        }
    }

    // MARK: - Cluster Config

    private var clusterSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionHeader("Distributed Inference", icon: "network")

            Toggle(isOn: $clusterEnabled) {
                Text("Enable cluster mode")
                    .font(.system(size: 12))
            }
            .toggleStyle(.switch)
            .controlSize(.small)
            .onChange(of: clusterEnabled) {
                cfgHasUnsavedChanges = true
                appState.clusterEnabled = clusterEnabled
                persistClusterToggle()
            }

            if clusterEnabled {
                // Role picker
                HStack(spacing: 12) {
                    Text("Role")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundColor(NovaTheme.Colors.textSecondary)
                        .frame(width: 80, alignment: .trailing)
                    Picker("", selection: $clusterRole) {
                        Text("Coordinator").tag("coordinator")
                        Text("Worker").tag("worker")
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 180)
                    .onChange(of: clusterRole) { cfgHasUnsavedChanges = true }
                }

                if clusterRole == "worker" {
                    // Coordinator host (worker needs to know where to connect)
                    HStack(spacing: 12) {
                        Text("Coordinator")
                            .font(.system(size: 11, weight: .medium))
                            .foregroundColor(NovaTheme.Colors.textSecondary)
                            .frame(width: 80, alignment: .trailing)
                        TextField("192.168.1.x", text: $clusterHost)
                            .textFieldStyle(.roundedBorder)
                            .controlSize(.small)
                            .frame(width: 160)
                            .onChange(of: clusterHost) { cfgHasUnsavedChanges = true }
                    }
                }

                // Strategy
                HStack(spacing: 12) {
                    Text("Strategy")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundColor(NovaTheme.Colors.textSecondary)
                        .frame(width: 80, alignment: .trailing)
                    Picker("", selection: $clusterStrategy) {
                        Text("Min Nodes").tag("minNodes")
                        Text("Proportional").tag("spread")
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 180)
                    .onChange(of: clusterStrategy) { cfgHasUnsavedChanges = true }
                }

                // Transport backend
                HStack(spacing: 12) {
                    Text("Transport")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundColor(NovaTheme.Colors.textSecondary)
                        .frame(width: 80, alignment: .trailing)
                    Picker("", selection: $clusterTransport) {
                        Text("TCP").tag("tcp")
                        Text("Ring (TCP)").tag("ring")
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 180)
                    .onChange(of: clusterTransport) { cfgHasUnsavedChanges = true }
                }

                // Min layers per shard
                HStack(spacing: 12) {
                    Text("Min Layers")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundColor(NovaTheme.Colors.textSecondary)
                        .frame(width: 80, alignment: .trailing)
                    TextField("32", value: $clusterMinLayers, format: .number)
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.small)
                        .frame(width: 60)
                        .onChange(of: clusterMinLayers) { cfgHasUnsavedChanges = true }
                    Text("layers per shard (prevents over-splitting)")
                        .font(.system(size: 10))
                        .foregroundColor(NovaTheme.Colors.textTertiary)
                }

                // Worker list (coordinator only)
                if clusterRole == "coordinator" && !clusterWorkers.isEmpty {
                    Divider()
                    Text("Connected Workers")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(NovaTheme.Colors.textSecondary)
                    ForEach(clusterWorkers.map { $0["nodeId"] as? String ?? "unknown" }, id: \.self) { nodeId in
                        HStack {
                            Circle()
                                .fill(NovaTheme.Colors.statusOK)
                                .frame(width: 6, height: 6)
                            Text(nodeId)
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor(NovaTheme.Colors.textPrimary)
                            Spacer()
                        }
                    }
                }

                Text("Changes require restart to take effect.")
                    .font(.system(size: 10))
                    .foregroundColor(NovaTheme.Colors.textTertiary)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .sectionCard()
        .task { refreshClusterWorkers() }
    }

    /// Persist cluster toggle to disk + in-memory config immediately.
    /// Without this, syncClusterEnabled() polls disk every 2s and re-enables cluster from stale config.
    private func persistClusterToggle() {
        let configPath = NovaMLXPaths.configFile
        guard let data = try? Data(contentsOf: configPath),
              var json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              var server = json["server"] as? [String: Any] else { return }

        if clusterEnabled {
            var clusterDict: [String: Any] = ["role": clusterRole]
            clusterDict["coordinatorPort"] = clusterPort
            server["cluster"] = clusterDict
        } else {
            server.removeValue(forKey: "cluster")
        }
        json["server"] = server

        do {
            let newData = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            try newData.write(to: configPath, options: .atomic)
        } catch {
            NovaMLXLog.error("[Settings] Failed to persist cluster toggle: \(error)")
        }

        // Keep in-memory config in sync so server picks up the change
        Task {
            let config = NovaMLXConfiguration.shared
            let currentServer = await config.serverConfig
            let clusterSettings: ServerConfig.ClusterSettings? = clusterEnabled
                ? ServerConfig.ClusterSettings(
                    role: clusterRole,
                    coordinatorHost: clusterRole == "worker" ? clusterHost : nil,
                    coordinatorPort: clusterPort,
                    strategy: clusterStrategy,
                    minLayersPerShard: clusterMinLayers
                )
                : nil
            let newServer = ServerConfig(
                host: currentServer.host,
                port: currentServer.port,
                adminPort: currentServer.adminPort,
                maxConcurrentRequests: currentServer.maxConcurrentRequests,
                requestTimeout: currentServer.requestTimeout,
                contextScalingTarget: currentServer.contextScalingTarget,
                tlsCertPath: currentServer.tlsCertPath,
                tlsKeyPath: currentServer.tlsKeyPath,
                tlsKeyPassword: currentServer.tlsKeyPassword,
                maxRequestSizeMB: currentServer.maxRequestSizeMB,
                maxProcessMemory: currentServer.maxProcessMemory,
                maxGpuMemory: currentServer.maxGpuMemory,
                prefixCacheEnabled: currentServer.prefixCacheEnabled,
                allowUnlistedDownloads: appState.allowUnlistedDownloads,
                exclusiveAutoUnload: appState.exclusiveAutoUnload,
                enforceToolSchemas: currentServer.enforceToolSchemas,
                autoLoad: currentServer.autoLoad,
                cluster: clusterSettings,
                prefixCacheRoots: currentServer.prefixCacheRoots,
                prefixCacheTTLSeconds: currentServer.prefixCacheTTLSeconds,
                prefixCacheHotBytes: currentServer.prefixCacheHotBytes,
                prefixCacheMaxBytes: currentServer.prefixCacheMaxBytes
            )
            await config.setServerConfig(newServer)
        }
    }

    private func refreshClusterWorkers() {
        let adminPort = appState.adminPort
        guard let url = URL(string: "http://127.0.0.1:\(adminPort)/admin/api/cluster/status") else { return }
        var request = URLRequest(url: url)
        request.setValue("Bearer \(appState.apiKey ?? "abcd1234")", forHTTPHeaderField: "Authorization")
        request.timeoutInterval = 3
        URLSession.shared.dataTask(with: request) { data, _, _ in
            guard let data,
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let workers = json["workers"] as? [[String: Any]] else { return }
            DispatchQueue.main.async { clusterWorkers = workers }
        }.resume()
    }

    // MARK: - Language

    private var languageSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionHeader(l10n.tr("settings.language"), icon: "globe")

            HStack(spacing: 12) {
                Text(l10n.tr("settings.systemDefault"))
                    .font(.system(size: 13))
                    .foregroundColor(.secondary)

                Spacer()

                Picker("", selection: Binding(
                    get: { l10n.currentLanguage },
                    set: { lang in l10n.setLanguage(lang) }
                )) {
                    ForEach(AppLanguage.allCases) { lang in
                        Text(lang.displayName).tag(lang)
                    }
                }
                .pickerStyle(.menu)
                .frame(width: 220)
            }
        }
        .padding(16)
        .sectionCard()
    }

    // MARK: - CLI Tool

    private var cliSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionHeader(l10n.tr("settings.cli"), icon: "terminal")

            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text(l10n.tr("settings.installCli"))
                        .font(.system(size: 13))
                    Text(cliInstallPath)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundColor(.secondary)
                }
                Spacer()
                if cliInstalled {
                    Label(l10n.tr("settings.installed"), systemImage: "checkmark.circle.fill")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundColor(NovaTheme.Colors.statusOK)
                } else {
                    Button("Install") { installCLI() }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                }
            }

            if let msg = cliInstallMessage {
                Text(msg)
                    .font(.caption)
                    .foregroundColor(cliInstalled ? NovaTheme.Colors.statusOK : NovaTheme.Colors.statusError)
            }
        }
        .padding(16)
        .sectionCard()
    }

    private var cliInstallPath: String {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        return "\(home)/.local/bin/nova"
    }

    private func installCLI() {
        let binaryPath = Bundle.main.bundlePath + "/Contents/MacOS/nova"
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let installDir = "\(home)/.local/bin"
        let linkPath = "\(installDir)/nova"

        if FileManager.default.fileExists(atPath: linkPath) {
            cliInstalled = true
            cliInstallMessage = l10n.tr("settings.alreadyInstalled")
            return
        }

        guard FileManager.default.fileExists(atPath: binaryPath) else {
            cliInstallMessage = l10n.tr("settings.cliNotFound")
            return
        }

        do {
            if !FileManager.default.fileExists(atPath: installDir) {
                try FileManager.default.createDirectory(atPath: installDir, withIntermediateDirectories: true)
            }

            try FileManager.default.createSymbolicLink(atPath: linkPath, withDestinationPath: binaryPath)
            cliInstalled = true
            cliInstallMessage = l10n.tr("settings.cliInstallSuccess")
        } catch {
            cliInstallMessage = "Error: \(error.localizedDescription)"
        }
    }

    // MARK: - TurboQuant

    private var turboQuantSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionHeader(l10n.tr("settings.turboQuant"), icon: "waveform.path.badge.minus")

            Text(l10n.tr("settings.turboQuantDesc"))
                .font(.caption).foregroundColor(.secondary)

            if appState.loadedModels.isEmpty {
                Text(l10n.tr("settings.loadModel"))
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            } else {
                ForEach(appState.loadedModels.filter { !inferenceService.isHostSideLoaded($0) }, id: \.self) { modelId in
                    turboQuantRow(modelId: modelId)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .sectionCard()
        .task(id: appState.loadedModels) {
            await loadPersistedTurboQuantConfigs()
        }
    }

    private func turboQuantRow(modelId: String) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    Text(modelId.components(separatedBy: "/").last ?? modelId)
                        .font(.system(size: 12, weight: .medium))
                        .lineLimit(1)
                    CopyIDButton(id: modelId)
                }
            }

            Spacer()

            let config = turboQuantConfigs[modelId]
            Group {
                tqButton(l10n.tr("settings.off"), bits: nil, modelId: modelId, isActive: config?.bits == nil)
                tqButton(l10n.tr("settings.bit8"), bits: 8, modelId: modelId, isActive: config?.bits == 8)
                tqButton(l10n.tr("settings.bit4"), bits: 4, modelId: modelId, isActive: config?.bits == 4)
                tqButton(l10n.tr("settings.bit2"), bits: 2, modelId: modelId, isActive: config?.bits == 2)
            }
        }
        .padding(.vertical, 8)
    }

    @ViewBuilder
    private func tqButton(_ label: String, bits: Int?, modelId: String, isActive: Bool) -> some View {
        if isActive {
            Button(label) { tqAction(bits: bits, modelId: modelId) }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
        } else {
            Button(label) { tqAction(bits: bits, modelId: modelId) }
                .buttonStyle(.bordered)
                .controlSize(.small)
        }
    }

    private func tqAction(bits: Int?, modelId: String) {
        if let bits {
            let config = TurboQuantService.Config(bits: bits, groupSize: 64)
            inferenceService.engine.turboQuantService.setConfig(config, forModel: modelId)
        } else {
            inferenceService.engine.turboQuantService.removeConfig(forModel: modelId)
        }

        inferenceService.settingsManager.updateSettings(modelId) { settings in
            if let bits {
                settings.kvBits = bits
                settings.kvGroupSize = 64
            } else {
                settings.kvBits = nil
                settings.kvGroupSize = nil
            }
        }

        if let bits {
            turboQuantConfigs[modelId] = TQConfig(bits: bits)
        } else {
            turboQuantConfigs[modelId] = nil
        }
    }

    // MARK: - Sessions

    private var sessionsSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionHeader(l10n.tr("settings.sessions"), icon: "clock.arrow.circlepath")

            HStack {
                Button(l10n.tr("settings.refresh")) {
                    Task { await loadSessions() }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button(l10n.tr("settings.clearAll")) {
                    Task {
                        let adminPort = appState.adminPort
                        let url = URL(string: "http://127.0.0.1:\(adminPort)/admin/sessions")!
                        var req = URLRequest(url: url)
                        req.httpMethod = "DELETE"
                        _ = try? await URLSession.shared.data(for: req)
                        sessions.removeAll()
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .foregroundColor(NovaTheme.Colors.statusError)
            }

            if sessions.isEmpty {
                Text(l10n.tr("settings.noSessions"))
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            } else {
                ForEach(sessions) { session in
                    HStack {
                        Text(session.id).font(.system(size: 12)).lineLimit(1)
                        Spacer()
                        Text(session.model).font(.caption).foregroundColor(.secondary)
                        Button {
                            Task {
                                let adminPort = appState.adminPort
                                let url = URL(string: "http://127.0.0.1:\(adminPort)/admin/sessions/\(session.id)")!
                                var req = URLRequest(url: url)
                                req.httpMethod = "DELETE"
                                _ = try? await URLSession.shared.data(for: req)
                                sessions.removeAll { $0.id == session.id }
                            }
                        } label: {
                            Image(systemName: "xmark.circle").font(.caption)
                        }
                        .buttonStyle(.plain)
                        .foregroundColor(.secondary)
                    }
                    .padding(.vertical, 6)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .sectionCard()
    }

    // MARK: - About

    private var aboutSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionHeader(l10n.tr("settings.about"), icon: "info.circle")

            settingsRow(l10n.tr("settings.version"), value: NovaMLXCore.version)
            settingsRow(l10n.tr("settings.buildConfig"), value: AppBuildIdentity.current.configurationLabel)
            settingsRow(l10n.tr("settings.build"), value: NovaMLXCore.buildTimestamp)
            VStack(alignment: .leading, spacing: 4) {
                Text(l10n.tr("settings.appLocation"))
                    .font(.system(size: 13))
                    .foregroundColor(.secondary)
                Text(AppBuildIdentity.current.bundlePath)
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundColor(.primary)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            settingsRow(l10n.tr("settings.license"), value: l10n.tr("settings.licenseValue"))
            settingsRow(l10n.tr("settings.platform"), value: "macOS \(ProcessInfo.processInfo.operatingSystemVersionString)")

            HStack(spacing: 12) {
                Button("GitHub") {
                    NSWorkspace.shared.open(URL(string: "https://github.com/cnshsliu/novamlx")!)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button("Documentation") {
                    NSWorkspace.shared.open(URL(string: "https://github.com/cnshsliu/novamlx#readme")!)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
        }
        .padding(16)
        .sectionCard()
    }

    // MARK: - tknet.ai

    private var tknetConfigSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionHeader("tknet.ai", icon: "link")

            VStack(alignment: .leading, spacing: 8) {
                Text(l10n.tr("settings.tknet.apiKey"))
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)

                HStack(spacing: 8) {
                    ZStack(alignment: .trailing) {
                        if tknetApiKeyVisible {
                            TextField(l10n.tr("settings.tknet.apiKeyPlaceholder"), text: $tknetApiKey)
                                .textFieldStyle(.roundedBorder)
                                .font(.system(size: 12, design: .monospaced))
                        } else {
                            SecureField(l10n.tr("settings.tknet.apiKeyPlaceholder"), text: $tknetApiKey)
                                .textFieldStyle(.roundedBorder)
                                .font(.system(size: 12, design: .monospaced))
                        }

                        Button(action: { tknetApiKeyVisible.toggle() }) {
                            Image(systemName: tknetApiKeyVisible ? "eye.slash.fill" : "eye.fill")
                                .foregroundColor(.secondary)
                        }
                        .buttonStyle(.plain)
                        .padding(.trailing, 8)
                    }

                    Button(l10n.tr("settings.tknet.verifyButton")) {
                        Task { await verifyAndFetchTknetModels() }
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(tknetApiKey.isEmpty || tknetVerifying)
                }

                if tknetVerifying {
                    ProgressView()
                        .scaleEffect(0.8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }

                if let message = tknetVerifyMessage {
                    Text(message)
                        .font(.system(size: 11))
                        .foregroundColor(tknetApiKeyVerified ? NovaTheme.Colors.statusOK : NovaTheme.Colors.statusError)
                }
            }
        }
        .padding(16)
        .sectionCard()
    }

    // MARK: - Helpers

    private func settingsRow(_ label: String, value: String) -> some View {
        HStack {
            Text(label).font(.system(size: 13)).foregroundColor(.secondary)
            Spacer()
            Text(value).font(.system(size: 13, weight: .medium)).foregroundColor(.primary)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
    }

    private func loadPersistedTurboQuantConfigs() async {
        for modelId in appState.loadedModels {
            if let config = inferenceService.engine.turboQuantService.getConfig(forModel: modelId) {
                turboQuantConfigs[modelId] = TQConfig(bits: config.bits)
            } else {
                let settings = inferenceService.settingsManager.getSettings(modelId)
                if let kvBits = settings.kvBits, kvBits > 0 {
                    turboQuantConfigs[modelId] = TQConfig(bits: kvBits)
                }
            }
        }
    }

    private func loadSessions() async {
        let adminPort = appState.adminPort
        guard let url = URL(string: "http://127.0.0.1:\(adminPort)/admin/sessions") else { return }
        do {
            let (data, _) = try await URLSession.shared.data(from: url)
            if let json = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] {
                sessions = json.compactMap { s in
                    guard let id = s["sessionId"] as? String, let model = s["modelId"] as? String else { return nil }
                    return SessionInfo(id: id, model: model)
                }
            }
        } catch {}
    }
}

private struct TQConfig {
    let bits: Int
}

private struct SessionInfo: Identifiable {
    let id: String
    let model: String
}
