#!/usr/bin/env swift
// Regenerate docs/features/supported-models.md from catalog/models.json.
//
// The committed page is the readable catalog. Re-run this script after editing
// catalog/models.json; do not hand-edit the generated tables.
//
//     swift Scripts/generate-supported-models-doc.swift

import Foundation

let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
let catalogURL = root.appendingPathComponent("catalog/models.json")
let outURL = root.appendingPathComponent("docs/features/supported-models.md")

// Display order. Unknown categories are appended after these.
let categoryOrder: [(String, String)] = [
    ("llm", "Text LLM"), ("vlm", "Vision-language"), ("audio", "Audio"),
    ("image", "Image"), ("embedding", "Embedding"), ("decision", "Decision"),
]

let exactHeader = """
    | Name | Weight id | Size / quant | Status | Minimum memory | Download | Hugging Face |
    |------|-----------|--------------|--------|----------------|----------|--------------|
    """
let familyHeader = """
    | Name | Catalog id | Size / quant | Status | Minimum memory | Browse |
    |------|------------|--------------|--------|----------------|--------|
    """

typealias Entry = [String: Any]

func str(_ e: Entry, _ key: String) -> String? { e[key] as? String }

func md(_ text: String?) -> String {
    (text ?? "").replacingOccurrences(of: "|", with: "\\|").replacingOccurrences(of: "\n", with: " ")
}

func fold(_ s: String) -> String {
    s.lowercased().replacingOccurrences(of: "-", with: "").replacingOccurrences(of: " ", with: "")
}

func sizeQuant(_ e: Entry) -> String {
    let size = str(e, "size")?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    let quant = str(e, "quant")?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    let quantInSize = !fold(quant).isEmpty && fold(size).contains(fold(quant))
    if !size.isEmpty && !quant.isEmpty && !quantInSize { return "\(size) / \(quant)" }
    if !size.isEmpty { return size }
    if !quant.isEmpty { return quant }
    return "—"
}

/// Python's `isinstance(x, int) and x > 0`: integer JSON numbers only.
func minRam(_ e: Entry) -> String {
    guard let n = e["minRamGB"] as? NSNumber, !CFNumberIsFloatType(n) else { return "—" }
    if CFGetTypeID(n) == CFBooleanGetTypeID() { return n.boolValue ? "1 GB" : "—" }
    return n.intValue > 0 ? "\(n.intValue) GB" : "—"
}

func isFamily(_ e: Entry) -> Bool {
    let id = str(e, "id") ?? ""
    let url = str(e, "url") ?? ""
    return id.hasSuffix("*") || url.contains("/models?") || url.contains("search=")
}

func hfLink(_ id: String) -> String { "[Hugging Face](https://huggingface.co/\(id))" }

func searchStem(_ id: String) -> String {
    var raw = id.hasSuffix("*") ? String(id.dropLast()) : id
    if let slash = raw.firstIndex(of: "/") { raw = String(raw[raw.index(after: slash)...]) }
    while raw.hasSuffix("-") { raw.removeLast() }
    return raw.isEmpty ? id : raw
}

func categoryHeading(_ c: String) -> String { categoryOrder.first { $0.0 == c }?.1 ?? c }

func orderedCategories(_ entries: [Entry]) -> [String] {
    let present = Set(entries.compactMap { str($0, "category") })
    let known = Set(categoryOrder.map { $0.0 })
    return categoryOrder.map { $0.0 }.filter { present.contains($0) } + present.subtracting(known).sorted()
}

func status(_ e: Entry, default d: String) -> String {
    let s = str(e, "status") ?? ""
    return s.isEmpty ? d : s
}

func name(_ e: Entry) -> String {
    let n = str(e, "name") ?? ""
    return n.isEmpty ? (str(e, "id") ?? "") : n
}

func exactRow(_ e: Entry, download: (String) -> String, defaultStatus: String) -> String {
    let id = str(e, "id") ?? ""
    return "| \(md(name(e))) | `\(md(id))` | \(md(sizeQuant(e))) | \(md(status(e, default: defaultStatus))) | \(md(minRam(e))) | \(download(id)) | \(hfLink(id)) |"
}

func exactTable(_ entries: [Entry]) -> String {
    ([exactHeader] + entries.map { exactRow($0, download: { "`nova download \(md($0))`" }, defaultStatus: "verified") })
        .joined(separator: "\n")
}

func unsupportedTable(_ entries: [Entry]) -> String {
    ([exactHeader] + entries.map { exactRow($0, download: { _ in "will not download" }, defaultStatus: "unsupported") })
        .joined(separator: "\n")
}

func familyTable(_ entries: [Entry]) -> String {
    ([familyHeader] + entries.map { e in
        let id = str(e, "id") ?? ""
        return "| \(md(name(e))) | `\(md(id))` | \(md(sizeQuant(e))) | \(md(status(e, default: "verified"))) | \(md(minRam(e))) | `nova search \(md(searchStem(id)))` |"
    }).joined(separator: "\n")
}

func render(_ catalog: [String: Any]) -> String {
    let updatedRaw = (catalog["updatedAt"] as? String) ?? ""
    let updatedHead = updatedRaw.split(separator: "T", maxSplits: 1, omittingEmptySubsequences: false).first.map(String.init) ?? ""
    let updated = updatedHead.isEmpty ? "unknown" : updatedHead
    let models = catalog["models"] as? [Entry] ?? []
    let isUnsupported = { (e: Entry) in str(e, "status") == "unsupported" }
    let exact = models.filter { !isFamily($0) && !isUnsupported($0) }
    let families = models.filter { isFamily($0) && !isUnsupported($0) }
    let unsupported = models.filter(isUnsupported)

    var parts = [
        "<!-- Generated from catalog/models.json by Scripts/generate-supported-models-doc.swift. Do not edit the tables by hand. -->",
        "",
        "# Supported models",
        "",
        "**Pitch:** Download an exact catalog weight id (`org/repo`), the same string as `nova download`.",
        "",
        "\"Supported\" means an id in [Exact weights](#exact-weights). That id is the same string as `nova download <id>`. A repo with a similar name and a different id may fail to load.",
        "",
        "This page matches the in-app catalog. Data date \(updated). `verified` entries have been tested; `preview` is in the catalog and is not marked verified. `unsupported` is listed at the end, and NovaMLX will not download or load it.",
        "",
        "## Download",
        "",
        "```bash",
        "nova download <id>",
        "nova search \"qwen\"",
        "```",
        "",
        "Pick a mirror on the app's Downloads page: Official (huggingface.co), ModelScope, or a custom endpoint. ModelScope and Hugging Face use the same id.",
        "",
        "Optional Hugging Face links are built from the id: `https://huggingface.co/<id>`. Download, cancel, and resume are covered in [Hugging Face](huggingface.md). Where files land is covered in [Model management](model-management.md).",
        "",
        "<a id=\"exact-weights\"></a>",
        "",
        "## Exact weights",
        "",
        "Each id below is one repository.",
        "",
    ]
    for category in orderedCategories(exact) {
        let rows = exact.filter { str($0, "category") == category }
        parts += ["<a id=\"\(category)\"></a>", "", "### \(categoryHeading(category))", "", exactTable(rows), ""]
    }
    parts += [
        "## Family browse",
        "",
        "These ids end in `*`, or point at a Hugging Face search page, and stand for a family of weights. Use `nova search` to list a concrete `org/repo`, then `nova download` that id. [Exact weights](#exact-weights) lists only concrete ids.",
        "",
        familyTable(families),
        "",
        "## Not loaded",
        "",
        "Ids with status `unsupported` stay in the catalog so they can be recognized. NovaMLX does not download or load them.",
        "",
    ]
    if unsupported.isEmpty {
        parts += ["The catalog currently has no `unsupported` entries.", ""]
    } else {
        parts += [unsupportedTable(unsupported), ""]
        for e in unsupported {
            let d = (str(e, "description") ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if !d.isEmpty { parts.append("- `\(str(e, "id") ?? "")` — \(d)") }
        }
        parts.append("")
    }
    parts += [
        "Tables are generated from [`catalog/models.json`](../../catalog/models.json) (`updatedAt` \(updated)). Regenerate with `swift Scripts/generate-supported-models-doc.swift`.",
        "",
    ]
    return parts.joined(separator: "\n")
}

guard let data = try? Data(contentsOf: catalogURL),
      let catalog = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
else {
    FileHandle.standardError.write(Data("cannot read \(catalogURL.path)\n".utf8))
    exit(1)
}
let text = render(catalog)
for word in ["促销", "feature-briefs", "feature brief", "video-maker", "modelscope.cn"]
where text.lowercased().contains(word.lowercased()) {
    FileHandle.standardError.write(Data("refusing to write: generated page contains '\(word)'\n".utf8))
    exit(1)
}
do { try text.write(to: outURL, atomically: true, encoding: .utf8) } catch {
    FileHandle.standardError.write(Data("cannot write \(outURL.path): \(error)\n".utf8))
    exit(1)
}
let exactCount = (catalog["models"] as? [Entry] ?? []).filter { !isFamily($0) && str($0, "status") != "unsupported" }.count
print("wrote docs/features/supported-models.md (\(exactCount) exact ids)")
