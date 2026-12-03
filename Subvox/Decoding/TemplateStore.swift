import Foundation

struct Dataset: Codable, Sendable {
    var vocabulary: [String]
    var templates: [Template]

    static let starter = Dataset(vocabulary: ["yes", "no", "next", "back", "stop"], templates: [])
}

/// Persists the training set as JSON in Application Support using a background serial queue
/// so saving large datasets never stalls the main UI thread.
enum TemplateStore {
    private static let ioQueue = DispatchQueue(label: "com.subvox.template-store", qos: .utility)

    static var url: URL {
        let dir = URL.applicationSupportDirectory.appending(path: "Subvox", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appending(path: "dataset.json")
    }

    static func load(from fileURL: URL? = nil) -> Dataset {
        let target = fileURL ?? url
        guard let data = try? Data(contentsOf: target),
              let dataset = try? JSONDecoder().decode(Dataset.self, from: data) else { return .starter }
        return dataset
    }

    /// Synchronous atomic save (useful for tests or explicit flush).
    static func save(_ dataset: Dataset, to fileURL: URL? = nil) {
        let target = fileURL ?? url
        do {
            let dir = target.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let data = try JSONEncoder().encode(dataset)
            try data.write(to: target, options: .atomic)
        } catch {
            print("Subvox: failed to save dataset: \(error)")
        }
    }

    /// Asynchronous ordered atomic save on a dedicated utility queue.
    static func saveAsync(_ dataset: Dataset, to fileURL: URL? = nil) {
        let target = fileURL ?? url
        ioQueue.async {
            save(dataset, to: target)
        }
    }
}
