import AVFoundation
import Observation

/// Records synchronized motion CSV + microphone audio + labelled segment events for offline
/// analysis (normal speech vs. whisper vs. silent mouthing).
///
/// Output: ~/Documents/Subvox/Sessions/<timestamp>-<condition>/
///   motion.csv  — every headphone-motion sample, t relative to session start
///   audio.caf   — microphone audio (if the mic is running; rotates to audio-partN.caf on format change)
///   events.csv  — captured segments with their label / prediction
///   meta.json   — condition, prompt, clock offsets
@MainActor @Observable
final class SessionRecorder {
    enum Condition: String, CaseIterable, Identifiable, Codable {
        case normal = "Normal speech"
        case whisper = "Whisper"
        case silent = "Silent mouthing"
        var id: String { rawValue }
        var slug: String {
            switch self {
            case .normal: "normal"
            case .whisper: "whisper"
            case .silent: "silent"
            }
        }
    }

    var condition: Condition = .silent
    var prompt = ""
    private(set) var isRecording = false
    private(set) var startedAt: Date?
    private(set) var motionCount = 0
    private(set) var eventCount = 0
    private(set) var lastSessionURL: URL?
    private(set) var error: String?

    static var root: URL {
        URL.documentsDirectory.appending(path: "Subvox/Sessions", directoryHint: .isDirectory)
    }

    @ObservationIgnored private var directory: URL?
    @ObservationIgnored private var startUptime: TimeInterval = 0
    @ObservationIgnored private var motionWriter: CSVFileWriter?
    @ObservationIgnored private var eventsWriter: CSVFileWriter?
    @ObservationIgnored private var audioWriter: AudioFileWriter?
    @ObservationIgnored private var sinkID: UUID?
    @ObservationIgnored private weak var sink: AudioSink?
    @ObservationIgnored private var audioDeviceName: String?

    func start(audio: AudioService, rootDirectory: URL? = nil) {
        guard !isRecording else { return }
        error = nil
        let baseRoot = rootDirectory ?? Self.root
        let dir = Self.uniqueSessionDirectory(root: baseRoot, slug: condition.slug)
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            motionWriter = try CSVFileWriter(
                url: dir.appending(path: "motion.csv"),
                header: MotionSample.csvHeader) { [weak self] message in
                    Task { @MainActor in self?.error = message }
                }
            eventsWriter = try CSVFileWriter(
                url: dir.appending(path: "events.csv"),
                header: "start,end,kind,label,confidence") { [weak self] message in
                    Task { @MainActor in self?.error = message }
                }
        } catch {
            self.error = error.localizedDescription
            motionWriter?.close()
            eventsWriter?.close()
            motionWriter = nil
            eventsWriter = nil
            return
        }

        directory = dir
        startUptime = ProcessInfo.processInfo.systemUptime
        startedAt = Date()
        motionCount = 0
        eventCount = 0
        audioDeviceName = nil

        if audio.isRunning {
            let writer = AudioFileWriter(directory: dir)
            audioWriter = writer
            sink = audio.sink
            sinkID = audio.sink.add { buffer, time in writer.enqueue(buffer, time) }
            audioDeviceName = audio.activeDeviceName
        }
        isRecording = true
    }

    func stop() {
        guard isRecording, let directory else { return }
        isRecording = false
        if let sinkID { sink?.remove(sinkID) }
        sinkID = nil
        let audioInfo = audioWriter?.finish()
        audioWriter = nil
        motionWriter?.close()
        eventsWriter?.close()
        motionWriter = nil
        eventsWriter = nil

        let meta: [String: Any] = [
            "condition": condition.rawValue,
            "prompt": prompt,
            "startedAt": startedAt?.ISO8601Format() ?? "",
            "startUptime": startUptime,
            "durationSeconds": ProcessInfo.processInfo.systemUptime - startUptime,
            "motionSamples": motionCount,
            "events": eventCount,
            "audioDevice": audioDeviceName ?? NSNull(),
            "audioSampleRate": audioInfo?.sampleRate ?? NSNull(),
            "audioStartOffsetSeconds": audioInfo?.firstHostSeconds.map { $0 - startUptime } ?? NSNull(),
            "audioDroppedBuffers": audioInfo?.droppedBuffers ?? 0,
            "audioFiles": audioInfo?.fileNames ?? [],
            "note": "Motion t and audioStartOffsetSeconds are relative to startUptime (seconds since boot).",
        ]
        if let data = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: directory.appending(path: "meta.json"), options: .atomic)
        }
        lastSessionURL = directory
        self.directory = nil
    }

    func record(_ sample: MotionSample) {
        guard isRecording, sample.isFinite else { return }
        motionWriter?.appendLine(sample.csvRow(relativeTo: startUptime))
        motionCount += 1
    }

    func logEvent(_ segment: [MotionSample], kind: String, label: String, confidence: Double?) {
        guard isRecording, let first = segment.first, let last = segment.last else { return }
        let row = [
            String(format: "%.4f", first.t - startUptime),
            String(format: "%.4f", last.t - startUptime),
            Self.csvEscape(kind),
            Self.csvEscape(label),
            confidence.map { String(format: "%.3f", $0) } ?? "",
        ].joined(separator: ",")
        eventsWriter?.appendLine(row)
        eventCount += 1
    }

    /// Escapes a CSV field safely: strips line breaks and quotes fields with commas or quotes.
    nonisolated static func csvEscape(_ raw: String) -> String {
        let singleLine = raw
            .replacingOccurrences(of: "\r\n", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
        if singleLine.contains(",") || singleLine.contains("\"") {
            return "\"" + singleLine.replacingOccurrences(of: "\"", with: "\"\"") + "\""
        }
        return singleLine
    }

    nonisolated static func uniqueSessionDirectory(root: URL, slug: String, now: Date = Date()) -> URL {
        let stamp = now.formatted(.iso8601.year().month().day().time(includingFractionalSeconds: true))
            .replacingOccurrences(of: ":", with: "")
        var candidate = root.appending(path: "\(stamp)-\(slug)", directoryHint: .isDirectory)
        var suffix = 2
        while FileManager.default.fileExists(atPath: candidate.path) {
            candidate = root.appending(path: "\(stamp)-\(slug)-\(suffix)", directoryHint: .isDirectory)
            suffix += 1
        }
        return candidate
    }
}

/// Imports a previously recorded session directory (`motion.csv` + `events.csv`) into templates
/// so offline experiments can be evaluated and compared directly inside Subvox.
enum SessionImporter {
    struct ImportedSession: Sendable {
        var templates: [Template]
        var sampleCount: Int
        var skippedEvents: Int
    }

    static func load(directory: URL) throws -> ImportedSession {
        let motionURL = directory.appending(path: "motion.csv")
        let eventsURL = directory.appending(path: "events.csv")

        let motionText = try String(contentsOf: motionURL, encoding: .utf8)
        var samples: [MotionSample] = []
        for (idx, line) in motionText.split(whereSeparator: \.isNewline).enumerated() {
            if idx == 0 && line.hasPrefix("t,") { continue }
            if let sample = MotionSample(csvRow: line) {
                samples.append(sample)
            }
        }
        samples.sort { $0.t < $1.t }

        let eventsText = try String(contentsOf: eventsURL, encoding: .utf8)
        var templates: [Template] = []
        var skipped = 0

        for (idx, line) in eventsText.split(whereSeparator: \.isNewline).enumerated() {
            if idx == 0 && line.hasPrefix("start,") { continue }
            let fields = parseCSVLine(line)
            guard fields.count >= 4,
                  let startT = Double(fields[0]),
                  let endT = Double(fields[1]),
                  endT > startT else {
                skipped += 1
                continue
            }
            let label = fields[3].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !label.isEmpty else {
                skipped += 1
                continue
            }
            let slice = sliceSamples(samples, from: startT, to: endT)
            guard slice.count >= 4 else {
                skipped += 1
                continue
            }
            templates.append(Template(label: label, samples: slice))
        }

        return ImportedSession(templates: templates, sampleCount: samples.count, skippedEvents: skipped)
    }

    /// Binary-searches sorted motion samples in `[startT, endT]` in `O(log N + K)`.
    private static func sliceSamples(_ samples: [MotionSample], from startT: TimeInterval, to endT: TimeInterval) -> [MotionSample] {
        guard !samples.isEmpty else { return [] }
        let eps = 1e-4
        var lo = 0, hi = samples.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if samples[mid].t < startT - eps { lo = mid + 1 } else { hi = mid }
        }
        var end = lo
        while end < samples.count && samples[end].t <= endT + eps {
            end += 1
        }
        return lo < end ? Array(samples[lo..<end]) : []
    }

    static func parseCSVLine(_ line: Substring) -> [String] {
        var fields: [String] = []
        var current = ""
        var inQuotes = false
        let chars = Array(line)
        var i = 0
        while i < chars.count {
            let ch = chars[i]
            if inQuotes {
                if ch == "\"" {
                    if i + 1 < chars.count && chars[i + 1] == "\"" {
                        current.append("\"")
                        i += 2
                        continue
                    } else {
                        inQuotes = false
                    }
                } else {
                    current.append(ch)
                }
            } else if ch == "\"" && current.isEmpty {
                inQuotes = true
            } else if ch == "," {
                fields.append(current)
                current = ""
            } else {
                current.append(ch)
            }
            i += 1
        }
        fields.append(current)
        return fields
    }
}

/// Safe background CSV writer using `FileHandle.write(contentsOf:)` (no ObjC NSException crashes,
/// zero synchronous disk I/O on the main thread).
private final class CSVFileWriter: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.subvox.csv-writer", qos: .utility)
    private let onError: (String) -> Void
    private var handle: FileHandle?
    private var failed = false

    init(url: URL, header: String, onError: @escaping (String) -> Void) throws {
        self.onError = onError
        try Data((header + "\n").utf8).write(to: url, options: .atomic)
        let handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        self.handle = handle
    }

    func appendLine(_ line: String) {
        let data = Data((line + "\n").utf8)
        queue.async { [self] in
            guard !failed, let handle else { return }
            do {
                try handle.write(contentsOf: data)
            } catch {
                failed = true
                onError("CSV write failed: \(error.localizedDescription)")
            }
        }
    }

    func close() {
        queue.sync {
            try? handle?.close()
            handle = nil
        }
    }
}

/// Copies audio buffers on the real-time render thread and performs all `AVAudioFile`
/// open/write disk I/O off-thread on a dedicated serial queue. Automatically rotates
/// output files if the user switches input devices mid-recording.
private final class AudioFileWriter: @unchecked Sendable {
    struct Info: Sendable {
        var sampleRate: Double
        var firstHostSeconds: Double?
        var droppedBuffers: Int
        var fileNames: [String]
    }

    private static let maxPendingBuffers = 64

    private let directory: URL
    private let queue = DispatchQueue(label: "com.subvox.audio-writer", qos: .utility)
    private let stateLock = NSLock()
    private var pendingCount = 0
    private var droppedCount = 0
    private var closed = false

    // Accessed exclusively on `queue`.
    private var file: AVAudioFile?
    private var activeFormat: AVAudioFormat?
    private var partIndex = 0
    private var fileNames: [String] = []
    private var firstSampleRate: Double = 0
    private var firstHostSeconds: Double?
    private var failed = false

    init(directory: URL) {
        self.directory = directory
    }

    /// Called on the CoreAudio real-time render thread: never touches disk or blocks on I/O.
    func enqueue(_ buffer: AVAudioPCMBuffer, _ time: AVAudioTime) {
        let shouldEnqueue = stateLock.withLock { () -> Bool in
            guard !closed else { return false }
            if pendingCount >= Self.maxPendingBuffers {
                droppedCount += 1
                return false
            }
            pendingCount += 1
            return true
        }
        guard shouldEnqueue else { return }

        guard let copy = Self.copyBuffer(buffer) else {
            stateLock.withLock {
                pendingCount = max(0, pendingCount - 1)
                droppedCount += 1
            }
            return
        }
        let hostSeconds: Double? = time.isHostTimeValid ? AVAudioTime.seconds(forHostTime: time.hostTime) : nil

        queue.async { [self] in
            defer {
                stateLock.withLock { pendingCount = max(0, pendingCount - 1) }
            }
            writeOnQueue(copy, hostSeconds: hostSeconds)
        }
    }

    func finish() -> Info? {
        let dropped = stateLock.withLock { () -> Int in
            closed = true
            return droppedCount
        }
        return queue.sync {
            file = nil
            activeFormat = nil
            guard firstSampleRate > 0 else { return nil }
            return Info(
                sampleRate: firstSampleRate,
                firstHostSeconds: firstHostSeconds,
                droppedBuffers: dropped,
                fileNames: fileNames)
        }
    }

    private func writeOnQueue(_ buffer: AVAudioPCMBuffer, hostSeconds: Double?) {
        guard !failed else { return }
        let format = buffer.format
        let formatChanged: Bool
        if let activeFormat {
            formatChanged = activeFormat.sampleRate != format.sampleRate
                || activeFormat.channelCount != format.channelCount
                || activeFormat.commonFormat != format.commonFormat
                || activeFormat.isInterleaved != format.isInterleaved
        } else {
            formatChanged = true
        }

        if file == nil || formatChanged {
            file = nil
            partIndex += 1
            let name = partIndex == 1 ? "audio.caf" : "audio-part\(partIndex).caf"
            let url = directory.appending(path: name)
            do {
                file = try AVAudioFile(
                    forWriting: url, settings: format.settings,
                    commonFormat: format.commonFormat, interleaved: format.isInterleaved)
                activeFormat = format
                fileNames.append(name)
                if firstSampleRate == 0 {
                    firstSampleRate = format.sampleRate
                    firstHostSeconds = hostSeconds
                }
            } catch {
                failed = true
                return
            }
        }
        do {
            try file?.write(from: buffer)
        } catch {
            failed = true
        }
    }

    private static func copyBuffer(_ source: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        guard let copy = AVAudioPCMBuffer(pcmFormat: source.format, frameCapacity: source.frameLength) else {
            return nil
        }
        copy.frameLength = source.frameLength
        let frames = Int(source.frameLength)
        let channels = Int(source.format.channelCount)
        if let srcFloat = source.floatChannelData, let dstFloat = copy.floatChannelData {
            if source.format.isInterleaved {
                memcpy(dstFloat[0], srcFloat[0], frames * channels * MemoryLayout<Float>.size)
            } else {
                for ch in 0..<channels {
                    memcpy(dstFloat[ch], srcFloat[ch], frames * MemoryLayout<Float>.size)
                }
            }
            return copy
        }
        if let srcInt16 = source.int16ChannelData, let dstInt16 = copy.int16ChannelData {
            if source.format.isInterleaved {
                memcpy(dstInt16[0], srcInt16[0], frames * channels * MemoryLayout<Int16>.size)
            } else {
                for ch in 0..<channels {
                    memcpy(dstInt16[ch], srcInt16[ch], frames * MemoryLayout<Int16>.size)
                }
            }
            return copy
        }
        return nil
    }
}
