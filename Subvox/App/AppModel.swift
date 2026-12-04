import AppKit
import Observation

struct DecodedWord: Identifiable, Hashable {
    let id = UUID()
    var prediction: Prediction
    var text: String { prediction.best?.label ?? "?" }
}

@MainActor @Observable
final class AppModel {
    enum Screen: String, CaseIterable, Identifiable {
        case sensors = "Sensors"
        case train = "Train"
        case decode = "Decode"
        var id: String { rawValue }
        var symbol: String {
            switch self {
            case .sensors: "waveform.path.ecg"
            case .train: "square.stack.3d.up"
            case .decode: "text.bubble"
            }
        }
    }

    let motion = HeadphoneMotionService()
    let audio = AudioService()
    let transcriber = MicTranscriber()
    let capture = CaptureController()
    let spotter = StreamingSpotter()
    let recorder = SessionRecorder()

    var screen: Screen = .train {
        willSet {
            // Always cancel in-flight capture BEFORE changing screen so a decode/sensors
            // segment can never be routed into the wrong screen (e.g. poisoning Train).
            if newValue != screen {
                capture.cancel()
                spotter.reset()
            }
        }
        didSet { syncCaptureMode() }
    }

    // MARK: Training

    private(set) var dataset = TemplateStore.load()
    private(set) var templateCounts: [String: Int] = [:]
    var selectedWord: String?
    var featureSet: FeatureSet = .all {
        didSet { rebuildClassifier() }
    }
    private(set) var classifier: TemplateClassifier?
    private(set) var evaluation: Evaluation?
    private(set) var ablation: [AblationEntry] = []
    private(set) var isEvaluating = false
    private(set) var isRunningAblation = false
    private(set) var lastTemplateID: Template.ID?
    private(set) var importStatus: String?

    // MARK: Decoding

    var decodeMode: CaptureController.Mode = .hold {
        willSet {
            if newValue != decodeMode {
                capture.cancel()
                spotter.reset()
            }
        }
        didSet { syncCaptureMode() }
    }
    /// Explicit on/off switch for Continuous spotting so it can be paused instantly without changing mode.
    var continuousListening = true {
        didSet { syncCaptureMode() }
    }
    var maxDistance: Double = 1.5
    var minConfidence: Double = 0.05
    private(set) var decoded: [DecodedWord] = []
    private(set) var lastSegment: [MotionSample] = []

    @ObservationIgnored private var keyMonitor: Any?
    @ObservationIgnored private var resignObserver: NSObjectProtocol?
    @ObservationIgnored private var started = false
    @ObservationIgnored private var evaluationGeneration = 0
    @ObservationIgnored private var evaluationTask: Task<Void, Never>?
    @ObservationIgnored private var ablationTask: Task<Void, Never>?

    init() {
        selectedWord = dataset.vocabulary.first
        rebuildCounts()
        rebuildClassifier()
    }

    deinit {
        if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
        }
        if let resignObserver {
            NotificationCenter.default.removeObserver(resignObserver)
        }
    }

    func start() {
        guard !started else { return }
        started = true
        motion.onSample = { [weak self] sample in self?.ingest(sample) }
        motion.onDisconnect = { [weak self] in
            self?.capture.resetStream()
            self?.spotter.reset()
        }
        capture.onSegment = { [weak self] segment in self?.handleSegment(segment) }
        spotter.onSpot = { [weak self] segment, prediction in self?.handleSpotted(segment, prediction: prediction) }
        audio.onRestart = { [weak self] in self?.transcriber.restartIfRunning() }
        motion.start()
        audio.refreshDevices()
        installKeyMonitor()
        installAppLifecycleObserver()
        syncCaptureMode()
    }

    private func ingest(_ sample: MotionSample) {
        capture.ingest(sample)
        spotter.ingest(sample, classifier: classifier, maxDistance: maxDistance, minConfidence: minConfidence)
        recorder.record(sample)
    }

    private func syncCaptureMode() {
        capture.autoEnabled = screen == .decode && decodeMode == .auto
        let shouldSpot = screen == .decode && decodeMode == .stream && continuousListening && classifier != nil
        spotter.isEnabled = shouldSpot
        if !shouldSpot { spotter.reset() }
    }

    private func handleSpotted(_ segment: [MotionSample], prediction: Prediction) {
        guard screen == .decode, decodeMode == .stream, continuousListening else { return }
        lastSegment = segment
        decoded.append(DecodedWord(prediction: prediction))
        recorder.logEvent(segment, kind: "stream",
                          label: prediction.best?.label ?? "", confidence: prediction.confidence)
    }

    private func handleSegment(_ segment: [MotionSample]) {
        lastSegment = segment
        switch screen {
        case .train:
            guard let word = selectedWord else { return }
            addTemplate(Template(label: word, samples: segment))
            recorder.logEvent(segment, kind: "train", label: word, confidence: nil)
        case .decode:
            guard let classifier else { return }
            let prediction = classifier.predict(segment, maxDistance: maxDistance, minConfidence: minConfidence)
            decoded.append(DecodedWord(prediction: prediction))
            recorder.logEvent(segment, kind: prediction.accepted ? "decode" : "reject",
                              label: prediction.best?.label ?? "", confidence: prediction.confidence)
        case .sensors:
            recorder.logEvent(segment, kind: "segment", label: recorder.prompt, confidence: nil)
        }
    }

    // MARK: Space bar = hold to capture

    private func installKeyMonitor() {
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp]) { [weak self] event in
            guard event.keyCode == 49 else { return event }
            let isDown = event.type == .keyDown
            let isRepeat = isDown && event.isARepeat
            let consumed = MainActor.assumeIsolated { () -> Bool in
                guard let self, self.spaceCapturesMotion else { return false }
                if !isDown {
                    self.capture.end()
                } else if !isRepeat {
                    self.capture.begin()
                }
                return true
            }
            return consumed ? nil : event
        }
    }

    private func installAppLifecycleObserver() {
        resignObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didResignActiveNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                // Prevent stuck capture if the user Cmd-Tabs away while holding Space.
                self?.capture.cancel()
            }
        }
    }

    private var spaceCapturesMotion: Bool {
        // Let text fields, sheets, and alerts keep the space bar.
        if NSApp.keyWindow?.attachedSheet != nil { return false }
        if NSApp.keyWindow?.firstResponder is NSText { return false }
        switch screen {
        case .train: return selectedWord != nil
        case .decode: return decodeMode == .hold && classifier != nil
        case .sensors: return recorder.isRecording
        }
    }

    // MARK: Dataset editing

    func templateCount(for word: String) -> Int {
        templateCounts[word] ?? 0
    }

    func templates(for word: String) -> [Template] {
        dataset.templates.filter { $0.label == word }
    }

    func addWord(_ raw: String) {
        let word = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !word.isEmpty, !dataset.vocabulary.contains(word) else { return }
        dataset.vocabulary.append(word)
        selectedWord = word
        persist()
    }

    func removeWord(_ word: String) {
        dataset.vocabulary.removeAll { $0 == word }
        dataset.templates.removeAll { $0.label == word }
        if selectedWord == word { selectedWord = dataset.vocabulary.first }
        persist()
    }

    func addTemplate(_ template: Template) {
        dataset.templates.append(template)
        lastTemplateID = template.id
        persist()
    }

    func deleteTemplate(_ id: Template.ID) {
        dataset.templates.removeAll { $0.id == id }
        persist()
    }

    /// Imports labelled motion takes from a recorded session folder (`motion.csv` + `events.csv`).
    func importSession(from directory: URL) {
        do {
            let imported = try SessionImporter.load(directory: directory)
            guard !imported.templates.isEmpty else {
                importStatus = "No labelled segments found in \(directory.lastPathComponent)."
                return
            }
            for template in imported.templates {
                if !dataset.vocabulary.contains(template.label) {
                    dataset.vocabulary.append(template.label)
                }
                dataset.templates.append(template)
            }
            if selectedWord == nil { selectedWord = dataset.vocabulary.first }
            lastTemplateID = imported.templates.last?.id
            persist()
            let suffix = imported.skippedEvents > 0 ? " (\(imported.skippedEvents) skipped)" : ""
            importStatus = "Imported \(imported.templates.count) takes from \(directory.lastPathComponent)\(suffix)."
        } catch {
            importStatus = "Import failed: \(error.localizedDescription)"
        }
    }

    private func rebuildCounts() {
        var counts: [String: Int] = [:]
        for template in dataset.templates {
            counts[template.label, default: 0] += 1
        }
        templateCounts = counts
    }

    private func persist() {
        rebuildCounts()
        TemplateStore.saveAsync(dataset)
        rebuildClassifier()
    }

    private func rebuildClassifier() {
        evaluationGeneration += 1
        evaluationTask?.cancel()
        ablationTask?.cancel()
        isEvaluating = false
        isRunningAblation = false
        spotter.reset()
        classifier = TemplateClassifier(templates: dataset.templates, featureSet: featureSet)
        evaluation = nil
        ablation = []
        syncCaptureMode()
    }

    func evaluate() {
        guard !isEvaluating else { return }
        evaluationGeneration += 1
        let gen = evaluationGeneration
        isEvaluating = true
        let templates = dataset.templates
        let featureSet = featureSet
        evaluationTask?.cancel()
        evaluationTask = Task {
            let result = await Task.detached(priority: .userInitiated) {
                Evaluation.run(templates: templates, featureSet: featureSet)
            }.value
            // Discard stale result if dataset or featureSet changed mid-run.
            guard gen == self.evaluationGeneration, !Task.isCancelled else { return }
            self.evaluation = result
            self.isEvaluating = false
        }
    }

    func runAblation() {
        guard !isRunningAblation else { return }
        let gen = evaluationGeneration
        isRunningAblation = true
        let templates = dataset.templates
        ablationTask?.cancel()
        ablationTask = Task {
            let entries = await Task.detached(priority: .userInitiated) {
                Evaluation.ablation(templates: templates)
            }.value
            guard gen == self.evaluationGeneration, !Task.isCancelled else { return }
            self.ablation = entries
            self.isRunningAblation = false
        }
    }

    // MARK: Decode transcript

    var transcript: String {
        decoded.filter(\.prediction.accepted).map(\.text).joined(separator: " ")
    }

    func clearDecoded() {
        decoded.removeAll()
        lastSegment = []
    }

    // MARK: Mic

    func toggleMic() async {
        if audio.isRunning {
            transcriber.stop()
            audio.stop()
        } else {
            await audio.start()
            if audio.isRunning { await transcriber.start(sink: audio.sink) }
        }
    }
}
