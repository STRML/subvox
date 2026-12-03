import AVFoundation
import Observation
import Speech

/// Continuous speech-to-text from the microphone. Used as the reference ("ground truth")
/// next to the motion decoder, and to test whether whispering is enough for input.
@MainActor @Observable
final class MicTranscriber {
    private static let maxConsecutiveFastFailures = 4

    private(set) var isRunning = false
    private(set) var text = ""
    private(set) var isOnDevice = false
    private(set) var error: String?

    @ObservationIgnored private let recognizer = SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
    @ObservationIgnored private let box = RequestBox()
    @ObservationIgnored private var task: SFSpeechRecognitionTask?
    @ObservationIgnored private var restartTask: Task<Void, Never>?
    @ObservationIgnored private var sinkID: UUID?
    @ObservationIgnored private weak var sink: AudioSink?
    @ObservationIgnored private var finalized = ""
    @ObservationIgnored private var lastPartial = ""
    @ObservationIgnored private var generation = 0
    @ObservationIgnored private var isStarting = false
    @ObservationIgnored private var taskStartedAt: TimeInterval = 0
    @ObservationIgnored private var consecutiveFastFailures = 0

    func start(sink: AudioSink) async {
        guard !isRunning, !isStarting else { return }
        isStarting = true
        generation += 1
        let startGen = generation
        defer { isStarting = false }

        error = nil

        let status = await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0) }
        }
        // Abort if `stop()` was called while the authorization sheet was open.
        guard startGen == generation, !isRunning else { return }

        guard status == .authorized else {
            error = "Speech recognition not authorized."
            return
        }
        guard let recognizer, recognizer.isAvailable else {
            error = "Speech recognizer unavailable."
            return
        }

        self.sink = sink
        sinkID = sink.add { [box] buffer, _ in box.append(buffer) }
        isRunning = true
        consecutiveFastFailures = 0
        startTask()
    }

    func stop() {
        isRunning = false
        generation += 1
        restartTask?.cancel()
        restartTask = nil
        if let sinkID { sink?.remove(sinkID) }
        sinkID = nil
        box.set(nil)
        task?.cancel()
        task = nil
        lastPartial = ""
    }

    /// Resets the recognition request when the underlying audio device/format changes.
    func restartIfRunning() {
        guard isRunning else { return }
        consecutiveFastFailures = 0
        commitPartialIfNeeded()
        startTask()
    }

    func clear() {
        finalized = ""
        lastPartial = ""
        text = ""
    }

    private func startTask() {
        guard isRunning, let recognizer else { return }
        guard recognizer.isAvailable else {
            error = "Speech recognizer became unavailable."
            stop()
            return
        }

        restartTask?.cancel()
        restartTask = nil
        generation += 1
        lastPartial = ""
        taskStartedAt = ProcessInfo.processInfo.systemUptime

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.addsPunctuation = true
        isOnDevice = recognizer.supportsOnDeviceRecognition
        request.requiresOnDeviceRecognition = isOnDevice
        box.set(request)

        task?.cancel()
        task = recognizer.recognitionTask(
            with: request,
            resultHandler: Self.resultHandler(owner: self, generation: generation))
    }

    private func commitPartialIfNeeded(_ incoming: String? = nil) {
        let candidate = (incoming?.isEmpty == false) ? incoming! : lastPartial
        if !candidate.isEmpty {
            finalized += candidate + " "
        }
        lastPartial = ""
        text = finalized
    }

    private func handle(generation: Int, partial: String?, isFinal: Bool, errorMessage: String?) {
        guard generation == self.generation, isRunning else { return }

        if let partial, !partial.isEmpty {
            lastPartial = partial
            text = finalized + partial
            consecutiveFastFailures = 0
        }

        let failed = errorMessage != nil
        if isFinal || failed {
            // Invalidate this task's generation immediately so a follow-up error/final
            // callback from the same task cannot double-commit or spawn duplicate restarts.
            self.generation += 1
            commitPartialIfNeeded(partial)

            if failed {
                let elapsed = ProcessInfo.processInfo.systemUptime - taskStartedAt
                if elapsed < 1.0 && (partial?.isEmpty ?? true) {
                    consecutiveFastFailures += 1
                } else {
                    consecutiveFastFailures = 0
                }
                if consecutiveFastFailures >= Self.maxConsecutiveFastFailures {
                    self.error = errorMessage ?? "Speech recognition stopped after repeated errors."
                    stop()
                    return
                }
            } else {
                consecutiveFastFailures = 0
            }

            // Recognition tasks end on silence/timeout; keep listening with bounded backoff.
            let delayMs: Int = failed ? min(2000, 300 * max(1, consecutiveFastFailures)) : 50
            restartTask?.cancel()
            restartTask = Task { @MainActor [weak self] in
                try? await Task.sleep(for: .milliseconds(delayMs))
                guard !Task.isCancelled else { return }
                self?.startTask()
            }
        }
    }

    nonisolated private static func resultHandler(owner: MicTranscriber, generation: Int)
        -> (SFSpeechRecognitionResult?, Error?) -> Void
    {
        { [weak owner] result, error in
            let partial = result?.bestTranscription.formattedString
            let isFinal = result?.isFinal ?? false
            let errorMessage = error?.localizedDescription
            Task { @MainActor in
                owner?.handle(generation: generation, partial: partial, isFinal: isFinal, errorMessage: errorMessage)
            }
        }
    }
}

/// The current recognition request, appended to from the audio thread.
private final class RequestBox: @unchecked Sendable {
    private let lock = NSLock()
    private var request: SFSpeechAudioBufferRecognitionRequest?

    func set(_ request: SFSpeechAudioBufferRecognitionRequest?) {
        lock.withLock {
            self.request?.endAudio()
            self.request = request
        }
    }

    func append(_ buffer: AVAudioPCMBuffer) {
        lock.withLock { request?.append(buffer) }
    }
}
