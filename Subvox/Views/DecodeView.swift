import SwiftUI

/// The "motion → text" screen: segments are classified against the trained vocabulary
/// and appended to a running transcript, with the mic transcript alongside for comparison.
struct DecodeView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if model.classifier == nil {
                    Label("Train at least two words in the Train tab first.", systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                }
                controls
                transcriptPanel
                HStack(alignment: .top, spacing: 16) {
                    lastPredictionPanel
                    micPanel
                }
            }
            .padding(20)
        }
    }

    // MARK: Controls

    private var controls: some View {
        @Bindable var model = model
        @Bindable var capture = model.capture
        return GroupBox {
            VStack(alignment: .leading, spacing: 12) {
                Picker("Segmentation", selection: $model.decodeMode) {
                    ForEach(CaptureController.Mode.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                .frame(maxWidth: 420)

                switch model.decodeMode {
                case .hold:
                    HoldToCaptureButton(
                        title: "Mouth a word",
                        isCapturing: capture.isCapturing,
                        isEnabled: model.classifier != nil && model.motion.status == .streaming,
                        onBegin: capture.begin,
                        onEnd: capture.end)
                case .auto:
                    autoControls
                case .stream:
                    continuousControls
                }

                HStack(spacing: 24) {
                    LabeledContent("Max distance") {
                        Slider(value: $model.maxDistance, in: 0.2...4).frame(width: 140)
                        Text(String(format: "%.2f", model.maxDistance)).monospacedDigit().frame(width: 36)
                    }
                    LabeledContent("Min confidence") {
                        Slider(value: $model.minConfidence, in: 0...0.5).frame(width: 140)
                        Text(String(format: "%.2f", model.minConfidence)).monospacedDigit().frame(width: 36)
                    }
                }
                .font(.callout)
            }
            .padding(6)
        }
    }

    private var autoControls: some View {
        @Bindable var capture = model.capture
        let scaleMax = max((capture.threshold ?? 0.05) * 2, 0.02)
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Button(capture.isCalibrating ? "Calibrating… stay still" : "Calibrate noise floor") {
                    capture.calibrate()
                }
                .disabled(capture.isCalibrating || model.motion.status != .streaming)
                if let floor = capture.noiseFloor {
                    Text(String(format: "floor %.4f", floor)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
                Spacer()
                Circle()
                    .fill(capture.isCapturing ? Color.red : Color.secondary.opacity(0.3))
                    .frame(width: 10, height: 10)
                Text(capture.isCapturing ? "Capturing" : "Listening")
                    .font(.caption)
            }
            LevelMeter(value: capture.energy / scaleMax,
                       marker: capture.threshold.map { $0 / scaleMax },
                       tint: capture.isCapturing ? .red : .blue)
            LabeledContent("Trigger × floor") {
                Slider(value: $capture.triggerRatio, in: 1.5...10).frame(width: 160)
                Text(String(format: "%.1f×", capture.triggerRatio)).monospacedDigit()
            }
            .font(.callout)
            if capture.noiseFloor == nil {
                Text("Calibrate first: keep still for 2 s so the detector learns your resting motion.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var continuousControls: some View {
        @Bindable var model = model
        @Bindable var spotter = model.spotter
        let isActive = spotter.isEnabled && model.motion.status == .streaming
        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Toggle("Continuous spotting", isOn: $model.continuousListening)
                    .toggleStyle(.switch)
                    .disabled(model.classifier == nil)
                Spacer()
                Circle()
                    .fill(spotterStatusColor(isActive: isActive, spotter: spotter))
                    .frame(width: 10, height: 10)
                Text(spotterStatusText(isActive: isActive, spotter: spotter))
                    .font(.caption)
            }
            LevelMeter(
                value: spotter.activityLevel,
                marker: min(spotter.minActivityRatio / 1.5, 1),
                tint: spotter.activeCandidate != nil ? .green : .blue)
            HStack(spacing: 24) {
                LabeledContent("Min activity") {
                    Slider(value: $spotter.minActivityRatio, in: 0.1...0.9).frame(width: 120)
                    Text(String(format: "%.0f%%", spotter.minActivityRatio * 100))
                        .monospacedDigit().frame(width: 36)
                }
                LabeledContent("Cooldown") {
                    Slider(value: $spotter.refractorySeconds, in: 0.2...1.2).frame(width: 120)
                    Text(String(format: "%.2fs", spotter.refractorySeconds))
                        .monospacedDigit().frame(width: 42)
                }
            }
            .font(.callout)
            if !spotter.liveScores.isEmpty {
                let finiteMax = spotter.liveScores.map(\.distance).filter(\.isFinite).max() ?? 1
                let scale = max(finiteMax * 1.2, 1e-6)
                VStack(alignment: .leading, spacing: 4) {
                    Text("Live match scores")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    ForEach(spotter.liveScores.prefix(5)) { candidate in
                        let fill = candidate.distance.isFinite ? max(0, 1 - candidate.distance / scale) : 0
                        HStack {
                            Text(candidate.label).font(.caption).frame(width: 70, alignment: .leading)
                            LevelMeter(
                                value: fill,
                                tint: candidate.label == spotter.activeCandidate ? .green : .blue.opacity(0.6))
                            Text(candidate.distance.isFinite ? String(format: "%.2f", candidate.distance) : "∞")
                                .font(.caption2.monospacedDigit())
                                .frame(width: 40, alignment: .trailing)
                        }
                    }
                }
            } else {
                Text("Scores sliding windows continuously against your trained words and commits once at each match peak. Switch off or pick Hold Space anytime.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func spotterStatusColor(isActive: Bool, spotter: StreamingSpotter) -> Color {
        guard isActive else { return .secondary.opacity(0.3) }
        if spotter.isInCooldown { return .orange }
        if spotter.activeCandidate != nil { return .green }
        return .blue
    }

    private func spotterStatusText(isActive: Bool, spotter: StreamingSpotter) -> String {
        guard isActive else { return model.continuousListening ? "Waiting for AirPods" : "Paused" }
        if spotter.isInCooldown { return "Cooldown" }
        if let candidate = spotter.activeCandidate { return "Matching “\(candidate)”" }
        return "Listening"
    }

    // MARK: Transcript

    private var transcriptPanel: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("Decoded from motion").font(.headline)
                    Spacer()
                    Button("Clear", action: model.clearDecoded)
                        .disabled(model.decoded.isEmpty)
                }
                if model.decoded.isEmpty {
                    Text("Mouth a trained word…")
                        .font(.system(size: 28, weight: .regular, design: .rounded))
                        .foregroundStyle(.tertiary)
                        .frame(maxWidth: .infinity, minHeight: 80, alignment: .topLeading)
                } else {
                    decodedText
                        .font(.system(size: 28, weight: .medium, design: .rounded))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, minHeight: 80, alignment: .topLeading)
                }
                Text("Faded words were rejected by the distance/confidence thresholds.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            .padding(6)
        }
    }

    private var decodedText: Text {
        model.decoded.reduce(Text("")) { text, word in
            let piece = Text(word.text + " ")
            return text + (word.prediction.accepted ? piece : piece.foregroundColor(.secondary.opacity(0.4)))
        }
    }

    // MARK: Diagnostics

    private var lastPredictionPanel: some View {
        GroupBox("Last segment") {
            VStack(alignment: .leading, spacing: 8) {
                if let prediction = model.decoded.last?.prediction {
                    let finiteMax = prediction.ranked.map(\.distance).filter(\.isFinite).max() ?? 1
                    let scale = max(finiteMax * 1.2, 1e-6)
                    ForEach(prediction.ranked) { candidate in
                        let fill = candidate.distance.isFinite ? max(0, 1 - candidate.distance / scale) : 0
                        HStack {
                            Text(candidate.label).frame(width: 70, alignment: .leading)
                            LevelMeter(value: fill,
                                       tint: candidate == prediction.best ? .green : .gray)
                            Text(candidate.distance.isFinite ? String(format: "%.2f", candidate.distance) : "∞")
                                .font(.caption.monospacedDigit())
                                .frame(width: 40, alignment: .trailing)
                        }
                    }
                    Text(String(format: "Confidence %.2f · %@", prediction.confidence,
                                prediction.accepted ? "accepted" : "rejected"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    SignalPlot(title: "Rotation rate", samples: model.lastSegment,
                               channels: SignalPlot.rotation, minScale: 0.05, height: 60)
                } else {
                    Text("DTW distance to each word's closest take appears here.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(6)
        }
    }

    private var micPanel: some View {
        GroupBox("Microphone transcript (reference)") {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Button(model.audio.isRunning ? "Stop Mic" : "Start Mic") {
                        Task { await model.toggleMic() }
                    }
                    LevelMeter(value: Double(model.audio.level))
                    Button("Clear", action: model.transcriber.clear)
                }
                Text(model.transcriber.text.isEmpty ? "Whisper or speak to compare against the motion decoder." : model.transcriber.text)
                    .foregroundStyle(model.transcriber.text.isEmpty ? .secondary : .primary)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, minHeight: 60, alignment: .topLeading)
                if model.transcriber.isRunning {
                    Text(model.transcriber.isOnDevice ? "On-device recognition" : "Server recognition")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                if let error = model.audio.error ?? model.transcriber.error {
                    Text(error).font(.caption).foregroundStyle(.red)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(6)
        }
    }
}
