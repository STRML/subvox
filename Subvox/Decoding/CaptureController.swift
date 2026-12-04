import Foundation
import Observation

/// Cuts the continuous motion stream into word-sized segments, either while Space is held
/// or automatically when motion energy rises above a calibrated noise floor.
@MainActor @Observable
final class CaptureController {
    enum Mode: String, CaseIterable, Identifiable {
        case hold = "Hold Space"
        case auto = "Auto-detect"
        case stream = "Continuous"
        var id: String { rawValue }
    }

    static let calibrationSeconds: TimeInterval = 2
    static let prerollSeconds: TimeInterval = 0.3
    static let hangoverSeconds: TimeInterval = 0.35
    static let maxAutoSeconds: TimeInterval = 3
    static let maxHoldSeconds: TimeInterval = 6
    static let minActiveDuration: TimeInterval = 0.15
    static let minActiveSamples = 4
    /// Timestamp gap above which preroll is considered stale (e.g. AirPods reconnect).
    static let streamGapSeconds: TimeInterval = 1.0

    var autoEnabled = false {
        didSet {
            // Cancel rather than emitting a segment that could land on a newly-selected screen.
            if !autoEnabled, isCapturing, !isManual { cancel() }
        }
    }
    var triggerRatio: Double = 3

    private(set) var isCapturing = false
    private(set) var isCalibrating = false
    private(set) var energy: Double = 0
    private(set) var noiseFloor: Double?

    var threshold: Double? { noiseFloor.map { $0 * triggerRatio } }

    var onSegment: (([MotionSample]) -> Void)?

    @ObservationIgnored private var isManual = false
    @ObservationIgnored private var buffer: [MotionSample] = []
    @ObservationIgnored private var preroll: [MotionSample] = []
    @ObservationIgnored private var calibration: [Double] = []
    @ObservationIgnored private var calibrationEnd: TimeInterval?
    @ObservationIgnored private var quietSince: TimeInterval?
    @ObservationIgnored private var activeStartTime: TimeInterval?
    @ObservationIgnored private var activeSampleCount = 0
    @ObservationIgnored private var lastSampleTime: TimeInterval?

    func begin() {
        guard !isCapturing else { return }
        if isCalibrating {
            isCalibrating = false
            calibration.removeAll(keepingCapacity: true)
            calibrationEnd = nil
        }
        isManual = true
        isCapturing = true
        activeStartTime = nil
        activeSampleCount = 0
        quietSince = nil
        buffer = preroll
    }

    func end() {
        guard isCapturing, isManual else { return }
        finish()
    }

    /// Aborts any in-progress capture without emitting a segment.
    func cancel() {
        buffer.removeAll(keepingCapacity: true)
        isCapturing = false
        isManual = false
        quietSince = nil
        activeStartTime = nil
        activeSampleCount = 0
    }

    /// Resets stream-derived state (called when AirPods disconnect or stream resets).
    func resetStream() {
        cancel()
        preroll.removeAll(keepingCapacity: true)
        calibration.removeAll(keepingCapacity: true)
        calibrationEnd = nil
        isCalibrating = false
        energy = 0
        lastSampleTime = nil
    }

    func calibrate() {
        cancel()
        calibration.removeAll(keepingCapacity: true)
        calibrationEnd = nil
        energy = 0
        isCalibrating = true
    }

    func ingest(_ sample: MotionSample) {
        guard sample.isFinite else { return }

        // Detect discontinuities (e.g. AirPods reconnect or non-monotonic clock) and flush stale preroll.
        if let prevT = lastSampleTime, sample.t < prevT || sample.t - prevT > Self.streamGapSeconds {
            preroll.removeAll(keepingCapacity: true)
            if isCapturing { cancel() }
        }
        lastSampleTime = sample.t

        let e = MotionFeatures.energy(sample)
        energy = energy == 0 ? e : (energy * 0.6 + e * 0.4)

        if isCalibrating {
            let end = calibrationEnd ?? sample.t + Self.calibrationSeconds
            calibrationEnd = end
            calibration.append(energy)
            if sample.t >= end {
                let sorted = calibration.sorted()
                noiseFloor = max(sorted[sorted.count / 2], 1e-4)
                isCalibrating = false
                calibration.removeAll(keepingCapacity: true)
                calibrationEnd = nil
            }
        }

        preroll.append(sample)
        let prerollCutoff = sample.t - Self.prerollSeconds
        if let keepFrom = preroll.firstIndex(where: { $0.t >= prerollCutoff }), keepFrom > 0 {
            preroll.removeFirst(keepFrom)
        }
        if preroll.count > 256 {
            preroll.removeFirst(preroll.count - 256)
        }

        if isCapturing {
            buffer.append(sample)
            if activeStartTime == nil { activeStartTime = sample.t }
            activeSampleCount += 1

            let activeDuration = sample.t - (activeStartTime ?? sample.t)
            if isManual {
                if activeDuration > Self.maxHoldSeconds { finish() }
            } else if let threshold {
                if energy < threshold * 0.7 {
                    let since = quietSince ?? sample.t
                    quietSince = since
                    if sample.t - since > Self.hangoverSeconds {
                        finish()
                        return
                    }
                } else {
                    quietSince = nil
                }
                if activeDuration > Self.maxAutoSeconds { finish() }
            }
        } else if autoEnabled, !isCalibrating, let threshold, energy > threshold {
            isManual = false
            isCapturing = true
            quietSince = nil
            activeStartTime = sample.t
            activeSampleCount = 1
            buffer = preroll
        }
    }

    private func finish() {
        let segment = buffer
        let samplesCaptured = activeSampleCount
        let startT = activeStartTime
        buffer.removeAll(keepingCapacity: true)
        isCapturing = false
        isManual = false
        quietSince = nil
        activeStartTime = nil
        activeSampleCount = 0

        // Measure active capture duration (excluding preroll) so accidental taps are rejected.
        guard samplesCaptured >= Self.minActiveSamples,
              let startT,
              let last = segment.last,
              last.t - startT >= Self.minActiveDuration else { return }
        onSegment?(segment)
    }
}
