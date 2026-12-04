import Foundation
import Observation

/// Continuous sliding-window word spotter that scores trailing motion windows directly
/// against trained prototypes, firing once per word at its local-minimum match peak
/// without requiring Space holds or dead-still pauses.
///
/// Designed to be cleanly toggled on/off without affecting Hold Space or Auto-detect modes.
@MainActor @Observable
final class StreamingSpotter {
    static let streamGapSeconds: TimeInterval = 1.0
    static let minWindowSamples = 6
    static let evalStride = 2
    static let maxBufferSamples = 400
    /// Minimum relative distance rise past the local minimum before committing a word.
    /// High enough (15%) to ride through intra-word ripples and fire once at the true end-of-word peak.
    static let peakRiseFactor = 1.15
    /// Maximum dwell past a peak before committing a plateaued match.
    static let maxPeakDwellSeconds: TimeInterval = 0.45
    /// Minimum consecutive qualifying ticks required before committing a peak.
    static let minConfirmHits = 3

    /// Master switch — when `false`, `ingest` is a complete no-op.
    var isEnabled = false {
        didSet {
            if !isEnabled {
                clearPendingState()
                liveScores = []
                activityLevel = 0
                isInCooldown = false
            }
        }
    }

    /// Cooldown after emitting a word so one utterance cannot double-fire.
    var refractorySeconds: TimeInterval = 0.45
    /// Minimum window Fisher-weighted RMS relative to the trained templates' median RMS.
    /// Rejects dead silence and tiny resting sway (which cosine similarity alone would scale-normalize).
    var minActivityRatio: Double = 0.35

    private(set) var liveScores: [RankedLabel] = []
    private(set) var activeCandidate: String?
    private(set) var activityLevel: Double = 0
    private(set) var isInCooldown = false

    @ObservationIgnored var onSpot: (([MotionSample], Prediction) -> Void)?

    private struct PendingMatch {
        var label: String
        var bestDistance: Double
        var prediction: Prediction
        var segment: [MotionSample]
        var hits: Int
        var peakTime: TimeInterval
    }

    @ObservationIgnored private var buffer: [MotionSample] = []
    @ObservationIgnored private var samplesSinceEval = 0
    @ObservationIgnored private var lastSampleTime: TimeInterval?
    @ObservationIgnored private var cooldownUntil: TimeInterval = -.infinity
    @ObservationIgnored private var pending: PendingMatch?

    /// Clears buffer and pending state (call on screen switch, AirPods disconnect, or classifier rebuild).
    func reset() {
        buffer.removeAll(keepingCapacity: true)
        samplesSinceEval = 0
        lastSampleTime = nil
        cooldownUntil = -.infinity
        clearPendingState()
        liveScores = []
        activityLevel = 0
        isInCooldown = false
    }

    func ingest(
        _ sample: MotionSample,
        classifier: TemplateClassifier?,
        maxDistance: Double,
        minConfidence: Double
    ) {
        guard isEnabled, sample.isFinite, let classifier else { return }

        // Flush stale samples on AirPods disconnect or clock discontinuity.
        if let prevT = lastSampleTime, sample.t < prevT || sample.t - prevT > Self.streamGapSeconds {
            reset()
        }
        lastSampleTime = sample.t

        if sample.t < cooldownUntil {
            // Discard tail samples immediately after a commit so the trailing edge of the
            // already-emitted word cannot seed a duplicate match, while still buffering the
            // second half of cooldown for fast back-to-back words.
            let tailDropUntil = cooldownUntil - refractorySeconds * 0.5
            if sample.t >= tailDropUntil {
                appendToBuffer(sample, classifier: classifier)
            }
            isInCooldown = true
            activeCandidate = nil
            return
        }
        isInCooldown = false
        appendToBuffer(sample, classifier: classifier)

        samplesSinceEval += 1
        guard samplesSinceEval >= Self.evalStride else { return }
        samplesSinceEval = 0

        evaluateWindows(at: sample.t, classifier: classifier, maxDistance: maxDistance, minConfidence: minConfidence)
    }

    private func appendToBuffer(_ sample: MotionSample, classifier: TemplateClassifier) {
        buffer.append(sample)
        let retainSeconds = max(2.6, classifier.durationRange.upperBound + 0.8)
        let cutoff = sample.t - retainSeconds
        if let keepFrom = buffer.firstIndex(where: { $0.t >= cutoff }), keepFrom > 0 {
            buffer.removeFirst(keepFrom)
        }
        if buffer.count > Self.maxBufferSamples {
            buffer.removeFirst(buffer.count - Self.maxBufferSamples)
        }
    }

    // MARK: - Window Evaluation & Peak-Commit Trigger

    private func evaluateWindows(
        at now: TimeInterval,
        classifier: TemplateClassifier,
        maxDistance: Double,
        minConfidence: Double
    ) {
        let windows = candidateWindowDurations(for: classifier)
        var bestEval: (ranked: [RankedLabel], weightedRMS: Double, segment: [MotionSample])?

        for duration in windows {
            let startT = now - duration
            guard let startIdx = firstIndex(atOrAfter: startT) else { continue }
            let count = buffer.count - startIdx
            guard count >= Self.minWindowSamples else { continue }
            // Ensure the buffer actually spans most of the requested window (avoid partial startup artifacts).
            let actualSpan = now - buffer[startIdx].t
            guard actualSpan >= duration * 0.75 else { continue }

            let slice = Array(buffer[startIdx..<buffer.count])
            let result = classifier.rankWindow(slice, trim: false)
            guard let top = result.ranked.first, top.distance.isFinite else { continue }

            if bestEval == nil || top.distance < (bestEval!.ranked.first?.distance ?? .infinity) {
                bestEval = (result.ranked, result.weightedRMS, slice)
            }
        }

        guard let best = bestEval, let top = best.ranked.first else {
            activityLevel = 0
            liveScores = []
            commitOrClearPending(at: now)
            return
        }

        liveScores = best.ranked
        let relActivity = best.weightedRMS / max(classifier.medianWeightedRMS, 1e-4)
        activityLevel = min(max(relActivity / 1.5, 0), 1)

        let confidence = TemplateClassifier.margin(best.ranked.map(\.distance))
        let hasEnoughActivity = relActivity >= minActivityRatio
        let qualifies = hasEnoughActivity && top.distance <= maxDistance && confidence >= minConfidence

        if qualifies {
            let prediction = Prediction(ranked: best.ranked, confidence: confidence, accepted: true)
            if var current = pending {
                if current.label == top.label {
                    current.hits += 1
                    if top.distance < current.bestDistance {
                        current.bestDistance = top.distance
                        current.prediction = prediction
                        current.segment = best.segment
                        current.peakTime = now
                        pending = current
                        activeCandidate = current.label
                    } else if current.hits >= Self.minConfirmHits &&
                                (top.distance > current.bestDistance * Self.peakRiseFactor ||
                                 now - current.peakTime >= Self.maxPeakDwellSeconds) {
                        commit(current, at: now)
                    } else {
                        pending = current
                        activeCandidate = current.label
                    }
                } else {
                    // Word identity switched: commit prior word if it had a solid peak, else re-arm.
                    if current.hits >= Self.minConfirmHits && current.bestDistance <= top.distance {
                        commit(current, at: now)
                    } else {
                        pending = PendingMatch(
                            label: top.label,
                            bestDistance: top.distance,
                            prediction: prediction,
                            segment: best.segment,
                            hits: 1,
                            peakTime: now)
                        activeCandidate = top.label
                    }
                }
            } else {
                pending = PendingMatch(
                    label: top.label,
                    bestDistance: top.distance,
                    prediction: prediction,
                    segment: best.segment,
                    hits: 1,
                    peakTime: now)
                activeCandidate = top.label
            }
        } else {
            commitOrClearPending(at: now)
        }
    }

    private func commitOrClearPending(at now: TimeInterval) {
        if let current = pending, current.hits >= 2 {
            commit(current, at: now)
        } else {
            clearPendingState()
        }
    }

    private func commit(_ match: PendingMatch, at now: TimeInterval) {
        let consumedThrough = max(match.segment.last?.t ?? now, now)
        if let keepFrom = buffer.firstIndex(where: { $0.t > consumedThrough }) {
            if keepFrom > 0 { buffer.removeFirst(keepFrom) }
        } else {
            buffer.removeAll(keepingCapacity: true)
        }
        clearPendingState()
        cooldownUntil = now + refractorySeconds
        isInCooldown = true
        onSpot?(match.segment, match.prediction)
    }

    private func clearPendingState() {
        pending = nil
        activeCandidate = nil
    }

    private func candidateWindowDurations(for classifier: TemplateClassifier) -> [TimeInterval] {
        let med = classifier.medianDuration
        let raw = [
            max(0.30, min(2.2, med * 0.78)),
            max(0.35, min(2.4, med)),
            max(0.45, min(2.6, med * 1.28)),
        ]
        var unique: [TimeInterval] = []
        for d in raw {
            if unique.allSatisfy({ abs($0 - d) >= 0.08 }) {
                unique.append(d)
            }
        }
        return unique
    }

    private func firstIndex(atOrAfter t: TimeInterval) -> Int? {
        guard !buffer.isEmpty else { return nil }
        var lo = 0, hi = buffer.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if buffer[mid].t < t { lo = mid + 1 } else { hi = mid }
        }
        return lo < buffer.count ? lo : nil
    }
}
