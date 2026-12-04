import Foundation
import simd

struct Template: Codable, Identifiable, Hashable, Sendable {
    var id = UUID()
    var label: String
    var samples: [MotionSample]
    var createdAt = Date()

    var duration: TimeInterval {
        guard let first = samples.first, let last = samples.last else { return 0 }
        return max(0, last.t - first.t)
    }
}

struct RankedLabel: Identifiable, Hashable, Sendable {
    var label: String
    var distance: Double
    var id: String { label }
}

struct Prediction: Hashable, Sendable {
    var ranked: [RankedLabel]
    /// 0…1 margin between the best and second-best class.
    var confidence: Double
    var accepted: Bool

    var best: RankedLabel? { ranked.first }
}

/// Discriminative signal summary for a single sensor axis (e.g. `rx`, `az`, `drx`).
struct ChannelSignal: Identifiable, Hashable, Sendable {
    var name: String
    /// One-way ANOVA F-ratio across classes averaged over time (> 1 indicates class separation).
    var fRatio: Double
    /// Normalized classifier weight applied to this axis.
    var weight: Double
    var id: String { name }
}

/// One row of an automated feature-set ablation sweep.
struct AblationEntry: Identifiable, Hashable, Sendable {
    var featureSet: FeatureSet
    var accuracy: Double
    var pValue: Double
    var id: Int { featureSet.rawValue }
}

/// Deterministic fast PRNG for reproducible permutation tests.
struct SplitMix64: RandomNumberGenerator, Sendable {
    private var state: UInt64

    init(seed: UInt64) {
        self.state = seed == 0 ? 0x9e3779b97f4a7c15 : seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
    }
}

/// Small-vocabulary silent-speech recognizer combining:
/// 1. Robust trimmed class prototypes + shift-tolerant matched-filter cosine matching (optimal in low SNR),
/// 2. Tight-band SIMD symmetric DTW against class prototypes (handles nonlinear speaking-rate warps),
/// 3. Leak-free ANOVA F-ratio channel weighting (suppresses pure-noise axes).
struct TemplateClassifier: Sendable {
    static let prototypeFrames = 24
    static let clipLimit: Float = 4.0

    let featureSet: FeatureSet
    let channelSignals: [ChannelSignal]
    let kNeighbors: Int
    /// Median duration (seconds) of the trimmed training templates.
    let medianDuration: TimeInterval
    /// Observed duration bounds (seconds) across trimmed training templates.
    let durationRange: ClosedRange<TimeInterval>
    /// Median Fisher-weighted RMS amplitude across trimmed training templates (used to reject
    /// dead silence during continuous streaming word spotting).
    let medianWeightedRMS: Double

    private struct Prototype: Sendable {
        let labelIndex: Int
        let sequence: FeatureSequence
    }

    private let sortedLabels: [String]
    private let prototypes: [Prototype]
    private let invScales: [Float]
    private let weights: [Float]

    var labels: [String] { sortedLabels }

    init?(templates: [Template], featureSet: FeatureSet, useChannelWeights: Bool = true) {
        guard !featureSet.isEmpty else { return nil }

        // Filter out empty/degenerate templates so a bad take can never zero out channel scales.
        var validLabels: [String] = []
        var rawSeqs: [FeatureSequence] = []
        var trimmedDurations: [TimeInterval] = []
        validLabels.reserveCapacity(templates.count)
        rawSeqs.reserveCapacity(templates.count)
        trimmedDurations.reserveCapacity(templates.count)

        for template in templates {
            let trimmed = MotionFeatures.trim(template.samples)
            guard trimmed.count >= 2 else { continue }
            let seq = MotionFeatures.sequence(trimmed, set: featureSet)
            guard !seq.isEmpty else { continue }
            validLabels.append(template.label)
            rawSeqs.append(seq)
            if let first = trimmed.first, let last = trimmed.last {
                trimmedDurations.append(max(0.2, last.t - first.t))
            }
        }

        let uniqueLabels = Array(Set(validLabels)).sorted()
        guard uniqueLabels.count >= 2 else { return nil }

        let scales = MotionFeatures.channelScales(rawSeqs)
        guard !scales.isEmpty else { return nil }

        let labelToIndex = Dictionary(uniqueKeysWithValues: uniqueLabels.enumerated().map { ($1, $0) })
        let labelIndices = validLabels.map { labelToIndex[$0]! }
        var classCounts = [Int](repeating: 0, count: uniqueLabels.count)
        for idx in labelIndices { classCounts[idx] += 1 }
        let minClassCount = classCounts.min() ?? 1

        let invScales = scales.map { 1.0 / $0 }
        let resampledClipped = rawSeqs.map {
            $0.multiplied(by: invScales).clipped(limit: Self.clipLimit).resampled(to: Self.prototypeFrames)
        }

        let fRatios = Self.channelFRatios(
            sequences: resampledClipped, labels: labelIndices, classCount: uniqueLabels.count)
        let weights = useChannelWeights
            ? Self.weightsFromFRatios(fRatios)
            : [Float](repeating: 1, count: scales.count)

        let names = MotionFeatures.channelNames(for: featureSet)
        let signals = (0..<scales.count).map { d in
            ChannelSignal(
                name: d < names.count ? names[d] : "ch\(d)",
                fRatio: d < fRatios.count ? fRatios[d] : 1,
                weight: Double(weights[d])
            )
        }

        // Build one outlier-resistant trimmed-mean prototype per word.
        let prototypes: [Prototype] = (0..<uniqueLabels.count).map { c in
            var members: [FeatureSequence] = []
            for (idx, seq) in zip(labelIndices, resampledClipped) where idx == c {
                members.append(seq)
            }
            let proto = Self.buildTrimmedPrototype(members: members, weights: weights)
            return Prototype(labelIndex: c, sequence: proto)
        }

        let sortedDurations = trimmedDurations.sorted()
        let medDur = sortedDurations.isEmpty ? 0.9 : sortedDurations[sortedDurations.count / 2]
        let minDur = max(0.25, sortedDurations.first ?? medDur)
        let maxDur = max(minDur, min(3.0, sortedDurations.last ?? medDur))

        let templateRMSValues = rawSeqs.map { seq -> Double in
            let weighted = seq.multiplied(by: invScales).clipped(limit: Self.clipLimit).multiplied(by: weights)
            return Self.sequenceRMS(weighted)
        }.sorted()
        let medRMS = templateRMSValues.isEmpty ? 0.5 : templateRMSValues[templateRMSValues.count / 2]

        self.featureSet = featureSet
        self.channelSignals = signals
        self.kNeighbors = min(3, max(1, minClassCount))
        self.medianDuration = max(0.3, min(2.5, medDur))
        self.durationRange = minDur...maxDur
        self.medianWeightedRMS = max(medRMS, 1e-4)
        self.sortedLabels = uniqueLabels
        self.prototypes = prototypes
        self.invScales = invScales
        self.weights = weights
    }

    func rank(_ samples: [MotionSample]) -> [RankedLabel] {
        rankWindow(samples, trim: true).ranked
    }

    /// Scores a candidate sample slice, returning both ranked class distances and the slice's
    /// Fisher-weighted RMS amplitude (used by `StreamingSpotter` to gate out resting silence).
    func rankWindow(_ samples: [MotionSample], trim: Bool = false) -> (ranked: [RankedLabel], weightedRMS: Double) {
        let input = trim ? MotionFeatures.trim(samples) : samples
        let raw = MotionFeatures.sequence(input, set: featureSet)
        guard !raw.isEmpty else {
            return (sortedLabels.map { RankedLabel(label: $0, distance: .infinity) }, 0)
        }
        let clipped = raw.multiplied(by: invScales).clipped(limit: Self.clipLimit)
        let querySeq = clipped.multiplied(by: weights)
        let rms = Self.sequenceRMS(querySeq)
        let queryResampled = clipped.resampled(to: Self.prototypeFrames).multiplied(by: weights)

        var scratchPrev: [Float] = []
        var scratchCurr: [Float] = []
        var results: [RankedLabel] = []
        results.reserveCapacity(sortedLabels.count)

        for proto in prototypes {
            let cosDist = Self.shiftCosineDistance(queryResampled, proto.sequence, maxShift: 3)
            let dtwDist = DTW.distance(
                querySeq, proto.sequence,
                bandFraction: 0.18,
                scratchPrev: &scratchPrev,
                scratchCurr: &scratchCurr)
            // Hybrid matched-filter cosine (strong at low SNR) + tight-band DTW (handles nonlinear warps).
            let combined = Double(cosDist) * 0.65 + Double(dtwDist) * 0.35
            results.append(RankedLabel(label: sortedLabels[proto.labelIndex], distance: combined))
        }

        results.sort {
            if $0.distance != $1.distance { return $0.distance < $1.distance }
            return $0.label < $1.label
        }
        return (results, rms)
    }

    private static func sequenceRMS(_ seq: FeatureSequence) -> Double {
        guard !seq.isEmpty else { return 0 }
        var sumSq: Double = 0
        let stride = seq.stride
        let d = seq.channelCount
        for i in 0..<seq.frameCount {
            let base = i * stride
            for c in 0..<d {
                let v = Double(seq.data[base + c])
                sumSq += v * v
            }
        }
        return (sumSq / Double(seq.frameCount * d)).squareRoot()
    }

    func predict(_ samples: [MotionSample], maxDistance: Double, minConfidence: Double) -> Prediction {
        let ranked = rank(samples)
        let confidence = Self.margin(ranked.map(\.distance))
        let bestDist = ranked.first?.distance ?? .infinity
        let accepted = bestDist.isFinite && bestDist <= maxDistance && confidence >= minConfidence
        return Prediction(ranked: ranked, confidence: confidence, accepted: accepted)
    }

    static func margin(_ sortedDistances: [Double]) -> Double {
        guard sortedDistances.count >= 2,
              sortedDistances[0].isFinite,
              sortedDistances[1].isFinite,
              sortedDistances[1] > 0 else { return 0 }
        return max(0, min(1, 1 - sortedDistances[0] / sortedDistances[1]))
    }

    // MARK: - Prototype & Matched-Filter Helpers

    /// Builds an outlier-resistant trimmed-mean prototype across takes of one word.
    static func buildTrimmedPrototype(members: [FeatureSequence], weights: [Float]) -> FeatureSequence {
        guard let first = members.first, !first.isEmpty else { return .empty }
        let m = first.frameCount
        let d = first.channelCount
        let stride = first.stride
        let count = members.count
        var proto = [Float](repeating: 0, count: m * stride)
        var vals = [Float](repeating: 0, count: count)
        let trimK = count >= 5 ? max(1, count / 5) : 0
        let keepCount = Float(max(1, count - 2 * trimK))

        for t in 0..<m {
            let off = t * stride
            for ch in 0..<d {
                for k in 0..<count { vals[k] = members[k].data[off + ch] }
                if trimK > 0 { vals.sort() }
                var sum: Float = 0
                for k in trimK..<(count - trimK) { sum += vals[k] }
                proto[off + ch] = (sum / keepCount) * weights[ch]
            }
        }
        return FeatureSequence(frameCount: m, channelCount: d, stride: stride, data: proto)
    }

    /// Shift-tolerant matched-filter cosine distance (`1 - max_shift cos(q, proto)`), in `[0, 2]`.
    static func shiftCosineDistance(_ q: FeatureSequence, _ p: FeatureSequence, maxShift: Int = 3) -> Float {
        let m = min(q.frameCount, p.frameCount)
        guard m > 0, q.channelCount == p.channelCount, q.channelCount > 0 else { return 2 }
        let stride = q.stride
        let chunks = stride >> 2
        var bestCos: Float = -1

        q.data.withUnsafeBufferPointer { qPtr in
            p.data.withUnsafeBufferPointer { pPtr in
                let qBase = qPtr.baseAddress!
                let pBase = pPtr.baseAddress!
                for shift in -maxShift...maxShift {
                    let iStart = max(0, -shift)
                    let iEnd = min(m, m - shift)
                    guard iStart < iEnd else { continue }
                    var dotAcc = SIMD4<Float>.zero
                    var nqAcc = SIMD4<Float>.zero
                    var npAcc = SIMD4<Float>.zero
                    for i in iStart..<iEnd {
                        let qOff = i * stride
                        let pOff = (i + shift) * stride
                        for k in 0..<chunks {
                            let idx = k << 2
                            let vq = SIMD4<Float>(qBase[qOff + idx], qBase[qOff + idx + 1], qBase[qOff + idx + 2], qBase[qOff + idx + 3])
                            let vp = SIMD4<Float>(pBase[pOff + idx], pBase[pOff + idx + 1], pBase[pOff + idx + 2], pBase[pOff + idx + 3])
                            dotAcc += vq * vp
                            nqAcc += vq * vq
                            npAcc += vp * vp
                        }
                    }
                    let denom = (nqAcc.sum() * npAcc.sum()).squareRoot()
                    let cosSim = denom > 1e-8 ? (dotAcc.sum() / denom) : 0
                    if cosSim > bestCos { bestCos = cosSim }
                }
            }
        }
        return max(0, 1 - bestCos)
    }

    // MARK: - Channel SNR / ANOVA F-ratio weighting

    /// Computes one-way ANOVA F-ratio per channel across classes, averaged over time bins.
    /// Pure-noise channels yield F ≈ 1; discriminative jaw axes yield F >> 1.
    static func channelFRatios(
        sequences: [FeatureSequence],
        labels: [Int],
        classCount: Int,
        phaseBins: Int = 12,
        excluding excludedIndex: Int? = nil
    ) -> [Double] {
        guard let dims = sequences.first(where: { !$0.isEmpty })?.channelCount,
              dims > 0, classCount >= 2 else { return [] }

        let resampled = sequences.map {
            $0.frameCount == phaseBins ? $0 : $0.resampled(to: phaseBins)
        }
        var classCounts = [Int](repeating: 0, count: classCount)
        var totalN = 0
        for i in 0..<sequences.count {
            if i == excludedIndex || sequences[i].isEmpty { continue }
            classCounts[labels[i]] += 1
            totalN += 1
        }
        let activeClasses = classCounts.filter { $0 > 0 }.count
        guard activeClasses >= 2, totalN > activeClasses else {
            return [Double](repeating: 1, count: dims)
        }

        let dfBetween = Double(activeClasses - 1)
        let dfWithin = Double(totalN - activeClasses)
        var fSum = [Double](repeating: 0, count: dims)
        var classMean = [Double](repeating: 0, count: classCount)

        for bin in 0..<phaseBins {
            for d in 0..<dims {
                var grandSum = 0.0
                for c in 0..<classCount { classMean[c] = 0 }

                for i in 0..<resampled.count {
                    if i == excludedIndex || resampled[i].isEmpty { continue }
                    let v = Double(resampled[i].data[bin * resampled[i].stride + d])
                    grandSum += v
                    classMean[labels[i]] += v
                }
                let grandMean = grandSum / Double(totalN)
                for c in 0..<classCount where classCounts[c] > 0 {
                    classMean[c] /= Double(classCounts[c])
                }

                var ssBetween = 0.0
                for c in 0..<classCount where classCounts[c] > 0 {
                    let diff = classMean[c] - grandMean
                    ssBetween += Double(classCounts[c]) * diff * diff
                }

                var ssWithin = 0.0
                for i in 0..<resampled.count {
                    if i == excludedIndex || resampled[i].isEmpty { continue }
                    let v = Double(resampled[i].data[bin * resampled[i].stride + d])
                    let diff = v - classMean[labels[i]]
                    ssWithin += diff * diff
                }

                let msBetween = ssBetween / dfBetween
                let msWithin = ssWithin / dfWithin
                let f = msWithin > 1e-12 ? (msBetween / msWithin) : 1.0
                fSum[d] += min(f, 50.0)
            }
        }
        return fSum.map { $0 / Double(phaseBins) }
    }

    /// Converts F-ratios into RMS-normalized channel multipliers for Euclidean/cosine distance.
    static func weightsFromFRatios(_ fRatios: [Double]) -> [Float] {
        guard !fRatios.isEmpty else { return [] }
        let raw = fRatios.map { f -> Double in
            let excess = max(f - 0.75, 0.04)
            return min(excess, 25.0).squareRoot()
        }
        let meanSq = raw.reduce(0.0) { $0 + $1 * $1 } / Double(raw.count)
        let rms = max(meanSq.squareRoot(), 1e-6)
        return raw.map { Float($0 / rms) }
    }
}

/// Leave-one-out accuracy plus a statistically calibrated label-permutation test: the honest
/// answer to "is the motion stream statistically distinguishable between words?"
struct Evaluation: Sendable {
    var labels: [String]
    /// confusion[actual][predicted]
    var confusion: [[Int]]
    var accuracy: Double
    /// Accuracy of always guessing the most common label.
    var chance: Double
    var permutationMean: Double
    var permutationP95: Double
    var pValue: Double
    var permutations: Int
    var templateCount: Int
    /// Per-axis signal strength sorted from strongest to weakest.
    var channelSignals: [ChannelSignal] = []
    /// True when takes were recorded in contiguous single-word blocks (risk of drift confound).
    var hasBlockOrderRisk: Bool = false

    /// Number of phase bins used for ultra-fast Gram-matrix matched-filter evaluation.
    private static let evalBins = 16 // Multiple of 4 for SIMD4 channel vectors

    static func run(
        templates: [Template],
        featureSet: FeatureSet,
        permutations: Int = 500,
        seed: UInt64? = nil
    ) -> Evaluation? {
        guard !featureSet.isEmpty else { return nil }

        // Keep only non-empty valid templates.
        var validTemplates: [Template] = []
        var rawSeqs: [FeatureSequence] = []
        validTemplates.reserveCapacity(templates.count)
        rawSeqs.reserveCapacity(templates.count)

        for template in templates {
            let trimmed = MotionFeatures.trim(template.samples)
            guard trimmed.count >= 2 else { continue }
            let seq = MotionFeatures.sequence(trimmed, set: featureSet)
            guard !seq.isEmpty else { continue }
            validTemplates.append(template)
            rawSeqs.append(seq)
        }

        let labels = Array(Set(validTemplates.map(\.label))).sorted()
        let counts = Dictionary(grouping: validTemplates, by: \.label).mapValues(\.count)
        guard labels.count >= 2, counts.values.allSatisfy({ $0 >= 2 }) else { return nil }

        let scales = MotionFeatures.channelScales(rawSeqs)
        guard !scales.isEmpty else { return nil }

        let n = rawSeqs.count
        let dCount = scales.count
        let classCount = labels.count
        let m = Self.evalBins
        let invScales = scales.map { 1.0 / $0 }

        // Pack into sample-major SIMD4 layout: `chanVecs[(i * dCount + d) * 4 + v]`
        // so the hot LOO loop over `(i, d)` streams sequentially through L1 cache.
        let vecsPerItem = m / 4 // 4 SIMD4<Float> vectors = 16 floats
        var chanVecs = [SIMD4<Float>](repeating: .zero, count: n * dCount * vecsPerItem)
        var chanNormSq = [Float](repeating: 0, count: n * dCount)

        for i in 0..<n {
            let res = rawSeqs[i]
                .multiplied(by: invScales)
                .clipped(limit: TemplateClassifier.clipLimit)
                .resampled(to: m)
            for d in 0..<dCount {
                let dstBase = (i * dCount + d) * vecsPerItem
                var nSq: Float = 0
                for v in 0..<vecsPerItem {
                    let t0 = v * 4
                    let vec = SIMD4<Float>(
                        res.data[(t0 + 0) * res.stride + d],
                        res.data[(t0 + 1) * res.stride + d],
                        res.data[(t0 + 2) * res.stride + d],
                        res.data[(t0 + 3) * res.stride + d]
                    )
                    chanVecs[dstBase + v] = vec
                    nSq += (vec * vec).sum()
                }
                chanNormSq[i * dCount + d] = nSq
            }
        }

        // Precompute permutation-invariant grand sums, total energy, and LOO grand norms ONCE.
        let invNMinus1 = 1.0 / Float(max(1, n - 1))
        var totalSqByChan = [Float](repeating: 0, count: dCount)
        var grandSqLOOByID = [Float](repeating: 0, count: n * dCount)
        for d in 0..<dCount {
            var g0 = SIMD4<Float>.zero, g1 = SIMD4<Float>.zero, g2 = SIMD4<Float>.zero, g3 = SIMD4<Float>.zero
            var dTotSq: Float = 0
            for i in 0..<n {
                let off = (i * dCount + d) * vecsPerItem
                g0 += chanVecs[off + 0]
                g1 += chanVecs[off + 1]
                g2 += chanVecs[off + 2]
                g3 += chanVecs[off + 3]
                dTotSq += chanNormSq[i * dCount + d]
            }
            totalSqByChan[d] = dTotSq
            let grandNormSq = (g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3).sum()
            for i in 0..<n {
                let off = (i * dCount + d) * vecsPerItem
                let gDot = (
                    chanVecs[off + 0] * g0 + chanVecs[off + 1] * g1 +
                    chanVecs[off + 2] * g2 + chanVecs[off + 3] * g3
                ).sum()
                let xiSq = chanNormSq[i * dCount + d]
                grandSqLOOByID[i * dCount + d] = max(0, grandNormSq - 2 * gDot + xiSq)
            }
        }

        let labelIndex = Dictionary(uniqueKeysWithValues: labels.enumerated().map { ($1, $0) })
        let truth = validTemplates.map { labelIndex[$0.label]! }
        let immutableVecs = chanVecs
        let immutableNormSq = chanNormSq
        let immutableTotalSq = totalSqByChan
        let immutableGrandSqLOO = grandSqLOOByID
        let dfBetween = Float(classCount - 1)
        let dfWithin = Float(max(1, n - 1 - classCount))

        // Reusable per-worker scratch buffers so 2,000+ permutations perform zero heap allocations.
        struct EvalScratch {
            var classCounts: [Int]
            var classSums: [SIMD4<Float>]
            var classSumNormSq: [Float]
            var dotByCD: [Float]
            var protoNormByCD: [Float]
            var wSq: [Float]

            init(dCount: Int, classCount: Int, vecsPerItem: Int) {
                classCounts = [Int](repeating: 0, count: classCount)
                classSums = [SIMD4<Float>](repeating: .zero, count: dCount * classCount * vecsPerItem)
                classSumNormSq = [Float](repeating: 0, count: dCount * classCount)
                dotByCD = [Float](repeating: 0, count: classCount * dCount)
                protoNormByCD = [Float](repeating: 0, count: classCount * dCount)
                wSq = [Float](repeating: 1, count: dCount)
            }
        }

        // Exact leak-free LOO matched-filter cosine evaluator with per-fold Fisher weights.
        // Because the exact same procedure runs for `truth` and every permutation `shuffled`,
        // the permutation p-value is strictly calibrated (no false-positive inflation on noise).
        @Sendable func evaluateLOO(
            _ assignment: [Int],
            scratch: inout EvalScratch,
            predictions: inout [Int]?
        ) -> Double {
            for c in 0..<classCount { scratch.classCounts[c] = 0 }
            for c in assignment { scratch.classCounts[c] += 1 }

            let totalClassVecs = dCount * classCount * vecsPerItem
            for idx in 0..<totalClassVecs { scratch.classSums[idx] = .zero }

            immutableVecs.withUnsafeBufferPointer { xPtr in
                scratch.classSums.withUnsafeMutableBufferPointer { csPtr in
                    scratch.classSumNormSq.withUnsafeMutableBufferPointer { csnPtr in
                        let xBase = xPtr.baseAddress!
                        let csBase = csPtr.baseAddress!
                        let csnBase = csnPtr.baseAddress!

                        // 1. Accumulate class sums sequentially through sample-major `xBase`.
                        for i in 0..<n {
                            let c = assignment[i]
                            let iBase = i * dCount * vecsPerItem
                            for d in 0..<dCount {
                                let xOff = iBase + d * vecsPerItem
                                let cOff = (d * classCount + c) * vecsPerItem
                                csBase[cOff + 0] += xBase[xOff + 0]
                                csBase[cOff + 1] += xBase[xOff + 1]
                                csBase[cOff + 2] += xBase[xOff + 2]
                                csBase[cOff + 3] += xBase[xOff + 3]
                            }
                        }
                        for d in 0..<dCount {
                            let dCBase = d * classCount * vecsPerItem
                            for c in 0..<classCount {
                                let cOff = dCBase + c * vecsPerItem
                                let s0 = csBase[cOff + 0], s1 = csBase[cOff + 1]
                                let s2 = csBase[cOff + 2], s3 = csBase[cOff + 3]
                                csnBase[d * classCount + c] = (s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3).sum()
                            }
                        }
                    }
                }
            }

            // 2. For each sample i, subtract i in O(1) from its own class to get EXACT LOO:
            //    - LOO Fisher channel weights w_sq[d] (zero label leakage from i!),
            //    - LOO prototype cosine similarity to every class c.
            var hits = 0
            immutableVecs.withUnsafeBufferPointer { xPtr in
                immutableNormSq.withUnsafeBufferPointer { normPtr in
                    immutableGrandSqLOO.withUnsafeBufferPointer { grandPtr in
                        scratch.classSums.withUnsafeBufferPointer { csPtr in
                            scratch.classSumNormSq.withUnsafeBufferPointer { csnPtr in
                                scratch.dotByCD.withUnsafeMutableBufferPointer { dotPtr in
                                    scratch.protoNormByCD.withUnsafeMutableBufferPointer { pNormPtr in
                                        scratch.wSq.withUnsafeMutableBufferPointer { wPtr in
                                            let xBase = xPtr.baseAddress!
                                            let normBase = normPtr.baseAddress!
                                            let grandBase = grandPtr.baseAddress!
                                            let csBase = csPtr.baseAddress!
                                            let csnBase = csnPtr.baseAddress!
                                            let dotBase = dotPtr.baseAddress!
                                            let pNormBase = pNormPtr.baseAddress!
                                            let wBase = wPtr.baseAddress!

                                            for i in 0..<n {
                                                let ci = assignment[i]
                                                let idBase = i * dCount
                                                let iVecBase = idBase * vecsPerItem
                                                var wSqMean: Float = 0

                                                for d in 0..<dCount {
                                                    let xOff = iVecBase + d * vecsPerItem
                                                    let xiSq = normBase[idBase + d]
                                                    let dCBase = d * classCount * vecsPerItem
                                                    let csnOff = d * classCount

                                                    let x0 = xBase[xOff + 0], x1 = xBase[xOff + 1]
                                                    let x2 = xBase[xOff + 2], x3 = xBase[xOff + 3]

                                                    var ssBetween: Float = 0
                                                    for c in 0..<classCount {
                                                        let cOff = dCBase + c * vecsPerItem
                                                        let rawDot = (
                                                            x0 * csBase[cOff + 0] + x1 * csBase[cOff + 1] +
                                                            x2 * csBase[cOff + 2] + x3 * csBase[cOff + 3]
                                                        ).sum()

                                                        let cnt = Float(c == ci ? (scratch.classCounts[c] - 1) : scratch.classCounts[c])
                                                        let invCnt = 1.0 / max(cnt, 1)
                                                        let sumSqLOO: Float
                                                        let dotLOO: Float
                                                        if c == ci {
                                                            dotLOO = (rawDot - xiSq) * invCnt
                                                            sumSqLOO = max(0, csnBase[csnOff + c] - 2 * rawDot + xiSq)
                                                        } else {
                                                            dotLOO = rawDot * invCnt
                                                            sumSqLOO = csnBase[csnOff + c]
                                                        }
                                                        dotBase[c * dCount + d] = dotLOO
                                                        pNormBase[c * dCount + d] = sumSqLOO * invCnt * invCnt
                                                        ssBetween += sumSqLOO * invCnt
                                                    }

                                                    let grandSqTerm = grandBase[idBase + d] * invNMinus1
                                                    let ssBetweenFinal = max(0, ssBetween - grandSqTerm)
                                                    let ssTotalLOO = max(0, (immutableTotalSq[d] - xiSq) - grandSqTerm)
                                                    let ssWithin = max(1e-9, ssTotalLOO - ssBetweenFinal)
                                                    let fRatio = min(50.0, (ssBetweenFinal / dfBetween) / (ssWithin / dfWithin))
                                                    let w2 = min(25.0, max(fRatio - 0.75, 0.04))
                                                    wBase[d] = w2
                                                    wSqMean += w2
                                                }

                                                let invW = wSqMean > 1e-8 ? (Float(dCount) / wSqMean) : 1.0
                                                var qNormSq: Float = 0
                                                for d in 0..<dCount {
                                                    let w2 = wBase[d] * invW
                                                    wBase[d] = w2
                                                    qNormSq += w2 * normBase[idBase + d]
                                                }

                                                var bestClass = i % classCount
                                                var bestCos: Float = -.infinity
                                                for c in 0..<classCount {
                                                    let cBase = c * dCount
                                                    var dot: Float = 0
                                                    var pNormSq: Float = 0
                                                    for d in 0..<dCount {
                                                        let w2 = wBase[d]
                                                        dot += w2 * dotBase[cBase + d]
                                                        pNormSq += w2 * pNormBase[cBase + d]
                                                    }
                                                    let denom = (qNormSq * pNormSq).squareRoot()
                                                    let cosSim = denom > 1e-8 ? (dot / denom) : -1
                                                    if cosSim > bestCos {
                                                        bestCos = cosSim
                                                        bestClass = c
                                                    }
                                                }

                                                predictions?[i] = bestClass
                                                if bestClass == ci { hits += 1 }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return Double(hits) / Double(n)
        }

        var mainScratch = EvalScratch(dCount: dCount, classCount: classCount, vecsPerItem: vecsPerItem)
        var predsOpt: [Int]? = [Int](repeating: 0, count: n)
        let observed = evaluateLOO(truth, scratch: &mainScratch, predictions: &predsOpt)
        let predicted = predsOpt ?? []
        var confusion = [[Int]](repeating: [Int](repeating: 0, count: classCount), count: classCount)
        for i in 0..<n { confusion[truth[i]][predicted[i]] += 1 }

        // Parallel permutation test with independent deterministic seeds per worker chunk.
        let baseSeed = seed ?? UInt64.random(in: 1...UInt64.max)
        let permCount = max(0, permutations)
        let workerCount = max(1, min(ProcessInfo.processInfo.activeProcessorCount, max(1, permCount / 32)))
        let nullPtr = UnsafeMutablePointer<Double>.allocate(capacity: max(permCount, 1))
        defer { nullPtr.deallocate() }

        if permCount > 0 {
            let chunkSize = (permCount + workerCount - 1) / workerCount
            DispatchQueue.concurrentPerform(iterations: workerCount) { worker in
                let start = worker * chunkSize
                let end = min(permCount, start + chunkSize)
                guard start < end else { return }
                var rng = SplitMix64(seed: baseSeed ^ (UInt64(worker + 1) &* 0x9e3779b97f4a7c15))
                var shuffled = truth
                var workerScratch = EvalScratch(dCount: dCount, classCount: classCount, vecsPerItem: vecsPerItem)
                var noPreds: [Int]? = nil
                for p in start..<end {
                    for idx in stride(from: n - 1, through: 1, by: -1) {
                        let swapIdx = Int(rng.next() % UInt64(idx + 1))
                        shuffled.swapAt(idx, swapIdx)
                    }
                    nullPtr[p] = evaluateLOO(shuffled, scratch: &workerScratch, predictions: &noPreds)
                }
            }
        }

        var nullAccuracies = permCount > 0 ? Array(UnsafeBufferPointer(start: nullPtr, count: permCount)) : []
        nullAccuracies.sort()
        let atLeast = nullAccuracies.filter { $0 >= observed - 1e-12 }.count

        // Per-channel ANOVA signal report for scientific diagnostics.
        let resampledForReport = rawSeqs.map {
            $0.multiplied(by: invScales).clipped(limit: TemplateClassifier.clipLimit).resampled(to: 12)
        }
        let fRatios = TemplateClassifier.channelFRatios(sequences: resampledForReport, labels: truth, classCount: classCount)
        let weights = TemplateClassifier.weightsFromFRatios(fRatios)
        let names = MotionFeatures.channelNames(for: featureSet)
        let channelSignals = (0..<dCount).map { d in
            ChannelSignal(
                name: d < names.count ? names[d] : "ch\(d)",
                fRatio: d < fRatios.count ? fRatios[d] : 1,
                weight: d < weights.count ? Double(weights[d]) : 1
            )
        }.sorted { $0.fRatio > $1.fRatio }

        let blockRisk = Self.detectBlockOrderRisk(validTemplates)

        return Evaluation(
            labels: labels,
            confusion: confusion,
            accuracy: observed,
            chance: Double(counts.values.max()!) / Double(n),
            permutationMean: nullAccuracies.isEmpty ? 0 : nullAccuracies.reduce(0, +) / Double(permCount),
            permutationP95: nullAccuracies.isEmpty ? 0 : nullAccuracies[Int(Double(nullAccuracies.count - 1) * 0.95)],
            pValue: Double(atLeast + 1) / Double(permCount + 1),
            permutations: permCount,
            templateCount: n,
            channelSignals: channelSignals,
            hasBlockOrderRisk: blockRisk
        )
    }

    /// Runs a full feature-modality ablation sweep in parallel so you can see which sensor
    /// channels actually carry word signal.
    static func ablation(
        templates: [Template],
        permutations: Int = 300,
        seed: UInt64? = nil
    ) -> [AblationEntry] {
        let subsets: [FeatureSet] = [
            .acceleration,
            .rotation,
            .attitude,
            .derivatives,
            [.acceleration, .rotation],
            .base,
            .all,
        ]
        let resBuf = UnsafeMutablePointer<AblationEntry?>.allocate(capacity: subsets.count)
        resBuf.initialize(repeating: nil, count: subsets.count)
        defer {
            resBuf.deinitialize(count: subsets.count)
            resBuf.deallocate()
        }
        let baseSeed = seed ?? UInt64.random(in: 1...UInt64.max)
        DispatchQueue.concurrentPerform(iterations: subsets.count) { idx in
            let subset = subsets[idx]
            if let eval = run(templates: templates, featureSet: subset, permutations: permutations,
                              seed: baseSeed &+ UInt64(idx + 1)) {
                resBuf[idx] = AblationEntry(featureSet: subset, accuracy: eval.accuracy, pValue: eval.pValue)
            }
        }
        let results = Array(UnsafeBufferPointer(start: resBuf, count: subsets.count))
        return results.compactMap { $0 }.sorted { $0.accuracy > $1.accuracy }
    }

    /// Flags datasets where takes were recorded mostly in contiguous single-word blocks
    /// (few label transitions over time), which can confound slow posture drift with word signal.
    static func detectBlockOrderRisk(_ templates: [Template]) -> Bool {
        let sorted = templates.sorted { $0.createdAt < $1.createdAt }
        guard sorted.count >= 6 else { return false }
        let unique = Set(sorted.map(\.label)).count
        guard unique >= 2 else { return false }
        guard let first = sorted.first?.createdAt, let last = sorted.last?.createdAt,
              last.timeIntervalSince(first) > 1.0 else { return false }
        var transitions = 0
        for i in 1..<sorted.count where sorted[i].label != sorted[i - 1].label {
            transitions += 1
        }
        return transitions <= unique
    }
}
