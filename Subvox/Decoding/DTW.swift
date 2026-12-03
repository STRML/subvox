import Foundation
import simd

/// Dynamic time warping between two multichannel sequences using a Sakoe–Chiba band
/// and the symmetric Rabiner–Juang step pattern (diagonal weight 2, horizontal/vertical weight 1,
/// normalized by `n + m`), so every valid warp path has identical total weight regardless of tempo.
enum DTW {
    /// Precomputed min/max Sakoe–Chiba envelope for a `FeatureSequence`, enabling exact
    /// lower-bound (`LB_Keogh`) pruning during template search.
    struct Envelope: Sendable {
        let frameCount: Int
        let channelCount: Int
        let stride: Int
        let radius: Int
        let lower: [Float]
        let upper: [Float]

        init(sequence: FeatureSequence, radius: Int) {
            let n = sequence.frameCount
            let d = sequence.channelCount
            let stride = sequence.stride
            self.frameCount = n
            self.channelCount = d
            self.stride = stride
            self.radius = max(0, radius)

            guard n > 0, d > 0 else {
                self.lower = []
                self.upper = []
                return
            }

            // Zero-initialize so SIMD4 padding lanes (`d..<stride`) stay `[0, 0]` and contribute 0.
            var loBuf = [Float](repeating: 0, count: n * stride)
            var hiBuf = [Float](repeating: 0, count: n * stride)
            let data = sequence.data
            let r = self.radius

            data.withUnsafeBufferPointer { src in
                loBuf.withUnsafeMutableBufferPointer { loPtr in
                    hiBuf.withUnsafeMutableBufferPointer { hiPtr in
                        for i in 0..<n {
                            let jLo = max(0, i - r)
                            let jHi = min(n - 1, i + r)
                            let dstBase = i * stride
                            let firstBase = jLo * stride
                            for c in 0..<d {
                                let v = src[firstBase + c]
                                loPtr[dstBase + c] = v
                                hiPtr[dstBase + c] = v
                            }
                            if jLo < jHi {
                                for j in (jLo + 1)...jHi {
                                    let srcBase = j * stride
                                    for c in 0..<d {
                                        let v = src[srcBase + c]
                                        if v < loPtr[dstBase + c] { loPtr[dstBase + c] = v }
                                        if v > hiPtr[dstBase + c] { hiPtr[dstBase + c] = v }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            self.lower = loBuf
            self.upper = hiBuf
        }
    }

    /// Backwards-compatible `[[Double]]` entry point.
    static func distance(_ a: [[Double]], _ b: [[Double]], bandFraction: Double = 0.25) -> Double {
        let sa = FeatureSequence(frames: a)
        let sb = FeatureSequence(frames: b)
        return distance(sa, sb, bandFraction: bandFraction)
    }

    /// Computes normalized symmetric DTW distance between two contiguous SIMD-aligned sequences.
    /// Returns `.infinity` if either sequence is empty, channel counts mismatch, or early-abandoning
    /// proves the true distance strictly exceeds `upperBound`.
    static func distance(
        _ a: FeatureSequence,
        _ b: FeatureSequence,
        bandFraction: Double = 0.25,
        upperBound: Float = .infinity
    ) -> Double {
        var prev: [Float] = []
        var curr: [Float] = []
        return Double(distance(a, b, bandFraction: bandFraction, upperBound: upperBound,
                               scratchPrev: &prev, scratchCurr: &curr))
    }

    /// Allocation-free hot-loop DTW using caller-owned scratch buffers and SIMD4<Float> vectorization.
    static func distance(
        _ a: FeatureSequence,
        _ b: FeatureSequence,
        bandFraction: Double = 0.25,
        upperBound: Float = .infinity,
        scratchPrev: inout [Float],
        scratchCurr: inout [Float]
    ) -> Float {
        let n = a.frameCount
        let m = b.frameCount
        guard n > 0, m > 0, a.channelCount > 0, a.channelCount == b.channelCount else {
            return .infinity
        }

        let band = max(abs(n - m), Int(Double(max(n, m)) * bandFraction))
        let stride = a.stride
        let chunks = stride >> 2 // stride is always a multiple of 4
        let norm = Float(n + m)
        let scaledBound: Float = upperBound.isFinite ? (upperBound * norm) : .infinity

        let needed = m + 1
        if scratchPrev.count < needed {
            scratchPrev = [Float](repeating: .infinity, count: needed)
            scratchCurr = [Float](repeating: .infinity, count: needed)
        }

        return a.data.withUnsafeBufferPointer { aPtr in
            b.data.withUnsafeBufferPointer { bPtr in
                scratchPrev.withUnsafeMutableBufferPointer { prev in
                    scratchCurr.withUnsafeMutableBufferPointer { curr in
                        var p = prev.baseAddress!
                        var c = curr.baseAddress!
                        let aBase = aPtr.baseAddress!
                        let bBase = bPtr.baseAddress!

                        for j in 0...m { p[j] = .infinity }
                        p[0] = 0

                        var prevLo = 1
                        var prevHi = 0

                        for i in 1...n {
                            let lo = max(1, i - band)
                            let hi = min(m, i + band)

                            // Clear only cells that could be read by the next row or left-step at `lo`.
                            if prevLo <= prevHi {
                                for j in prevLo...prevHi { c[j] = .infinity }
                            }
                            c[lo - 1] = .infinity
                            if hi < m { c[hi + 1] = .infinity }
                            c[0] = .infinity

                            let aRow = aBase + (i - 1) * stride
                            var rowMin: Float = .infinity

                            if lo <= hi {
                                for j in lo...hi {
                                    let bRow = bBase + (j - 1) * stride
                                    let cost = frameDistanceSIMD(aRow, bRow, chunks: chunks)
                                    let diag = p[j - 1] + 2 * cost
                                    let up = p[j] + cost
                                    let left = c[j - 1] + cost
                                    let best = min(diag, min(up, left))
                                    c[j] = best
                                    if best < rowMin { rowMin = best }
                                }
                            }

                            if rowMin > scaledBound {
                                return .infinity
                            }

                            prevLo = lo
                            prevHi = hi
                            swap(&p, &c)
                        }
                        let result = p[m] / norm
                        return result > upperBound ? .infinity : result
                    }
                }
            }
        }
    }

    /// Guaranteed lower bound on `DTW.distance(a, b, bandFraction:)` using `b`'s precomputed envelope.
    /// Returns 0 whenever `envelope.radius` is smaller than the required Sakoe–Chiba band.
    static func lbKeogh(
        query a: FeatureSequence,
        against bEnvelope: Envelope,
        bandFraction: Double = 0.25
    ) -> Float {
        let n = a.frameCount
        let m = bEnvelope.frameCount
        guard n > 0, m > 0, a.channelCount == bEnvelope.channelCount, a.channelCount > 0 else {
            return .infinity
        }
        let band = max(abs(n - m), Int(Double(max(n, m)) * bandFraction))
        guard band <= bEnvelope.radius else { return 0 }

        let limit = min(n, m)
        let stride = a.stride
        let chunks = stride >> 2
        var total: Float = 0

        a.data.withUnsafeBufferPointer { aPtr in
            bEnvelope.lower.withUnsafeBufferPointer { loPtr in
                bEnvelope.upper.withUnsafeBufferPointer { hiPtr in
                    let aBase = aPtr.baseAddress!
                    let loBase = loPtr.baseAddress!
                    let hiBase = hiPtr.baseAddress!
                    let zero = SIMD4<Float>.zero

                    for i in 0..<limit {
                        let off = i * stride
                        var sumSq = SIMD4<Float>.zero
                        for k in 0..<chunks {
                            let idx = off + (k << 2)
                            let v = SIMD4<Float>(aBase[idx], aBase[idx + 1], aBase[idx + 2], aBase[idx + 3])
                            let lo = SIMD4<Float>(loBase[idx], loBase[idx + 1], loBase[idx + 2], loBase[idx + 3])
                            let hi = SIMD4<Float>(hiBase[idx], hiBase[idx + 1], hiBase[idx + 2], hiBase[idx + 3])
                            let above = simd_max(v - hi, zero)
                            let below = simd_max(lo - v, zero)
                            let diff = above + below
                            sumSq += diff * diff
                        }
                        total += sumSq.sum().squareRoot()
                    }
                }
            }
        }
        return total / Float(n + m)
    }

    /// Two-sided tighter `LB_Keogh` lower bound when envelopes for both sequences are available.
    static func lbKeoghSymmetric(
        _ a: FeatureSequence, _ aEnv: Envelope,
        _ b: FeatureSequence, _ bEnv: Envelope,
        bandFraction: Double = 0.25
    ) -> Float {
        let lbA = lbKeogh(query: a, against: bEnv, bandFraction: bandFraction)
        let lbB = lbKeogh(query: b, against: aEnv, bandFraction: bandFraction)
        if !lbA.isFinite || !lbB.isFinite { return .infinity }
        return lbA + lbB
    }

    @inline(__always)
    private static func frameDistanceSIMD(
        _ a: UnsafePointer<Float>,
        _ b: UnsafePointer<Float>,
        chunks: Int
    ) -> Float {
        var acc = SIMD4<Float>.zero
        for k in 0..<chunks {
            let idx = k << 2
            let va = SIMD4<Float>(a[idx], a[idx + 1], a[idx + 2], a[idx + 3])
            let vb = SIMD4<Float>(b[idx], b[idx + 1], b[idx + 2], b[idx + 3])
            let diff = va - vb
            acc += diff * diff
        }
        return acc.sum().squareRoot()
    }
}
