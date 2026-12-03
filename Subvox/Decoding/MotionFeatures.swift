import Foundation

/// Which motion channels feed the classifier. Toggling these is the ablation experiment:
/// does articulation show up in acceleration, rotation, head attitude, or sharp derivatives?
struct FeatureSet: OptionSet, Codable, Hashable, Sendable {
    let rawValue: Int

    static let acceleration = FeatureSet(rawValue: 1 << 0)
    static let rotation = FeatureSet(rawValue: 1 << 1)
    static let attitude = FeatureSet(rawValue: 1 << 2)
    /// Temporal derivatives (jerk & angular acceleration) that isolate sharp jaw impulses
    /// from slow head sway and posture drift.
    static let derivatives = FeatureSet(rawValue: 1 << 3)
    static let all: FeatureSet = [.acceleration, .rotation, .attitude, .derivatives]
    static let base: FeatureSet = [.acceleration, .rotation, .attitude]

    var shortLabel: String {
        var parts: [String] = []
        if contains(.acceleration) { parts.append("Accel") }
        if contains(.rotation) { parts.append("Rot") }
        if contains(.attitude) { parts.append("Att") }
        if contains(.derivatives) { parts.append("Deriv") }
        return parts.isEmpty ? "None" : parts.joined(separator: "+")
    }
}

/// Contiguous, 4-float aligned multichannel feature sequence for SIMD-accelerated DTW.
struct FeatureSequence: Sendable, Hashable {
    let frameCount: Int
    let channelCount: Int
    /// Channels rounded up to a multiple of 4 (trailing lanes are always 0).
    let stride: Int
    /// Frame-major contiguous storage (`frameCount * stride` elements).
    let data: [Float]

    static let empty = FeatureSequence(frameCount: 0, channelCount: 0, stride: 0, data: [])

    var isEmpty: Bool { frameCount == 0 || channelCount == 0 }

    init(frameCount: Int, channelCount: Int, stride: Int, data: [Float]) {
        self.frameCount = frameCount
        self.channelCount = channelCount
        self.stride = stride
        self.data = data
    }

    init(frames: [[Double]]) {
        guard let first = frames.first, !first.isEmpty else {
            self = .empty
            return
        }
        let n = frames.count
        let d = first.count
        let stride = (d + 3) & ~3
        var buf = [Float](repeating: 0, count: n * stride)
        for i in 0..<n {
            let row = frames[i]
            let base = i * stride
            let lim = min(d, row.count)
            for c in 0..<lim {
                let v = row[c]
                buf[base + c] = v.isFinite ? Float(v) : 0
            }
        }
        self.frameCount = n
        self.channelCount = d
        self.stride = stride
        self.data = buf
    }

    /// Returns a copy where each channel `c` is multiplied by `multipliers[c]`.
    func multiplied(by multipliers: [Float]) -> FeatureSequence {
        guard !isEmpty, multipliers.count >= channelCount else { return self }
        var out = data
        for i in 0..<frameCount {
            let base = i * stride
            for c in 0..<channelCount {
                out[base + c] *= multipliers[c]
            }
        }
        return FeatureSequence(frameCount: frameCount, channelCount: channelCount, stride: stride, data: out)
    }

    /// Linearly resamples the sequence onto `targetFrames` evenly spaced phase bins (for fast ANOVA/channel scoring).
    func resampled(to targetFrames: Int) -> FeatureSequence {
        guard !isEmpty, targetFrames > 0 else { return .empty }
        if frameCount == targetFrames { return self }
        var out = [Float](repeating: 0, count: targetFrames * stride)
        if frameCount == 1 {
            for t in 0..<targetFrames {
                let dst = t * stride
                for c in 0..<channelCount { out[dst + c] = data[c] }
            }
            return FeatureSequence(frameCount: targetFrames, channelCount: channelCount, stride: stride, data: out)
        }
        let scale = Float(frameCount - 1) / Float(max(targetFrames - 1, 1))
        for t in 0..<targetFrames {
            let pos = Float(t) * scale
            let lo = min(Int(pos), frameCount - 1)
            let hi = min(lo + 1, frameCount - 1)
            let frac = pos - Float(lo)
            let oneMinus = 1 - frac
            let srcLo = lo * stride
            let srcHi = hi * stride
            let dst = t * stride
            for c in 0..<channelCount {
                out[dst + c] = data[srcLo + c] * oneMinus + data[srcHi + c] * frac
            }
        }
        return FeatureSequence(frameCount: targetFrames, channelCount: channelCount, stride: stride, data: out)
    }

    /// Returns a copy with extreme outlier values softly clamped to `[-limit, limit]`
    /// so an occasional head nod or bump cannot dominate distances or prototypes.
    func clipped(limit: Float = 4.0) -> FeatureSequence {
        guard !isEmpty else { return self }
        var out = data
        for i in out.indices {
            let v = out[i]
            if v > limit { out[i] = limit }
            else if v < -limit { out[i] = -limit }
        }
        return FeatureSequence(frameCount: frameCount, channelCount: channelCount, stride: stride, data: out)
    }

    /// Converts back to `[[Double]]` for interoperability and tests.
    func asDoubleFrames() -> [[Double]] {
        guard !isEmpty else { return [] }
        return (0..<frameCount).map { i in
            let base = i * stride
            return (0..<channelCount).map { Double(data[base + $0]) }
        }
    }
}

enum MotionFeatures {
    /// Human-readable channel names matching the exact layout produced by `sequence(_:set:)`.
    static func channelNames(for set: FeatureSet) -> [String] {
        var names: [String] = []
        if set.contains(.acceleration) { names += ["ax", "ay", "az"] }
        if set.contains(.rotation) { names += ["rx", "ry", "rz"] }
        if set.contains(.attitude) { names += ["att_x", "att_y", "att_z"] }
        if set.contains(.derivatives) { names += ["dax", "day", "daz", "drx", "dry", "drz"] }
        return names
    }

    /// Instantaneous activity score used for live segmentation. Rotation (rad/s) and
    /// acceleration (g) live on different scales; the 5× weight puts jaw values in the same range.
    static func energy(_ s: MotionSample) -> Double {
        guard s.isFinite else { return 0 }
        let rotation = (s.rx * s.rx + s.ry * s.ry + s.rz * s.rz).squareRoot()
        let accel = (s.ax * s.ax + s.ay * s.ay + s.az * s.az).squareRoot()
        return rotation + 5 * accel
    }

    /// Drops quiet lead-in/lead-out frames so templates align on the articulation itself.
    /// Detrends acceleration and rotation before computing energy so slow head drift does not
    /// defeat endpoint detection.
    static func trim(_ samples: [MotionSample], padding: Int = 2) -> [MotionSample] {
        let clean = samples.filter(\.isFinite)
        guard clean.count > 6 else { return clean }
        let n = clean.count
        let ts = clean.map(\.t)

        var ax = clean.map(\.ax), ay = clean.map(\.ay), az = clean.map(\.az)
        var rx = clean.map(\.rx), ry = clean.map(\.ry), rz = clean.map(\.rz)
        ax = smooth3(ax); ay = smooth3(ay); az = smooth3(az)
        rx = smooth3(rx); ry = smooth3(ry); rz = smooth3(rz)
        detrendInPlace(&ax, t: ts); detrendInPlace(&ay, t: ts); detrendInPlace(&az, t: ts)
        detrendInPlace(&rx, t: ts); detrendInPlace(&ry, t: ts); detrendInPlace(&rz, t: ts)

        var energies = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let rot = (rx[i] * rx[i] + ry[i] * ry[i] + rz[i] * rz[i]).squareRoot()
            let acc = (ax[i] * ax[i] + ay[i] * ay[i] + az[i] * az[i]).squareRoot()
            energies[i] = rot + 5 * acc
        }
        let sorted = energies.sorted()
        let floor = sorted[n / 5]
        let peak = sorted[n - 1]
        // Only trim when there is a clear quiet-to-active contrast; otherwise low-SNR
        // silent mouthing could lose articulation frames to a random noise peak.
        guard peak > max(floor * 2.2, 1e-6) else { return clean }
        let threshold = floor + 0.15 * (peak - floor)
        guard let first = energies.firstIndex(where: { $0 > threshold }),
              let last = energies.lastIndex(where: { $0 > threshold }) else { return clean }
        let lo = max(0, first - padding)
        let hi = min(n - 1, last + padding)
        guard hi - lo + 1 >= 5 else { return clean }
        return Array(clean[lo...hi])
    }

    /// Extracts a flat SIMD-aligned feature sequence.
    /// - Attitude uses body-frame quaternion relative rotation (`2 * log(q0⁻¹ ⊗ qt)`),
    ///   eliminating Euler gimbal lock and heading/wraparound artifacts.
    /// - Every channel is linearly detrended over timestamps to strip constant posture offset
    ///   and slow head-sway drift without filter startup transients.
    static func sequence(_ samples: [MotionSample], set: FeatureSet) -> FeatureSequence {
        let clean = samples.filter(\.isFinite)
        guard !clean.isEmpty, !set.isEmpty else { return .empty }
        let n = clean.count
        let ts = clean.map(\.t)

        var channels: [[Double]] = []
        channels.reserveCapacity(15)

        let needAccel = set.contains(.acceleration) || set.contains(.derivatives)
        let needRot = set.contains(.rotation) || set.contains(.derivatives)

        var ax = [Double](), ay = [Double](), az = [Double]()
        if needAccel {
            ax = smooth3(smooth3(clean.map(\.ax)))
            ay = smooth3(smooth3(clean.map(\.ay)))
            az = smooth3(smooth3(clean.map(\.az)))
        }
        var rx = [Double](), ry = [Double](), rz = [Double]()
        if needRot {
            rx = smooth3(smooth3(clean.map(\.rx)))
            ry = smooth3(smooth3(clean.map(\.ry)))
            rz = smooth3(smooth3(clean.map(\.rz)))
        }

        if set.contains(.acceleration) {
            var c0 = ax, c1 = ay, c2 = az
            detrendInPlace(&c0, t: ts); detrendInPlace(&c1, t: ts); detrendInPlace(&c2, t: ts)
            channels.append(c0); channels.append(c1); channels.append(c2)
        }
        if set.contains(.rotation) {
            var c0 = rx, c1 = ry, c2 = rz
            detrendInPlace(&c0, t: ts); detrendInPlace(&c1, t: ts); detrendInPlace(&c2, t: ts)
            channels.append(c0); channels.append(c1); channels.append(c2)
        }
        if set.contains(.attitude) {
            var (ap, ar, ayaw) = relativeAttitude(clean)
            ap = smooth3(ap); ar = smooth3(ar); ayaw = smooth3(ayaw)
            detrendInPlace(&ap, t: ts); detrendInPlace(&ar, t: ts); detrendInPlace(&ayaw, t: ts)
            channels.append(ap); channels.append(ar); channels.append(ayaw)
        }
        if set.contains(.derivatives) {
            // Central finite difference of acceleration (jerk) and rotation rate (angular accel).
            var dax = centralDerivative(ax, t: ts)
            var day = centralDerivative(ay, t: ts)
            var daz = centralDerivative(az, t: ts)
            var drx = centralDerivative(rx, t: ts)
            var dry = centralDerivative(ry, t: ts)
            var drz = centralDerivative(rz, t: ts)
            detrendInPlace(&dax, t: ts); detrendInPlace(&day, t: ts); detrendInPlace(&daz, t: ts)
            detrendInPlace(&drx, t: ts); detrendInPlace(&dry, t: ts); detrendInPlace(&drz, t: ts)
            channels.append(dax); channels.append(day); channels.append(daz)
            channels.append(drx); channels.append(dry); channels.append(drz)
        }

        let d = channels.count
        guard d > 0 else { return .empty }
        let stride = (d + 3) & ~3
        var buf = [Float](repeating: 0, count: n * stride)
        for c in 0..<d {
            let col = channels[c]
            for i in 0..<n {
                buf[i * stride + c] = Float(col[i])
            }
        }
        return FeatureSequence(frameCount: n, channelCount: d, stride: stride, data: buf)
    }

    /// Backwards-compatible `[[Double]]` view of `sequence(_:set:)`.
    static func frames(_ samples: [MotionSample], set: FeatureSet) -> [[Double]] {
        sequence(samples, set: set).asDoubleFrames()
    }

    /// Robust per-channel scale (90%-trimmed RMS) across a corpus of `FeatureSequence`s.
    /// Immune to outlier head nods (which inflate raw std) while remaining non-zero on sparse signals.
    static func channelScales(_ sequences: [FeatureSequence]) -> [Float] {
        guard let dims = sequences.first(where: { !$0.isEmpty })?.channelCount, dims > 0 else { return [] }
        let totalFrames = sequences.reduce(0) { $0 + ($1.channelCount == dims ? $1.frameCount : 0) }
        guard totalFrames > 1 else { return [Float](repeating: 1, count: dims) }

        var absBuf = [Float]()
        absBuf.reserveCapacity(totalFrames)

        return (0..<dims).map { d in
            absBuf.removeAll(keepingCapacity: true)
            for seq in sequences where !seq.isEmpty && seq.channelCount == dims {
                let stride = seq.stride
                let data = seq.data
                for i in 0..<seq.frameCount {
                    absBuf.append(abs(data[i * stride + d]))
                }
            }
            guard absBuf.count > 1 else { return 1 }
            absBuf.sort()
            // Keep bottom 90% to discard head-nod outliers; scale by 1/0.822 for Gaussian consistency.
            let keep = max(1, Int(Double(absBuf.count) * 0.90))
            var sumSq = 0.0
            for i in 0..<keep {
                let v = Double(absBuf[i])
                sumSq += v * v
            }
            let trimmedRMS = (sumSq / Double(keep)).squareRoot() / 0.822
            if trimmedRMS > 1e-6 {
                return Float(trimmedRMS)
            }
            // Sparse fallback: full RMS across all samples.
            var fullSumSq = sumSq
            for i in keep..<absBuf.count {
                let v = Double(absBuf[i])
                fullSumSq += v * v
            }
            return Float(max((fullSumSq / Double(absBuf.count)).squareRoot(), 1e-6))
        }
    }

    /// Per-channel standard deviation across `[[Double]]` sequences (skips empty sequences).
    static func channelScales(_ sequences: [[[Double]]]) -> [Double] {
        guard let dims = sequences.first(where: { !($0.first?.isEmpty ?? true) })?.first?.count, dims > 0 else {
            return []
        }
        var sum = [Double](repeating: 0, count: dims)
        var sumSq = [Double](repeating: 0, count: dims)
        var n = 0.0
        for sequence in sequences {
            for frame in sequence where frame.count >= dims {
                for d in 0..<dims {
                    sum[d] += frame[d]
                    sumSq[d] += frame[d] * frame[d]
                }
                n += 1
            }
        }
        guard n > 1 else { return [Double](repeating: 1, count: dims) }
        return (0..<dims).map { d in
            let mean = sum[d] / n
            let variance = max(sumSq[d] / n - mean * mean, 0)
            return max(variance.squareRoot(), 1e-6)
        }
    }

    static func scaled(_ frames: [[Double]], by scales: [Double]) -> [[Double]] {
        guard !scales.isEmpty else { return frames }
        return frames.map { frame in zip(frame, scales).map { $0 / $1 } }
    }

    // MARK: - Signal math helpers

    /// Computes relative 3D orientation in the headphone's body frame using unit quaternions:
    /// `q_rel = conj(q0) ⊗ qt`, mapped via `so(3)` log to axis-angle `(rx, ry, rz)`.
    /// Falls back to continuously unwrapped Euler deltas only for legacy datasets whose
    /// quaternions are all identity `(1,0,0,0)` while Euler angles vary.
    static func relativeAttitude(_ samples: [MotionSample]) -> ([Double], [Double], [Double]) {
        let n = samples.count
        guard n > 0 else { return ([], [], []) }

        var hasNonIdentityQuat = false
        var hasNonZeroEuler = false
        for s in samples {
            let qNormSq = s.qw * s.qw + s.qx * s.qx + s.qy * s.qy + s.qz * s.qz
            if qNormSq > 0.25 && (abs(s.qw - 1) > 1e-6 || abs(s.qx) > 1e-6 || abs(s.qy) > 1e-6 || abs(s.qz) > 1e-6) {
                hasNonIdentityQuat = true
                break
            }
            if abs(s.pitch) > 1e-6 || abs(s.roll) > 1e-6 || abs(s.yaw) > 1e-6 {
                hasNonZeroEuler = true
            }
        }

        var c0 = [Double](repeating: 0, count: n)
        var c1 = [Double](repeating: 0, count: n)
        var c2 = [Double](repeating: 0, count: n)

        if !hasNonIdentityQuat && hasNonZeroEuler {
            // Legacy fallback: continuously unwrap frame-to-frame deltas to avoid +/-pi jumps.
            for i in 1..<n {
                c0[i] = c0[i - 1] + wrapped(samples[i].pitch - samples[i - 1].pitch)
                c1[i] = c1[i - 1] + wrapped(samples[i].roll - samples[i - 1].roll)
                c2[i] = c2[i - 1] + wrapped(samples[i].yaw - samples[i - 1].yaw)
            }
            return (c0, c1, c2)
        }

        let s0 = samples[0]
        let n0 = (s0.qw * s0.qw + s0.qx * s0.qx + s0.qy * s0.qy + s0.qz * s0.qz).squareRoot()
        guard n0 > 1e-6 else { return (c0, c1, c2) }
        // Inverse of unit q0 is conjugate (w, -x, -y, -z).
        let iw = s0.qw / n0, ix = -s0.qx / n0, iy = -s0.qy / n0, iz = -s0.qz / n0

        for i in 0..<n {
            let s = samples[i]
            let ni = (s.qw * s.qw + s.qx * s.qx + s.qy * s.qy + s.qz * s.qz).squareRoot()
            guard ni > 1e-6 else { continue }
            let qw = s.qw / ni, qx = s.qx / ni, qy = s.qy / ni, qz = s.qz / ni
            // q_rel = q0⁻¹ ⊗ qt
            var rw = iw * qw - ix * qx - iy * qy - iz * qz
            var rx = iw * qx + ix * qw + iy * qz - iz * qy
            var ry = iw * qy - ix * qz + iy * qw + iz * qx
            var rz = iw * qz + ix * qy - iy * qx + iz * qw
            // Shortest-arc hemisphere sign alignment.
            if rw < 0 { rw = -rw; rx = -rx; ry = -ry; rz = -rz }
            let vNorm = (rx * rx + ry * ry + rz * rz).squareRoot()
            let factor: Double = vNorm < 1e-8 ? 2.0 : (2.0 * atan2(vNorm, rw) / vNorm)
            c0[i] = rx * factor
            c1[i] = ry * factor
            c2[i] = rz * factor
        }
        return (c0, c1, c2)
    }

    /// Subtracts the OLS linear trend `a + b * (t - tMean)` in place.
    /// Removes both DC posture offset and constant angular/linear drift without filter lag.
    static func detrendInPlace(_ y: inout [Double], t: [Double]) {
        let n = y.count
        guard n > 0 else { return }
        let invN = 1.0 / Double(n)
        var meanY = 0.0
        for v in y { meanY += v }
        meanY *= invN

        if n <= 2 || t.count != n {
            for i in 0..<n { y[i] -= meanY }
            return
        }

        var meanT = 0.0
        for ti in t { meanT += ti }
        meanT *= invN

        var varT = 0.0
        var covTY = 0.0
        for i in 0..<n {
            let dt = t[i] - meanT
            varT += dt * dt
            covTY += dt * (y[i] - meanY)
        }
        let slope = varT > 1e-12 ? (covTY / varT) : 0.0
        for i in 0..<n {
            y[i] -= meanY + slope * (t[i] - meanT)
        }
    }

    /// Zero-phase 3-tap binomial low-pass `[0.25, 0.5, 0.25]` that suppresses high-frequency
    /// sensor noise while preserving 1–6 Hz jaw articulation with zero phase shift.
    static func smooth3(_ y: [Double]) -> [Double] {
        let n = y.count
        guard n >= 3 else { return y }
        var out = y
        out[0] = 0.75 * y[0] + 0.25 * y[1]
        for i in 1..<(n - 1) {
            out[i] = 0.25 * y[i - 1] + 0.5 * y[i] + 0.25 * y[i + 1]
        }
        out[n - 1] = 0.25 * y[n - 2] + 0.75 * y[n - 1]
        return out
    }

    /// Sample-rate-invariant central finite difference `dy/dt` (clamps degenerate `dt`).
    static func centralDerivative(_ y: [Double], t: [Double]) -> [Double] {
        let n = y.count
        guard n >= 2 else { return [Double](repeating: 0, count: n) }
        var out = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let lo = max(0, i - 1)
            let hi = min(n - 1, i + 1)
            let dt = max(t[hi] - t[lo], 1e-3)
            out[i] = (y[hi] - y[lo]) / dt
        }
        return out
    }

    private static func wrapped(_ angle: Double) -> Double {
        atan2(sin(angle), cos(angle))
    }
}
