import XCTest
@testable import Subvox

final class DecodingTests: XCTestCase {
    // MARK: - Deterministic synthetic generators

    private static func nextDouble(_ rng: inout SplitMix64) -> Double {
        Double(rng.next() >> 11) * (1.0 / Double(1 << 53))
    }

    private static func nextGaussian(_ rng: inout SplitMix64) -> Double {
        let u1 = max(nextDouble(&rng), 1e-12)
        let u2 = nextDouble(&rng)
        return (-2.0 * log(u1)).squareRoot() * cos(2.0 * .pi * u2)
    }

    /// A deterministic synthetic "word": a burst of rotation at `frequency` cycles over the segment.
    private func take(
        _ frequency: Double,
        axis: Int,
        frames: Int = 30,
        noise: Double = 0.01,
        rng: inout SplitMix64
    ) -> [MotionSample] {
        (0..<frames).map { i in
            let t = Double(i) / 25
            let envelope = sin(Double.pi * Double(i) / Double(max(frames - 1, 1)))
            let v = 0.2 * envelope * sin(2 * .pi * frequency * Double(i) / Double(frames))
            let j0 = (Self.nextDouble(&rng) * 2 - 1) * noise
            let j1 = (Self.nextDouble(&rng) * 2 - 1) * noise
            let j2 = (Self.nextDouble(&rng) * 2 - 1) * noise
            var rotation = (j0, j1, j2)
            switch axis {
            case 0: rotation.0 += v
            case 1: rotation.1 += v
            default: rotation.2 += v
            }
            return MotionSample(t: t, rotation: rotation)
        }
    }

    private struct Quat {
        var w: Double, x: Double, y: Double, z: Double

        static func fromEuler(pitch: Double, roll: Double, yaw: Double) -> Quat {
            let cp = cos(pitch * 0.5), sp = sin(pitch * 0.5)
            let cr = cos(roll * 0.5), sr = sin(roll * 0.5)
            let cy = cos(yaw * 0.5), sy = sin(yaw * 0.5)
            return Quat(
                w: cr * cp * cy + sr * sp * sy,
                x: sr * cp * cy - cr * sp * sy,
                y: cr * sp * cy + sr * cp * sy,
                z: cr * cp * sy - sr * sp * cy
            )
        }

        static func fromAxisAngle(_ ax: Double, _ ay: Double, _ az: Double) -> Quat {
            let theta = (ax * ax + ay * ay + az * az).squareRoot()
            guard theta > 1e-12 else { return Quat(w: 1, x: 0, y: 0, z: 0) }
            let s = sin(theta * 0.5) / theta
            return Quat(w: cos(theta * 0.5), x: ax * s, y: ay * s, z: az * s)
        }

        static func * (a: Quat, b: Quat) -> Quat {
            Quat(
                w: a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z,
                x: a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
                y: a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
                z: a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w
            )
        }

        func toEuler() -> (pitch: Double, roll: Double, yaw: Double) {
            let roll = atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
            let pitch = asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
            let yaw = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            return (pitch, roll, yaw)
        }
    }

    private func makeDriftingSilentDataset(
        words: Int = 5,
        takesPerWord: Int = 12,
        signalScale: Double = 0.03,
        driftScale: Double = 0.20,
        noiseScale: Double = 0.012,
        outlierRate: Double = 0.12,
        seed: UInt64 = 777
    ) -> [Template] {
        var rng = SplitMix64(seed: seed)
        var templates: [Template] = []
        let dt = 1.0 / 25.0

        func articulation(_ word: Int, _ u: Double) -> (Double, Double, Double, Double, Double, Double) {
            let env = sin(.pi * u)
            switch word % 5 {
            case 0:
                let jaw = sin(2 * .pi * u) * env
                return (0, 0.25 * jaw, -0.35 * jaw, jaw, 0.15 * jaw, 0)
            case 1:
                let jaw = exp(-pow((u - 0.35) / 0.18, 2)) - 0.8 * exp(-pow((u - 0.72) / 0.16, 2))
                return (0, -0.2 * jaw, 0.3 * jaw, 0.7 * jaw, -0.4 * jaw, 0)
            case 2:
                let b1 = exp(-pow((u - 0.25) / 0.09, 2))
                let b2 = -exp(-pow((u - 0.75) / 0.10, 2))
                let jaw = b1 + 0.9 * b2
                return (0, 0.3 * (b1 - b2), -0.25 * jaw, 0.9 * jaw, 0.25 * b2, 0)
            case 3:
                let jaw = exp(-pow((u - 0.22) / 0.08, 2)) * 1.1 - 0.5 * exp(-pow((u - 0.58) / 0.22, 2))
                return (0, -0.3 * jaw, -0.35 * jaw, -0.85 * jaw, 0.3 * jaw, 0)
            default:
                let jaw = sin(3 * .pi * u) * env
                return (0, 0.2 * cos(2 * .pi * u) * env, 0.3 * jaw, 0.8 * jaw, -0.25 * jaw, 0)
            }
        }

        for w in 0..<words {
            for _ in 0..<takesPerWord {
                let isOutlier = Self.nextDouble(&rng) < outlierRate
                let tempo = 0.75 + Self.nextDouble(&rng) * 0.60
                let leadPad = 4 + Int(rng.next() % 5)
                let trailPad = 4 + Int(rng.next() % 5)
                let activeFrames = max(16, Int(round(28.0 * tempo)))
                let totalFrames = leadPad + activeFrames + trailPad

                var q = Quat.fromEuler(
                    pitch: (Self.nextDouble(&rng) - 0.5) * 1.1,
                    roll: (Self.nextDouble(&rng) - 0.5) * 0.5,
                    yaw: (Self.nextDouble(&rng) - 0.5) * 2.0 * .pi
                )
                let driftRx = Self.nextGaussian(&rng) * driftScale
                let driftRy = Self.nextGaussian(&rng) * driftScale
                let driftRz = Self.nextGaussian(&rng) * driftScale * 1.5
                let outlierCenter = 0.2 + Self.nextDouble(&rng) * 0.6
                let outlierAmp = isOutlier ? (0.35 + Self.nextDouble(&rng) * 0.3) : 0.0

                var samples: [MotionSample] = []
                for i in 0..<totalFrames {
                    let activeIdx = i - leadPad
                    let art = (activeIdx >= 0 && activeIdx < activeFrames)
                        ? articulation(w, Double(activeIdx) / Double(max(activeFrames - 1, 1)))
                        : (0, 0, 0, 0, 0, 0)
                    let uAll = Double(i) / Double(max(totalFrames - 1, 1))
                    let nod = outlierAmp * exp(-pow((uAll - outlierCenter) / 0.12, 2))
                    let rx = signalScale * art.3 + driftRx * (0.5 + uAll) + nod + Self.nextGaussian(&rng) * noiseScale
                    let ry = signalScale * art.4 + driftRy * (0.5 + uAll) + Self.nextGaussian(&rng) * noiseScale
                    let rz = signalScale * art.5 + driftRz * (0.5 + uAll) + Self.nextGaussian(&rng) * (noiseScale * 1.5)
                    let ax = signalScale * 0.2 * art.0 + Self.nextGaussian(&rng) * (noiseScale * 0.4)
                    let ay = signalScale * 0.2 * art.1 + Self.nextGaussian(&rng) * (noiseScale * 0.25)
                    let az = signalScale * 0.2 * art.2 + Self.nextGaussian(&rng) * (noiseScale * 0.25)

                    q = q * Quat.fromAxisAngle(rx * dt, ry * dt, rz * dt)
                    let (p, r, y) = q.toEuler()
                    samples.append(MotionSample(
                        t: Double(i) * dt,
                        accel: (ax, ay, az),
                        rotation: (rx, ry, rz),
                        attitude: (p, r, y),
                        quaternion: (q.w, q.x, q.y, q.z)
                    ))
                }
                templates.append(Template(label: "w\(w)", samples: samples))
            }
        }
        return templates
    }

    // MARK: - Core decoding tests

    func testDTWIdenticalIsZeroAndWarpTolerant() {
        var rng = SplitMix64(seed: 1)
        let a = MotionFeatures.frames(take(2, axis: 0, noise: 0, rng: &rng), set: .rotation)
        let stretched = MotionFeatures.frames(take(2, axis: 0, frames: 40, noise: 0, rng: &rng), set: .rotation)
        let other = MotionFeatures.frames(take(2, axis: 1, noise: 0, rng: &rng), set: .rotation)
        XCTAssertEqual(DTW.distance(a, a), 0, accuracy: 1e-6)
        XCTAssertLessThan(DTW.distance(a, stretched), DTW.distance(a, other))
    }

    func testClassifierSeparatesDistinctWords() throws {
        var rng = SplitMix64(seed: 2)
        var templates: [Template] = []
        for _ in 0..<6 {
            templates.append(Template(label: "yes", samples: take(2, axis: 0, rng: &rng)))
            templates.append(Template(label: "no", samples: take(3, axis: 1, rng: &rng)))
        }
        let classifier = try XCTUnwrap(TemplateClassifier(templates: templates, featureSet: .all))
        let prediction = classifier.predict(take(3, axis: 1, rng: &rng), maxDistance: 10, minConfidence: 0)
        XCTAssertEqual(prediction.best?.label, "no")
        XCTAssertTrue(prediction.accepted)
    }

    func testEvaluationBeatsChanceOnlyWhenSignalExists() throws {
        var rng = SplitMix64(seed: 3)
        var real: [Template] = []
        var noise: [Template] = []
        for _ in 0..<8 {
            real.append(Template(label: "yes", samples: take(2, axis: 0, rng: &rng)))
            real.append(Template(label: "no", samples: take(3, axis: 2, rng: &rng)))
            noise.append(Template(label: "yes", samples: take(0, axis: 0, noise: 0.05, rng: &rng)))
            noise.append(Template(label: "no", samples: take(0, axis: 0, noise: 0.05, rng: &rng)))
        }
        let signal = try XCTUnwrap(Evaluation.run(templates: real, featureSet: .all, permutations: 200, seed: 101))
        XCTAssertGreaterThan(signal.accuracy, 0.9)
        XCTAssertLessThan(signal.pValue, 0.01)

        let null = try XCTUnwrap(Evaluation.run(templates: noise, featureSet: .all, permutations: 200, seed: 202))
        XCTAssertGreaterThan(null.pValue, 0.05)
    }

    func testTrimDropsQuietPadding() {
        var rng = SplitMix64(seed: 4)
        let quiet = (0..<20).map { MotionSample(t: Double($0) / 25) }
        let burst = take(2, axis: 0, noise: 0, rng: &rng).map { s -> MotionSample in
            var s = s; s.t += 0.8; return s
        }
        let trimmed = MotionFeatures.trim(quiet + burst + quiet.map { var s = $0; s.t += 2; return s })
        XCTAssertLessThan(trimmed.count, 40)
        XCTAssertGreaterThanOrEqual(trimmed.count, 20)
    }

    // MARK: - DTW & LB_Keogh mathematical property tests

    func testDTWSymmetryAndConstantOffsetScaleInvariance() {
        var rng = SplitMix64(seed: 10)
        // Property 1: Symmetry d(a, b) == d(b, a) across random lengths & dimensions.
        for _ in 0..<40 {
            let n = 6 + Int(rng.next() % 25)
            let m = 6 + Int(rng.next() % 25)
            let d = 1 + Int(rng.next() % 12)
            let a = FeatureSequence(frames: (0..<n).map { _ in (0..<d).map { _ in Self.nextGaussian(&rng) } })
            let b = FeatureSequence(frames: (0..<m).map { _ in (0..<d).map { _ in Self.nextGaussian(&rng) } })
            let dab = DTW.distance(a, b)
            let dba = DTW.distance(b, a)
            XCTAssertEqual(dab, dba, accuracy: 1e-4)
            XCTAssertEqual(DTW.distance(a, a), 0, accuracy: 1e-5)
        }

        // Property 2: Rabiner–Juang step weighting makes constant-offset sequences have exact
        // distance `c` regardless of length mismatch (n = 10 vs m = 35).
        let aConst = FeatureSequence(frames: Array(repeating: [0.0, 0.0, 0.0], count: 10))
        let bConst = FeatureSequence(frames: Array(repeating: [3.0, 4.0, 0.0], count: 35))
        XCTAssertEqual(DTW.distance(aConst, bConst), 5.0, accuracy: 1e-4)
    }

    func testLBKeoghNeverExceedsTrueDTWAndEarlyAbandonIsExact() {
        var rng = SplitMix64(seed: 11)
        for _ in 0..<80 {
            let n = 8 + Int(rng.next() % 30)
            let m = 8 + Int(rng.next() % 30)
            let d = 3 + Int(rng.next() % 10)
            let a = FeatureSequence(frames: (0..<n).map { _ in (0..<d).map { _ in Self.nextGaussian(&rng) } })
            let b = FeatureSequence(frames: (0..<m).map { _ in (0..<d).map { _ in Self.nextGaussian(&rng) } })
            let radius = max(12, max(n, m) / 2)
            let envA = DTW.Envelope(sequence: a, radius: radius)
            let envB = DTW.Envelope(sequence: b, radius: radius)

            let exact = DTW.distance(a, b)
            let lb1 = Double(DTW.lbKeogh(query: a, against: envB))
            let lbSym = Double(DTW.lbKeoghSymmetric(a, envA, b, envB))
            XCTAssertLessThanOrEqual(lb1, exact + 1e-4, "One-sided LB_Keogh must never exceed true DTW")
            XCTAssertLessThanOrEqual(lbSym, exact + 1e-4, "Two-sided LB_Keogh must never exceed true DTW")

            // Early abandoning above exact must return exact; below exact must return infinity.
            let loose = DTW.distance(a, b, upperBound: Float(exact + 0.05))
            XCTAssertEqual(loose, exact, accuracy: 1e-4)
            if exact > 0.1 {
                let tight = DTW.distance(a, b, upperBound: Float(exact * 0.5))
                XCTAssertTrue(tight.isInfinite)
            }
        }
    }

    // MARK: - Bug regression & signal-quality ratchets

    func testEmptyAndNaNTemplatesDoNotZeroClassifierDistances() throws {
        var rng = SplitMix64(seed: 12)
        var templates: [Template] = [
            Template(label: "yes", samples: []), // previously zeroed ALL distances!
            Template(label: "no", samples: [MotionSample(t: .nan, rotation: (.nan, 0, 0))]),
        ]
        for _ in 0..<6 {
            templates.append(Template(label: "yes", samples: take(2, axis: 0, rng: &rng)))
            templates.append(Template(label: "no", samples: take(3, axis: 1, rng: &rng)))
        }
        let clf = try XCTUnwrap(TemplateClassifier(templates: templates, featureSet: .all))
        let ranked = clf.rank(take(3, axis: 1, rng: &rng))
        XCTAssertEqual(ranked.first?.label, "no")
        XCTAssertGreaterThan(ranked.last?.distance ?? 0, ranked.first?.distance ?? 0)
        XCTAssertTrue(ranked.allSatisfy { $0.distance.isFinite })
    }

    func testQuaternionAttitudeIsHeadingAndWraparoundInvariant() {
        // Apply identical 10-degree body-frame pitch oscillation starting from two completely
        // different initial head orientations (one upright facing 0 deg, one tilted + crossing yaw +/-pi).
        func makePitchNod(basePitch: Double, baseRoll: Double, baseYaw: Double) -> [MotionSample] {
            let q0 = Quat.fromEuler(pitch: basePitch, roll: baseRoll, yaw: baseYaw)
            let dt = 1.0 / 25.0
            return (0..<25).map { i in
                let angle = 0.15 * sin(2 * .pi * Double(i) / 24.0)
                let q = q0 * Quat.fromAxisAngle(angle, 0, 0)
                let (p, r, y) = q.toEuler()
                return MotionSample(t: Double(i) * dt, attitude: (p, r, y), quaternion: (q.w, q.x, q.y, q.z))
            }
        }
        let upright = MotionFeatures.sequence(makePitchNod(basePitch: 0, baseRoll: 0, baseYaw: 0), set: .attitude)
        let tiltedWrapping = MotionFeatures.sequence(
            makePitchNod(basePitch: 0.75, baseRoll: -0.4, baseYaw: .pi - 0.02),
            set: .attitude)
        XCTAssertEqual(DTW.distance(upright, tiltedWrapping), 0, accuracy: 1e-4)
    }

    func testDriftingLowSNRSilentMouthingSignalRatchet() throws {
        // Under severe head drift + random 3D head pose + 12% head-nod outliers,
        // the original prototype scored 14.3% (p = 0.85). Our upgraded pipeline must clear >55%, p < 0.01.
        let ds = makeDriftingSilentDataset(
            words: 5, takesPerWord: 14,
            signalScale: 0.025, driftScale: 0.25, noiseScale: 0.012, outlierRate: 0.15,
            seed: 777)
        let eval = try XCTUnwrap(Evaluation.run(templates: ds, featureSet: .all, permutations: 400, seed: 888))
        XCTAssertGreaterThan(eval.accuracy, 0.55)
        XCTAssertLessThan(eval.pValue, 0.01)
        XCTAssertFalse(eval.channelSignals.isEmpty)
        // Top signal axis should be a pitch/jaw-related axis with F > 2.
        XCTAssertGreaterThan(eval.channelSignals[0].fRatio, 2.0)
    }

    func testNullCalibrationHasNoFalsePositiveInflation() throws {
        var falsePositives = 0
        var accSum = 0.0
        let trials = 20
        for t in 0..<trials {
            let noiseDS = makeDriftingSilentDataset(
                words: 5, takesPerWord: 10,
                signalScale: 0.0, driftScale: 0.1, noiseScale: 0.015, outlierRate: 0.1,
                seed: UInt64(5000 + t))
            let ev = try XCTUnwrap(Evaluation.run(templates: noiseDS, featureSet: .all, permutations: 150, seed: UInt64(6000 + t)))
            accSum += ev.accuracy
            if ev.pValue < 0.05 { falsePositives += 1 }
        }
        XCTAssertLessThan(accSum / Double(trials), 0.28)
        XCTAssertLessThanOrEqual(falsePositives, 3)
    }

    func testBlockOrderRiskAndAblationSweep() {
        var rng = SplitMix64(seed: 19)
        let baseDate = Date(timeIntervalSince1970: 1_700_000_000)

        // Blocked order: all "yes" first, then all "no".
        var blocked: [Template] = []
        for i in 0..<6 {
            blocked.append(Template(label: "yes", samples: take(2, axis: 0, rng: &rng), createdAt: baseDate.addingTimeInterval(Double(i))))
        }
        for i in 0..<6 {
            blocked.append(Template(label: "no", samples: take(3, axis: 1, rng: &rng), createdAt: baseDate.addingTimeInterval(Double(10 + i))))
        }
        XCTAssertTrue(Evaluation.detectBlockOrderRisk(blocked))

        // Interleaved order: alternating "yes", "no".
        var interleaved: [Template] = []
        for i in 0..<12 {
            let label = i.isMultiple(of: 2) ? "yes" : "no"
            let axis = i.isMultiple(of: 2) ? 0 : 1
            interleaved.append(Template(label: label, samples: take(2, axis: axis, rng: &rng), createdAt: baseDate.addingTimeInterval(Double(i))))
        }
        XCTAssertFalse(Evaluation.detectBlockOrderRisk(interleaved))

        let ablation = Evaluation.ablation(templates: interleaved, permutations: 100, seed: 42)
        XCTAssertEqual(ablation.count, 7)
        XCTAssertGreaterThan(ablation.first?.accuracy ?? 0, 0.8)
    }

    // MARK: - CaptureController lifecycle invariants

    @MainActor
    func testPrerollDoesNotBypassMinActiveDuration() {
        let controller = CaptureController()
        var captured: [[MotionSample]] = []
        controller.onSegment = { captured.append($0) }

        // Fill 0.4s of preroll before pressing Space.
        for i in 0..<10 {
            controller.ingest(MotionSample(t: Double(i) * 0.04))
        }
        // Accidental 2-frame (0.08s) Space tap must be rejected despite 0.4s preroll!
        controller.begin()
        controller.ingest(MotionSample(t: 0.40))
        controller.ingest(MotionSample(t: 0.44))
        controller.end()
        XCTAssertTrue(captured.isEmpty, "Preroll must not satisfy minimum active duration")

        // Real hold >= 0.15s and >= 4 active frames must emit.
        controller.begin()
        for i in 0..<6 {
            controller.ingest(MotionSample(t: 0.50 + Double(i) * 0.04))
        }
        controller.end()
        XCTAssertEqual(captured.count, 1)
    }

    @MainActor
    func testAutoDisableCancelsInsteadOfEmittingPoisonedSegment() {
        let controller = CaptureController()
        var captured: [[MotionSample]] = []
        controller.onSegment = { captured.append($0) }

        // Calibrate quiet floor.
        controller.calibrate()
        for i in 0..<60 {
            controller.ingest(MotionSample(t: Double(i) * 0.04, rotation: (0.01, 0, 0)))
        }
        XCTAssertFalse(controller.isCalibrating)
        XCTAssertNotNil(controller.noiseFloor)

        // Trigger auto capture, then disable autoEnabled (simulating tab switch to Train).
        controller.autoEnabled = true
        for i in 60..<70 {
            controller.ingest(MotionSample(t: Double(i) * 0.04, rotation: (0.5, 0, 0)))
        }
        XCTAssertTrue(controller.isCapturing)
        controller.autoEnabled = false
        XCTAssertFalse(controller.isCapturing)
        XCTAssertTrue(captured.isEmpty, "Disabling auto mode mid-capture must cancel, not emit")
    }

    @MainActor
    func testStreamGapFlushesStalePrerollAndCancelsCapture() {
        let controller = CaptureController()
        var captured: [[MotionSample]] = []
        controller.onSegment = { captured.append($0) }

        for i in 0..<10 {
            controller.ingest(MotionSample(t: Double(i) * 0.04))
        }
        // Simulate 60-second AirPods disconnect gap.
        controller.ingest(MotionSample(t: 60.0))
        controller.begin()
        for i in 1...6 {
            controller.ingest(MotionSample(t: 60.0 + Double(i) * 0.04))
        }
        controller.end()
        XCTAssertEqual(captured.count, 1)
        // Ensure no stale t=0.0 samples survived into the post-reconnect capture.
        XCTAssertGreaterThanOrEqual(captured[0].first?.t ?? 0, 59.9)
    }

    // MARK: - Session CSV export & import round-trip

    func testSessionCSVAndImportRoundTrip() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appending(path: "subvox-test-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        var motionLines = [MotionSample.csvHeader]
        for i in 0..<40 {
            let s = MotionSample(t: Double(i) * 0.04, accel: (0.01, 0.02, -0.01), rotation: (0.1, 0.2, 0.3))
            motionLines.append(s.csvRow(relativeTo: 0))
        }
        try motionLines.joined(separator: "\n").write(to: tmp.appending(path: "motion.csv"), atomically: true, encoding: .utf8)

        let weirdLabel = SessionRecorder.csvEscape("yes, \"please\"\nnow")
        let eventsText = """
        start,end,kind,label,confidence
        0.0800,0.6000,train,yes,
        0.8000,1.4000,train,\(weirdLabel),
        """
        try eventsText.write(to: tmp.appending(path: "events.csv"), atomically: true, encoding: .utf8)

        let imported = try SessionImporter.load(directory: tmp)
        XCTAssertEqual(imported.sampleCount, 40)
        XCTAssertEqual(imported.templates.count, 2)
        XCTAssertEqual(imported.templates[0].label, "yes")
        XCTAssertEqual(imported.templates[1].label, "yes, \"please\" now")
        XCTAssertGreaterThanOrEqual(imported.templates[0].samples.count, 12)
    }

    func testUniqueSessionDirectoryNeverCollides() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appending(path: "subvox-uniq-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let now = Date(timeIntervalSince1970: 1_750_000_000)
        let first = SessionRecorder.uniqueSessionDirectory(root: tmp, slug: "silent", now: now)
        try FileManager.default.createDirectory(at: first, withIntermediateDirectories: true)
        let second = SessionRecorder.uniqueSessionDirectory(root: tmp, slug: "silent", now: now)
        XCTAssertNotEqual(first, second)
    }

    // MARK: - Continuous streaming word spotter invariants

    @MainActor
    func testStreamingSpotterSpotsMultiWordSequenceAndIgnoresSilenceAndDistractors() throws {
        var rng = SplitMix64(seed: 31415)
        var templates: [Template] = []
        for _ in 0..<8 {
            templates.append(Template(label: "yes", samples: take(2, axis: 0, frames: 28, noise: 0.008, rng: &rng)))
            templates.append(Template(label: "no", samples: take(3, axis: 1, frames: 28, noise: 0.008, rng: &rng)))
            templates.append(Template(label: "next", samples: take(1.5, axis: 2, frames: 28, noise: 0.008, rng: &rng)))
        }
        let clf = try XCTUnwrap(TemplateClassifier(templates: templates, featureSet: .rotation))

        let spotter = StreamingSpotter()
        spotter.isEnabled = true
        spotter.refractorySeconds = 0.55
        spotter.minActivityRatio = 0.35

        var spotted: [String] = []
        spotter.onSpot = { _, pred in
            if let label = pred.best?.label { spotted.append(label) }
        }

        let dt = 1.0 / 25.0
        var t = 0.0
        func appendSilence(_ frames: Int) {
            for _ in 0..<frames {
                let s = MotionSample(
                    t: t,
                    rotation: (
                        Self.nextGaussian(&rng) * 0.002,
                        Self.nextGaussian(&rng) * 0.002,
                        Self.nextGaussian(&rng) * 0.002
                    ))
                spotter.ingest(s, classifier: clf, maxDistance: 0.9, minConfidence: 0.15)
                t += dt
            }
        }
        func appendWord(_ freq: Double, axis: Int) {
            let w = take(freq, axis: axis, frames: 28, noise: 0.008, rng: &rng)
            for var s in w {
                s.t = t
                spotter.ingest(s, classifier: clf, maxDistance: 0.9, minConfidence: 0.15)
                t += dt
            }
        }

        appendSilence(30)            // 1.2s resting silence
        appendWord(2, axis: 0)       // "yes"
        appendSilence(25)            // 1.0s silence
        appendWord(3, axis: 1)       // "no"
        appendSilence(25)            // 1.0s silence
        appendWord(1.5, axis: 2)     // "next"
        appendSilence(30)            // 1.2s trailing silence

        XCTAssertEqual(spotted, ["yes", "no", "next"])
    }

    @MainActor
    func testStreamingSpotterToggleOffIsInertAndClearsState() throws {
        var rng = SplitMix64(seed: 27182)
        var templates: [Template] = []
        for _ in 0..<6 {
            templates.append(Template(label: "yes", samples: take(2, axis: 0, frames: 28, noise: 0.008, rng: &rng)))
            templates.append(Template(label: "no", samples: take(3, axis: 1, frames: 28, noise: 0.008, rng: &rng)))
        }
        let clf = try XCTUnwrap(TemplateClassifier(templates: templates, featureSet: .rotation))

        let spotter = StreamingSpotter()
        XCTAssertFalse(spotter.isEnabled, "StreamingSpotter must default to off")
        var spotted: [String] = []
        spotter.onSpot = { _, pred in
            if let label = pred.best?.label { spotted.append(label) }
        }

        // With spotter OFF, streaming full trained words must emit nothing and leave liveScores empty.
        let dt = 1.0 / 25.0
        var t = 0.0
        for var s in take(2, axis: 0, frames: 28, noise: 0.005, rng: &rng) {
            s.t = t
            spotter.ingest(s, classifier: clf, maxDistance: 1.5, minConfidence: 0.05)
            t += dt
        }
        XCTAssertTrue(spotted.isEmpty)
        XCTAssertTrue(spotter.liveScores.isEmpty)

        // Enable, stream, then disable mid-stream — disabling must clear liveScores & pending state.
        spotter.isEnabled = true
        for var s in take(2, axis: 0, frames: 24, noise: 0.005, rng: &rng) {
            s.t = t
            spotter.ingest(s, classifier: clf, maxDistance: 1.5, minConfidence: 0.05)
            t += dt
        }
        spotter.isEnabled = false
        XCTAssertTrue(spotter.liveScores.isEmpty)
        XCTAssertNil(spotter.activeCandidate)
    }

    @MainActor
    func testStreamingSpotterDisconnectGapFlushesStaleBuffer() throws {
        var rng = SplitMix64(seed: 9001)
        var templates: [Template] = []
        for _ in 0..<6 {
            templates.append(Template(label: "yes", samples: take(2, axis: 0, frames: 28, noise: 0.008, rng: &rng)))
            templates.append(Template(label: "no", samples: take(3, axis: 1, frames: 28, noise: 0.008, rng: &rng)))
        }
        let clf = try XCTUnwrap(TemplateClassifier(templates: templates, featureSet: .rotation))

        let spotter = StreamingSpotter()
        spotter.isEnabled = true
        var segments: [[MotionSample]] = []
        var labels: [String] = []
        spotter.onSpot = { seg, pred in
            segments.append(seg)
            if let l = pred.best?.label { labels.append(l) }
        }

        let dt = 1.0 / 25.0
        // Pre-disconnect partial samples at t = 0...0.5s.
        for i in 0..<12 {
            spotter.ingest(MotionSample(t: Double(i) * dt, rotation: (0.1, 0, 0)),
                           classifier: clf, maxDistance: 0.9, minConfidence: 0.15)
        }
        // Jump ahead 120 seconds (AirPods reconnect) and stream "no" + trailing silence.
        var t = 120.0
        for var s in take(3, axis: 1, frames: 28, noise: 0.008, rng: &rng) {
            s.t = t
            spotter.ingest(s, classifier: clf, maxDistance: 0.9, minConfidence: 0.15)
            t += dt
        }
        for _ in 0..<20 {
            spotter.ingest(MotionSample(t: t), classifier: clf, maxDistance: 0.9, minConfidence: 0.15)
            t += dt
        }

        XCTAssertEqual(labels, ["no"])
        XCTAssertGreaterThanOrEqual(segments.first?.first?.t ?? 0, 120.0)
    }

    // MARK: - Performance ratchet

    func testEvaluationAndRankPerformanceRatchet() throws {
        let ds = makeDriftingSilentDataset(words: 10, takesPerWord: 15, seed: 4242)
        let t0 = CFAbsoluteTimeGetCurrent()
        let eval = try XCTUnwrap(Evaluation.run(templates: ds, featureSet: .all, permutations: 500, seed: 1))
        let evalMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000
        XCTAssertEqual(eval.templateCount, 150)

        let clf = try XCTUnwrap(TemplateClassifier(templates: ds, featureSet: .all))
        let q = ds[0].samples
        let t1 = CFAbsoluteTimeGetCurrent()
        for _ in 0..<20 { _ = clf.rank(q) }
        let rankMs = (CFAbsoluteTimeGetCurrent() - t1) * 1000 / 20.0

        #if DEBUG
        XCTAssertLessThan(evalMs, 2500, "Evaluation (150 templates, 500 perms) regressed in Debug: \(evalMs) ms")
        XCTAssertLessThan(rankMs, 25, "Online rank regressed in Debug: \(rankMs) ms")
        #else
        XCTAssertLessThan(evalMs, 40, "Evaluation (150 templates, 500 perms) regressed in Release: \(evalMs) ms")
        XCTAssertLessThan(rankMs, 0.5, "Online rank regressed in Release: \(rankMs) ms")
        #endif
    }
}
