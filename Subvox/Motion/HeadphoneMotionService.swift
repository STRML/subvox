import CoreMotion
import Observation

/// Streams `CMHeadphoneMotionManager` updates from connected AirPods.
@MainActor @Observable
final class HeadphoneMotionService {
    enum Status: Equatable {
        case unsupported
        case denied
        case waiting
        case streaming
        case error(String)

        var label: String {
            switch self {
            case .unsupported: "Headphone motion unsupported"
            case .denied: "Motion access denied"
            case .waiting: "Waiting for AirPods"
            case .streaming: "Streaming"
            case .error(let message): message
            }
        }
    }

    static let historySeconds: TimeInterval = 10
    static let maxHistorySamples = 1200

    private(set) var status: Status = .waiting
    private(set) var isConnected = false
    private(set) var latest: MotionSample?
    private(set) var history: [MotionSample] = []
    private(set) var sampleRate: Double = 0
    private(set) var sampleCount = 0

    var onSample: ((MotionSample) -> Void)?
    var onDisconnect: (() -> Void)?

    @ObservationIgnored private let manager = CMHeadphoneMotionManager()
    @ObservationIgnored private let proxy = DelegateProxy()
    @ObservationIgnored private var rateTimestamps: [TimeInterval] = []
    @ObservationIgnored private var rateHead = 0
    @ObservationIgnored private var isStarted = false

    func start() {
        guard !isStarted else { return }
        guard manager.isDeviceMotionAvailable else {
            status = .unsupported
            return
        }
        switch CMHeadphoneMotionManager.authorizationStatus() {
        case .denied, .restricted:
            status = .denied
            return
        default:
            break
        }

        isStarted = true
        proxy.onChange = { [weak self] connected in
            Task { @MainActor in self?.connectionChanged(connected) }
        }
        manager.delegate = proxy
        manager.startConnectionStatusUpdates()
        manager.startDeviceMotionUpdates(to: .main) { [weak self] motion, error in
            MainActor.assumeIsolated {
                self?.handle(motion, error)
            }
        }
    }

    func stop() {
        guard isStarted else { return }
        isStarted = false
        manager.stopDeviceMotionUpdates()
        manager.stopConnectionStatusUpdates()
        proxy.onChange = nil
        manager.delegate = nil
    }

    private func connectionChanged(_ connected: Bool) {
        let wasConnected = isConnected
        isConnected = connected
        if !connected {
            status = .waiting
            sampleRate = 0
            rateTimestamps.removeAll(keepingCapacity: true)
            rateHead = 0
            if wasConnected {
                onDisconnect?()
            }
        }
    }

    private func handle(_ motion: CMDeviceMotion?, _ error: Error?) {
        if let error {
            let ns = error as NSError
            if ns.domain == CMErrorDomain, ns.code == Int(CMErrorMotionActivityNotAuthorized.rawValue) {
                status = .denied
            } else {
                status = .error(error.localizedDescription)
            }
            return
        }
        guard let motion else { return }

        let sample = MotionSample(motion)
        guard sample.isFinite else { return }

        latest = sample
        status = .streaming
        isConnected = true
        sampleCount += 1

        history.append(sample)
        let cutoff = sample.t - Self.historySeconds
        if let firstKept = history.firstIndex(where: { $0.t >= cutoff }), firstKept > 0 {
            history.removeFirst(firstKept)
        }
        if history.count > Self.maxHistorySamples {
            history.removeFirst(history.count - Self.maxHistorySamples)
        }

        // Amortized O(1) sliding 1-second window for sample rate estimation.
        rateTimestamps.append(sample.t)
        let rateCutoff = sample.t - 1.0
        while rateHead < rateTimestamps.count && rateTimestamps[rateHead] < rateCutoff {
            rateHead += 1
        }
        let activeCount = rateTimestamps.count - rateHead
        if activeCount >= 2 {
            let span = sample.t - rateTimestamps[rateHead]
            if span > 1e-4 {
                sampleRate = Double(activeCount - 1) / span
            }
        }
        if rateHead > 128 {
            rateTimestamps.removeFirst(rateHead)
            rateHead = 0
        }

        onSample?(sample)
    }
}

private final class DelegateProxy: NSObject, CMHeadphoneMotionManagerDelegate {
    var onChange: ((Bool) -> Void)?

    func headphoneMotionManagerDidConnect(_ manager: CMHeadphoneMotionManager) {
        onChange?(true)
    }

    func headphoneMotionManagerDidDisconnect(_ manager: CMHeadphoneMotionManager) {
        onChange?(false)
    }
}
