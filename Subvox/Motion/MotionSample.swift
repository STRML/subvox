import CoreMotion

/// One processed headphone-motion reading. `t` is seconds since boot (same clock as
/// `ProcessInfo.systemUptime` and `AVAudioTime` host time), so motion and audio line up.
struct MotionSample: Codable, Hashable, Sendable {
    var t: TimeInterval
    // User acceleration (g), gravity removed.
    var ax: Double, ay: Double, az: Double
    // Rotation rate (rad/s).
    var rx: Double, ry: Double, rz: Double
    // Attitude (rad).
    var pitch: Double, roll: Double, yaw: Double
    // Gravity vector (g).
    var gx: Double, gy: Double, gz: Double
    // Attitude quaternion.
    var qw: Double, qx: Double, qy: Double, qz: Double

    init(_ m: CMDeviceMotion) {
        t = m.timestamp
        ax = m.userAcceleration.x; ay = m.userAcceleration.y; az = m.userAcceleration.z
        rx = m.rotationRate.x; ry = m.rotationRate.y; rz = m.rotationRate.z
        pitch = m.attitude.pitch; roll = m.attitude.roll; yaw = m.attitude.yaw
        gx = m.gravity.x; gy = m.gravity.y; gz = m.gravity.z
        let q = m.attitude.quaternion
        qw = q.w; qx = q.x; qy = q.y; qz = q.z
    }

    init(t: TimeInterval,
         accel: (Double, Double, Double) = (0, 0, 0),
         rotation: (Double, Double, Double) = (0, 0, 0),
         attitude: (Double, Double, Double) = (0, 0, 0),
         gravity: (Double, Double, Double)? = nil,
         quaternion: (Double, Double, Double, Double)? = nil) {
        self.t = t
        (ax, ay, az) = accel
        (rx, ry, rz) = rotation
        (pitch, roll, yaw) = attitude
        if let quaternion {
            (qw, qx, qy, qz) = quaternion
        } else {
            // Convert Euler (pitch, roll, yaw) to unit quaternion (ZYX intrinsic) so synthetic
            // and test samples have consistent quaternion and Euler representations.
            let cp = cos(pitch * 0.5), sp = sin(pitch * 0.5)
            let cr = cos(roll * 0.5), sr = sin(roll * 0.5)
            let cy = cos(yaw * 0.5), sy = sin(yaw * 0.5)
            qw = cr * cp * cy + sr * sp * sy
            qx = sr * cp * cy - cr * sp * sy
            qy = cr * sp * cy + sr * cp * sy
            qz = cr * cp * sy - sr * sp * cy
        }
        if let gravity {
            (gx, gy, gz) = gravity
        } else {
            gx = -2.0 * (qx * qz - qw * qy)
            gy = -2.0 * (qy * qz + qw * qx)
            gz = -(1.0 - 2.0 * (qx * qx + qy * qy))
        }
    }

    /// True if every numeric sensor field is finite (no NaN or +/-infinity).
    var isFinite: Bool {
        t.isFinite && ax.isFinite && ay.isFinite && az.isFinite
            && rx.isFinite && ry.isFinite && rz.isFinite
            && pitch.isFinite && roll.isFinite && yaw.isFinite
            && gx.isFinite && gy.isFinite && gz.isFinite
            && qw.isFinite && qx.isFinite && qy.isFinite && qz.isFinite
    }

    static let csvHeader = "t,ax,ay,az,rx,ry,rz,pitch,roll,yaw,gx,gy,gz,qw,qx,qy,qz"

    func csvRow(relativeTo t0: TimeInterval) -> String {
        String(
            format: "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f",
            t - t0, ax, ay, az, rx, ry, rz, pitch, roll, yaw, gx, gy, gz, qw, qx, qy, qz)
    }

    /// Parses one CSV data row exported by `SessionRecorder`.
    init?(csvRow: Substring, baseTime: TimeInterval = 0) {
        let parts = csvRow.split(separator: ",")
        guard parts.count >= 17 else { return nil }
        guard let relT = Double(parts[0]),
              let ax = Double(parts[1]), let ay = Double(parts[2]), let az = Double(parts[3]),
              let rx = Double(parts[4]), let ry = Double(parts[5]), let rz = Double(parts[6]),
              let pitch = Double(parts[7]), let roll = Double(parts[8]), let yaw = Double(parts[9]),
              let gx = Double(parts[10]), let gy = Double(parts[11]), let gz = Double(parts[12]),
              let qw = Double(parts[13]), let qx = Double(parts[14]), let qy = Double(parts[15]), let qz = Double(parts[16])
        else { return nil }
        self.t = baseTime + relT
        self.ax = ax; self.ay = ay; self.az = az
        self.rx = rx; self.ry = ry; self.rz = rz
        self.pitch = pitch; self.roll = roll; self.yaw = yaw
        self.gx = gx; self.gy = gy; self.gz = gz
        self.qw = qw; self.qx = qx; self.qy = qy; self.qz = qz
        guard isFinite else { return nil }
    }
}
