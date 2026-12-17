import 'dart:math' as math;
import 'dart:typed_data';

/// Identical channel order and standardization to Python; no UCI filter is claimed.
class WindowBuffer {
  WindowBuffer({this.size = 128, this.stride = 64})
      : assert(size > 0 && stride > 0 && stride <= size);
  final int size;
  final int stride;
  final List<List<double>> _samples = [];
  int _sincePrediction = 0;
  bool _started = false;
  void clear() { _samples.clear(); _sincePrediction = 0; _started = false; }
  List<List<double>>? add(List<double> sample) {
    if (sample.length != 6 || sample.any((v) => !v.isFinite)) {
      throw ArgumentError("A sample must have six finite channels");
    }
    _samples.add(List<double>.of(sample));
    if (_samples.length > size) _samples.removeAt(0);
    if (_samples.length < size) return null;
    if (!_started) {
      _started = true;
      _sincePrediction = 0;
      return _samples.map((s) => List<double>.of(s)).toList();
    }
    _sincePrediction++;
    if (_sincePrediction < stride) return null;
    _sincePrediction = 0;
    return _samples.map((s) => List<double>.of(s)).toList();
  }
}

/// Tracks actual accelerometer/gyroscope hardware delivery cadence and inter-sensor skew.
class SensorSyncTracker {
  SensorSyncTracker({this.maxSkewMs = 40.0});
  final double maxSkewMs;

  int? _lastAccUs;
  int? _lastGyroUs;
  final List<double> accIntervalsMs = [];
  final List<double> gyroIntervalsMs = [];
  final List<double> syncSkewsMs = [];
  int acceptedTicks = 0;
  int rejectedTicks = 0;

  void reset() {
    _lastAccUs = null;
    _lastGyroUs = null;
    accIntervalsMs.clear();
    gyroIntervalsMs.clear();
    syncSkewsMs.clear();
    acceptedTicks = 0;
    rejectedTicks = 0;
  }

  void recordAccTimestamp(int timestampUs) {
    if (_lastAccUs != null) {
      final dtMs = (timestampUs - _lastAccUs!) / 1000.0;
      if (dtMs > 0 && dtMs < 500.0) accIntervalsMs.add(dtMs);
    }
    _lastAccUs = timestampUs;
  }

  void recordGyroTimestamp(int timestampUs) {
    if (_lastGyroUs != null) {
      final dtMs = (timestampUs - _lastGyroUs!) / 1000.0;
      if (dtMs > 0 && dtMs < 500.0) gyroIntervalsMs.add(dtMs);
    }
    _lastGyroUs = timestampUs;
  }

  bool recordPairedTick({
    required int? accHardwareUs,
    required int? gyroHardwareUs,
    required bool isFresh,
  }) {
    if (!isFresh || accHardwareUs == null || gyroHardwareUs == null) {
      rejectedTicks++;
      return false;
    }
    final skewMs = (accHardwareUs - gyroHardwareUs).abs() / 1000.0;
    syncSkewsMs.add(skewMs);
    if (skewMs > maxSkewMs) {
      rejectedTicks++;
      return false;
    }
    acceptedTicks++;
    return true;
  }

  static double _mean(List<double> v) =>
      v.isEmpty ? 0.0 : v.reduce((a, b) => a + b) / v.length;

  static double _p95(List<double> v) {
    if (v.isEmpty) return 0.0;
    final s = List<double>.of(v)..sort();
    return s[(s.length * 0.95).ceil() - 1];
  }

  Map<String, dynamic> summary() {
    final accMeanDt = _mean(accIntervalsMs);
    final gyroMeanDt = _mean(gyroIntervalsMs);
    return {
      'acc_hz_mean': accMeanDt > 0 ? 1000.0 / accMeanDt : 0.0,
      'gyro_hz_mean': gyroMeanDt > 0 ? 1000.0 / gyroMeanDt : 0.0,
      'acc_dt_mean_ms': accMeanDt,
      'gyro_dt_mean_ms': gyroMeanDt,
      'sync_skew_mean_ms': _mean(syncSkewsMs),
      'sync_skew_p95_ms': _p95(syncSkewsMs),
      'sync_skew_max_ms': syncSkewsMs.isEmpty ? 0.0 : syncSkewsMs.reduce(math.max),
      'accepted_ticks': acceptedTicks,
      'rejected_ticks': rejectedTicks,
      'max_allowed_skew_ms': maxSkewMs,
    };
  }
}

List<List<double>> normalizeWindow(List<List<double>> window, List<double> mean, List<double> scale) {
  if (mean.length != 6 || scale.length != 6 || scale.any((v) => v <= 0 || !v.isFinite)) {
    throw ArgumentError("Invalid normalization configuration");
  }
  return window.map((row) {
    if (row.length != 6) throw ArgumentError("Invalid channel count");
    return List<double>.generate(6, (i) => (row[i] - mean[i]) / scale[i]);
  }).toList();
}

Uint8List quantizeInt8(List<List<double>> window, double scale, int zeroPoint) {
  if (scale <= 0 || !scale.isFinite) throw ArgumentError('Invalid quantization scale');
  return Uint8List.fromList(window.expand((row) => row.map((value) {
    final signed = (value / scale + zeroPoint).round().clamp(-128, 127);
    return signed & 0xff;
  })).toList());
}

List<double> dequantizeInt8(Uint8List bytes, double scale, int zeroPoint) {
  if (scale <= 0 || !scale.isFinite) throw ArgumentError('Invalid quantization scale');
  return bytes.map((byte) => ((byte >= 128 ? byte - 256 : byte) - zeroPoint) * scale).toList();
}
