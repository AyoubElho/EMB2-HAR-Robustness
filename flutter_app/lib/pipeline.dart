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
