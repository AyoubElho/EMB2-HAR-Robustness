import 'package:flutter_test/flutter_test.dart';
import 'package:emb2_har/benchmark.dart';

void main() {
  test('latency summary uses microseconds, median and nearest-rank p95', () {
    final values = List.generate(20, (i) => (i + 1) * 1000).reversed.toList();
    expect(latencySummary(values), {'mean': 10.5, 'median': 10.5, 'p95': 19.0});
    expect(() => latencySummary([]), throwsArgumentError);
    expect(() => latencySummary([-1]), throwsArgumentError);
  });
}
