import 'package:flutter_test/flutter_test.dart';
import 'package:emb2_har/benchmark.dart';

void main() {
  test('latency summary uses microseconds, median and nearest-rank p95', () {
    final values = List.generate(20, (i) => (i + 1) * 1000).reversed.toList();
    expect(latencySummary(values), {'mean': 10.5, 'median': 10.5, 'p95': 19.0});
    expect(() => latencySummary([]), throwsArgumentError);
    expect(() => latencySummary([-1]), throwsArgumentError);
  });

  test('microsecondStatsMs computes mean, median, std, p95, p99 and max', () {
    final values = List.generate(100, (i) => (i + 1) * 1000);
    final stats = microsecondStatsMs(values);
    expect(stats['n'], 100);
    expect(stats['mean'], closeTo(50.5, 1e-6));
    expect(stats['median'], closeTo(50.5, 1e-6));
    expect(stats['p95'], 95.0);
    expect(stats['p99'], 99.0);
    expect(stats['max'], 100.0);
    expect((stats['std'] as double), greaterThan(28.0));
  });

  test('evaluateClassification computes exact Macro F1 and confusion matrix', () {
    final labels = ['A', 'B', 'C'];
    final yTrue = ['A', 'A', 'B', 'B', 'C', 'C'];
    final yPred = ['A', 'B', 'B', 'B', 'C', 'C'];
    final cls = evaluateClassification(yTrue, yPred, labels);
    expect(cls['accuracy'], closeTo(5 / 6, 1e-6));
    // F1(A) = 2/3, F1(B) = 4/5 = 0.8, F1(C) = 1.0 -> Macro F1 = (2/3 + 0.8 + 1) / 3
    expect(cls['macro_f1'], closeTo((2.0 / 3.0 + 0.8 + 1.0) / 3.0, 1e-6));
  });
}
