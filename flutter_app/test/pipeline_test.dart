import "package:flutter_test/flutter_test.dart";
import "package:emb2_har/pipeline.dart";

void main() {
  test("windowing uses 50 percent overlap without emitting incomplete windows", () {
    final buffer = WindowBuffer(size: 4, stride: 2);
    expect(buffer.add(List.filled(6, 0)), isNull);
    expect(buffer.add(List.filled(6, 1)), isNull);
    expect(buffer.add(List.filled(6, 2)), isNull);
    expect(buffer.add(List.filled(6, 3))!.first.first, 0);
    expect(buffer.add(List.filled(6, 4)), isNull);
    expect(buffer.add(List.filled(6, 5))!.first.first, 2);
    buffer.clear();
    expect(buffer.add(List.filled(6, 0)), isNull);
  });

  test("default 128-window 50 percent overlap emits at 128 and every 64 steps", () {
    final buffer = WindowBuffer(size: 128, stride: 64);
    for (var i = 0; i < 127; i++) {
      expect(buffer.add(List.filled(6, i.toDouble())), isNull);
    }
    final firstWin = buffer.add(List.filled(6, 127.0));
    expect(firstWin, isNotNull);
    expect(firstWin!.length, 128);
    expect(firstWin.first.first, 0.0);

    for (var i = 0; i < 63; i++) {
      expect(buffer.add(List.filled(6, (128 + i).toDouble())), isNull);
    }
    final secondWin = buffer.add(List.filled(6, 191.0));
    expect(secondWin, isNotNull);
    expect(secondWin!.first.first, 64.0);
  });

  test("SensorSyncTracker measures 50 Hz cadence and rejects out-of-sync ticks", () {
    final tracker = SensorSyncTracker(maxSkewMs: 30.0);
    for (var i = 0; i < 5; i++) {
      tracker.recordAccTimestamp(i * 20000);
      tracker.recordGyroTimestamp(i * 20000 + 2000); // 2 ms skew
      expect(
        tracker.recordPairedTick(
          accHardwareUs: i * 20000,
          gyroHardwareUs: i * 20000 + 2000,
          isFresh: true,
        ),
        isTrue,
      );
    }
    // Reject skew > 30 ms
    expect(
      tracker.recordPairedTick(accHardwareUs: 100000, gyroHardwareUs: 150000, isFresh: true),
      isFalse,
    );
    final summary = tracker.summary();
    expect((summary['acc_hz_mean'] as double), closeTo(50.0, 0.1));
    expect((summary['gyro_hz_mean'] as double), closeTo(50.0, 0.1));
    expect(summary['accepted_ticks'], 5);
    expect(summary['rejected_ticks'], 1);
  });

  test("normalization follows the exported channel parameters", () {
    final result = normalizeWindow([[1, 2, 3, 4, 5, 6]], [1, 1, 1, 1, 1, 1], [1, 2, 1, 1, 2, 5]);
    expect(result.single, [0, .5, 2, 3, 2, 1]);
    expect(() => normalizeWindow([[1, 2, 3, 4, 5, 6]], List.filled(6, 0), List.filled(6, 0)), throwsArgumentError);
  });

  test("INT8 quantization saturates and decodes signed output", () {
    final encoded = quantizeInt8([[-1000, -1, 0, 1, 1000, .5]], .5, 0);
    expect(encoded, [128, 254, 0, 2, 127, 1]);
    expect(dequantizeInt8(encoded, .5, 0), [-64, -1, 0, 1, 63.5, .5]);
  });
}
