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
