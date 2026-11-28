import 'dart:convert';
import 'dart:io';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

const _channel = MethodChannel('emb2/benchmark');

Map<String, double> latencySummary(List<int> microseconds) {
  if (microseconds.isEmpty || microseconds.any((x) => x < 0)) {
    throw ArgumentError('Durées invalides');
  }
  final sorted = List<int>.of(microseconds)..sort();
  final middle = sorted.length ~/ 2;
  final median = sorted.length.isOdd ? sorted[middle].toDouble() : (sorted[middle - 1] + sorted[middle]) / 2;
  return {
    'mean': microseconds.reduce((a, b) => a + b) / microseconds.length / 1000,
    'median': median / 1000,
    'p95': sorted[(sorted.length * .95).ceil() - 1] / 1000,
  };
}

Future<String> runAndroidBenchmark(Interpreter interpreter) async {
  if (!Platform.isAndroid) throw UnsupportedError('Benchmark disponible uniquement sur Android');
  const warmup = 50, iterations = 500, sampleEvery = 10;
  final device = await _channel.invokeMapMethod<String, dynamic>('device');
  final input = interpreter.getInputTensor(0);
  final output = interpreter.getOutputTensor(0);
  final zero = input.params.zeroPoint & 0xff;
  input.data = Uint8List.fromList(List.filled(input.numElements(), zero));
  final before = await _channel.invokeMapMethod<String, dynamic>('memory');
  for (var i = 0; i < warmup; i++) { interpreter.invoke(); }
  final durations = <int>[];
  final memory = <Map<String, dynamic>?>[];
  for (var i = 0; i < iterations; i++) {
    final watch = Stopwatch()..start();
    interpreter.invoke();
    watch.stop();
    durations.add(watch.elapsedMicroseconds);
    if ((i + 1) % sampleEvery == 0) {
      memory.add(await _channel.invokeMapMethod<String, dynamic>('memory'));
      await Future<void>.delayed(Duration.zero);
    }
  }
  final pss = memory.map((m) => m?['pss_kb']).whereType<int>().toList();
  final report = {
    'created_utc': DateTime.now().toUtc().toIso8601String(), 'device': device,
    'model': 'assets/har_model_int8.tflite', 'model_format': 'int8',
    'tflite_flutter_version': 'Voir pubspec.lock', 'tflite_runtime_version': version,
    'interpreter_options': 'Options et délégués par défaut',
    'input_shape': input.shape, 'output_shape': output.shape,
    'input': 'fenêtre synthétique constante : zéro après normalisation',
    'latency_scope': 'invoke() uniquement, sans quantification, E/S ni normalisation',
    'warmup_iterations': warmup, 'measured_iterations': iterations,
    'latency_ms': latencySummary(durations), 'latency_microseconds': durations,
    'memory_scope': 'PSS échantillonné après chargement du modèle ; VmHWM depuis le démarrage du processus',
    'memory_sampling_every_iterations': sampleEvery, 'memory_before_warmup': before,
    'memory_samples': memory, 'max_sampled_pss_kb': pss.isEmpty ? null : pss.reduce((a, b) => a > b ? a : b),
    'limitations': 'PSS échantillonné : le pic réel peut être manqué. Aucune qualité de classification ni mesure de placement.',
  };
  final directory = await getApplicationDocumentsDirectory();
  final file = File('${directory.path}/benchmark_${DateTime.now().toUtc().microsecondsSinceEpoch}.json');
  await file.create(exclusive: true);
  await file.writeAsString(const JsonEncoder.withIndent('  ').convert(report), flush: true);
  return file.path;
}
