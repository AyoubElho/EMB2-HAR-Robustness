import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

import 'pipeline.dart';

const _channel = MethodChannel('emb2/benchmark');

Map<String, double> latencySummary(List<int> microseconds) {
  if (microseconds.isEmpty || microseconds.any((x) => x < 0)) {
    throw ArgumentError('Durées invalides');
  }
  final sorted = List<int>.of(microseconds)..sort();
  final middle = sorted.length ~/ 2;
  final median = sorted.length.isOdd
      ? sorted[middle].toDouble()
      : (sorted[middle - 1] + sorted[middle]) / 2;
  return {
    'mean': microseconds.reduce((a, b) => a + b) / microseconds.length / 1000,
    'median': median / 1000,
    'p95': sorted[(sorted.length * .95).ceil() - 1] / 1000,
  };
}

Map<String, dynamic> distributionStats(List<double> values) {
  if (values.isEmpty || values.any((v) => !v.isFinite || v < 0)) {
    throw ArgumentError('Valeurs statistiques invalides');
  }
  final sorted = List<double>.of(values)..sort();
  final n = sorted.length;
  final mean = values.reduce((a, b) => a + b) / n;
  final mid = n ~/ 2;
  final median = n.isOdd ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2.0;
  double variance = 0.0;
  if (n > 1) {
    final sq = values.fold<double>(0.0, (acc, v) => acc + (v - mean) * (v - mean));
    variance = sq / (n - 1);
  }
  return {
    'n': n,
    'mean': mean,
    'median': median,
    'std': math.sqrt(variance),
    'p95': sorted[(n * 0.95).ceil() - 1],
    'p99': sorted[(n * 0.99).ceil() - 1],
    'min': sorted.first,
    'max': sorted.last,
  };
}

Map<String, dynamic> microsecondStatsMs(List<int> microseconds) {
  if (microseconds.isEmpty || microseconds.any((x) => x < 0)) {
    throw ArgumentError('Durées en microsecondes invalides');
  }
  return distributionStats(microseconds.map((u) => u / 1000.0).toList());
}

Map<String, dynamic> evaluateClassification(
  List<String> yTrue,
  List<String> yPred,
  List<String> labels,
) {
  if (yTrue.length != yPred.length || yTrue.isEmpty) {
    throw ArgumentError('Vecteurs yTrue / yPred invalides');
  }
  final k = labels.length;
  final idx = {for (var i = 0; i < k; i++) labels[i]: i};
  final cm = List.generate(k, (_) => List.filled(k, 0));
  int correct = 0;
  for (var i = 0; i < yTrue.length; i++) {
    final t = idx[yTrue[i]];
    final p = idx[yPred[i]];
    if (t == null || p == null) {
      throw ArgumentError('Étiquette inconnue: ${yTrue[i]} / ${yPred[i]}');
    }
    cm[t][p]++;
    if (t == p) correct++;
  }

  final perClass = <String, Map<String, dynamic>>{};
  final f1Values = <double>[];
  for (var c = 0; c < k; c++) {
    final tp = cm[c][c];
    int fp = 0, fn = 0, support = 0;
    for (var r = 0; r < k; r++) {
      support += cm[c][r];
      if (r != c) {
        fp += cm[r][c];
        fn += cm[c][r];
      }
    }
    final prec = (tp + fp) > 0 ? tp / (tp + fp) : 0.0;
    final rec = (tp + fn) > 0 ? tp / (tp + fn) : 0.0;
    final f1 = (prec + rec) > 0 ? (2.0 * prec * rec) / (prec + rec) : 0.0;
    if (support > 0) f1Values.add(f1);
    perClass[labels[c]] = {
      'support': support,
      'precision': prec,
      'recall': rec,
      'f1': f1,
    };
  }
  final macroF1 = f1Values.isEmpty
      ? 0.0
      : f1Values.reduce((a, b) => a + b) / f1Values.length;

  return {
    'n_windows': yTrue.length,
    'accuracy': correct / yTrue.length,
    'macro_f1': macroF1,
    'n_classes_present': f1Values.length,
    'per_class': perClass,
    'confusion_matrix': cm,
  };
}

String sanitizeTag(String raw) =>
    raw.toLowerCase().replaceAll(RegExp(r'[^a-z0-9]+'), '_').replaceAll(RegExp(r'^_+|_+$'), '');

Future<Map<String, dynamic>> getDeviceMetadata() async {
  if (!Platform.isAndroid) return {'platform': Platform.operatingSystem};
  return Map<String, dynamic>.from(
    (await _channel.invokeMapMethod<String, dynamic>('device')) ?? {},
  );
}

Future<Map<String, dynamic>> getSensorHardware() async {
  if (!Platform.isAndroid) return {};
  return Map<String, dynamic>.from(
    (await _channel.invokeMapMethod<String, dynamic>('sensorHardware')) ?? {},
  );
}

Future<Map<String, dynamic>> getMemorySnapshot() async {
  if (!Platform.isAndroid) return {};
  return Map<String, dynamic>.from(
    (await _channel.invokeMapMethod<String, dynamic>('memory')) ?? {},
  );
}

Future<Map<String, dynamic>> getLaunchExtras() async {
  if (!Platform.isAndroid) return {};
  return Map<String, dynamic>.from(
    (await _channel.invokeMapMethod<String, dynamic>('launchExtras')) ?? {},
  );
}

Future<Map<String, String>> savePrivateAndPublicFile(String filename, String content) async {
  final dir = await getApplicationDocumentsDirectory();
  final localFile = File('${dir.path}/$filename');
  await localFile.writeAsString(content, flush: true);
  String publicPath = '';
  if (Platform.isAndroid) {
    publicPath = await _channel.invokeMethod<String>('exportFile', {
          'filename': filename,
          'content': content,
        }) ??
        '';
  }
  return {'local': localFile.path, 'public': publicPath};
}

class RealSensorWindow {
  RealSensorWindow({
    required this.activity,
    required this.window,
    required this.collectionMs,
    this.predicted = '',
    this.confidence = 0.0,
  });

  final String activity;
  final List<List<double>> window;
  final double collectionMs;
  final String predicted;
  final double confidence;

  Map<String, dynamic> toJson() => {
        'activity': activity,
        'collection_ms': collectionMs,
        'predicted': predicted,
        'confidence': confidence,
        'window': window,
      };

  factory RealSensorWindow.fromJson(Map<String, dynamic> json) {
    final rawRows = (json['window'] as List)
        .map((r) => (r as List).map((v) => (v as num).toDouble()).toList())
        .toList();
    return RealSensorWindow(
      activity: json['activity'] as String,
      window: rawRows,
      collectionMs: (json['collection_ms'] as num?)?.toDouble() ?? 1280.0,
      predicted: (json['predicted'] as String?) ?? '',
      confidence: (json['confidence'] as num?)?.toDouble() ?? 0.0,
    );
  }
}

Future<Map<String, dynamic>> runH32RealSession({
  required Interpreter interpreter,
  required List<double> means,
  required List<double> scales,
  required List<String> labels,
  required List<RealSensorWindow> realWindows,
  required int sessionNumber,
  required Map<String, dynamic>? phaseAMetadata,
  required Future<void> Function(String label, double score, double windowMs) onDisplayPrediction,
  int warmup = 50,
  int iterations = 500,
  int sampleEvery = 10,
}) async {
  if (!Platform.isAndroid) {
    throw UnsupportedError('Benchmark H3.2 disponible uniquement sur Android physique');
  }
  if (realWindows.isEmpty) {
    throw StateError('Aucune fenêtre capteur réelle capturée. Lancez d’abord la Phase A (6 activités).');
  }

  final deviceStart = await getDeviceMetadata();
  final sensors = await getSensorHardware();
  final deviceTag = sanitizeTag('${deviceStart['manufacturer']}_${deviceStart['model']}');
  final input = interpreter.getInputTensor(0);
  final output = interpreter.getOutputTensor(0);
  final inScale = input.params.scale;
  final inZero = input.params.zeroPoint;
  final outScale = output.params.scale;
  final outZero = output.params.zeroPoint;

  final memBeforeWarmup = await getMemorySnapshot();

  // 50 warm-up iterations running the full pipeline on real windows
  for (var i = 0; i < warmup; i++) {
    final item = realWindows[i % realWindows.length];
    final norm = normalizeWindow(item.window, means, scales);
    input.data = quantizeInt8(norm, inScale, inZero);
    interpreter.invoke();
    dequantizeInt8(output.data, outScale, outZero);
  }

  final memAfterWarmup = await getMemorySnapshot();

  final bufferFetchUs = <int>[];
  final preprocessingUs = <int>[];
  final quantizationUs = <int>[];
  final inferenceUs = <int>[];
  final postprocessingUs = <int>[];
  final windowProcessingUs = <int>[];
  final totalDisplayUs = <int>[];
  final memorySamples = <Map<String, dynamic>>[];

  final yTrueEval = <String>[];
  final yPredEval = <String>[];

  final csvRows = StringBuffer()
    ..writeln(
      'session,iteration,activity_true,activity_pred,confidence,'
      'buffer_fetch_us,preprocessing_us,quantization_us,inference_us,'
      'postprocessing_us,window_processing_us,total_display_us,pss_kb,rss_kb,vm_hwm_kb',
    );

  for (var i = 0; i < iterations; i++) {
    final totalWatch = Stopwatch()..start();

    final fetchWatch = Stopwatch()..start();
    final item = realWindows[i % realWindows.length];
    final rawWin = item.window.map((r) => List<double>.of(r)).toList(growable: false);
    fetchWatch.stop();

    final procWatch = Stopwatch()..start();

    final prepWatch = Stopwatch()..start();
    final normalized = normalizeWindow(rawWin, means, scales);
    prepWatch.stop();

    final quantWatch = Stopwatch()..start();
    final quantized = quantizeInt8(normalized, inScale, inZero);
    input.data = quantized;
    quantWatch.stop();

    final infWatch = Stopwatch()..start();
    interpreter.invoke();
    infWatch.stop();

    final postWatch = Stopwatch()..start();
    final scores = dequantizeInt8(output.data, outScale, outZero);
    int best = 0;
    for (var c = 1; c < scores.length; c++) {
      if (scores[c] > scores[best]) best = c;
    }
    postWatch.stop();

    procWatch.stop();

    final predLabel = labels[best];
    final conf = scores[best];
    await onDisplayPrediction(predLabel, conf, procWatch.elapsedMicroseconds / 1000.0);
    totalWatch.stop();

    final fetchU = fetchWatch.elapsedMicroseconds;
    final prepU = prepWatch.elapsedMicroseconds;
    final quantU = quantWatch.elapsedMicroseconds;
    final infU = infWatch.elapsedMicroseconds;
    final postU = postWatch.elapsedMicroseconds;
    final procU = procWatch.elapsedMicroseconds;
    final dispU = totalWatch.elapsedMicroseconds;

    bufferFetchUs.add(fetchU);
    preprocessingUs.add(prepU);
    quantizationUs.add(quantU);
    inferenceUs.add(infU);
    postprocessingUs.add(postU);
    windowProcessingUs.add(procU);
    totalDisplayUs.add(dispU);

    yTrueEval.add(item.activity);
    yPredEval.add(predLabel);

    int? pssKb;
    int? rssKb;
    int? hwmKb;
    if ((i + 1) % sampleEvery == 0) {
      final snap = await getMemorySnapshot();
      snap['iteration'] = i + 1;
      memorySamples.add(snap);
      pssKb = snap['pss_kb'] as int?;
      rssKb = snap['rss_kb'] as int?;
      hwmKb = snap['process_rss_high_water_kb'] as int?;
    }

    csvRows.writeln(
      '$sessionNumber,${i + 1},${item.activity},$predLabel,${conf.toStringAsFixed(6)},'
      '$fetchU,$prepU,$quantU,$infU,$postU,$procU,$dispU,'
      '${pssKb ?? ""},${rssKb ?? ""},${hwmKb ?? ""}',
    );
  }

  final memEnd = await getMemorySnapshot();
  final deviceEnd = await getDeviceMetadata();

  final allPssMib = memorySamples
      .map((m) => m['pss_kb'])
      .whereType<int>()
      .map((kb) => kb / 1024.0)
      .toList();
  final allRssMib = memorySamples
      .map((m) => m['rss_kb'])
      .whereType<int>()
      .map((kb) => kb / 1024.0)
      .toList();

  final infStats = microsecondStatsMs(inferenceUs);
  final procStats = microsecondStatsMs(windowProcessingUs);
  final dispStats = microsecondStatsMs(totalDisplayUs);
  final pssStats = distributionStats(allPssMib);
  final rssStats = distributionStats(allRssMib);

  // Evaluate Macro F1 across unique real windows too (avoiding duplicate-count bias in replay)
  final uniqueTrue = <String>[];
  final uniquePred = <String>[];
  for (var idx = 0; idx < realWindows.length; idx++) {
    uniqueTrue.add(yTrueEval[idx]);
    uniquePred.add(yPredEval[idx]);
  }
  final uniqueCls = evaluateClassification(uniqueTrue, uniquePred, labels);
  final replayCls = evaluateClassification(yTrueEval, yPredEval, labels);

  final thresholds = {
    'inference_p95_le_128_ms': (infStats['p95'] as double) <= 128.0,
    'window_processing_p95_le_1280_ms': (procStats['p95'] as double) <= 1280.0,
    'total_display_p95_le_1280_ms': (dispStats['p95'] as double) <= 1280.0,
    'max_sampled_pss_le_512_mib': (pssStats['max'] as double) <= 512.0,
  };

  final report = {
    'protocol': 'reports/protocole_h32_deployment.md',
    'created_utc': DateTime.now().toUtc().toIso8601String(),
    'device_tag': deviceTag,
    'session_number': sessionNumber,
    'device_start': deviceStart,
    'device_end': deviceEnd,
    'sensor_hardware': sensors,
    'phase_a_capture_summary': phaseAMetadata,
    'model': 'assets/har_model_int8.tflite',
    'model_format': 'int8',
    'tflite_runtime_version': version,
    'input_shape': input.shape,
    'output_shape': output.shape,
    'input_source': 'real_physical_sensors_6_activities',
    'n_unique_real_windows': realWindows.length,
    'warmup_iterations': warmup,
    'measured_iterations': iterations,
    'timings_ms': {
      'buffer_fetch_ms': microsecondStatsMs(bufferFetchUs),
      'preprocessing_ms': microsecondStatsMs(preprocessingUs),
      'quantization_ms': microsecondStatsMs(quantizationUs),
      'inference_ms': infStats,
      'postprocessing_ms': microsecondStatsMs(postprocessingUs),
      'window_processing_ms': procStats,
      'total_display_latency_ms': dispStats,
      'live_signal_collection_ms': phaseAMetadata?['signal_collection_ms'],
    },
    'memory_mib': {
      'sampling_every_iterations': sampleEvery,
      'before_warmup': memBeforeWarmup,
      'after_warmup': memAfterWarmup,
      'end': memEnd,
      'pss_mib': pssStats,
      'rss_mib': rssStats,
      'max_sampled_pss_mib': pssStats['max'],
      'max_sampled_rss_mib': rssStats['max'],
      'samples': memorySamples,
    },
    'classification_unique_real_windows': uniqueCls,
    'classification_replay_500': replayCls,
    'thresholds_pass': thresholds,
    'session_passed': thresholds.values.every((ok) => ok),
  };

  final jsonFilename = 'h32_${deviceTag}_session_$sessionNumber.json';
  final csvFilename = 'h32_${deviceTag}_session_${sessionNumber}_raw.csv';
  final jsonPaths = await savePrivateAndPublicFile(
    jsonFilename,
    const JsonEncoder.withIndent('  ').convert(report),
  );
  final csvPaths = await savePrivateAndPublicFile(csvFilename, csvRows.toString());

  return {
    'report': report,
    'json_paths': jsonPaths,
    'csv_paths': csvPaths,
  };
}
