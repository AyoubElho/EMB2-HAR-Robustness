import "dart:async";
import "dart:convert";
import "dart:io";
// ignore: deprecated_member_use
import "package:flutter/material.dart";
import "package:flutter/services.dart";
import "package:path_provider/path_provider.dart";
import "package:sensors_plus/sensors_plus.dart";
import "package:tflite_flutter/tflite_flutter.dart";
import "benchmark.dart";
import "pipeline.dart";

const _expectedInt8Sha256 = "280b1fe53c6e4af58889b2d8b996b960058960e93d496cc4dd1e3626ceb987f6";

void main() => runApp(const HarApp());

class HarApp extends StatelessWidget {
  const HarApp({super.key});
  @override
  Widget build(BuildContext context) => MaterialApp(
        title: "EMB-2 HAR H3.2",
        theme: ThemeData(
          colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xff176b87)),
          useMaterial3: true,
        ),
        home: const HarScreen(),
      );
}

class HarScreen extends StatefulWidget {
  const HarScreen({super.key});
  @override
  State<HarScreen> createState() => _HarScreenState();
}

class _HarScreenState extends State<HarScreen> with WidgetsBindingObserver {
  Interpreter? interpreter;
  List<double> means = [], scales = [], acc = [], gyro = [];
  List<String> labels = [];
  Map<String, dynamic> deviceInfo = {};
  Map<String, dynamic>? phaseAMeta;
  List<RealSensorWindow> capturedWindows = [];

  StreamSubscription<AccelerometerEvent>? accSub;
  StreamSubscription<GyroscopeEvent>? gyroSub;
  Timer? timer;
  final watch = Stopwatch()..start();
  final window = WindowBuffer(size: 128, stride: 64);
  final syncTracker = SensorSyncTracker(maxSkewMs: 40.0);

  int accArrivalUs = 0, gyroArrivalUs = 0, lastSampleUs = 0;
  int? accHardwareUs, gyroHardwareUs;
  int strideStartUs = 0;
  int predictions = 0;
  double latency = 0, confidence = 0;

  String status = "Chargement du modèle…";
  String prediction = "—";
  String guideCue = "";
  String currentExportPath = "";
  int selectedSession = 1;
  int activitySeconds = 16;

  bool running = false;
  bool capturingPhaseA = false;
  bool benchmarking = false;

  // Phase A live capture buffers
  String? activeTruthLabel;
  bool recordingActive = false;
  final List<RealSensorWindow> _liveWinBuf = [];
  final List<int> _liveCollectUs = [];
  final List<int> _livePrepUs = [];
  final List<int> _liveQuantUs = [];
  final List<int> _liveInfUs = [];
  final List<int> _livePostUs = [];
  final List<int> _liveProcUs = [];
  final List<int> _liveDispUs = [];
  final List<Map<String, dynamic>> _liveMemSamples = [];

  final names = const {
    "LAYING": "1. Allongé (à plat)",
    "SITTING": "2. Assis",
    "STANDING": "3. Debout",
    "WALKING": "4. Marche",
    "WALKING_UPSTAIRS": "5. Montée d'escaliers",
    "WALKING_DOWNSTAIRS": "6. Descente d'escaliers",
  };

  final guidedOrder = const [
    "LAYING",
    "SITTING",
    "STANDING",
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
  ];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    load();
  }

  Future<void> load() async {
    try {
      final config = jsonDecode(await rootBundle.loadString("assets/preprocessing_config.json")) as Map<String, dynamic>;
      means = (config["mean"] as List).map((v) => (v as num).toDouble()).toList();
      scales = (config["scale"] as List).map((v) => (v as num).toDouble()).toList();
      labels = (jsonDecode(await rootBundle.loadString("assets/labels.json")) as List).cast<String>();
      if (config["window_size"] != 128 || config["sampling_hz"] != 50 || labels.length != 6) {
        throw StateError("Configuration incompatible");
      }
      normalizeWindow([List.filled(6, 0.0)], means, scales);
      interpreter = await Interpreter.fromAsset("assets/har_model_int8.tflite");
      final input = interpreter!.getInputTensor(0);
      final output = interpreter!.getOutputTensor(0);
      if (input.type != TensorType.int8 ||
          output.type != TensorType.int8 ||
          input.numElements() != 128 * 6 ||
          output.numElements() != 6 ||
          input.params.scale <= 0 ||
          output.params.scale <= 0) {
        throw StateError("Modèle INT8 incompatible");
      }
      deviceInfo = await getDeviceMetadata();
      await _loadSavedRealWindows();

      if (!mounted) {
        interpreter?.close();
        return;
      }
      setState(() {
        status = capturedWindows.isEmpty
            ? "Prêt · Lancez Phase A (6 activités réelles)"
            : "Prêt · ${capturedWindows.length} fenêtres réelles chargées";
      });

      final extras = await getLaunchExtras();
      if (extras["auto_mode"] == "session" && capturedWindows.isNotEmpty) {
        final sid = (extras["session_id"] as int?) ?? 1;
        final warmup = (extras["warmup"] as int?) ?? 50;
        final iters = (extras["iterations"] as int?) ?? 500;
        setState(() => selectedSession = sid);
        await Future<void>.delayed(const Duration(milliseconds: 500));
        await runPhaseBSession(sid, warmup: warmup, iterations: iters);
      }
    } catch (e) {
      interpreter?.close();
      interpreter = null;
      if (mounted) setState(() => status = "Erreur de chargement : $e");
    }
  }

  Future<void> _loadSavedRealWindows() async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final f = File("${dir.path}/real_windows_h32.json");
      if (!await f.exists()) return;
      final data = jsonDecode(await f.readAsString()) as Map<String, dynamic>;
      final list = (data["windows"] as List)
          .map((e) => RealSensorWindow.fromJson(Map<String, dynamic>.from(e as Map)))
          .toList();
      capturedWindows = list;
      phaseAMeta = data["phase_a_metadata"] as Map<String, dynamic>?;
    } catch (_) {}
  }

  void _startSensorStreams() {
    window.clear();
    syncTracker.reset();
    acc = [];
    gyro = [];
    accArrivalUs = 0;
    gyroArrivalUs = 0;
    accHardwareUs = null;
    gyroHardwareUs = null;
    lastSampleUs = 0;
    strideStartUs = watch.elapsedMicroseconds;

    accSub = accelerometerEventStream(samplingPeriod: const Duration(milliseconds: 20)).listen(
      (event) {
        acc = [event.x / 9.80665, event.y / 9.80665, event.z / 9.80665];
        accArrivalUs = watch.elapsedMicroseconds;
        final hwUs = event.timestamp.microsecondsSinceEpoch;
        accHardwareUs = hwUs;
        syncTracker.recordAccTimestamp(hwUs);
      },
      onError: (Object e) => _sensorError(e),
      cancelOnError: true,
    );

    gyroSub = gyroscopeEventStream(samplingPeriod: const Duration(milliseconds: 20)).listen(
      (event) {
        gyro = [event.x, event.y, event.z];
        gyroArrivalUs = watch.elapsedMicroseconds;
        final hwUs = event.timestamp.microsecondsSinceEpoch;
        gyroHardwareUs = hwUs;
        syncTracker.recordGyroTimestamp(hwUs);
      },
      onError: (Object e) => _sensorError(e),
      cancelOnError: true,
    );

    timer = Timer.periodic(const Duration(milliseconds: 20), (_) => _onSampleTick());
  }

  void _stopSensorStreams() {
    timer?.cancel();
    timer = null;
    accSub?.cancel();
    gyroSub?.cancel();
    accSub = null;
    gyroSub = null;
    window.clear();
  }

  void _sensorError(Object e) {
    _stopSensorStreams();
    if (mounted) {
      setState(() {
        running = false;
        capturingPhaseA = false;
        status = "Erreur capteur : $e";
      });
    }
  }

  Future<void> _commitPredictionUi(String label, double score, double procMs) async {
    if (!mounted) return;
    setState(() {
      prediction = names[label] ?? label;
      confidence = score;
      latency = procMs;
      predictions++;
    });
    await WidgetsBinding.instance.endOfFrame.timeout(
      const Duration(milliseconds: 250),
      onTimeout: () {},
    );
  }

  Future<void> _onSampleTick() async {
    final nowUs = watch.elapsedMicroseconds;
    final fresh = acc.isNotEmpty &&
        gyro.isNotEmpty &&
        (nowUs - accArrivalUs) <= 100000 &&
        (nowUs - gyroArrivalUs) <= 100000 &&
        (lastSampleUs == 0 || (nowUs - lastSampleUs) <= 60000);

    final pairedOk = syncTracker.recordPairedTick(
      accHardwareUs: accHardwareUs,
      gyroHardwareUs: gyroHardwareUs,
      isFresh: fresh,
    );

    if (!pairedOk) {
      window.clear();
      lastSampleUs = nowUs;
      strideStartUs = nowUs;
      return;
    }
    lastSampleUs = nowUs;

    if (capturingPhaseA && !recordingActive) {
      window.clear();
      strideStartUs = nowUs;
      return;
    }

    final framed = window.add([...acc, ...gyro]);
    if (framed == null) return;

    final collectUs = nowUs - strideStartUs;
    strideStartUs = nowUs;

    try {
      final dispWatch = Stopwatch()..start();
      final procWatch = Stopwatch()..start();

      final input = interpreter!.getInputTensor(0);
      final output = interpreter!.getOutputTensor(0);

      final prepWatch = Stopwatch()..start();
      final normalized = normalizeWindow(framed, means, scales);
      prepWatch.stop();

      final quantWatch = Stopwatch()..start();
      input.data = quantizeInt8(normalized, input.params.scale, input.params.zeroPoint);
      quantWatch.stop();

      final infWatch = Stopwatch()..start();
      interpreter!.invoke();
      infWatch.stop();

      final postWatch = Stopwatch()..start();
      final scores = dequantizeInt8(output.data, output.params.scale, output.params.zeroPoint);
      int best = 0;
      for (var c = 1; c < scores.length; c++) {
        if (scores[c] > scores[best]) best = c;
      }
      postWatch.stop();
      procWatch.stop();

      final label = labels[best];
      await _commitPredictionUi(label, scores[best], procWatch.elapsedMicroseconds / 1000.0);
      dispWatch.stop();

      if (capturingPhaseA && recordingActive && activeTruthLabel != null) {
        _liveWinBuf.add(RealSensorWindow(
          activity: activeTruthLabel!,
          window: framed,
          collectionMs: collectUs / 1000.0,
          predicted: label,
          confidence: scores[best],
        ));
        _liveCollectUs.add(collectUs);
        _livePrepUs.add(prepWatch.elapsedMicroseconds);
        _liveQuantUs.add(quantWatch.elapsedMicroseconds);
        _liveInfUs.add(infWatch.elapsedMicroseconds);
        _livePostUs.add(postWatch.elapsedMicroseconds);
        _liveProcUs.add(procWatch.elapsedMicroseconds);
        _liveDispUs.add(dispWatch.elapsedMicroseconds);
        if (_liveWinBuf.length % 5 == 0) {
          final snap = await getMemorySnapshot();
          snap["window_index"] = _liveWinBuf.length;
          _liveMemSamples.add(snap);
        }
      }
    } catch (e) {
      _sensorError(e);
    }
  }

  Future<void> runGuidedPhaseACapture() async {
    if (interpreter == null || running || capturingPhaseA || benchmarking) return;

    _liveWinBuf.clear();
    _liveCollectUs.clear();
    _livePrepUs.clear();
    _liveQuantUs.clear();
    _liveInfUs.clear();
    _livePostUs.clear();
    _liveProcUs.clear();
    _liveDispUs.clear();
    _liveMemSamples.clear();
    predictions = 0;

    setState(() {
      capturingPhaseA = true;
      recordingActive = false;
      status = "Phase A démarrée (6 activités réelles)";
    });
    _startSensorStreams();

    try {
      for (var i = 0; i < guidedOrder.length; i++) {
        if (!mounted || !capturingPhaseA) break;
        final act = guidedOrder[i];
        final labelFr = names[act] ?? act;

        // 4s transition countdown (never recorded)
        recordingActive = false;
        activeTruthLabel = null;
        window.clear();
        for (var t = 4; t >= 1; t--) {
          if (!mounted || !capturingPhaseA) break;
          setState(() => guideCue = "PRÉPAREZ : $labelFr (${t}s)\n(Transition non enregistrée)");
          await Future<void>.delayed(const Duration(seconds: 1));
        }
        if (!mounted || !capturingPhaseA) break;

        // Active capture for activitySeconds
        window.clear();
        strideStartUs = watch.elapsedMicroseconds;
        activeTruthLabel = act;
        recordingActive = true;
        HapticFeedback.mediumImpact();

        for (var s = activitySeconds; s >= 1; s--) {
          if (!mounted || !capturingPhaseA) break;
          final count = _liveWinBuf.where((w) => w.activity == act).length;
          setState(() => guideCue = "ENREGISTREMENT : $labelFr\nReste ${s}s · Fenêtres : $count");
          await Future<void>.delayed(const Duration(seconds: 1));
        }
        recordingActive = false;
        activeTruthLabel = null;
      }

      _stopSensorStreams();
      if (!capturingPhaseA) return;

      final sync = syncTracker.summary();
      final yTrue = _liveWinBuf.map((w) => w.activity).toList();
      final yPred = _liveWinBuf.map((w) => w.predicted).toList();
      final cls = _liveWinBuf.isNotEmpty
          ? evaluateClassification(yTrue, yPred, labels)
          : <String, dynamic>{};

      final meta = {
        "created_utc": DateTime.now().toUtc().toIso8601String(),
        "device": await getDeviceMetadata(),
        "sensor_hardware": await getSensorHardware(),
        "activity_seconds_each": activitySeconds,
        "n_windows": _liveWinBuf.length,
        "sensor_sync": sync,
        "signal_collection_ms": _liveCollectUs.isNotEmpty ? microsecondStatsMs(_liveCollectUs) : null,
        "preprocessing_ms": _livePrepUs.isNotEmpty ? microsecondStatsMs(_livePrepUs) : null,
        "quantization_ms": _liveQuantUs.isNotEmpty ? microsecondStatsMs(_liveQuantUs) : null,
        "inference_ms": _liveInfUs.isNotEmpty ? microsecondStatsMs(_liveInfUs) : null,
        "postprocessing_ms": _livePostUs.isNotEmpty ? microsecondStatsMs(_livePostUs) : null,
        "window_processing_ms": _liveProcUs.isNotEmpty ? microsecondStatsMs(_liveProcUs) : null,
        "total_display_latency_ms": _liveDispUs.isNotEmpty ? microsecondStatsMs(_liveDispUs) : null,
        "memory_samples": _liveMemSamples,
        "live_classification": cls,
      };

      final bundle = {
        "phase_a_metadata": meta,
        "windows": _liveWinBuf.map((w) => w.toJson()).toList(),
      };

      final dir = await getApplicationDocumentsDirectory();
      final localWin = File("${dir.path}/real_windows_h32.json");
      final jsonStr = jsonEncode(bundle);
      await localWin.writeAsString(jsonStr, flush: true);

      final tag = sanitizeTag("${deviceInfo['manufacturer']}_${deviceInfo['model']}");
      final paths = await savePrivateAndPublicFile(
        "h32_${tag}_phase_a.json",
        const JsonEncoder.withIndent("  ").convert(bundle),
      );

      capturedWindows = List.of(_liveWinBuf);
      phaseAMeta = meta;

      if (mounted) {
        setState(() {
          capturingPhaseA = false;
          guideCue = "Phase A terminée : ${capturedWindows.length} fenêtres réelles (Macro F1 = ${((cls['macro_f1'] as num?)?.toDouble() ?? 0).toStringAsFixed(3)})";
          currentExportPath = paths["public"] ?? "";
          status = "Phase A sauvegardée · Prêt pour Phase B (5 sessions)";
        });
      }
    } catch (e) {
      _stopSensorStreams();
      if (mounted) {
        setState(() {
          capturingPhaseA = false;
          status = "Erreur Phase A : $e";
        });
      }
    }
  }

  Future<void> runPhaseBSession(int sessionNumber, {int warmup = 50, int iterations = 500}) async {
    if (interpreter == null || running || capturingPhaseA || benchmarking) return;
    setState(() {
      benchmarking = true;
      status = "Session $sessionNumber en cours (50 warm-up + $iterations inférences réelles)…";
    });
    try {
      final res = await runH32RealSession(
        interpreter: interpreter!,
        means: means,
        scales: scales,
        labels: labels,
        realWindows: capturedWindows,
        sessionNumber: sessionNumber,
        phaseAMetadata: phaseAMeta,
        warmup: warmup,
        iterations: iterations,
        onDisplayPrediction: _commitPredictionUi,
      );
      final report = res["report"] as Map<String, dynamic>;
      final jsonPaths = res["json_paths"] as Map<String, String>;
      final infP95 = ((report["timings_ms"] as Map)["inference_ms"] as Map)["p95"] as double;
      final procP95 = ((report["timings_ms"] as Map)["window_processing_ms"] as Map)["p95"] as double;
      final pssMax = (report["memory_mib"] as Map)["max_sampled_pss_mib"] as double;
      final passed = report["session_passed"] as bool;

      if (mounted) {
        setState(() {
          currentExportPath = jsonPaths["public"] ?? "";
          status =
              "Session $sessionNumber ${passed ? 'PASS' : 'FAIL'} · inf p95=${infP95.toStringAsFixed(2)} ms · proc p95=${procP95.toStringAsFixed(2)} ms · PSS max=${pssMax.toStringAsFixed(1)} MiB";
          if (selectedSession < 5) selectedSession++;
        });
      }
    } catch (e) {
      if (mounted) setState(() => status = "Erreur Session $sessionNumber : $e");
    } finally {
      if (mounted) {
        setState(() => benchmarking = false);
      } else {
        interpreter?.close();
      }
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state != AppLifecycleState.resumed && (running || capturingPhaseA)) {
      _stopSensorStreams();
      setState(() {
        running = false;
        capturingPhaseA = false;
      });
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _stopSensorStreams();
    if (!benchmarking) interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final buildMode = (deviceInfo["build_mode"] ?? "?").toString().toUpperCase();
    final modelHash = (deviceInfo["model_sha256"] ?? "").toString();
    final hashOk = modelHash == _expectedInt8Sha256;
    final sync = syncTracker.summary();
    final byClassCounts = <String, int>{};
    for (final w in capturedWindows) {
      byClassCounts[w.activity] = (byClassCounts[w.activity] ?? 0) + 1;
    }

    return Scaffold(
      appBar: AppBar(title: const Text("EMB-2 · Campagne H3.2 Release")),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: [
            Card(
              color: buildMode == "RELEASE" ? const Color(0xffe6f4ea) : const Color(0xfffce8e6),
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      "${deviceInfo['manufacturer'] ?? ''} ${deviceInfo['model'] ?? ''} · Android ${deviceInfo['android_version'] ?? ''} · Build: $buildMode",
                      style: const TextStyle(fontWeight: FontWeight.bold),
                    ),
                    const SizedBox(height: 4),
                    Text("SoC: ${deviceInfo['soc'] ?? '?'} · SHA-256 INT8: ${hashOk ? 'VALIDE (27 264 o)' : 'NON VÉRIFIÉ'} · Bat: ${(deviceInfo['battery_pct'] as num?)?.toStringAsFixed(0) ?? '?'}%"),
                    if (syncTracker.accIntervalsMs.isNotEmpty)
                      Text(
                        "Capteurs: Acc ${(sync['acc_hz_mean'] as double).toStringAsFixed(1)} Hz · Gyro ${(sync['gyro_hz_mean'] as double).toStringAsFixed(1)} Hz · Skew p95 ${(sync['sync_skew_p95_ms'] as double).toStringAsFixed(1)} ms",
                      ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 12),
            if (guideCue.isNotEmpty)
              Card(
                color: const Color(0xffe8f0fe),
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Text(
                    guideCue,
                    textAlign: TextAlign.center,
                    style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
                  ),
                ),
              ),
            const SizedBox(height: 8),
            Text("Prédiction en cours : $prediction", style: Theme.of(context).textTheme.titleLarge),
            Text("Confiance : ${(confidence * 100).toStringAsFixed(1)} % · Traitement fenêtre : ${latency.toStringAsFixed(2)} ms"),
            const SizedBox(height: 14),
            FilledButton.icon(
              onPressed: interpreter == null || benchmarking
                  ? null
                  : (capturingPhaseA
                      ? () {
                          _stopSensorStreams();
                          setState(() {
                            capturingPhaseA = false;
                            guideCue = "Capture interrompue";
                          });
                        }
                      : runGuidedPhaseACapture),
              icon: Icon(capturingPhaseA ? Icons.stop : Icons.directions_run),
              label: Text(capturingPhaseA
                  ? "Arrêter Phase A"
                  : "Phase A : Capture guidée 6 activités ($activitySeconds s/classe)"),
            ),
            const SizedBox(height: 10),
            Row(
              children: [
                Expanded(
                  child: DropdownButtonFormField<int>(
                    initialValue: selectedSession,
                    decoration: const InputDecoration(labelText: "Session Phase B (1–5)", border: OutlineInputBorder()),
                    items: [1, 2, 3, 4, 5].map((s) => DropdownMenuItem(value: s, child: Text("Session $s"))).toList(),
                    onChanged: benchmarking ? null : (v) => setState(() => selectedSession = v ?? 1),
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  flex: 2,
                  child: FilledButton.tonalIcon(
                    onPressed: interpreter == null || capturingPhaseA || benchmarking || capturedWindows.isEmpty
                        ? null
                        : () => runPhaseBSession(selectedSession),
                    icon: const Icon(Icons.speed),
                    label: const Text("Lancer 50+500 (Réel)"),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            Text(status, style: const TextStyle(fontWeight: FontWeight.w600)),
            Text("Fenêtres réelles capturées (${capturedWindows.length}) : ${guidedOrder.map((a) => '${a.substring(0, 3)}=${byClassCounts[a] ?? 0}').join(' · ')}"),
            if (currentExportPath.isNotEmpty) ...[
              const SizedBox(height: 6),
              SelectableText("Export : $currentExportPath", style: const TextStyle(fontSize: 12)),
            ],
          ],
        ),
      ),
    );
  }
}
