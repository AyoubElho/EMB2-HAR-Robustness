import "dart:async";
import "dart:convert";
import "dart:io";
// Kept for compatibility with Flutter versions predating the material_ui split.
// ignore: deprecated_member_use
import "package:flutter/material.dart";
import "package:flutter/services.dart";
import "package:path_provider/path_provider.dart";
import "package:sensors_plus/sensors_plus.dart";
import "package:tflite_flutter/tflite_flutter.dart";
import "pipeline.dart";
import "benchmark.dart";

void main() => runApp(const HarApp());

class HarApp extends StatelessWidget {
  const HarApp({super.key});
  @override
  Widget build(BuildContext context) => MaterialApp(
    title: "EMB-2 HAR", theme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xff176b87)), useMaterial3: true), home: const HarScreen());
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
  StreamSubscription<AccelerometerEvent>? accSub;
  StreamSubscription<GyroscopeEvent>? gyroSub;
  Timer? timer;
  Future<void> pendingLog = Future.value();
  final watch = Stopwatch()..start();
  final window = WindowBuffer();
  int accAt = 0, gyroAt = 0, lastSample = 0, predictions = 0;
  double latency = 0, confidence = 0;
  String status = "Chargement du modèle…", prediction = "—", placement = "Taille", truth = "Non renseignée", logPath = "", benchmarkPath = "";
  bool running = false, benchmarking = false;
  final names = {"WALKING":"Marche", "WALKING_UPSTAIRS":"Montée d’escaliers", "WALKING_DOWNSTAIRS":"Descente d’escaliers", "SITTING":"Assis", "STANDING":"Debout", "LAYING":"Allongé"};

  @override
  void initState() { super.initState(); WidgetsBinding.instance.addObserver(this); load(); }
  Future<void> load() async {
    try {
      final config = jsonDecode(await rootBundle.loadString("assets/preprocessing_config.json")) as Map<String, dynamic>;
      means = (config["mean"] as List).map((v) => (v as num).toDouble()).toList();
      scales = (config["scale"] as List).map((v) => (v as num).toDouble()).toList();
      labels = (jsonDecode(await rootBundle.loadString("assets/labels.json")) as List).cast<String>();
      if (config["window_size"] != 128 || config["sampling_hz"] != 50 || labels.length != 6) throw StateError("Configuration incompatible");
      normalizeWindow([List.filled(6, 0.0)], means, scales);
      interpreter = await Interpreter.fromAsset("assets/har_model_int8.tflite");
      final input = interpreter!.getInputTensor(0), output = interpreter!.getOutputTensor(0);
      if (input.type != TensorType.int8 || output.type != TensorType.int8 ||
          input.numElements() != 128 * 6 || output.numElements() != 6 ||
          input.params.scale <= 0 || output.params.scale <= 0) {
        throw StateError("Modèle INT8 ou paramètres de quantification incompatibles");
      }
      if (!mounted) { interpreter?.close(); return; }
      setState(() => status = "Prêt pour un essai exploratoire");
    } catch (e) {
      interpreter?.close(); interpreter = null;
      if (mounted) setState(() => status = "Erreur de chargement : $e");
    }
  }
  void start() {
    if (interpreter == null || running || benchmarking) return;
    window.clear(); acc = []; gyro = []; lastSample = 0;
    setState(() { running = true; status = "Attente des capteurs…"; });
    accSub = accelerometerEventStream(samplingPeriod: const Duration(milliseconds: 20)).listen((event) {
      acc = [event.x / 9.80665, event.y / 9.80665, event.z / 9.80665]; accAt = watch.elapsedMilliseconds;
    }, onError: (Object e) => sensorError(e), cancelOnError: true);
    gyroSub = gyroscopeEventStream(samplingPeriod: const Duration(milliseconds: 20)).listen((event) {
      gyro = [event.x, event.y, event.z]; gyroAt = watch.elapsedMilliseconds;
    }, onError: (Object e) => sensorError(e), cancelOnError: true);
    timer = Timer.periodic(const Duration(milliseconds: 20), (_) => sample());
  }
  void sensorError(Object e) { stop(); if (mounted) setState(() => status = "Capteur indisponible : $e"); }
  void sample() {
    final now = watch.elapsedMilliseconds;
    // Reject missing/stale samples and long timer gaps rather than silently filling a window.
    if (acc.isEmpty || gyro.isEmpty || now - accAt > 100 || now - gyroAt > 100 || (lastSample != 0 && now - lastSample > 60)) {
      window.clear(); lastSample = now;
      if (mounted) setState(() => status = "Signal irrégulier : nouvelle fenêtre en cours…");
      return;
    }
    lastSample = now;
    final framed = window.add([...acc, ...gyro]);
    if (framed == null) return;
    try {
      final input = interpreter!.getInputTensor(0), output = interpreter!.getOutputTensor(0);
      final normalized = normalizeWindow(framed, means, scales);
      final clock = Stopwatch()..start();
      input.data = quantizeInt8(normalized, input.params.scale, input.params.zeroPoint);
      interpreter!.invoke();
      final scores = dequantizeInt8(output.data, output.params.scale, output.params.zeroPoint);
      clock.stop();
      int best = 0;
      for (var i = 1; i < scores.length; i++) { if (scores[i] > scores[best]) best = i; }
      final ms = clock.elapsedMicroseconds / 1000;
      final label = labels[best];
      setState(() { prediction = names[label] ?? label; confidence = scores[best]; latency = ms; predictions++; status = "Mesure en cours"; });
      final selectedPlacement = placement, selectedTruth = truth, timestamp = DateTime.now().toUtc();
      pendingLog = pendingLog.then((_) => writeLog(timestamp, selectedPlacement, selectedTruth, label, scores[best], ms));
    } catch (e) { stop(); if (mounted) setState(() => status = "Erreur d’inférence : $e"); }
  }
  Future<void> writeLog(DateTime timestamp, String selectedPlacement, String selectedTruth, String label, double score, double ms) async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final file = File("${dir.path}/essais_har.csv");
      if (!await file.exists()) await file.writeAsString("utc,placement,activite_reference,prediction,score,latence_ms\n");
      await file.writeAsString("${timestamp.toIso8601String()},$selectedPlacement,$selectedTruth,$label,${score.toStringAsFixed(6)},${ms.toStringAsFixed(3)}\n", mode: FileMode.append, flush: true);
      if (mounted && logPath != file.path) setState(() => logPath = file.path);
    } catch (e) { if (mounted) setState(() => status = "Journal indisponible : $e"); }
  }
  Future<void> benchmark() async {
    if (interpreter == null || running || benchmarking) return;
    setState(() { benchmarking = true; status = "Benchmark Android en cours…"; });
    try {
      final path = await runAndroidBenchmark(interpreter!);
      if (mounted) setState(() { benchmarkPath = path; status = "Benchmark enregistré"; });
    } catch (e) {
      if (mounted) setState(() => status = "Erreur de benchmark : $e");
    } finally {
      if (mounted) { setState(() => benchmarking = false); } else { interpreter?.close(); }
    }
  }
  void stop() { timer?.cancel(); timer = null; accSub?.cancel(); gyroSub?.cancel(); accSub = null; gyroSub = null; window.clear(); if (mounted) setState(() { running = false; status = "Mesure arrêtée"; }); }
  @override
  void didChangeAppLifecycleState(AppLifecycleState state) { if (state != AppLifecycleState.resumed && running) stop(); }
  @override
  void dispose() { WidgetsBinding.instance.removeObserver(this); timer?.cancel(); accSub?.cancel(); gyroSub?.cancel(); if (!benchmarking) interpreter?.close(); super.dispose(); }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text("EMB-2 · Activité")),
    body: SafeArea(child: ListView(padding: const EdgeInsets.all(20), children: [
      const Card(child: Padding(padding: EdgeInsets.all(16), child: Text("Prototype de recherche : modèle pilote non validé. Le prétraitement Android ne reproduit pas entièrement les filtres UCI. Ne pas interpréter la prédiction comme une mesure fiable."))),
      const SizedBox(height: 18),
      Text("Activité estimée", style: Theme.of(context).textTheme.titleMedium),
      Text(prediction, style: Theme.of(context).textTheme.headlineMedium),
      Text("Score : ${(confidence * 100).toStringAsFixed(1)} % · Inférence : ${latency.toStringAsFixed(1)} ms"),
      const SizedBox(height: 16),
      DropdownButtonFormField<String>(initialValue: placement, decoration: const InputDecoration(labelText: "Position du téléphone"), items: ["Taille", "Poche", "Main", "Sac"].map((s) => DropdownMenuItem(value: s, child: Text(s))).toList(), onChanged: running ? null : (s) => setState(() => placement = s!)),
      const SizedBox(height: 12),
      DropdownButtonFormField<String>(initialValue: truth, decoration: const InputDecoration(labelText: "Activité de référence"), items: ["Non renseignée", ...labels].map((s) => DropdownMenuItem(value: s, child: Text(names[s] ?? s))).toList(), onChanged: running ? null : (s) => setState(() => truth = s!)),
      const SizedBox(height: 20),
      FilledButton.icon(onPressed: interpreter == null || benchmarking ? null : (running ? stop : start), icon: Icon(running ? Icons.stop : Icons.play_arrow), label: Text(running ? "Arrêter" : "Commencer")),
      const SizedBox(height: 12),
      OutlinedButton(onPressed: interpreter == null || running || benchmarking ? null : benchmark,
        child: const Text("Benchmark Android : latence et mémoire")),
      const SizedBox(height: 12), Text(status), Text("Fenêtres analysées : $predictions"),
      if (logPath.isNotEmpty) SelectableText("Journal local : $logPath"),
      if (benchmarkPath.isNotEmpty) SelectableText("Benchmark local : $benchmarkPath"),
      const SizedBox(height: 18), const Text("Le journal contient la position, l’activité choisie, la prédiction et la latence. Il reste dans le stockage privé de l’application."),
    ])),
  );
}
