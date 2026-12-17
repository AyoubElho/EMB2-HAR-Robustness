package org.enset.emb2.emb2_har

import android.app.ActivityManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ApplicationInfo
import android.hardware.Sensor
import android.hardware.SensorManager
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.os.Environment
import android.provider.MediaStore
import android.view.WindowManager
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.security.MessageDigest

class MainActivity : FlutterActivity() {
    private var launchExtrasMap: Map<String, Any?> = emptyMap()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        launchExtrasMap = extractIntentExtras(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        launchExtrasMap = extractIntentExtras(intent)
    }

    private fun extractIntentExtras(intent: Intent?): Map<String, Any?> {
        val extras = intent?.extras ?: return emptyMap()
        val out = mutableMapOf<String, Any?>()
        for (key in extras.keySet()) {
            @Suppress("DEPRECATION")
            val value = extras.get(key)
            if (value is String || value is Int || value is Long || value is Double || value is Boolean) {
                out[key] = value
            }
        }
        return out
    }

    private fun batterySnapshot(): Map<String, Any?> {
        val status = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = status?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = status?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
        val pct = if (level >= 0 && scale > 0) (level * 100.0 / scale) else null
        val plugged = status?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
        val tempTenths = status?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1
        return mapOf(
            "battery_pct" to pct,
            "is_charging" to (plugged != 0),
            "battery_plugged_type" to plugged,
            "battery_temp_c" to if (tempTenths >= 0) tempTenths / 10.0 else null
        )
    }

    private fun sensorInfo(type: Int): Map<String, Any?>? {
        val manager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        val s: Sensor = manager.getDefaultSensor(type) ?: return null
        return mapOf(
            "name" to s.name,
            "vendor" to s.vendor,
            "version" to s.version,
            "min_delay_us" to s.minDelay,
            "max_delay_us" to s.maxDelay,
            "max_supported_hz" to if (s.minDelay > 0) 1_000_000.0 / s.minDelay else null,
            "max_range" to s.maximumRange.toDouble(),
            "resolution" to s.resolution.toDouble(),
            "power_ma" to s.power.toDouble(),
            "is_wakeup" to s.isWakeUpSensor
        )
    }

    private fun exportToDownloads(filename: String, content: String): String {
        val subDir = "Download/emb2_h32"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val resolver = contentResolver
            val selection = "${MediaStore.MediaColumns.DISPLAY_NAME}=? AND ${MediaStore.MediaColumns.RELATIVE_PATH}=?"
            val selectionArgs = arrayOf(filename, "$subDir/")
            resolver.delete(MediaStore.Downloads.EXTERNAL_CONTENT_URI, selection, selectionArgs)

            val mime = if (filename.endsWith(".json")) "application/json"
            else if (filename.endsWith(".csv")) "text/csv"
            else "text/plain"
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, filename)
                put(MediaStore.MediaColumns.MIME_TYPE, mime)
                put(MediaStore.MediaColumns.RELATIVE_PATH, subDir)
            }
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("Impossible de créer $filename dans MediaStore.Downloads")
            resolver.openOutputStream(uri)?.use { out ->
                out.write(content.toByteArray(Charsets.UTF_8))
                out.flush()
            } ?: throw IllegalStateException("Impossible d'ouvrir le flux de sortie pour $filename")
            return "/sdcard/$subDir/$filename"
        } else {
            @Suppress("DEPRECATION")
            val dir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "emb2_h32")
            dir.mkdirs()
            val target = File(dir, filename)
            target.writeText(content, Charsets.UTF_8)
            return target.absolutePath
        }
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "emb2/benchmark").setMethodCallHandler { call, result ->
            try {
                when (call.method) {
                    "device" -> {
                        val memory = ActivityManager.MemoryInfo()
                        (getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(memory)
                        val digest = MessageDigest.getInstance("SHA-256")
                        val bytes = assets.open("flutter_assets/assets/har_model_int8.tflite").use { it.readBytes() }
                        val hash = digest.digest(bytes).joinToString("") { "%02x".format(it) }
                        val isDebuggable = (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
                        val out = mutableMapOf<String, Any?>(
                            "manufacturer" to Build.MANUFACTURER,
                            "model" to Build.MODEL,
                            "device" to Build.DEVICE,
                            "android_version" to Build.VERSION.RELEASE,
                            "api_level" to Build.VERSION.SDK_INT,
                            "soc" to if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else Build.HARDWARE,
                            "board" to Build.BOARD,
                            "total_ram_bytes" to memory.totalMem,
                            "available_ram_bytes" to memory.availMem,
                            "model_sha256" to hash,
                            "model_bytes" to bytes.size,
                            "cpu_abis" to Build.SUPPORTED_ABIS.toList(),
                            "build_mode" to if (isDebuggable) "debug" else "release"
                        )
                        out.putAll(batterySnapshot())
                        result.success(out)
                    }
                    "battery" -> result.success(batterySnapshot())
                    "sensorHardware" -> {
                        result.success(mapOf(
                            "accelerometer" to sensorInfo(Sensor.TYPE_ACCELEROMETER),
                            "gyroscope" to sensorInfo(Sensor.TYPE_GYROSCOPE)
                        ))
                    }
                    "memory" -> {
                        val info = Debug.MemoryInfo()
                        Debug.getMemoryInfo(info)
                        val status = File("/proc/self/status").readLines()
                        fun statusKb(key: String): Long? = status.firstOrNull { it.startsWith("$key:") }
                            ?.substringAfter(':')?.trim()?.split(Regex("\\s+"))?.firstOrNull()?.toLongOrNull()
                        result.success(mapOf(
                            "pss_kb" to info.totalPss,
                            "rss_kb" to statusKb("VmRSS"),
                            "process_rss_high_water_kb" to statusKb("VmHWM")
                        ))
                    }
                    "launchExtras" -> result.success(launchExtrasMap)
                    "exportFile" -> {
                        val filename = call.argument<String>("filename")
                            ?: throw IllegalArgumentException("filename manquant")
                        val content = call.argument<String>("content")
                            ?: throw IllegalArgumentException("content manquant")
                        result.success(exportToDownloads(filename, content))
                    }
                    else -> result.notImplemented()
                }
            } catch (error: Exception) {
                result.error("benchmark_error", error.message, null)
            }
        }
    }
}
