package org.enset.emb2.emb2_har

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.Debug
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.security.MessageDigest

class MainActivity : FlutterActivity() {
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
                    result.success(mapOf(
                        "manufacturer" to Build.MANUFACTURER, "model" to Build.MODEL,
                        "android_version" to Build.VERSION.RELEASE, "api_level" to Build.VERSION.SDK_INT,
                        "soc" to if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else Build.HARDWARE,
                        "total_ram_bytes" to memory.totalMem, "model_sha256" to hash,
                        "model_bytes" to bytes.size, "cpu_abis" to Build.SUPPORTED_ABIS.toList()
                    ))
                }
                "memory" -> {
                    val info = Debug.MemoryInfo()
                    Debug.getMemoryInfo(info)
                    val status = java.io.File("/proc/self/status").readLines()
                    fun statusKb(key: String): Long? = status.firstOrNull { it.startsWith("$key:") }
                        ?.substringAfter(':')?.trim()?.split(Regex("\\s+"))?.firstOrNull()?.toLongOrNull()
                    result.success(mapOf("pss_kb" to info.totalPss, "rss_kb" to statusKb("VmRSS"),
                        "process_rss_high_water_kb" to statusKb("VmHWM")))
                }
                else -> result.notImplemented()
            }
            } catch (error: Exception) {
                result.error("benchmark_error", error.message, null)
            }
        }
    }
}
