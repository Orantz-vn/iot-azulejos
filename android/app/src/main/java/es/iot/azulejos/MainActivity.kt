package es.iot.azulejos

import android.Manifest
import android.app.AlertDialog
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.util.Range
import android.view.Gravity
import android.view.Surface
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraInfo
import androidx.camera.core.CameraSelector
import androidx.camera.core.DynamicRange
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.VideoCapture
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import java.io.File
import java.util.Locale
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    private val session get() = (application as RecorderApplication).session
    private lateinit var preview: PreviewView
    private lateinit var status: TextView
    private lateinit var quality: TextView
    private lateinit var duration: TextView
    private lateinit var start: Button
    private lateinit var stop: Button
    private lateinit var permission: Button
    private lateinit var inspection: Button
    private lateinit var files: LinearLayout
    private var capture: VideoCapture<Recorder>? = null
    private var configuration: CameraConfiguration? = null
    private var observedCamera: CameraInfo? = null
    private val cameraGate = CameraBindGate()
    private var lastListKey: List<Any>? = null

    private val cameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            cameraGate.prepareRetry()
            bindCamera()
        } else {
            session.cameraReady(false)
            session.report("Permiso CAMERA denegado. No se puede previsualizar ni grabar. " +
                "Puedes concederlo con el botón o desde Ajustes.")
        }
    }

    private val document = registerForActivityResult(
        ActivityResultContracts.CreateDocument("video/mp4")
    ) { uri -> session.exportTo(uri) }

    private val metadataDocument = registerForActivityResult(
        ActivityResultContracts.CreateDocument("application/json")
    ) { uri -> session.exportTo(uri) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildUi()
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                session.ui.collect { render(it) }
            }
        }
        if (savedInstanceState == null && !hasPermission()) {
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onStart() {
        super.onStart()
        activateCameraSession()
    }

    override fun onResume() {
        super.onResume()
        if (!cameraGate.active) {
            activateCameraSession()
        }
    }

    override fun onStop() {
        // The session keeps the camera source alive only to drain this stop to Finalize.
        yieldCamera()
        super.onStop()
    }

    private fun activateCameraSession() {
        cameraGate.enter()
        session.foreground(true)
        if (hasPermission()) bindCamera()
    }

    private fun yieldCamera() {
        cameraGate.leave()
        observedCamera?.cameraState?.removeObservers(this)
        observedCamera = null
        capture = null
        configuration = null
        session.foreground(false)
    }

    private fun hasPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(8), dp(12), dp(8))
        }
        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            view.setPadding(bars.left + dp(12), bars.top + dp(8),
                bars.right + dp(12), bars.bottom + dp(8))
            insets
        }
        root.addView(label("Azulejos · Vídeo local limpio", 20f))
        root.addView(label("Sin audio ni overlays. Evita personas, documentos y otras capturas sensibles."))
        preview = PreviewView(this).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FIT_CENTER
        }
        root.addView(preview, LinearLayout.LayoutParams(-1, 0, 1f))
        quality = label("Cámara trasera · objetivo FHD / 30 fps (no garantizados).")
        status = label("Preparando…")
        status.accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        duration = label("Duración: 00:00")
        root.addView(quality)
        root.addView(duration)
        root.addView(status)
        permission = button("Permiso / reintentar cámara") {
            if (hasPermission()) {
                cameraGate.prepareRetry()
                observedCamera?.cameraState?.removeObservers(this)
                observedCamera = null
                capture = null
                configuration = null
                session.cameraReady(false)
                session.unbindOwnUseCases()
                bindCamera()
            } else {
                AlertDialog.Builder(this)
                    .setMessage("Se necesita CAMERA. Si Android ya no muestra la solicitud, " +
                        "habilita el permiso en Ajustes de esta aplicación.")
                    .setPositiveButton("Solicitar") { _, _ ->
                        cameraPermission.launch(Manifest.permission.CAMERA)
                    }
                    .setNeutralButton("Ajustes") { _, _ ->
                        startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                            Uri.parse("package:$packageName")))
                    }
                    .setNegativeButton("Cancelar", null)
                    .show()
            }
        }
        root.addView(permission)
        val controls = LinearLayout(this).apply { gravity = Gravity.CENTER }
        start = button("Iniciar") {
            val current = capture
            val config = configuration
            if (hasPermission() && current != null && config != null) {
                current.targetRotation = preview.display?.rotation ?: Surface.ROTATION_0
                session.start(current, config)
            } else {
                session.report("Cámara no disponible o permiso revocado.")
            }
        }
        stop = button("Parar") { session.stop() }
        controls.addView(start, LinearLayout.LayoutParams(0, -2, 1f))
        controls.addView(stop, LinearLayout.LayoutParams(0, -2, 1f))
        root.addView(controls)
        inspection = button("Inspección DEMO (modelo no validado)") {
            val currentUi = session.ui.value
            if (session.gate.phase != RecordingGate.Phase.IDLE || currentUi.busy || currentUi.exporting) {
                return@button
            }
            // Cede y desvincula los casos de grabación antes de abrir Inspección (sus STARTED se solapan).
            yieldCamera()
            startActivity(Intent(this, es.iot.azulejos.inspeccion.InspectionActivity::class.java))
        }
        root.addView(inspection)
        root.addView(label("Grabaciones privadas finalizadas · exportar o borrar"))
        files = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val scroll = ScrollView(this).apply { addView(files) }
        root.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        setContentView(root)
    }

    private fun render(state: SessionUi) {
        status.text = state.message
        val seconds = state.durationNanos / 1_000_000_000
        duration.text = String.format(Locale.ROOT, "Duración: %02d:%02d", seconds / 60, seconds % 60)
        val idle = state.phase == RecordingGate.Phase.IDLE
        start.isEnabled = idle && !state.busy && !state.exporting && state.storageReady &&
            session.gate.cameraReady && session.gate.foreground && hasPermission()
        stop.isEnabled = state.phase == RecordingGate.Phase.STARTING ||
            state.phase == RecordingGate.Phase.RECORDING
        permission.isEnabled = idle && !state.busy && !state.exporting
        inspection.isEnabled = idle && !state.busy && !state.exporting
        val canChangeFiles = idle && !state.busy && !state.exporting
        val key = listOf(state.videos, state.interrupted, canChangeFiles)
        if (lastListKey != key) {
            lastListKey = key
            files.removeAllViews()
            if (state.videos.isEmpty()) files.addView(label("Aún no hay vídeos finalizados correctamente."))
            state.videos.forEach { video ->
                files.addView(label(video.name))
                val actions = LinearLayout(this)
                actions.addView(button("MP4") { confirmExport(video, metadata = false) }.apply {
                    isEnabled = canChangeFiles
                }, LinearLayout.LayoutParams(0, -2, 1f))
                actions.addView(button("JSON") { confirmExport(video, metadata = true) }.apply {
                    isEnabled = canChangeFiles
                }, LinearLayout.LayoutParams(0, -2, 1f))
                actions.addView(button("Borrar") {
                    AlertDialog.Builder(this)
                        .setTitle("¿Borrar vídeo privado?")
                        .setMessage("${video.name}\nTambién se borrará su JSON. No se puede deshacer.")
                        .setPositiveButton("Borrar") { _, _ -> session.delete(video) }
                        .setNegativeButton("Cancelar", null).show()
                }.apply { isEnabled = canChangeFiles }, LinearLayout.LayoutParams(0, -2, 1f))
                files.addView(actions)
            }
            if (state.interrupted.isNotEmpty()) {
                files.addView(label("Pendientes no publicados (${state.interrupted.size}). " +
                    "Pueden ser parciales de un cierre inesperado o vídeos que no se pudieron " +
                    "publicar. No se consideran grabaciones válidas. No se borran automáticamente."))
                state.interrupted.forEach { partial ->
                    files.addView(button("Eliminar pendiente: ${partial.name}") {
                        AlertDialog.Builder(this)
                            .setTitle("¿Eliminar archivo pendiente?")
                            .setMessage("No se conoce su validez. Si hubo un error al publicar, " +
                                "podría contener un vídeo válido. Borrarlo es irreversible.\n${partial.name}")
                            .setPositiveButton("Eliminar") { _, _ -> session.discardInterrupted(partial) }
                            .setNegativeButton("Conservar", null).show()
                    }.apply { isEnabled = canChangeFiles })
                }
            }
        }
        // A recreated/resumed Activity may bind only after the previous Finalize completed.
        if (idle && session.gate.foreground && capture == null && cameraGate.canBind() &&
            hasPermission()) bindCamera()
    }

    private fun confirmExport(video: File, metadata: Boolean) {
        AlertDialog.Builder(this)
            .setTitle("Exportación manual")
            .setMessage("Selecciona únicamente almacenamiento LOCAL autorizado, nunca nube. " +
                "Android puede ofrecer proveedores remotos: esta app no puede garantizar " +
                "que un destino sea local. Cancela si no estás seguro.\n\n" +
                "Se copiará solo ${if (metadata) "el JSON" else "el MP4"} sin modificarlo. " +
                "Los originales permanecen privados.")
            .setPositiveButton("Elegir destino local") { _, _ ->
                if (session.selectExport(video, metadata)) {
                    try {
                        if (metadata) {
                            metadataDocument.launch("${video.nameWithoutExtension}.json")
                        } else {
                            document.launch(video.name)
                        }
                    } catch (error: RuntimeException) {
                        session.exportTo(null)
                        session.report("No se pudo abrir el selector de documentos: ${error.message}")
                    }
                }
            }
            .setNegativeButton("Cancelar", null).show()
    }

    private fun bindCamera() {
        if (capture != null || !session.gate.foreground || !hasPermission() ||
            session.gate.phase != RecordingGate.Phase.IDLE) return
        val request = cameraGate.beginBind() ?: return
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            if (!cameraGate.isCurrent(request) || !session.gate.foreground) return@addListener
            try {
                val provider = future.get()
                val selector = CameraSelector.DEFAULT_BACK_CAMERA
                if (!provider.hasCamera(selector)) error("No hay cámara trasera disponible.")
                val info = selector.filter(provider.availableCameraInfos).firstOrNull()
                    ?: error("No se pudo consultar la cámara trasera.")
                val supported = Recorder.getVideoCapabilities(info)
                    .getSupportedQualities(DynamicRange.SDR)
                val qualities = listOf(Quality.FHD, Quality.HD, Quality.SD, Quality.UHD)
                    .filter { it in supported }
                if (qualities.isEmpty()) error("La cámara no ofrece una calidad de vídeo SDR compatible.")
                val ranges = info.supportedFrameRateRanges
                val supports30 = ranges.any { it.contains(30) }
                var lastError: Exception? = null
                var bound = false
                // Explicit quality fallback. The first viable binding wins; no fps claim.
                for (candidate in qualities) {
                    val requests = if (supports30) listOf(30, null) else listOf(null)
                    for (fps in requests) {
                        var cameraPreview: Preview? = null
                        var video: VideoCapture<Recorder>? = null
                        try {
                            session.unbindOwnUseCases(provider)
                            val recorder = Recorder.Builder()
                                .setQualitySelector(QualitySelector.from(candidate)).build()
                            val builder = VideoCapture.Builder(recorder)
                            if (fps != null) builder.setTargetFrameRate(Range(fps, fps))
                            video = builder.build()
                            cameraPreview = Preview.Builder().build().also {
                                it.setSurfaceProvider(preview.surfaceProvider)
                            }
                            val camera = provider.bindToLifecycle(session, selector, cameraPreview, video)
                            session.attachCamera(provider, cameraPreview, video)
                            capture = video
                            configuration = CameraConfiguration(
                                qualityName(candidate),
                                supported.map(::qualityName),
                                ranges.map { "${it.lower}-${it.upper}" }.sorted(),
                                fps,
                            )
                            quality.text = "Trasera · ${qualityName(candidate)} · " +
                                (if (fps == null) "fps automáticos" else "solicitud 30 fps") +
                                " (no garantizados). Resolución real disponible en JSON."
                            observedCamera?.cameraState?.removeObservers(this)
                            observedCamera = camera.cameraInfo
                            camera.cameraInfo.cameraState.observe(this) { cameraState ->
                                cameraState.error?.let { error ->
                                    cameraGate.onCameraError()
                                    session.cameraReady(false)
                                    session.stop()
                                    session.report("Error de cámara ${error.code}: " +
                                        "${error.cause?.message ?: "sin detalle"}. Reintenta cuando finalice.")
                                }
                            }
                            bound = true
                            break
                        } catch (error: Exception) {
                            val failedCases = listOfNotNull(cameraPreview, video).toTypedArray()
                            if (failedCases.isNotEmpty()) provider.unbind(*failedCases)
                            lastError = error
                        }
                    }
                    if (bound) break
                }
                if (!bound) throw lastError ?: IllegalStateException("No se pudo vincular la cámara.")
                val completed = cameraGate.completeBind(request)
                session.cameraReady(completed && !cameraGate.failed)
            } catch (error: Exception) {
                cameraGate.failBind(request)
                capture = null
                configuration = null
                session.cameraReady(false)
                quality.text = "Cámara trasera no disponible."
                session.report("No se pudo preparar CameraX: ${error.message}. Usa reintentar cámara.")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun qualityName(value: Quality): String = when (value) {
        Quality.FHD -> "FHD"
        Quality.HD -> "HD"
        Quality.SD -> "SD"
        Quality.UHD -> "UHD"
        else -> value.toString()
    }

    private fun label(text: String, size: Float = 14f) = TextView(this).apply {
        this.text = text
        textSize = size
        setPadding(0, dp(3), 0, dp(3))
    }

    private fun button(text: String, action: () -> Unit) = Button(this).apply {
        this.text = text
        setOnClickListener { action() }
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()
}
