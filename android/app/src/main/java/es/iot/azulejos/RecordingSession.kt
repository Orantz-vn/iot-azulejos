package es.iot.azulejos

import android.Manifest
import android.app.Application
import android.content.pm.PackageManager
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.StatFs
import androidx.camera.core.UseCase
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.FileOutputOptions
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import java.io.File
import java.io.IOException
import java.time.Instant
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

internal data class CameraConfiguration(
    val quality: String,
    val supportedQualities: List<String>,
    val frameRateRanges: List<String>,
    val requestedFps: Int?,
)

internal data class SessionUi(
    val message: String = "Preparando almacenamiento privado…",
    val durationNanos: Long = 0,
    val videos: List<File> = emptyList(),
    val interrupted: List<File> = emptyList(),
    val storageReady: Boolean = false,
    val busy: Boolean = true,
    val phase: RecordingGate.Phase = RecordingGate.Phase.IDLE,
    val exporting: Boolean = false,
    val foreground: Boolean = false,
    val cameraReady: Boolean = false,
)

/** Main-thread state, with all file work on IO. No Activity or View is retained. */
internal class RecordingSession(private val app: Application) : LifecycleOwner {
    private val cameraLifecycle = LifecycleRegistry(this).apply {
        currentState = Lifecycle.State.CREATED
    }
    override val lifecycle: Lifecycle get() = cameraLifecycle
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val mutableUi = MutableStateFlow(SessionUi())
    val ui = mutableUi.asStateFlow()
    val gate = RecordingGate()
    private var store: RecordingFiles? = null
    private var recording: Recording? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var boundUseCases: Array<UseCase> = emptyArray()
    private var selectedExport: File? = null
    private var fileBusy = true

    init {
        scope.launch {
            try {
                store = withContext(Dispatchers.IO) {
                    RecordingFiles(File(app.filesDir, "videos"))
                }
                refresh("Listo. Los vídeos permanecen en almacenamiento privado.")
            } catch (error: Exception) {
                report("Almacenamiento no disponible: ${error.message}")
            } finally {
                fileBusy = false
                emit()
            }
        }
    }

    fun foreground(value: Boolean) {
        gate.foreground = value
        if (value) {
            cameraLifecycle.currentState = Lifecycle.State.STARTED
        } else {
            gate.cameraReady = false
            stop()
            // CameraX must drain a stopped recording before closing the camera source.
            // Binding to Activity directly can deactivate it before onStop is called.
            if (recording == null) releaseCamera()
        }
        emit()
    }

    fun cameraReady(value: Boolean) {
        gate.cameraReady = value
        emit()
    }

    fun attachCamera(provider: ProcessCameraProvider, vararg useCases: UseCase) {
        cameraProvider = provider
        boundUseCases = arrayOf(*useCases)
        if (gate.foreground) cameraLifecycle.currentState = Lifecycle.State.STARTED
    }

    fun unbindOwnUseCases(provider: ProcessCameraProvider? = cameraProvider) {
        if (recording != null) return
        val current = boundUseCases
        boundUseCases = emptyArray()
        if (current.isNotEmpty()) {
            (provider ?: cameraProvider)?.unbind(*current)
        }
        if (provider == null) {
            cameraProvider = null
        }
    }

    private fun releaseCamera() {
        cameraLifecycle.currentState = Lifecycle.State.CREATED
        // Release Preview's surface provider too, so no stopped Activity is retained.
        // Only our own use cases: the inspection screen may already own the camera.
        unbindOwnUseCases()
        cameraProvider = null
    }

    fun report(message: String) {
        mutableUi.value = mutableUi.value.copy(message = message)
        emit()
    }

    private fun emit() {
        mutableUi.value = mutableUi.value.copy(
            storageReady = store != null,
            busy = fileBusy,
            phase = gate.phase,
            exporting = gate.exporting,
            foreground = gate.foreground,
            cameraReady = gate.cameraReady,
        )
    }

    fun start(capture: VideoCapture<Recorder>, configuration: CameraConfiguration) {
        val files = store ?: return
        if (fileBusy) return
        val id = gate.begin() ?: return
        mutableUi.value = mutableUi.value.copy(durationNanos = 0)
        report("Preparando grabación…")
        scope.launch {
            var partial: File? = null
            try {
                val prepared = withContext(Dispatchers.IO) {
                    val available = StatFs(app.filesDir.absolutePath).availableBytes
                    if (available < MIN_FREE_BYTES) {
                        throw IOException("Espacio insuficiente: se requieren al menos 100 MiB libres.")
                    }
                    files.create() to (available - RESERVED_BYTES)
                }
                partial = prepared.first
                if (!gate.foreground || gate.phase == RecordingGate.Phase.STOPPING) {
                    withContext(Dispatchers.IO) { files.discard(prepared.first) }
                    gate.finalized(id) // No CameraX Recording was created.
                    report("Inicio cancelado al salir de primer plano.")
                    return@launch
                }
                val output = FileOutputOptions.Builder(prepared.first)
                    .setFileSizeLimit(prepared.second)
                    .build()
                val requestedAt = Instant.now().toString()
                var startedAt: String? = null
                if (ContextCompat.checkSelfPermission(app, Manifest.permission.CAMERA) !=
                    PackageManager.PERMISSION_GRANTED) {
                    throw SecurityException("Permiso CAMERA revocado antes del inicio.")
                }
                // Deliberately never call withAudioEnabled(): no audio permission or track.
                recording = capture.output.prepareRecording(app, output).start(
                    ContextCompat.getMainExecutor(app)
                ) { event ->
                    when (event) {
                        is VideoRecordEvent.Start -> {
                            startedAt = Instant.now().toString()
                            gate.started(id)
                            if (!gate.foreground || gate.phase == RecordingGate.Phase.STOPPING) {
                                gate.requestStop()
                                report("Deteniendo; esperando Finalize…")
                                stopActiveRecording()
                            } else {
                                report("Grabando sin audio.")
                            }
                        }
                        is VideoRecordEvent.Status -> {
                            mutableUi.value = mutableUi.value.copy(
                                durationNanos = event.recordingStats.recordedDurationNanos
                            )
                        }
                        is VideoRecordEvent.Finalize -> {
                            recording = null
                            mutableUi.value = mutableUi.value.copy(
                                durationNanos = event.recordingStats.recordedDurationNanos
                            )
                            if (!gate.foreground) {
                                releaseCamera()
                            }
                            gate.requestStop()
                            report("Finalizando y guardando…")
                            scope.launch {
                                try {
                                    val message = withContext(Dispatchers.IO) {
                                        if (event.hasError()) {
                                            val reason = finalizeError(event)
                                            try {
                                                files.discard(prepared.first)
                                                "$reason El parcial se ha eliminado."
                                            } catch (error: IOException) {
                                                "$reason No se pudo limpiar el parcial: ${error.message}"
                                            }
                                        } else {
                                            val fileMetadata = readVideoMetadata(prepared.first)
                                            val metadata = JSONObject().apply {
                                                put("schemaVersion", 1)
                                                put("fileName", prepared.first.name.removePrefix(".pending-"))
                                                put("requestedAtUtc", requestedAt)
                                                put("startedAtUtc", startedAt ?: JSONObject.NULL)
                                                put("finalizedAtUtc", Instant.now().toString())
                                                put("lensFacing", "BACK")
                                                put("qualityRequested", "FHD")
                                                put("qualitySelected", configuration.quality)
                                                put("fpsGoal", 30)
                                                put("supportedQualities", JSONArray(configuration.supportedQualities))
                                                put("requestedFps", configuration.requestedFps ?: JSONObject.NULL)
                                                put("supportedFrameRateRanges", JSONArray(configuration.frameRateRanges))
                                                put("actualFps", JSONObject.NULL)
                                                put("resolutionWidth", fileMetadata.width ?: JSONObject.NULL)
                                                put("resolutionHeight", fileMetadata.height ?: JSONObject.NULL)
                                                put("rotationDegrees", fileMetadata.rotation ?: JSONObject.NULL)
                                                put("resolutionSource", "finalizedMp4")
                                                put("metadataWarning", fileMetadata.warning ?: JSONObject.NULL)
                                                put("durationNanos", event.recordingStats.recordedDurationNanos)
                                                put("bytes", event.recordingStats.numBytesRecorded)
                                                put("audioEnabled", false)
                                            }.toString(2)
                                            val published = files.publish(prepared.first, metadata)
                                            val publicationMessage = if (published.metadataError == null) {
                                                "Vídeo guardado: ${published.video.name}"
                                            } else {
                                                "Vídeo válido conservado, pero falló su JSON: " +
                                                    published.metadataError.message
                                            }
                                            publicationMessage + (fileMetadata.warning?.let {
                                                " Advertencia de metadatos: $it"
                                            } ?: "")
                                        }
                                    }
                                    refresh(message)
                                } catch (error: Exception) {
                                    // Never discard on a publication failure after successful Finalize.
                                    refresh("Error al finalizar: ${error.message}. No se borra el original conservado.")
                                } finally {
                                    gate.finalized(id)
                                    emit()
                                }
                            }
                        }
                    }
                }
            } catch (error: Exception) {
                var cleanupError: String? = null
                withContext(Dispatchers.IO) {
                    partial?.let {
                        try {
                            files.discard(it)
                        } catch (cleanup: IOException) {
                            cleanupError = " Además, no se pudo limpiar el parcial: ${cleanup.message}"
                        }
                    }
                }
                gate.finalized(id) // prepare/start threw; no active Recording exists.
                refresh("No se pudo iniciar: ${error.message}${cleanupError.orEmpty()}")
                emit()
            }
        }
    }

    fun stop() {
        if (gate.requestStop()) {
            report("Deteniendo; esperando Finalize…")
            stopActiveRecording()
        }
    }

    private fun stopActiveRecording() {
        try {
            recording?.stop()
        } catch (error: RuntimeException) {
            // Force the source inactive rather than risk continuing in background.
            // Do not release the gate: CameraX must still deliver Finalize.
            cameraLifecycle.currentState = Lifecycle.State.CREATED
            gate.cameraReady = false
            report("Error al solicitar parada: ${error.message}. " +
                "Fuente de cámara desactivada; esperando Finalize.")
        }
    }

    /** Reserve both the source file and the recording gate before opening the picker. */
    fun selectExport(video: File, metadata: Boolean = false): Boolean {
        if (fileBusy || !mutableUi.value.videos.contains(video) || !gate.beginExport()) return false
        try {
            selectedExport = if (metadata) store!!.metadataFor(video) else video
        } catch (error: Exception) {
            gate.endExport()
            report("No se pudo seleccionar el original: ${error.message}")
            return false
        }
        report("Elige almacenamiento LOCAL autorizado, no nube. El original privado se conserva.")
        return true
    }

    fun exportTo(uri: Uri?) {
        val source = selectedExport
        if (source == null) {
            gate.endExport()
            report("No hay exportación pendiente; vuelve a seleccionar el vídeo.")
            return
        }
        if (uri == null) {
            selectedExport = null
            gate.endExport()
            report("Exportación cancelada; original privado intacto.")
            return
        }
        selectedExport = null
        report("Exportando en segundo plano de I/O…")
        scope.launch {
            try {
                withContext(Dispatchers.IO) {
                    source.inputStream().use { input ->
                        val output = app.contentResolver.openOutputStream(uri, "wt")
                            ?: throw IOException("El destino no permite escribir.")
                        output.use { input.copyTo(it) }
                    }
                }
                report("Exportación completada. Original privado conservado.")
            } catch (error: Exception) {
                if (error is CancellationException) throw error
                report("Exportación fallida: ${error.message}. El original sigue intacto; " +
                    "el destino puede contener una copia incompleta, elimínala manualmente.")
            } finally {
                gate.endExport()
                emit()
            }
        }
    }

    fun delete(video: File) = mutateFiles {
        store!!.delete(video)
        "Vídeo y metadatos borrados."
    }

    fun discardInterrupted(partial: File) = mutateFiles {
        store!!.discard(partial)
        "Archivo pendiente eliminado."
    }

    private fun mutateFiles(operation: () -> String) {
        if (fileBusy || gate.phase != RecordingGate.Phase.IDLE || gate.exporting || store == null) return
        fileBusy = true
        emit()
        scope.launch {
            try {
                val message = withContext(Dispatchers.IO) { operation() }
                refresh(message)
            } catch (error: Exception) {
                refresh("Error de archivos: ${error.message}")
            } finally {
                fileBusy = false
                emit()
            }
        }
    }

    private suspend fun refresh(message: String) {
        try {
            val listing = withContext(Dispatchers.IO) {
                store?.let { it.list() to it.interrupted() } ?: (emptyList<File>() to emptyList())
            }
            mutableUi.value = mutableUi.value.copy(
                videos = listing.first,
                interrupted = listing.second,
                message = message,
            )
        } catch (error: Exception) {
            report("$message No se pudo actualizar la lista: ${error.message}")
        }
    }

    private fun finalizeError(event: VideoRecordEvent.Finalize): String {
        val description = when (event.error) {
            VideoRecordEvent.Finalize.ERROR_INSUFFICIENT_STORAGE -> "Espacio insuficiente"
            VideoRecordEvent.Finalize.ERROR_FILE_SIZE_LIMIT_REACHED -> "Límite preventivo de tamaño alcanzado"
            VideoRecordEvent.Finalize.ERROR_SOURCE_INACTIVE -> "La fuente de cámara dejó de estar activa"
            VideoRecordEvent.Finalize.ERROR_NO_VALID_DATA -> "Sin datos válidos"
            VideoRecordEvent.Finalize.ERROR_ENCODING_FAILED -> "Falló el codificador"
            VideoRecordEvent.Finalize.ERROR_RECORDER_ERROR -> "Falló Recorder"
            VideoRecordEvent.Finalize.ERROR_INVALID_OUTPUT_OPTIONS -> "Salida no válida"
            else -> "Error CameraX"
        }
        return "$description (código ${event.error}): ${event.cause?.message ?: "sin detalle"}."
    }

    /** Called only on Dispatchers.IO, after a successful CameraX Finalize. */
    private fun readVideoMetadata(video: File): VideoFileMetadata {
        var retriever: MediaMetadataRetriever? = null
        var metadata = VideoFileMetadata(null, null, null, null)
        try {
            val reader = MediaMetadataRetriever()
            retriever = reader
            reader.setDataSource(video.absolutePath)
            metadata = VideoFileMetadata.fromValues(
                reader.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH),
                reader.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT),
                reader.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION),
            )
        } catch (error: Exception) {
            metadata = metadata.copy(warning = "No se pudieron leer los metadatos del MP4: ${error.message}")
        } finally {
            try {
                retriever?.release()
            } catch (error: Exception) {
                metadata = metadata.copy(warning = listOfNotNull(
                    metadata.warning,
                    "No se pudo liberar MediaMetadataRetriever: ${error.message}",
                ).joinToString(" "))
            }
        }
        return metadata
    }

    companion object {
        private const val MIN_FREE_BYTES = 100L * 1024 * 1024
        private const val RESERVED_BYTES = 50L * 1024 * 1024
    }
}
