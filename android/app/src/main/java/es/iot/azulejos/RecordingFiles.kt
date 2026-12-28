package es.iot.azulejos

import java.io.File
import java.io.IOException
import java.time.Instant
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.util.UUID

/** Only this class chooses paths. Never accepts names/paths from document providers. */
internal class RecordingFiles(private val directory: File) {
    data class Published(val video: File, val metadataError: IOException?)

    init {
        if (!directory.isDirectory && !directory.mkdirs()) {
            throw IOException("No se pudo crear el directorio privado de vídeos.")
        }
    }

    fun create(): File {
        val date = DateTimeFormatter.ofPattern("uuuuMMdd_HHmmss_SSS")
            .withZone(ZoneOffset.UTC).format(Instant.now())
        val file = File(directory, ".pending-${date}_${UUID.randomUUID()}.mp4")
        if (!file.createNewFile()) throw IOException("No se pudo reservar el nombre del vídeo.")
        return file
    }

    fun publish(partial: File, metadata: String): Published {
        requireOwned(partial, pending = true)
        if (!partial.isFile || partial.length() == 0L) throw IOException("Vídeo finalizado vacío.")
        val video = File(directory, partial.name.removePrefix(".pending-"))
        // A rename failure must not delete an otherwise valid recording.
        if (video.exists() || !partial.renameTo(video)) {
            throw IOException("No se pudo publicar el vídeo. Se conserva ${partial.name} para recuperación.")
        }
        val error = try {
            metadataFor(video).writeText(metadata, Charsets.UTF_8)
            null
        } catch (error: IOException) {
            error
        }
        return Published(video, error)
    }

    fun list(): List<File> = entries()
        .filter { it.isFile && !it.name.startsWith(".") && it.extension == "mp4" }
        .sortedByDescending { it.name }

    // Unknown files after process death are never assumed valid, nor silently removed:
    // a successful Finalize followed by a failed rename must remain recoverable.
    fun interrupted(): List<File> = entries()
        .filter { it.isFile && it.name.startsWith(".pending-") && it.extension == "mp4" }

    fun metadataFor(video: File): File {
        requireOwned(video, pending = false)
        return File(directory, "${video.nameWithoutExtension}.json")
    }

    fun discard(partial: File) {
        requireOwned(partial, pending = true)
        remove(partial)
    }

    fun delete(video: File) {
        requireOwned(video, pending = false)
        remove(video)
        remove(metadataFor(video))
    }

    private fun remove(file: File) {
        if (file.exists() && !file.delete()) throw IOException("No se pudo borrar ${file.name}.")
    }

    private fun entries(): Array<File> =
        directory.listFiles() ?: throw IOException("No se pudo leer el directorio de vídeos.")

    private fun requireOwned(file: File, pending: Boolean) {
        require(file.canonicalFile.parentFile == directory.canonicalFile &&
            file.extension == "mp4" && file.name.startsWith(".pending-") == pending) {
            "Archivo ajeno al almacén privado."
        }
    }
}
