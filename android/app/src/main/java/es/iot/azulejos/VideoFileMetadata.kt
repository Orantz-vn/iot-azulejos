package es.iot.azulejos

internal data class VideoFileMetadata(
    val width: Int?,
    val height: Int?,
    val rotation: Int?,
    val warning: String?,
) {
    companion object {
        fun fromValues(width: String?, height: String?, rotation: String?): VideoFileMetadata {
            val parsedWidth = width?.toIntOrNull()?.takeIf { it > 0 }
            val parsedHeight = height?.toIntOrNull()?.takeIf { it > 0 }
            val parsedRotation = rotation?.toIntOrNull()?.takeIf { it in listOf(0, 90, 180, 270) }
            val warning = if (parsedWidth == null || parsedHeight == null || parsedRotation == null) {
                "El MP4 no proporciona ancho, alto o rotación válidos; los datos desconocidos quedan en null."
            } else {
                null
            }
            return VideoFileMetadata(parsedWidth, parsedHeight, parsedRotation, warning)
        }
    }
}
