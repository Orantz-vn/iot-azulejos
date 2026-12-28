package es.iot.azulejos.alertas

import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Registro local de decisiones y resultados de avisos; nunca guarda token ni URL. */
class RegistroAvisos(
    private val archivo: File,
    private val maximoBytes: Long = 256 * 1024,
    private val ahora: () -> Date = { Date() },
) {
    @Synchronized
    fun anotar(idEvento: String, confianza: Float, accion: String, detalle: String) {
        if (!archivo.exists()) archivo.writeText(CABECERA)
        if (archivo.length() > maximoBytes) {
            val anterior = File(archivo.parentFile, archivo.nameWithoutExtension + ".1.csv")
            anterior.delete()
            if (!archivo.renameTo(anterior)) archivo.delete()
            archivo.writeText(CABECERA)
        }
        val hora = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssZ", Locale.ROOT).format(ahora())
        val fila = listOf(hora, idEvento, String.format(Locale.ROOT, "%.3f", confianza), accion, detalle)
            .joinToString(",") { limpiar(it) }
        archivo.appendText(fila + "\n")
    }

    private fun limpiar(valor: String) = valor.replace(Regex("[,\\r\\n\"]"), " ").take(200)

    private companion object {
        const val CABECERA = "hora,id_evento,confianza,accion,detalle\n"
    }
}
