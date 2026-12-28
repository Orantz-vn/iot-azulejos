package es.iot.azulejos.alertas

import com.google.gson.JsonParser
import java.io.IOException
import java.util.Locale
import java.util.concurrent.TimeUnit
import okhttp3.FormBody
import okhttp3.OkHttpClient
import okhttp3.Request

object MensajesDemo {
    fun prueba() = "[DEMO] Prueba de conexión desde la app de azulejos. No es una alerta."

    fun defecto(confianza: Float, hora: String) = String.format(
        Locale.ROOT,
        "[DEMO – modelo no validado]\nPosible azulejo defectuoso: episodio confirmado en la app de pruebas." +
            "\nConfianza del modelo: %.2f\nHora del móvil: %s\nNo es una alerta operativa; comprobar visualmente.",
        confianza, hora,
    )

    fun describir(resultado: ResultadoEnvio) = when (resultado) {
        ResultadoEnvio.Entregado -> "Telegram aceptó el mensaje DEMO (no garantiza que se haya leído)."
        is ResultadoEnvio.Fallido -> "Envío fallido: ${resultado.motivo}. No se considera entregado."
    }
}

object ValidacionTelegram {
    private val FORMATO_TOKEN = Regex("^[0-9]{5,15}:[A-Za-z0-9_-]{30,64}$")

    fun tokenValido(token: String) = FORMATO_TOKEN.matches(token)

    /** Solo chats privados: Telegram los identifica con un entero positivo. */
    fun chatPrivado(texto: String): Long? = texto.trim().toLongOrNull()?.takeIf { it > 0 }
}

/** Decide si un evento genera aviso: interruptor, deduplicación por id y enfriamiento. */
class ControlAvisos(
    private val enfriamientoMs: Long = 60_000,
    private val reloj: () -> Long,
) {
    sealed interface Decision {
        data object Enviar : Decision
        data class Omitir(val motivo: String) : Decision
    }

    private val enviados = ArrayDeque<String>()
    private var ultimoIntento: Long? = null

    fun decidir(idEvento: String, activado: Boolean): Decision {
        if (!activado) return Decision.Omitir("Telegram desactivado en ajustes")
        if (idEvento in enviados) return Decision.Omitir("evento duplicado")
        val ahora = reloj()
        ultimoIntento?.let {
            val restante = enfriamientoMs - (ahora - it)
            if (restante > 0) return Decision.Omitir("enfriamiento activo (${(restante + 999) / 1000} s)")
        }
        ultimoIntento = ahora
        enviados.addLast(idEvento)
        if (enviados.size > 100) enviados.removeFirst()
        return Decision.Enviar
    }
}

data class RespuestaHttp(val codigo: Int, val cuerpo: String)

fun interface TransporteHttp {
    @Throws(IOException::class)
    fun postFormulario(url: String, campos: Map<String, String>): RespuestaHttp
}

sealed interface ResultadoEnvio {
    data object Entregado : ResultadoEnvio
    data class Fallido(val motivo: String) : ResultadoEnvio
}

/** Envía solo texto. Un reintento tras respuesta ambigua puede duplicar el mensaje. */
class ClienteTelegram(
    private val transporte: TransporteHttp,
    private val reintentos: Int = 2,
    private val esperaBaseMs: Long = 2_000,
    private val esperar: (Long) -> Unit = { Thread.sleep(it) },
) {
    fun enviarTexto(token: String, chatId: Long, texto: String): ResultadoEnvio {
        if (!ValidacionTelegram.tokenValido(token) || chatId <= 0) {
            return ResultadoEnvio.Fallido("credenciales con formato inválido")
        }
        val url = "https://api.telegram.org/bot$token/sendMessage"
        val campos = mapOf("chat_id" to chatId.toString(), "text" to texto.take(4000))
        var motivo = "sin respuesta"
        try {
            for (intento in 0..reintentos) {
                try {
                    val respuesta = transporte.postFormulario(url, campos)
                    if (respuesta.codigo == 200 && confirmado(respuesta.cuerpo)) return ResultadoEnvio.Entregado
                    motivo = "HTTP ${respuesta.codigo}"
                    if (respuesta.codigo != 429 && respuesta.codigo < 500) {
                        return ResultadoEnvio.Fallido("Telegram rechazó el mensaje ($motivo)")
                    }
                } catch (error: IOException) {
                    // El mensaje de la excepción puede incluir la URL con el token: no se muestra.
                    motivo = "error de red o tiempo de espera"
                }
                if (intento < reintentos) esperar(esperaBaseMs * (intento + 1))
            }
        } catch (error: InterruptedException) {
            Thread.currentThread().interrupt()
            return ResultadoEnvio.Fallido("envío cancelado")
        } catch (error: RuntimeException) {
            return ResultadoEnvio.Fallido("error interno")
        }
        return ResultadoEnvio.Fallido("sin confirmación tras ${reintentos + 1} intentos ($motivo)")
    }

    private fun confirmado(cuerpo: String): Boolean = try {
        JsonParser.parseString(cuerpo).asJsonObject["ok"]?.asBoolean == true
    } catch (error: RuntimeException) {
        false
    }
}

class TransporteOkHttp : TransporteHttp {
    private val cliente = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(10, TimeUnit.SECONDS)
        .writeTimeout(10, TimeUnit.SECONDS)
        .callTimeout(20, TimeUnit.SECONDS)
        .retryOnConnectionFailure(false)
        .build()

    override fun postFormulario(url: String, campos: Map<String, String>): RespuestaHttp {
        val cuerpo = FormBody.Builder().apply { campos.forEach { (k, v) -> add(k, v) } }.build()
        val peticion = Request.Builder().url(url).post(cuerpo).build()
        return cliente.newCall(peticion).execute().use {
            RespuestaHttp(it.code, it.body?.string()?.take(4096).orEmpty())
        }
    }
}
