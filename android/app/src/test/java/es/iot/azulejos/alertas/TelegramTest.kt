package es.iot.azulejos.alertas

import java.io.IOException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TelegramTest {
    private val token = "123456789:" + "A".repeat(35)

    @Test
    fun validacionDeTokenYChatPrivado() {
        assertTrue(ValidacionTelegram.tokenValido(token))
        assertFalse(ValidacionTelegram.tokenValido("123:corto"))
        assertFalse(ValidacionTelegram.tokenValido("$token/../x"))
        assertEquals(42L, ValidacionTelegram.chatPrivado(" 42 "))
        assertNull(ValidacionTelegram.chatPrivado("-100123"))
        assertNull(ValidacionTelegram.chatPrivado("0"))
        assertNull(ValidacionTelegram.chatPrivado("abc"))
    }

    @Test
    fun controlOmiteDesactivadoDuplicadoYEnfriamiento() {
        var ahora = 0L
        val control = ControlAvisos(enfriamientoMs = 60_000, reloj = { ahora })
        assertTrue(control.decidir("a", activado = false) is ControlAvisos.Decision.Omitir)
        assertEquals(ControlAvisos.Decision.Enviar, control.decidir("a", activado = true))
        assertTrue(control.decidir("a", activado = true) is ControlAvisos.Decision.Omitir)
        ahora = 59_999
        assertTrue(control.decidir("b", activado = true) is ControlAvisos.Decision.Omitir)
        ahora = 60_000
        assertEquals(ControlAvisos.Decision.Enviar, control.decidir("b", activado = true))
    }

    private class Falso(private val respuestas: List<() -> RespuestaHttp>) : TransporteHttp {
        val urls = mutableListOf<String>()
        val campos = mutableListOf<Map<String, String>>()

        override fun postFormulario(url: String, campos: Map<String, String>): RespuestaHttp {
            urls += url
            this.campos += campos
            return respuestas[urls.size - 1]()
        }
    }

    private val esperas = mutableListOf<Long>()

    private fun cliente(transporte: TransporteHttp) =
        ClienteTelegram(transporte, reintentos = 2, esperaBaseMs = 10, esperar = { esperas += it })

    @Test
    fun entregadoSoloConOkTrue() {
        val transporte = Falso(listOf({ RespuestaHttp(200, """{"ok":true,"result":{}}""") }))
        assertEquals(ResultadoEnvio.Entregado, cliente(transporte).enviarTexto(token, 42, "hola"))
        assertTrue(transporte.urls.single().startsWith("https://api.telegram.org/bot"))
        assertEquals(mapOf("chat_id" to "42", "text" to "hola"), transporte.campos.single())
    }

    @Test
    fun respuesta200SinOkNoSeConsideraEntregada() {
        val transporte = Falso(List(3) { { RespuestaHttp(200, """{"ok":false}""") } })
        assertTrue(cliente(transporte).enviarTexto(token, 42, "x") is ResultadoEnvio.Fallido)
    }

    @Test
    fun error4xxNoSeReintenta() {
        val transporte = Falso(listOf({ RespuestaHttp(403, "{}") }))
        val resultado = cliente(transporte).enviarTexto(token, 42, "x")
        assertTrue(resultado is ResultadoEnvio.Fallido)
        assertEquals(1, transporte.urls.size)
    }

    @Test
    fun error5xxSeReintentaDosVecesComoMaximo() {
        val transporte = Falso(List(3) { { RespuestaHttp(502, "") } })
        val resultado = cliente(transporte).enviarTexto(token, 42, "x") as ResultadoEnvio.Fallido
        assertEquals(3, transporte.urls.size)
        assertEquals(listOf(10L, 20L), esperas)
        assertFalse(resultado.motivo.contains(token))
    }

    @Test
    fun errorDeRedSeReintentaSinExponerToken() {
        val transporte = Falso(listOf(
            { throw IOException("fallo en https://api.telegram.org/bot$token/sendMessage") },
            { RespuestaHttp(200, """{"ok":true}""") },
        ))
        assertEquals(ResultadoEnvio.Entregado, cliente(transporte).enviarTexto(token, 42, "x"))
        val fallido = Falso(List(3) { { throw IOException("bot$token") } })
        val resultado = cliente(fallido).enviarTexto(token, 42, "x") as ResultadoEnvio.Fallido
        assertFalse(resultado.motivo.contains(token))
    }

    @Test
    fun credencialesInvalidasNoLleganARed() {
        val transporte = Falso(emptyList())
        assertTrue(cliente(transporte).enviarTexto("malo", 42, "x") is ResultadoEnvio.Fallido)
        assertTrue(cliente(transporte).enviarTexto(token, -5, "x") is ResultadoEnvio.Fallido)
        assertTrue(transporte.urls.isEmpty())
    }

    @Test
    fun interrupcionDuranteEsperaDevuelveCanceladoSinCerrarLaApp() {
        val transporte = Falso(List(3) { { RespuestaHttp(502, "") } })
        val cliente = ClienteTelegram(transporte, esperar = { throw InterruptedException() })
        val resultado = cliente.enviarTexto(token, 42, "x") as ResultadoEnvio.Fallido
        assertEquals("envío cancelado", resultado.motivo)
        assertTrue(Thread.interrupted())
    }

    @Test
    fun excepcionInesperadaDelTransporteEsFalloInterno() {
        val transporte = Falso(listOf({ throw IllegalStateException("bot$token") }))
        val resultado = cliente(transporte).enviarTexto(token, 42, "x") as ResultadoEnvio.Fallido
        assertEquals("error interno", resultado.motivo)
    }

    @Test
    fun registroLocalSinSaltosNiComasYConRotacion() {
        val directorio = kotlin.io.path.createTempDirectory().toFile()
        try {
            val archivo = java.io.File(directorio, "avisos.csv")
            val registro = RegistroAvisos(archivo, maximoBytes = 200, ahora = { java.util.Date(0) })
            registro.anotar("e1", 0.9f, "resultado", "fallido: a,b\nc")
            val lineas = archivo.readLines()
            assertEquals("hora,id_evento,confianza,accion,detalle", lineas[0])
            assertEquals(5, lineas[1].split(",").size)
            repeat(5) { registro.anotar("e$it", 0.5f, "omitido", "x".repeat(50)) }
            assertTrue(java.io.File(directorio, "avisos.1.csv").exists())
            assertTrue(archivo.length() < 400)
        } finally {
            directorio.deleteRecursively()
        }
    }

    @Test
    fun mensajeDemoMarcadoYSinDatosSensibles() {
        val texto = MensajesDemo.defecto(0.93f, "2026-12-01 10:00:00")
        assertTrue(texto.startsWith("[DEMO"))
        assertTrue(texto.contains("0.93"))
        assertTrue(MensajesDemo.describir(ResultadoEnvio.Fallido("x")).contains("No se considera entregado"))
    }
}
