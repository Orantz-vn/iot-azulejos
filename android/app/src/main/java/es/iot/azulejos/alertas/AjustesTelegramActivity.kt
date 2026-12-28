package es.iot.azulejos.alertas

import android.os.Bundle
import android.text.InputType
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import java.util.concurrent.Executors

class AjustesTelegramActivity : ComponentActivity() {
    private lateinit var credenciales: CredencialesTelegram
    private lateinit var token: EditText
    private lateinit var chat: EditText
    private lateinit var activar: Switch
    private lateinit var estado: TextView
    private lateinit var probar: Button
    private val red = Executors.newSingleThreadExecutor()
    private val cliente = ClienteTelegram(TransporteOkHttp())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Evita capturas de pantalla mientras se escribe el token.
        window.setFlags(WindowManager.LayoutParams.FLAG_SECURE, WindowManager.LayoutParams.FLAG_SECURE)
        credenciales = CredencialesTelegram(this)
        construirUi()
        refrescar()
    }

    override fun onDestroy() {
        red.shutdownNow()
        super.onDestroy()
    }

    private fun construirUi() {
        val raiz = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(12), dp(16), dp(12))
        }
        ViewCompat.setOnApplyWindowInsetsListener(raiz) { vista, insets ->
            val barras = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            vista.setPadding(barras.left + dp(16), barras.top + dp(12), barras.right + dp(16), barras.bottom + dp(12))
            insets
        }
        raiz.addView(texto("Telegram · avisos DEMO", 20f))
        raiz.addView(texto("Solo texto marcado DEMO, sin imágenes, a un chat PRIVADO autorizado. " +
            "El token se guarda cifrado en este móvil y no se muestra de nuevo. " +
            "Desactivado por defecto."))
        token = EditText(this).apply {
            hint = "Token del bot"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO
            isSingleLine = true
        }
        chat = EditText(this).apply {
            hint = "chat_id del chat privado (número positivo)"
            inputType = InputType.TYPE_CLASS_NUMBER
            importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO
            isSingleLine = true
        }
        raiz.addView(token)
        raiz.addView(chat)
        raiz.addView(boton("Guardar credenciales") { guardar() })
        activar = Switch(this).apply {
            text = "Enviar avisos DEMO al confirmar un episodio"
            setOnCheckedChangeListener { _, marcado ->
                if (marcado && credenciales.leer() == null) {
                    isChecked = false
                    mostrar("Primero guarda token y chat_id.")
                } else {
                    credenciales.activado = marcado
                }
            }
        }
        raiz.addView(activar)
        probar = boton("Enviar mensaje de prueba DEMO") { enviarPrueba() }
        raiz.addView(probar)
        raiz.addView(boton("Borrar credenciales") {
            val mensaje = try {
                credenciales.borrar()
                "Credenciales borradas y avisos desactivados."
            } catch (error: Exception) {
                "No se pudieron borrar las credenciales (${error.javaClass.simpleName})."
            }
            refrescar()
            mostrar(mensaje)
        })
        estado = texto("")
        estado.accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        raiz.addView(estado)
        setContentView(ScrollView(this).apply { addView(raiz) })
    }

    private fun guardar() {
        val valorToken = token.text.toString().trim()
        val chatId = ValidacionTelegram.chatPrivado(chat.text.toString())
        when {
            !ValidacionTelegram.tokenValido(valorToken) -> mostrar("Formato de token no válido.")
            chatId == null -> mostrar("chat_id no válido: debe ser el número positivo de un chat privado.")
            else -> {
                try {
                    credenciales.guardar(valorToken, chatId)
                } catch (error: Exception) {
                    mostrar("No se pudo guardar de forma segura (${error.javaClass.simpleName}).")
                    return
                }
                token.text.clear()
                refrescar()
                val estadoAvisos = if (credenciales.activado) "Los avisos DEMO están ACTIVADOS."
                else "Los avisos siguen desactivados hasta que los actives."
                mostrar("Credenciales guardadas. $estadoAvisos Si pegaste el token, borra el portapapeles.")
            }
        }
    }

    private fun enviarPrueba() {
        val actuales = credenciales.leer() ?: return mostrar("Primero guarda token y chat_id.")
        probar.isEnabled = false
        mostrar("Enviando…")
        red.execute {
            val resultado = cliente.enviarTexto(actuales.token, actuales.chatId, MensajesDemo.prueba())
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                probar.isEnabled = true
                mostrar(MensajesDemo.describir(resultado))
            }
        }
    }

    private fun refrescar() {
        val actuales = credenciales.leer()
        chat.setText(actuales?.chatId?.toString().orEmpty())
        activar.isChecked = credenciales.activado
        mostrar(if (actuales == null) "Sin credenciales guardadas." else "Token guardado (oculto).")
    }

    private fun mostrar(mensaje: String) {
        estado.text = mensaje
    }

    private fun texto(valor: String, tamano: Float = 14f) = TextView(this).apply {
        text = valor
        textSize = tamano
        setPadding(0, dp(4), 0, dp(4))
    }

    private fun boton(valor: String, accion: () -> Unit) = Button(this).apply {
        text = valor
        setOnClickListener { accion() }
    }

    private fun dp(valor: Int) = (valor * resources.displayMetrics.density).toInt()
}
