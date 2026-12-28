package es.iot.azulejos.inspeccion

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraInfo
import androidx.camera.core.CameraSelector
import androidx.camera.core.CameraState
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCase
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import es.iot.azulejos.CameraBindGate
import es.iot.azulejos.alertas.AjustesTelegramActivity
import es.iot.azulejos.alertas.ClienteTelegram
import es.iot.azulejos.alertas.ControlAvisos
import es.iot.azulejos.alertas.CredencialesTelegram
import es.iot.azulejos.alertas.MensajesDemo
import es.iot.azulejos.alertas.RegistroAvisos
import es.iot.azulejos.alertas.ResultadoEnvio
import es.iot.azulejos.alertas.TransporteOkHttp
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/** Inspección DEMO: cámara -> ROI -> clasificador -> episodios -> aviso de texto opcional. */
class InspectionActivity : ComponentActivity() {
    private lateinit var preview: PreviewView
    private lateinit var overlay: RoiOverlay
    private lateinit var miniatura: ImageView
    private lateinit var estado: TextView
    private lateinit var detalle: TextView
    private lateinit var avisos: TextView
    private lateinit var botonInspeccion: Button
    private lateinit var botonRoi: Button
    private lateinit var credenciales: CredencialesTelegram

    private val analisis: ExecutorService = Executors.newSingleThreadExecutor()
    private val red: ExecutorService = Executors.newSingleThreadExecutor()
    private val cliente = ClienteTelegram(TransporteOkHttp())

    // Solo se usan desde el hilo de análisis.
    private var clasificador: ClasificadorAzulejos? = null
    private var errorModelo: String? = null
    private var gestor = GestorEpisodios()
    private val controlAvisos = ControlAvisos(reloj = { SystemClock.elapsedRealtime() })
    private var dimensiones: Pair<Int, Int>? = null

    @Volatile private var roi: RoiNormalizada? = null
    @Volatile private var inspeccionando = false
    @Volatile private var ultimoAnalisis = 0L
    @Volatile private var ultimoFotograma = 0L
    private var proveedor: ProcessCameraProvider? = null
    private var casosPropios: Array<UseCase> = emptyArray()
    private var infoCamara: CameraInfo? = null
    private val controlCamara = CameraBindGate()
    private var camaraLista = false
    private var reintentandoCamara = false
    private lateinit var registro: RegistroAvisos
    private val vigilante = Handler(Looper.getMainLooper())
    private val comprobarFotogramas = object : Runnable {
        override fun run() {
            if (!inspeccionando) return
            val ahora = SystemClock.elapsedRealtime()
            if (ahora - ultimoFotograma > SIN_DATOS_MS) {
                estado.text = "SIN DATOS DE CÁMARA"
                estado.setTextColor(Color.rgb(176, 0, 32))
                detalle.text = "No llegan fotogramas: no significa pieza buena."
                analisis.execute { gestor.informarError() }
            } else if (ahora - ultimoAnalisis > SIN_DATOS_MS) {
                estado.setTextColor(Color.rgb(176, 0, 32))
            }
            vigilante.postDelayed(this, 1_000)
        }
    }

    private val permisoCamara = registerForActivityResult(ActivityResultContracts.RequestPermission()) {
        if (it) {
            vincularCamara(reintento = true)
        } else {
            estado.text = "Permiso de cámara denegado: sin inspección."
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // La vista previa muestra la línea: evitar capturas y miniaturas en recientes.
        window.setFlags(WindowManager.LayoutParams.FLAG_SECURE, WindowManager.LayoutParams.FLAG_SECURE)
        credenciales = CredencialesTelegram(this)
        registro = RegistroAvisos(File(filesDir, "avisos.csv"))
        roi = cargarRoi()
        construirUi()
        analisis.execute {
            try {
                clasificador = ClasificadorAzulejos.abrir(this)
                publicar { detalle.text = "Modelo DEMO cargado. Ajusta la ROI y pulsa Inspeccionar." }
            } catch (error: Exception) {
                Log.e(TAG, "No se pudo cargar el modelo", error)
                errorModelo = "Modelo no disponible (${error.javaClass.simpleName}): sin inspección."
                publicar { detalle.text = errorModelo }
            }
        }
        if (!tienePermiso()) permisoCamara.launch(Manifest.permission.CAMERA)
    }

    override fun onPause() {
        detenerInspeccion()
        liberarCamara()
        super.onPause()
    }

    override fun onDestroy() {
        liberarCamara()
        analisis.execute {
            clasificador?.close()
            clasificador = null
        }
        analisis.shutdown()
        red.shutdown()
        super.onDestroy()
    }

    private fun tienePermiso() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun construirUi() {
        val raiz = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(8), dp(8), dp(8), dp(8))
        }
        ViewCompat.setOnApplyWindowInsetsListener(raiz) { vista, insets ->
            val barras = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            vista.setPadding(barras.left + dp(8), barras.top + dp(8), barras.right + dp(8), barras.bottom + dp(8))
            insets
        }
        raiz.addView(TextView(this).apply {
            text = "DEMO – modelo NO validado. No usar para operar la línea."
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.rgb(176, 0, 32))
            gravity = Gravity.CENTER
            textSize = 16f
            setPadding(dp(6), dp(6), dp(6), dp(6))
        })
        val camara = FrameLayout(this)
        preview = PreviewView(this).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FIT_CENTER
        }
        overlay = RoiOverlay(this) { nueva ->
            roi = nueva
            guardarRoi(nueva)
            botonRoi.text = "Ajustar ROI"
            // Una ROI nueva es otra fuente: el episodio anterior no aplica.
            analisis.execute { gestor = GestorEpisodios() }
        }.also { it.roi = roi }
        camara.addView(preview, FrameLayout.LayoutParams(-1, -1))
        camara.addView(overlay, FrameLayout.LayoutParams(-1, -1))
        raiz.addView(camara, LinearLayout.LayoutParams(-1, 0, 1f))

        val fila = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
        miniatura = ImageView(this).apply {
            contentDescription = "Recorte que recibe el modelo"
            setBackgroundColor(Color.rgb(114, 114, 114))
        }
        estado = TextView(this).apply {
            textSize = 20f
            setPadding(dp(8), 0, 0, 0)
            text = "Detenido"
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        }
        fila.addView(miniatura, LinearLayout.LayoutParams(dp(88), dp(88)))
        fila.addView(estado, LinearLayout.LayoutParams(0, -2, 1f))
        raiz.addView(fila)
        detalle = TextView(this).apply { text = "Cargando modelo…" }
        avisos = TextView(this).apply { text = "Telegram: ${if (credenciales.activado) "activado" else "desactivado"}" }
        raiz.addView(detalle)
        raiz.addView(avisos)

        val botones = LinearLayout(this)
        botonInspeccion = boton("Inspeccionar") {
            if (inspeccionando) detenerInspeccion() else iniciarInspeccion()
        }
        botonRoi = boton("Ajustar ROI") {
            if (inspeccionando) detenerInspeccion()
            overlay.editando = !overlay.editando
            botonRoi.text = if (overlay.editando) "Cancelar ROI" else "Ajustar ROI"
        }
        botones.addView(botonInspeccion, LinearLayout.LayoutParams(0, -2, 1f))
        botones.addView(botonRoi, LinearLayout.LayoutParams(0, -2, 1f))
        botones.addView(boton("Telegram") {
            startActivity(Intent(this, AjustesTelegramActivity::class.java))
        }, LinearLayout.LayoutParams(0, -2, 1f))
        raiz.addView(botones)
        setContentView(raiz)
    }

    override fun onResume() {
        super.onResume()
        avisos.text = "Telegram: ${if (credenciales.activado) "activado (solo texto DEMO)" else "desactivado"}"
        controlCamara.enter()
        if (tienePermiso()) vincularCamara()
    }

    private fun iniciarInspeccion() {
        if (!tienePermiso()) {
            estado.text = "Permiso de cámara requerido: sin inspección"
            permisoCamara.launch(Manifest.permission.CAMERA)
            return
        }
        if (!camaraLista) {
            if (controlCamara.binding) {
                estado.text = "Preparando cámara… vuelve a pulsar Inspeccionar"
            } else {
                reintentandoCamara = true
                estado.text = "Reintentando cámara… sin inspección"
                vincularCamara(reintento = true)
            }
            return
        }
        if (roi == null) {
            estado.text = "Sin ROI: sin inspección"
            return
        }
        overlay.editando = false
        botonRoi.text = "Ajustar ROI"
        ultimoAnalisis = SystemClock.elapsedRealtime()
        ultimoFotograma = ultimoAnalisis
        inspeccionando = true
        botonInspeccion.text = "Detener"
        estado.text = "Inspeccionando…"
        vigilante.removeCallbacks(comprobarFotogramas)
        vigilante.postDelayed(comprobarFotogramas, 1_000)
    }

    private fun detenerInspeccion() {
        val estaba = inspeccionando
        inspeccionando = false
        vigilante.removeCallbacks(comprobarFotogramas)
        botonInspeccion.text = "Inspeccionar"
        if (estaba) {
            estado.text = "Detenido (no significa pieza buena)"
            // Una pausa rompe la continuidad entre fotogramas.
            analisis.execute { gestor.interrumpirRachas() }
        }
    }

    private fun desvincularCasosPropios(instanciaProveedor: ProcessCameraProvider? = proveedor) {
        infoCamara?.cameraState?.removeObservers(this)
        infoCamara = null
        val propios = casosPropios
        casosPropios = emptyArray()
        propios.filterIsInstance<ImageAnalysis>().forEach { it.clearAnalyzer() }
        if (propios.isNotEmpty()) {
            instanciaProveedor?.unbind(*propios)
        }
    }

    private fun liberarCamara() {
        controlCamara.leave()
        reintentandoCamara = false
        camaraLista = false
        desvincularCasosPropios()
    }

    private fun vincularCamara(reintento: Boolean = false) {
        if (!tienePermiso()) return
        if (reintento) desvincularCasosPropios()
        val solicitud = controlCamara.beginBind(forceRetry = reintento) ?: return
        val futuro = ProcessCameraProvider.getInstance(this)
        futuro.addListener({
            if (!controlCamara.isCurrent(solicitud)) return@addListener
            var vista: Preview? = null
            var caso: ImageAnalysis? = null
            try {
                val proveedor = futuro.get().also { this.proveedor = it }
                val resolucion = ResolutionSelector.Builder()
                    .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                    .build()
                vista = Preview.Builder().setResolutionSelector(resolucion).build().also {
                    it.setSurfaceProvider(preview.surfaceProvider)
                }
                caso = ImageAnalysis.Builder()
                    .setResolutionSelector(
                        ResolutionSelector.Builder()
                            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                            .setResolutionStrategy(
                                ResolutionStrategy(
                                    Size(1280, 960),
                                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER,
                                )
                            )
                            .build()
                    )
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                    .also { it.setAnalyzer(analisis, ::analizar) }
                // Solo los casos de uso propios: la pantalla de grabación gestiona los suyos.
                desvincularCasosPropios(proveedor)
                camaraLista = false
                val camara = proveedor.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, vista, caso)
                if (!controlCamara.completeBind(solicitud)) {
                    caso.clearAnalyzer()
                    proveedor.unbind(vista, caso)
                    return@addListener
                }
                casosPropios = arrayOf(vista, caso)
                camaraLista = true
                if (reintentandoCamara && !inspeccionando) {
                    reintentandoCamara = false
                    estado.text = "Detenido"
                }
                infoCamara = camara.cameraInfo
                camara.cameraInfo.cameraState.observe(this) { estadoCamara ->
                    val fallo = estadoCamara.error
                    if (fallo == null) {
                        if (estadoCamara.type == CameraState.Type.OPEN) camaraLista = true
                    } else {
                        reintentandoCamara = false
                        camaraLista = false
                        controlCamara.onCameraError()
                        detenerInspeccion()
                        estado.text = "ERROR de cámara ${fallo.code}: sin inspección"
                    }
                }
            } catch (error: Exception) {
                reintentandoCamara = false
                caso?.clearAnalyzer()
                val fallidos = listOfNotNull(vista, caso).toTypedArray()
                if (fallidos.isNotEmpty()) this.proveedor?.unbind(*fallidos)
                controlCamara.failBind(solicitud)
                Log.e(TAG, "No se pudo preparar la cámara", error)
                camaraLista = false
                estado.text = "ERROR de cámara: sin inspección."
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analizar(imagen: ImageProxy) {
        try {
            val giro = imagen.imageInfo.rotationDegrees
            val nuevas = if (giro % 180 == 0) imagen.width to imagen.height else imagen.height to imagen.width
            if (nuevas != dimensiones) {
                dimensiones = nuevas
                publicar { overlay.aspectoImagen = nuevas.first.toFloat() / nuevas.second }
            }
            if (!inspeccionando) return
            ultimoFotograma = SystemClock.elapsedRealtime()
            val zona = roi ?: return publicar { estado.text = "Sin ROI: sin inspección" }
            val modelo = clasificador ?: run {
                gestor.informarError()
                return publicar { estado.text = errorModelo ?: "Modelo cargando: sin inspección" }
            }
            val inicio = SystemClock.elapsedRealtimeNanos()
            val vertical = girar(imagen.toBitmap(), giro)
            val rect = zona.enPixeles(vertical.width, vertical.height)
            val pixeles = IntArray(rect.ancho * rect.alto)
            vertical.getPixels(pixeles, 0, rect.ancho, rect.x, rect.y, rect.ancho, rect.alto)
            val prediccion = modelo.clasificar(Preprocesado.letterbox(pixeles, rect.ancho, rect.alto))
            val milisegundos = (SystemClock.elapsedRealtimeNanos() - inicio) / 1_000_000
            val evento = gestor.actualizar(prediccion)
            ultimoAnalisis = SystemClock.elapsedRealtime()
            val recorte = Bitmap.createBitmap(pixeles, rect.ancho, rect.alto, Bitmap.Config.ARGB_8888)
            val episodio = gestor.episodioActivo
            publicar { mostrarResultado(prediccion, milisegundos, episodio, recorte) }
            evento?.let {
                try {
                    avisar(it)
                } catch (error: Exception) {
                    anotar(it.id, it.prediccion.confianza, "resultado", "fallido: error interno")
                    publicar { avisos.text = "Episodio confirmado. Aviso no enviado: error interno." }
                }
            }
        } catch (error: Exception) {
            gestor.informarError()
            Log.e(TAG, "Inspección fallida", error)
            publicar {
                estado.text = "ERROR: inspección fallida"
                detalle.text = "${error.javaClass.simpleName}. Un fallo NO equivale a pieza buena."
            }
        } finally {
            imagen.close()
        }
    }

    private fun girar(origen: Bitmap, grados: Int): Bitmap {
        if (grados == 0) return origen
        val matriz = Matrix().apply { postRotate(grados.toFloat()) }
        return Bitmap.createBitmap(origen, 0, 0, origen.width, origen.height, matriz, true)
    }

    private fun mostrarResultado(prediccion: Prediccion, ms: Long, episodio: Boolean, recorte: Bitmap) {
        if (!inspeccionando) return
        miniatura.setImageBitmap(recorte)
        val fiable = prediccion.confianza >= ConfiguracionEpisodios().confianzaMinima
        estado.text = when {
            !fiable -> "Baja confianza"
            prediccion.clase == Clase.DEFECTUOSO -> "Posible DEFECTUOSO"
            else -> "Parece bueno"
        }
        estado.setTextColor(if (episodio) Color.rgb(176, 0, 32) else Color.DKGRAY)
        detalle.text = String.format(
            Locale.ROOT, "p(defectuoso)=%.2f · confianza %.2f · %d ms · episodio %s",
            prediccion.probDefectuoso, prediccion.confianza, ms, if (episodio) "CONFIRMADO" else "no",
        )
    }

    private fun avisar(evento: EventoDefecto) {
        val confianza = evento.prediccion.confianza
        when (val decision = controlAvisos.decidir(evento.id, credenciales.activado)) {
            is ControlAvisos.Decision.Omitir -> {
                anotar(evento.id, confianza, "omitido", decision.motivo)
                publicar { avisos.text = "Episodio confirmado. Aviso no enviado: ${decision.motivo}." }
            }
            ControlAvisos.Decision.Enviar -> {
                val actuales = credenciales.leer() ?: run {
                    anotar(evento.id, confianza, "omitido", "faltan credenciales")
                    return publicar { avisos.text = "Episodio confirmado. Aviso no enviado: faltan credenciales." }
                }
                val hora = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.ROOT).format(Date())
                val texto = MensajesDemo.defecto(confianza, hora)
                anotar(evento.id, confianza, "enviando", "texto DEMO")
                publicar { avisos.text = "Episodio confirmado. Enviando aviso DEMO…" }
                red.execute {
                    val resultado = cliente.enviarTexto(actuales.token, actuales.chatId, texto)
                    val detalle = when (resultado) {
                        ResultadoEnvio.Entregado -> "aceptado por Telegram"
                        is ResultadoEnvio.Fallido -> "fallido: ${resultado.motivo}"
                    }
                    anotar(evento.id, confianza, "resultado", detalle)
                    publicar { avisos.text = MensajesDemo.describir(resultado) }
                }
            }
        }
    }

    private fun anotar(id: String, confianza: Float, accion: String, detalle: String) {
        try {
            registro.anotar(id, confianza, accion, detalle)
        } catch (error: java.io.IOException) {
            Log.e(TAG, "No se pudo escribir el registro local de avisos")
        }
    }

    private fun publicar(accion: () -> Unit) = runOnUiThread {
        if (!isDestroyed) accion()
    }

    private fun cargarRoi(): RoiNormalizada? {
        val preferencias = getSharedPreferences(PREFERENCIAS, MODE_PRIVATE)
        if (!preferencias.contains("roi_izquierda")) return null
        return try {
            RoiNormalizada(
                preferencias.getFloat("roi_izquierda", 0f), preferencias.getFloat("roi_arriba", 0f),
                preferencias.getFloat("roi_derecha", 0f), preferencias.getFloat("roi_abajo", 0f),
            )
        } catch (error: IllegalArgumentException) {
            null
        }
    }

    private fun guardarRoi(valor: RoiNormalizada) = getSharedPreferences(PREFERENCIAS, MODE_PRIVATE).edit {
        putFloat("roi_izquierda", valor.izquierda)
        putFloat("roi_arriba", valor.arriba)
        putFloat("roi_derecha", valor.derecha)
        putFloat("roi_abajo", valor.abajo)
    }

    private fun boton(texto: String, accion: () -> Unit) = Button(this).apply {
        text = texto
        setOnClickListener { accion() }
    }

    private fun dp(valor: Int) = (valor * resources.displayMetrics.density).toInt()

    private companion object {
        const val TAG = "InspeccionDemo"
        const val PREFERENCIAS = "inspeccion"
        const val SIN_DATOS_MS = 2_000L
    }
}
