package es.iot.azulejos

/**
 * Coordina en el hilo principal la posesión de cámara de una pantalla y descarta
 * callbacks asíncronos obsoletos al pausar, navegar o reintentar.
 */
internal class CameraBindGate {
    var active = false
        private set
    var binding = false
        private set
    var bound = false
        private set
    var failed = false
        private set
    private var generation = 0L

    fun canBind(): Boolean = active && !binding && !bound && !failed

    fun enter() {
        if (!active) {
            active = true
            failed = false
        }
    }

    /** Cede la cámara e invalida cualquier apertura asíncrona pendiente. */
    fun leave(): Boolean {
        val hadCamera = bound || binding
        active = false
        binding = false
        bound = false
        generation++
        return hadCamera
    }

    /** Limpia el estado de fallo o vinculación previa para forzar un nuevo intento explícito. */
    fun prepareRetry() {
        binding = false
        bound = false
        failed = false
        generation++
    }

    fun beginBind(forceRetry: Boolean = false): Long? {
        if (!active) return null
        if (forceRetry) prepareRetry()
        if (!canBind()) return null
        binding = true
        return ++generation
    }

    fun isCurrent(request: Long): Boolean = active && binding && request == generation

    fun completeBind(request: Long): Boolean {
        if (!isCurrent(request)) return false
        binding = false
        bound = true
        return true
    }

    fun failBind(request: Long): Boolean {
        if (!isCurrent(request)) return false
        binding = false
        bound = false
        failed = true
        return true
    }

    fun onCameraError() {
        if (!active) return
        binding = false
        bound = false
        failed = true
        generation++
    }
}
