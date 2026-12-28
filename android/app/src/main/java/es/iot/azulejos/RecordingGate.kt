package es.iot.azulejos

/** Access only from the main thread. A stop request is not a finalization. */
internal class RecordingGate {
    enum class Phase { IDLE, STARTING, RECORDING, STOPPING }

    var foreground = false
    var cameraReady = false
    var exporting = false
        private set
    var phase = Phase.IDLE
        private set
    private var sequence = 0L
    private var active: Long? = null

    fun begin(): Long? {
        if (!foreground || !cameraReady || exporting || phase != Phase.IDLE) return null
        return (++sequence).also {
            active = it
            phase = Phase.STARTING
        }
    }

    fun started(id: Long) {
        if (active == id && phase == Phase.STARTING) phase = Phase.RECORDING
    }

    fun requestStop(): Boolean {
        if (phase != Phase.STARTING && phase != Phase.RECORDING) return false
        phase = Phase.STOPPING
        return true
    }

    fun finalized(id: Long): Boolean {
        if (active != id) return false
        active = null
        phase = Phase.IDLE
        return true
    }

    fun beginExport(): Boolean {
        if (!foreground || exporting || phase != Phase.IDLE) return false
        exporting = true
        return true
    }

    fun endExport() {
        exporting = false
    }
}
