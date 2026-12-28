package es.iot.azulejos.inspeccion

import java.util.UUID

enum class Clase { BUENO, DEFECTUOSO }

data class Prediccion(val clase: Clase, val confianza: Float, val probDefectuoso: Float) {
    companion object {
        const val UMBRAL_DEFECTUOSO = 0.5f

        fun desdeProbabilidades(bueno: Float, defectuoso: Float): Prediccion {
            val rango = -TOLERANCIA..1f + TOLERANCIA
            require(bueno.isFinite() && defectuoso.isFinite() && bueno in rango && defectuoso in rango) {
                "Salida del modelo inválida"
            }
            val pBueno = bueno.coerceIn(0f, 1f)
            val pDefectuoso = defectuoso.coerceIn(0f, 1f)
            val clase = if (pDefectuoso >= UMBRAL_DEFECTUOSO) Clase.DEFECTUOSO else Clase.BUENO
            return Prediccion(clase, maxOf(pBueno, pDefectuoso), pDefectuoso)
        }

        private const val TOLERANCIA = 1e-4f
    }
}

/** Parámetros de ensayo, no calibrados (mismos valores que src/eventos_defecto.py). */
data class ConfiguracionEpisodios(
    val prediccionesDefecto: Int = 3,
    val prediccionesBuenas: Int = 3,
    val confianzaMinima: Float = 0.8f,
) {
    init {
        require(prediccionesDefecto >= 1 && prediccionesBuenas >= 1) { "Rachas deben ser positivas" }
        require(confianzaMinima.isFinite() && confianzaMinima in 0f..1f) { "Confianza fuera de 0..1" }
    }
}

data class EventoDefecto(val id: String, val prediccion: Prediccion)

/** Puerto de src/eventos_defecto.py. Un null no significa pieza buena. */
class GestorEpisodios(
    private val configuracion: ConfiguracionEpisodios = ConfiguracionEpisodios(),
    private val nuevoId: () -> String = { UUID.randomUUID().toString() },
) {
    private var rachaDefecto = 0
    private var rachaBuena = 0

    var episodioActivo = false
        private set

    fun actualizar(prediccion: Prediccion): EventoDefecto? {
        if (prediccion.confianza < configuracion.confianzaMinima) {
            interrumpirRachas()
            return null
        }
        if (prediccion.clase == Clase.DEFECTUOSO) {
            rachaBuena = 0
            if (!episodioActivo) {
                rachaDefecto++
                if (rachaDefecto >= configuracion.prediccionesDefecto) {
                    episodioActivo = true
                    interrumpirRachas()
                    return EventoDefecto(nuevoId(), prediccion)
                }
            }
        } else {
            rachaDefecto = 0
            if (episodioActivo) {
                rachaBuena++
                if (rachaBuena >= configuracion.prediccionesBuenas) {
                    episodioActivo = false
                    interrumpirRachas()
                }
            }
        }
        return null
    }

    /** Fallo de captura o inferencia: corta rachas sin rearmar el episodio. */
    fun informarError() = interrumpirRachas()

    fun interrumpirRachas() {
        rachaDefecto = 0
        rachaBuena = 0
    }
}
