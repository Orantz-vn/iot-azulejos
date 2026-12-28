package es.iot.azulejos.inspeccion

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round

/** ROI en fracciones [0, 1] de la imagen ya girada a su orientación de visualización. */
data class RoiNormalizada(
    val izquierda: Float,
    val arriba: Float,
    val derecha: Float,
    val abajo: Float,
) {
    init {
        require(
            izquierda.isFinite() && arriba.isFinite() && derecha.isFinite() && abajo.isFinite() &&
                0f <= izquierda && izquierda < derecha && derecha <= 1f &&
                0f <= arriba && arriba < abajo && abajo <= 1f
        ) { "ROI fuera de límites" }
    }

    fun enPixeles(ancho: Int, alto: Int): RectPixeles {
        require(ancho > 0 && alto > 0) { "Imagen vacía" }
        val x0 = floor(izquierda * ancho).toInt().coerceIn(0, ancho - 1)
        val y0 = floor(arriba * alto).toInt().coerceIn(0, alto - 1)
        val x1 = ceil(derecha * ancho).toInt().coerceIn(x0 + 1, ancho)
        val y1 = ceil(abajo * alto).toInt().coerceIn(y0 + 1, alto)
        return RectPixeles(x0, y0, x1 - x0, y1 - y0)
    }
}

data class RectPixeles(val x: Int, val y: Int, val ancho: Int, val alto: Int)

object GeometriaRoi {
    const val FRACCION_MINIMA = 0.05f

    /** Rectángulo donde FIT_CENTER dibuja una imagen de aspecto ancho/alto dentro de la vista. */
    fun contenido(anchoVista: Float, altoVista: Float, aspectoImagen: Float): FloatArray {
        require(anchoVista > 0f && altoVista > 0f && aspectoImagen > 0f)
        val (ancho, alto) = if (anchoVista / altoVista > aspectoImagen) {
            altoVista * aspectoImagen to altoVista
        } else {
            anchoVista to anchoVista / aspectoImagen
        }
        val izquierda = (anchoVista - ancho) / 2f
        val arriba = (altoVista - alto) / 2f
        return floatArrayOf(izquierda, arriba, ancho, alto)
    }

    /** Convierte un arrastre en la vista a ROI normalizada; null si es demasiado pequeña. */
    fun desdeArrastre(
        x0: Float, y0: Float, x1: Float, y1: Float, contenido: FloatArray,
    ): RoiNormalizada? {
        val (izquierda, arriba, ancho, alto) = contenido.toList()
        fun nx(x: Float) = ((x - izquierda) / ancho).coerceIn(0f, 1f)
        fun ny(y: Float) = ((y - arriba) / alto).coerceIn(0f, 1f)
        val l = min(nx(x0), nx(x1))
        val r = max(nx(x0), nx(x1))
        val t = min(ny(y0), ny(y1))
        val b = max(ny(y0), ny(y1))
        if (r - l < FRACCION_MINIMA || b - t < FRACCION_MINIMA) return null
        return RoiNormalizada(l, t, r, b)
    }
}

/**
 * Replica src/dataset/recortes.py: letterbox centrado con relleno 114 y cv2.INTER_AREA
 * (pesos por área al reducir; interpolación de OpenCV para INTER_AREA al ampliar).
 */
object Preprocesado {
    const val LADO = 224
    const val RELLENO = 114f

    private class Muestreo(val indices: Array<IntArray>, val pesos: Array<FloatArray>)

    private fun muestreo(origen: Int, destino: Int, area: Boolean): Muestreo {
        val escala = origen.toDouble() / destino
        val indices = Array(destino) { IntArray(0) }
        val pesos = Array(destino) { FloatArray(0) }
        for (d in 0 until destino) {
            if (area) {
                val a = d * escala
                val b = (d + 1) * escala
                val i0 = floor(a).toInt()
                val i1 = min(origen, ceil(b - 1e-9).toInt())
                indices[d] = IntArray(i1 - i0) { i0 + it }
                pesos[d] = FloatArray(i1 - i0) {
                    val i = i0 + it
                    ((min(b, i + 1.0) - max(a, i.toDouble())) / escala).toFloat()
                }
            } else {
                var s = floor(d * escala).toInt()
                var f = (d + 1) - (s + 1) / escala
                f = if (f <= 0) 0.0 else f - floor(f)
                if (s >= origen - 1) {
                    s = origen - 1
                    f = 0.0
                }
                indices[d] = intArrayOf(s, min(s + 1, origen - 1))
                pesos[d] = floatArrayOf((1 - f).toFloat(), f.toFloat())
            }
        }
        return Muestreo(indices, pesos)
    }

    /** Píxeles ARGB (fila a fila) a tensor NHWC RGB float32 en rango 0..255. */
    fun letterbox(pixeles: IntArray, ancho: Int, alto: Int, lado: Int = LADO): FloatArray {
        require(ancho > 0 && alto > 0 && pixeles.size == ancho * alto) { "Recorte inválido" }
        val escala = lado.toDouble() / max(ancho, alto)
        // round() de Kotlin redondea al par, igual que round() de Python.
        val nuevoAncho = max(1, round(ancho * escala).toInt()).coerceAtMost(lado)
        val nuevoAlto = max(1, round(alto * escala).toInt()).coerceAtMost(lado)
        val desplX = (lado - nuevoAncho) / 2
        val desplY = (lado - nuevoAlto) / 2
        // OpenCV solo usa pesos por área si ambos ejes se reducen o mantienen.
        val area = ancho >= nuevoAncho && alto >= nuevoAlto
        val mx = muestreo(ancho, nuevoAncho, area)
        val my = muestreo(alto, nuevoAlto, area)

        val horizontal = FloatArray(alto * nuevoAncho * 3)
        for (sy in 0 until alto) {
            val fila = sy * ancho
            for (x in 0 until nuevoAncho) {
                var r = 0f
                var g = 0f
                var b = 0f
                val idx = mx.indices[x]
                val w = mx.pesos[x]
                for (k in idx.indices) {
                    val p = pixeles[fila + idx[k]]
                    r += w[k] * ((p shr 16) and 0xFF)
                    g += w[k] * ((p shr 8) and 0xFF)
                    b += w[k] * (p and 0xFF)
                }
                val destino = (sy * nuevoAncho + x) * 3
                horizontal[destino] = r
                horizontal[destino + 1] = g
                horizontal[destino + 2] = b
            }
        }

        val salida = FloatArray(lado * lado * 3) { RELLENO }
        for (y in 0 until nuevoAlto) {
            val idx = my.indices[y]
            val w = my.pesos[y]
            for (x in 0 until nuevoAncho) {
                val destino = ((desplY + y) * lado + desplX + x) * 3
                for (c in 0 until 3) {
                    var suma = 0f
                    for (k in idx.indices) suma += w[k] * horizontal[(idx[k] * nuevoAncho + x) * 3 + c]
                    salida[destino + c] = suma.coerceIn(0f, 255f)
                }
            }
        }
        return salida
    }
}
