package es.iot.azulejos.inspeccion

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class PreprocesadoTest {
    private fun color(r: Int, g: Int, b: Int) = (0xFF shl 24) or (r shl 16) or (g shl 8) or b

    private fun pixel(tensor: FloatArray, x: Int, y: Int, lado: Int = Preprocesado.LADO) =
        floatArrayOf(tensor[(y * lado + x) * 3], tensor[(y * lado + x) * 3 + 1], tensor[(y * lado + x) * 3 + 2])

    @Test
    fun recorteApaisadoRellenaArribaYAbajoCon114() {
        val tensor = Preprocesado.letterbox(IntArray(200 * 100) { color(10, 20, 30) }, 200, 100)
        assertEquals(224 * 224 * 3, tensor.size)
        // 200x100 -> 224x112, desplazamiento vertical 56.
        assertArrayEquals(floatArrayOf(114f, 114f, 114f), pixel(tensor, 112, 55), 0f)
        assertArrayEquals(floatArrayOf(10f, 20f, 30f), pixel(tensor, 112, 56), 1e-3f)
        assertArrayEquals(floatArrayOf(10f, 20f, 30f), pixel(tensor, 112, 167), 1e-3f)
        assertArrayEquals(floatArrayOf(114f, 114f, 114f), pixel(tensor, 112, 168), 0f)
    }
    

    @Test
    fun recorteVerticalRellenaLosLados() {
        val tensor = Preprocesado.letterbox(IntArray(50 * 100) { color(200, 0, 0) }, 50, 100)
        assertArrayEquals(floatArrayOf(114f, 114f, 114f), pixel(tensor, 55, 100), 0f)
        assertArrayEquals(floatArrayOf(200f, 0f, 0f), pixel(tensor, 56, 100), 1e-3f)
    }

    @Test
    fun reduccionPromediaPorArea() {
        val pixeles = intArrayOf(color(0, 0, 0), color(100, 100, 100), color(200, 200, 200), color(100, 100, 100))
        val tensor = Preprocesado.letterbox(pixeles, 2, 2, lado = 1)
        assertArrayEquals(floatArrayOf(100f, 100f, 100f), tensor, 1e-3f)
    }

    @Test
    fun rechazaTamanoIncoherente() {
        assertThrows(IllegalArgumentException::class.java) { Preprocesado.letterbox(IntArray(3), 2, 2) }
    }

    @Test
    fun roiSeConvierteAPixelesDentroDeLaImagen() {
        val rect = RoiNormalizada(0.25f, 0.5f, 0.75f, 1f).enPixeles(640, 480)
        assertEquals(RectPixeles(160, 240, 320, 240), rect)
    }

    @Test
    fun roiFueraDeLimitesSeRechaza() {
        assertThrows(IllegalArgumentException::class.java) { RoiNormalizada(0.5f, 0f, 0.4f, 1f) }
        assertThrows(IllegalArgumentException::class.java) { RoiNormalizada(0f, 0f, 1.1f, 1f) }
        assertThrows(IllegalArgumentException::class.java) { RoiNormalizada(Float.NaN, 0f, 1f, 1f) }
    }

    @Test
    fun contenidoFitCenterConBandasLaterales() {
        // Vista 1000x600, imagen 4:3 -> 800x600 centrada.
        assertArrayEquals(floatArrayOf(100f, 0f, 800f, 600f), GeometriaRoi.contenido(1000f, 600f, 4f / 3f), 1e-3f)
    }

    @Test
    fun arrastreSeNormalizaYRecortaAlContenido() {
        val contenido = floatArrayOf(100f, 0f, 800f, 600f)
        val roi = GeometriaRoi.desdeArrastre(900f, 450f, 50f, 150f, contenido)!!
        assertEquals(0f, roi.izquierda, 1e-6f)
        assertEquals(0.25f, roi.arriba, 1e-6f)
        assertEquals(1f, roi.derecha, 1e-6f)
        assertEquals(0.75f, roi.abajo, 1e-6f)
    }

    @Test
    fun arrastreDiminutoSeIgnora() {
        assertNull(GeometriaRoi.desdeArrastre(100f, 100f, 110f, 300f, floatArrayOf(0f, 0f, 800f, 600f)))
    }

    /**
     * Referencias generadas con src/dataset/recortes.letterbox (cv2.INTER_AREA) sobre el mismo patrón:
     * R = x*255 div (w-1), G = y*255 div (h-1), B = tablero 7x5 (0/255).
     */
    @Test
    fun paridadConLetterboxDePython() {
        for ((ancho, alto) in listOf(300 to 170, 150 to 100, 225 to 113, 180 to 250, 448 to 224)) {
            val pixeles = IntArray(ancho * alto) { i ->
                val x = i % ancho
                val y = i / ancho
                color(x * 255 / (ancho - 1), y * 255 / (alto - 1), ((x / 7 + y / 5) % 2) * 255)
            }
            val esperado = javaClass.getResourceAsStream("/paridad/letterbox_${ancho}x$alto.bin")!!
                .use { it.readBytes() }
            val obtenido = Preprocesado.letterbox(pixeles, ancho, alto)
            assertEquals(esperado.size, obtenido.size)
            var maxima = 0f
            var suma = 0.0
            for (i in obtenido.indices) {
                val diferencia = kotlin.math.abs(obtenido[i] - (esperado[i].toInt() and 0xFF))
                maxima = maxOf(maxima, diferencia)
                suma += diferencia
            }
            val media = suma / obtenido.size
            assertTrue("${ancho}x$alto: diferencia máxima $maxima", maxima <= 3f)
            assertTrue("${ancho}x$alto: diferencia media $media", media <= 0.6)
        }
    }
}
