package es.iot.azulejos.inspeccion

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class GestorEpisodiosTest {
    private val defecto = Prediccion(Clase.DEFECTUOSO, 0.9f, 0.9f)
    private val bueno = Prediccion(Clase.BUENO, 0.9f, 0.1f)
    private val dudosa = Prediccion(Clase.DEFECTUOSO, 0.6f, 0.6f)
    private var contador = 0
    private val gestor = GestorEpisodios(nuevoId = { "e${++contador}" })

    @Test
    fun confirmaTrasTresDefectosYEmiteUnaSolaVez() {
        assertNull(gestor.actualizar(defecto))
        assertNull(gestor.actualizar(defecto))
        val evento = gestor.actualizar(defecto)
        assertEquals("e1", evento!!.id)
        assertTrue(gestor.episodioActivo)
        repeat(5) { assertNull(gestor.actualizar(defecto)) }
    }

    @Test
    fun bajaConfianzaRompeLaRacha() {
        gestor.actualizar(defecto)
        gestor.actualizar(defecto)
        gestor.actualizar(dudosa)
        assertNull(gestor.actualizar(defecto))
        assertNull(gestor.actualizar(defecto))
        assertNotNull(gestor.actualizar(defecto))
    }

    @Test
    fun claseOpuestaRompeLaRacha() {
        gestor.actualizar(defecto)
        gestor.actualizar(defecto)
        gestor.actualizar(bueno)
        assertNull(gestor.actualizar(defecto))
        assertFalse(gestor.episodioActivo)
    }

    @Test
    fun tresBuenosRearmanYPermitenOtroEpisodio() {
        repeat(3) { gestor.actualizar(defecto) }
        repeat(2) { gestor.actualizar(bueno) }
        assertTrue(gestor.episodioActivo)
        gestor.actualizar(bueno)
        assertFalse(gestor.episodioActivo)
        repeat(2) { gestor.actualizar(defecto) }
        assertEquals("e2", gestor.actualizar(defecto)!!.id)
    }

    @Test
    fun errorRompeRachasSinRearmar() {
        repeat(3) { gestor.actualizar(defecto) }
        repeat(2) { gestor.actualizar(bueno) }
        gestor.informarError()
        gestor.actualizar(bueno)
        assertTrue(gestor.episodioActivo)
    }

    @Test
    fun prediccionDesdeProbabilidades() {
        val p = Prediccion.desdeProbabilidades(0.3f, 0.7f)
        assertEquals(Clase.DEFECTUOSO, p.clase)
        assertEquals(0.7f, p.confianza, 0f)
        assertEquals(Clase.BUENO, Prediccion.desdeProbabilidades(0.51f, 0.49f).clase)
        assertThrows(IllegalArgumentException::class.java) { Prediccion.desdeProbabilidades(Float.NaN, 0.5f) }
        assertThrows(IllegalArgumentException::class.java) { Prediccion.desdeProbabilidades(-0.1f, 1.1f) }
        assertEquals(1f, Prediccion.desdeProbabilidades(0f, 1.00001f).probDefectuoso, 0f)
    }

    @Test
    fun configuracionInvalidaSeRechaza() {
        assertThrows(IllegalArgumentException::class.java) { ConfiguracionEpisodios(prediccionesDefecto = 0) }
        assertThrows(IllegalArgumentException::class.java) { ConfiguracionEpisodios(confianzaMinima = 1.5f) }
    }
}
