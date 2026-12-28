package es.iot.azulejos

import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CameraBindGateTest {
    @Test
    fun handoffBetweenMainAndInspectionNeverOverlapsActiveOwners() {
        val main = CameraBindGate()
        val inspection = CameraBindGate()

        // MainActivity arranca y vincula su cámara.
        main.enter()
        val mainReq = main.beginBind()!!
        assertTrue(main.completeBind(mainReq))
        assertTrue(main.bound)

        // Al pulsar "Inspección DEMO", MainActivity cede antes de startActivity.
        assertTrue(main.leave())
        assertFalse(main.active)
        assertFalse(main.bound)
        assertFalse(main.canBind()) // render() no revincula durante onPause -> onStop.

        // InspectionActivity entra en onResume sin casos activos de MainActivity.
        inspection.enter()
        val inspReq = inspection.beginBind()!!
        assertTrue(inspection.completeBind(inspReq))
        assertTrue(inspection.bound)

        // MainActivity.onStop llega después: no tenía ya cámara ni invalida a Inspección.
        assertFalse(main.leave())
        assertTrue(inspection.bound)

        // Al pulsar Atrás, InspectionActivity.onPause libera antes de MainActivity.onStart.
        assertTrue(inspection.leave())
        assertFalse(inspection.bound)

        main.enter()
        val backReq = main.beginBind()!!
        assertTrue(main.completeBind(backReq))
        assertTrue(main.bound)
    }

    @Test
    fun leaveInvalidatesInFlightProviderCallback() {
        val gate = CameraBindGate()
        gate.enter()
        val stale = gate.beginBind()!!
        assertTrue(gate.binding)

        // El usuario navega a otra pantalla antes de que ProcessCameraProvider responda.
        assertTrue(gate.leave())
        assertFalse(gate.isCurrent(stale))
        assertFalse(gate.completeBind(stale))
        assertFalse(gate.failBind(stale))
        assertFalse(gate.bound)
    }

    @Test
    fun permissionCallbackAndOnResumeDoNotDoubleBind() {
        val gate = CameraBindGate()

        // Caso 1: callback de permiso llega antes de onResume (pantalla aún en pausa).
        assertNull(gate.beginBind(forceRetry = true))
        gate.enter()
        val first = gate.beginBind()
        assertNotNull(first)
        // Un segundo intento inmediato mientras sigue en vuelo se ignora.
        assertNull(gate.beginBind())
        assertTrue(gate.completeBind(first!!))
        assertNull(gate.beginBind())

        // Caso 2: callback llega ya en onResume; onResume posterior no duplica.
        gate.leave()
        gate.enter()
        val fromPermission = gate.beginBind(forceRetry = true)!!
        gate.enter()
        assertNull(gate.beginBind())
        assertTrue(gate.completeBind(fromPermission))
    }

    @Test
    fun bindFailureAndCameraErrorBlockAutoLoopUntilExplicitRetryOrReentry() {
        val gate = CameraBindGate()
        gate.enter()
        val attempt = gate.beginBind()!!
        assertTrue(gate.failBind(attempt))
        assertTrue(gate.failed)
        assertFalse(gate.canBind())
        assertNull(gate.beginBind())

        // Reintento explícito del usuario desbloquea un nuevo intento.
        val retry = gate.beginBind(forceRetry = true)
        assertNotNull(retry)
        assertFalse(gate.failed)
        assertTrue(gate.completeBind(retry!!))

        // Error asíncrono de CameraState invalida y bloquea hasta reintento o nueva entrada.
        gate.onCameraError()
        assertTrue(gate.failed)
        assertFalse(gate.bound)
        assertNull(gate.beginBind())

        gate.leave()
        gate.enter()
        assertFalse(gate.failed)
        assertNotNull(gate.beginBind())
    }
}
