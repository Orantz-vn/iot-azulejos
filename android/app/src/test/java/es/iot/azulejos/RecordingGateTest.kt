package es.iot.azulejos

import org.junit.Assert.*
import org.junit.Test

class RecordingGateTest {
    @Test fun startRequiresForegroundCameraAndNoExport() {
        val gate = RecordingGate()
        assertNull(gate.begin())
        gate.foreground = true
        assertNull(gate.begin())
        gate.cameraReady = true
        assertTrue(gate.beginExport())
        assertNull(gate.begin())
        assertFalse(gate.beginExport())
        gate.endExport()
        assertNotNull(gate.begin())
        assertFalse(gate.beginExport())
        assertNull(gate.begin())
    }

    @Test fun stopBeforeStartAndResumeRemainBlockedUntilMatchingFinalize() {
        val gate = readyGate()
        val id = gate.begin()!!
        assertTrue(gate.requestStop())
        assertFalse(gate.requestStop())
        gate.foreground = false
        gate.foreground = true
        gate.started(id)
        assertEquals(RecordingGate.Phase.STOPPING, gate.phase)
        assertNull(gate.begin())
        assertFalse(gate.finalized(id + 1))
        assertTrue(gate.finalized(id))
        assertFalse(gate.finalized(id))
        assertNotNull(gate.begin())
    }

    @Test fun normalStartStopAndStaleCallbacks() {
        val gate = readyGate()
        val first = gate.begin()!!
        gate.started(first + 1)
        assertEquals(RecordingGate.Phase.STARTING, gate.phase)
        gate.started(first)
        assertEquals(RecordingGate.Phase.RECORDING, gate.phase)
        assertTrue(gate.requestStop())
        assertTrue(gate.finalized(first))
        val second = gate.begin()!!
        gate.started(first)
        assertFalse(gate.finalized(first))
        gate.started(second)
        assertEquals(RecordingGate.Phase.RECORDING, gate.phase)
    }

    @Test fun idleStopAndBackgroundExportAreRejected() {
        val gate = RecordingGate()
        assertFalse(gate.requestStop())
        assertFalse(gate.beginExport())
        gate.foreground = true
        assertTrue(gate.beginExport())
        gate.endExport()
        assertTrue(gate.beginExport())
    }

    private fun readyGate() = RecordingGate().apply {
        foreground = true
        cameraReady = true
    }
}
