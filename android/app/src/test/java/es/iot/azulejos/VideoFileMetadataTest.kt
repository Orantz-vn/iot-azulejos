package es.iot.azulejos

import org.junit.Assert.*
import org.junit.Test

class VideoFileMetadataTest {
    @Test fun parsesEncodedDimensionsAndRotationWithoutSwappingAxes() {
        val metadata = VideoFileMetadata.fromValues("1920", "1080", "90")
        assertEquals(1920, metadata.width)
        assertEquals(1080, metadata.height)
        assertEquals(90, metadata.rotation)
        assertNull(metadata.warning)
    }

    @Test fun missingOrInvalidValuesRemainUnknownWithAnExplicitWarning() {
        val metadata = VideoFileMetadata.fromValues(null, "invalid", "45")
        assertNull(metadata.width)
        assertNull(metadata.height)
        assertNull(metadata.rotation)
        assertNotNull(metadata.warning)
    }

    @Test fun nonPositiveAndOverflowDimensionsAreRejected() {
        for (value in listOf("0", "-1", "999999999999999999999")) {
            val metadata = VideoFileMetadata.fromValues(value, value, "0")
            assertNull(metadata.width)
            assertNull(metadata.height)
            assertEquals(0, metadata.rotation)
            assertNotNull(metadata.warning)
        }
    }

    @Test fun allDocumentedRotationsAreAcceptedAndKnownValuesArePreserved() {
        for (rotation in listOf(0, 90, 180, 270)) {
            val metadata = VideoFileMetadata.fromValues("1280", null, rotation.toString())
            assertEquals(1280, metadata.width)
            assertNull(metadata.height)
            assertEquals(rotation, metadata.rotation)
            assertNotNull(metadata.warning)
        }
    }
}
