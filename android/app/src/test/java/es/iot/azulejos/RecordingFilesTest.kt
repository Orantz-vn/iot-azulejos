package es.iot.azulejos

import java.io.File
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class RecordingFilesTest {
    @get:Rule val temporary = TemporaryFolder()

    @Test fun onlySuccessfulFinalizationsAreListedWithSeparateMetadata() {
        val store = RecordingFiles(temporary.newFolder())
        val pending = store.create()
        pending.writeBytes(byteArrayOf(1, 2, 3))
        assertTrue(store.list().isEmpty())
        val result = store.publish(pending, """{"quality":"FHD"}""")
        assertNull(result.metadataError)
        assertEquals(listOf(result.video), store.list())
        assertEquals("""{"quality":"FHD"}""", store.metadataFor(result.video).readText())
        assertFalse(pending.exists())
        store.delete(result.video)
        assertTrue(store.list().isEmpty())
        assertFalse(store.metadataFor(result.video).exists())
    }

    @Test fun failureCleansOnlyItsOwnPartialAndNamesAreUnique() {
        val store = RecordingFiles(temporary.newFolder())
        val first = store.create()
        val second = store.create()
        assertNotEquals(first.name, second.name)
        first.writeText("bad")
        second.writeText("good")
        val good = store.publish(second, "{}").video
        store.discard(first)
        assertFalse(first.exists())
        assertTrue(good.exists())
        assertEquals(listOf(good), store.list())
    }

    @Test fun metadataFailureDoesNotDiscardSuccessfullyFinalizedVideo() {
        val store = RecordingFiles(temporary.newFolder())
        val partial = store.create().apply { writeText("valid") }
        val expected = File(partial.parentFile, partial.name.removePrefix(".pending-"))
        store.metadataFor(expected).mkdir()
        val result = store.publish(partial, "{}")
        assertNotNull(result.metadataError)
        assertEquals("valid", result.video.readText())
        assertEquals(listOf(result.video), store.list())
    }

    @Test fun emptyOrForeignFilesCannotBePublishedOrDeleted() {
        val store = RecordingFiles(temporary.newFolder())
        val empty = store.create()
        assertThrows(java.io.IOException::class.java) { store.publish(empty, "{}") }
        val foreign = temporary.newFile("outside.mp4")
        foreign.writeText("keep")
        assertThrows(IllegalArgumentException::class.java) { store.delete(foreign) }
        assertThrows(IllegalArgumentException::class.java) { store.discard(foreign) }
        assertThrows(IllegalArgumentException::class.java) { store.publish(foreign, "{}") }
        assertEquals("keep", foreign.readText())
    }

    @Test fun interruptedPartialsAreNotPublishedOrSilentlyDeleted() {
        val directory = temporary.newFolder()
        val partial = RecordingFiles(directory).create().apply { writeText("unknown") }
        val reopened = RecordingFiles(directory)
        assertTrue(reopened.list().isEmpty())
        assertEquals(listOf(partial), reopened.interrupted())
        reopened.discard(partial)
        assertTrue(reopened.interrupted().isEmpty())
    }

    @Test fun publicationCollisionPreservesBothFiles() {
        val directory = temporary.newFolder()
        val store = RecordingFiles(directory)
        val partial = store.create().apply { writeText("new valid video") }
        val existing = File(directory, partial.name.removePrefix(".pending-"))
        existing.writeText("previous valid video")
        assertThrows(java.io.IOException::class.java) { store.publish(partial, "{}") }
        assertEquals("new valid video", partial.readText())
        assertEquals("previous valid video", existing.readText())
    }

    @Test fun directoryErrorsAreNotReportedAsAnEmptyList() {
        val directory = temporary.newFolder()
        val store = RecordingFiles(directory)
        assertTrue(directory.delete())
        directory.writeText("not a directory")
        assertThrows(java.io.IOException::class.java) { store.list() }
        assertThrows(java.io.IOException::class.java) { store.interrupted() }
        assertThrows(java.io.IOException::class.java) { RecordingFiles(directory) }
    }

    @Test fun deletionFailureIsExplicitAndDoesNotDeleteOtherVideos() {
        val directory = temporary.newFolder()
        val store = RecordingFiles(directory)
        val blocked = File(directory, ".pending-blocked.mp4").apply { mkdir() }
        File(blocked, "child").writeText("blocks directory deletion")
        assertThrows(java.io.IOException::class.java) { store.discard(blocked) }
        val good = store.create().apply { writeText("valid") }
        val video = store.publish(good, "{}").video
        store.metadataFor(video).delete()
        store.metadataFor(video).mkdir()
        File(store.metadataFor(video), "child").writeText("blocks deletion")
        assertThrows(java.io.IOException::class.java) { store.delete(video) }
        assertTrue(store.metadataFor(video).exists())
        store.discard(store.create())
        assertThrows(java.io.IOException::class.java) { store.delete(video) }
        File(store.metadataFor(video), "child").delete()
        store.delete(video) // A missing video is harmless once its sidecar can be deleted.
        assertFalse(store.metadataFor(video).exists())
    }
}
