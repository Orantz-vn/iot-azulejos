package es.iot.azulejos

import android.app.Application

class RecorderApplication : Application() {
    // Application lifetime: Finalize and document copies survive Activity recreation.
    internal val session by lazy { RecordingSession(this) }
}
