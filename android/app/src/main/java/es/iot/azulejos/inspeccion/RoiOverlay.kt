package es.iot.azulejos.inspeccion

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.MotionEvent
import android.util.TypedValue
import android.view.View

/** Dibuja la ROI sobre una vista previa FIT_CENTER y permite redibujarla arrastrando. */
@SuppressLint("ViewConstructor")
class RoiOverlay(context: Context, private val alCambiar: (RoiNormalizada) -> Unit) : View(context) {
    var aspectoImagen: Float? = null
        set(valor) {
            field = valor
            invalidate()
        }
    var roi: RoiNormalizada? = null
        set(valor) {
            field = valor
            invalidate()
        }
    var editando = false
        set(valor) {
            field = valor
            inicio = null
            actual = null
            invalidate()
        }

    private var inicio: Pair<Float, Float>? = null
    private var actual: Pair<Float, Float>? = null
    private val trazo = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 4f * resources.displayMetrics.density
        color = Color.GREEN
    }
    private val velo = Paint().apply { color = Color.argb(90, 0, 0, 0) }
    private val texto = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 16f, resources.displayMetrics)
    }

    private fun contenido(): FloatArray? {
        val aspecto = aspectoImagen ?: return null
        if (width == 0 || height == 0) return null
        return GeometriaRoi.contenido(width.toFloat(), height.toFloat(), aspecto)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val (izquierda, arriba, ancho, alto) = contenido()?.toList() ?: return
        if (editando) {
            canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), velo)
            canvas.drawText("Encuadra UN azulejo con un pequeño margen", izquierda + 16f, arriba + 48f, texto)
            val a = inicio
            val b = actual
            if (a != null && b != null) {
                canvas.drawRect(minOf(a.first, b.first), minOf(a.second, b.second),
                    maxOf(a.first, b.first), maxOf(a.second, b.second), trazo)
            }
            return
        }
        roi?.let {
            canvas.drawRect(izquierda + it.izquierda * ancho, arriba + it.arriba * alto,
                izquierda + it.derecha * ancho, arriba + it.abajo * alto, trazo)
        }
    }

    override fun onTouchEvent(evento: MotionEvent): Boolean {
        if (!editando) return false
        when (evento.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                inicio = evento.x to evento.y
                actual = inicio
            }
            MotionEvent.ACTION_MOVE -> actual = evento.x to evento.y
            MotionEvent.ACTION_UP -> {
                performClick()
                val a = inicio
                val caja = contenido()
                if (a != null && caja != null) {
                    GeometriaRoi.desdeArrastre(a.first, a.second, evento.x, evento.y, caja)?.let {
                        roi = it
                        editando = false
                        alCambiar(it)
                    }
                }
                inicio = null
                actual = null
            }
            MotionEvent.ACTION_CANCEL -> {
                inicio = null
                actual = null
            }
        }
        invalidate()
        return true
    }

    override fun performClick(): Boolean = super.performClick()
}
