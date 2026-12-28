package es.iot.azulejos.inspeccion

import android.content.Context
import com.google.gson.JsonParser
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter

/** Clasificador DEMO de recortes. Usar siempre desde un único hilo. */
class ClasificadorAzulejos private constructor(private val interprete: Interpreter) : Closeable {
    private val entrada = ByteBuffer.allocateDirect(TAMANO_ENTRADA * 4).order(ByteOrder.nativeOrder())
    private val salida = Array(1) { FloatArray(2) }

    fun clasificar(tensor: FloatArray): Prediccion {
        require(tensor.size == TAMANO_ENTRADA) { "Tensor de entrada con tamaño inesperado" }
        entrada.rewind()
        entrada.asFloatBuffer().put(tensor)
        interprete.run(entrada, salida)
        return Prediccion.desdeProbabilidades(salida[0][0], salida[0][1])
    }

    override fun close() = interprete.close()

    companion object {
        const val MODELO = "clasificador_azulejos.tflite"
        const val CONTRATO = "contrato.json"
        private const val TAMANO_ENTRADA = Preprocesado.LADO * Preprocesado.LADO * 3

        fun abrir(context: Context): ClasificadorAzulejos {
            val bytes = context.assets.open(MODELO).use { it.readBytes() }
            val contrato = context.assets.open(CONTRATO).use {
                JsonParser.parseReader(it.reader()).asJsonObject
            }
            check(sha256(bytes) == contrato["sha256"].asString) { "El modelo no coincide con su contrato" }
            val buffer = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
            buffer.put(bytes).rewind()
            val interprete = Interpreter(buffer, Interpreter.Options().setNumThreads(4))
            try {
                val tensorEntrada = interprete.getInputTensor(0)
                val tensorSalida = interprete.getOutputTensor(0)
                check(
                    tensorEntrada.shape().contentEquals(intArrayOf(1, Preprocesado.LADO, Preprocesado.LADO, 3)) &&
                        tensorEntrada.dataType() == DataType.FLOAT32 &&
                        tensorSalida.shape().contentEquals(intArrayOf(1, 2)) &&
                        tensorSalida.dataType() == DataType.FLOAT32
                ) { "Formas del modelo distintas del contrato" }
            } catch (error: Exception) {
                interprete.close()
                throw error
            }
            return ClasificadorAzulejos(interprete)
        }

        private fun sha256(bytes: ByteArray): String =
            MessageDigest.getInstance("SHA-256").digest(bytes)
                .joinToString("") { (it.toInt() and 0xFF).toString(16).padStart(2, '0') }
    }
}
