package es.iot.azulejos.alertas

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import androidx.core.content.edit
import java.security.GeneralSecurityException
import java.security.KeyStore
import java.security.ProviderException
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/** Token cifrado con una clave AES-GCM del Android Keystore; nunca se incluye en el APK. */
class CredencialesTelegram(context: Context) {
    data class Credenciales(val token: String, val chatId: Long)

    private val preferencias = context.getSharedPreferences("telegram_demo", Context.MODE_PRIVATE)

    var activado: Boolean
        get() = preferencias.getBoolean(ACTIVADO, false) && leer() != null
        set(valor) = preferencias.edit { putBoolean(ACTIVADO, valor) }

    fun guardar(token: String, chatId: Long) {
        require(ValidacionTelegram.tokenValido(token) && chatId > 0) { "Credenciales inválidas" }
        val cifrador = Cipher.getInstance(TRANSFORMACION).apply { init(Cipher.ENCRYPT_MODE, clave()) }
        val cifrado = cifrador.iv + cifrador.doFinal(token.toByteArray(Charsets.UTF_8))
        preferencias.edit {
            putString(TOKEN, Base64.encodeToString(cifrado, Base64.NO_WRAP))
            putLong(CHAT, chatId)
        }
    }

    fun leer(): Credenciales? {
        val guardado = preferencias.getString(TOKEN, null) ?: return null
        val chatId = preferencias.getLong(CHAT, 0L).takeIf { it > 0 } ?: return null
        return try {
            val bytes = Base64.decode(guardado, Base64.NO_WRAP)
            val cifrador = Cipher.getInstance(TRANSFORMACION).apply {
                init(Cipher.DECRYPT_MODE, clave(), GCMParameterSpec(128, bytes, 0, LONGITUD_IV))
            }
            val token = String(cifrador.doFinal(bytes, LONGITUD_IV, bytes.size - LONGITUD_IV), Charsets.UTF_8)
            Credenciales(token, chatId)
        } catch (error: GeneralSecurityException) {
            null
        } catch (error: ProviderException) {
            null
        } catch (error: IllegalArgumentException) {
            null
        }
    }

    fun borrar() {
        preferencias.edit { clear() }
        KeyStore.getInstance(ALMACEN).apply { load(null) }.deleteEntry(ALIAS)
    }

    private fun clave(): SecretKey {
        val almacen = KeyStore.getInstance(ALMACEN).apply { load(null) }
        (almacen.getKey(ALIAS, null) as? SecretKey)?.let { return it }
        val generador = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, ALMACEN)
        generador.init(
            KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build()
        )
        return generador.generateKey()
    }

    private companion object {
        const val ALMACEN = "AndroidKeyStore"
        const val ALIAS = "telegram_demo_token"
        const val TRANSFORMACION = "AES/GCM/NoPadding"
        const val LONGITUD_IV = 12
        const val ACTIVADO = "activado"
        const val TOKEN = "token_cifrado"
        const val CHAT = "chat_id"
    }
}
