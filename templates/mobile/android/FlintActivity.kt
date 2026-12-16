package com.flint.engine

import android.app.NativeActivity
import android.content.Context
import android.graphics.Color
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Build
import android.os.Bundle
import android.text.InputType
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.view.inputmethod.BaseInputConnection
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputConnection
import android.view.inputmethod.InputMethodManager
import android.widget.FrameLayout
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat

/**
 * Production Android `NativeActivity` host scaffold for Flint Engine v5/v6 Pure-Mojo apps.
 *
 * Bridges Android platform callbacks directly to the `@export` C-ABI symbols defined in
 * `src/flint/platform/android_window.mojo`:
 *   - `flint_android_on_window_insets_ime(ime_height_px: Int32, ime_visible: Int32)`
 *   - `flint_android_on_audio_focus_change(focus_change: Int32)`
 *   - `flint_android_on_ime_text_commit(utf8_ptr: UInt64, byte_len: Int32)`
 *   - `flint_android_on_ime_delete_backward(count: Int32)`
 *
 * Note: `ANativeActivity_onCreate` is exported directly from `libflint_app.so` and invoked by
 * Android's `NativeActivity` base class on startup.
 */
open class FlintActivity : NativeActivity() {

    private var audioManager: AudioManager? = null
    private var audioFocusRequest: AudioFocusRequest? = null
    private var hasAudioFocus: Boolean = false
    private lateinit var imeInputView: FlintImeInputView

    private val audioFocusChangeListener = AudioManager.OnAudioFocusChangeListener { focusChange ->
        if (focusChange == AudioManager.AUDIOFOCUS_LOSS) {
            hasAudioFocus = false
        } else if (focusChange == AudioManager.AUDIOFOCUS_GAIN) {
            hasAudioFocus = true
        }
        // Matches `ANDROID_AUDIOFOCUS_GAIN` (+1), `LOSS` (-1), `LOSS_TRANSIENT` (-2),
        // and `LOSS_TRANSIENT_CAN_DUCK` (-3) in `src/flint/platform/android_window.mojo`.
        flint_android_on_audio_focus_change(focusChange)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Edge-to-edge rendering so `SafeAreaInsets` and `WindowInsetsCompat.Type.ime()` report exact pixel bounds.
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        configureImmersiveBars()

        audioManager = getSystemService(Context.AUDIO_SERVICE) as? AudioManager

        // Attach transparent invisible IME proxy view so soft keyboards deliver UTF-8 commits & backspace
        // cleanly without stealing touch events from the NativeActivity Vulkan surface.
        imeInputView = FlintImeInputView(this).apply {
            isFocusable = true
            isFocusableInTouchMode = true
            setBackgroundColor(Color.TRANSPARENT)
        }
        val params = FrameLayout.LayoutParams(1, 1)
        addContentView(imeInputView, params)

        // Propagate live soft-keyboard IME inset height (px) & visibility via WindowInsetsCompat.
        val decorView = window.decorView
        ViewCompat.setOnApplyWindowInsetsListener(decorView) { view, insets ->
            val imeInsets = insets.getInsets(WindowInsetsCompat.Type.ime())
            val imeVisible = insets.isVisible(WindowInsetsCompat.Type.ime())
            val imeHeightPx = imeInsets.bottom.coerceAtLeast(0)
            flint_android_on_window_insets_ime(imeHeightPx, if (imeVisible) 1 else 0)
            ViewCompat.onApplyWindowInsets(view, insets)
        }
        ViewCompat.requestApplyInsets(decorView)
    }

    override fun onResume() {
        super.onResume()
        configureImmersiveBars()
        requestEngineAudioFocus()
    }

    override fun onPause() {
        abandonEngineAudioFocus()
        super.onPause()
    }

    override fun onDestroy() {
        abandonEngineAudioFocus()
        ViewCompat.setOnApplyWindowInsetsListener(window.decorView, null)
        super.onDestroy()
    }

    /** Called via JNI or game UI when an editable `text_input` / `text_area` gains focus. */
    fun showSoftKeyboard(inputType: Int = InputType.TYPE_CLASS_TEXT) {
        runOnUiThread {
            imeInputView.requestedInputType = inputType
            imeInputView.requestFocus()
            val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
            imm?.showSoftInput(imeInputView, InputMethodManager.SHOW_IMPLICIT)
        }
    }

    /** Called via JNI or game UI when text editing ends. */
    fun hideSoftKeyboard() {
        runOnUiThread {
            val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
            imm?.hideSoftInputFromWindow(imeInputView.windowToken, 0)
            imeInputView.clearFocus()
        }
    }

    private fun configureImmersiveBars() {
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        controller.hide(WindowInsetsCompat.Type.statusBars() or WindowInsetsCompat.Type.navigationBars())
    }

    private fun requestEngineAudioFocus() {
        val am = audioManager ?: return
        if (hasAudioFocus) return
        val granted = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val attrs = AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_GAME)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build()
            val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
                .setAudioAttributes(attrs)
                .setAcceptsDelayedFocusGain(true)
                .setOnAudioFocusChangeListener(audioFocusChangeListener)
                .build()
            audioFocusRequest = req
            am.requestAudioFocus(req) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
        } else {
            @Suppress("DEPRECATION")
            am.requestAudioFocus(
                audioFocusChangeListener,
                AudioManager.STREAM_MUSIC,
                AudioManager.AUDIOFOCUS_GAIN
            ) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
        }
        hasAudioFocus = granted
        if (granted) {
            flint_android_on_audio_focus_change(AudioManager.AUDIOFOCUS_GAIN)
        }
    }

    private fun abandonEngineAudioFocus() {
        val am = audioManager ?: return
        if (audioFocusRequest == null && !hasAudioFocus) return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            audioFocusRequest?.let { am.abandonAudioFocusRequest(it) }
            audioFocusRequest = null
        } else {
            @Suppress("DEPRECATION")
            am.abandonAudioFocus(audioFocusChangeListener)
        }
        hasAudioFocus = false
    }

    /**
     * Lightweight `View` + `BaseInputConnection` forwarding Android IME text commits and
     * backspace deletions directly to Flint's lock-free Android bridge ring buffer.
     */
    private class FlintImeInputView(context: Context) : View(context) {
        var requestedInputType: Int = InputType.TYPE_CLASS_TEXT

        override fun onCheckIsTextEditor(): Boolean = true

        override fun onCreateInputConnection(outAttrs: EditorInfo): InputConnection {
            outAttrs.inputType = requestedInputType
            outAttrs.imeOptions = EditorInfo.IME_ACTION_DONE or EditorInfo.IME_FLAG_NO_EXTRACT_UI
            return object : BaseInputConnection(this, false) {
                override fun commitText(text: CharSequence?, newCursorPosition: Int): Boolean {
                    val str = text?.toString()
                    if (!str.isNullOrEmpty()) {
                        val utf8 = str.toByteArray(Charsets.UTF_8)
                        flint_android_on_ime_text_commit(utf8, utf8.size)
                    }
                    return true
                }

                override fun deleteSurroundingText(beforeLength: Int, afterLength: Int): Boolean {
                    if (beforeLength > 0) {
                        flint_android_on_ime_delete_backward(beforeLength)
                    }
                    return true
                }

                override fun sendKeyEvent(event: KeyEvent): Boolean {
                    if (event.action == KeyEvent.ACTION_DOWN) {
                        if (event.keyCode == KeyEvent.KEYCODE_DEL) {
                            flint_android_on_ime_delete_backward(1)
                            return true
                        }
                        val unicodeChar = event.unicodeChar
                        if (unicodeChar != 0 && unicodeChar >= 0x20) {
                            val utf8 = String(Character.toChars(unicodeChar)).toByteArray(Charsets.UTF_8)
                            flint_android_on_ime_text_commit(utf8, utf8.size)
                            return true
                        }
                    }
                    return super.sendKeyEvent(event)
                }
            }
        }
    }

    companion object {
        init {
            System.loadLibrary("flint_app")
        }

        // Bound directly to the `@export("Java_com_flint_engine_FlintActivity_...")` JNI
        // wrappers in `src/flint/platform/android_window.mojo` (standard JNI symbol resolution).
        @JvmStatic
        external fun flint_android_on_window_insets_ime(imeHeightPx: Int, imeVisible: Int)

        @JvmStatic
        external fun flint_android_on_audio_focus_change(focusChange: Int)

        @JvmStatic
        external fun flint_android_on_ime_text_commit(utf8Bytes: ByteArray, byteLen: Int)

        @JvmStatic
        external fun flint_android_on_ime_delete_backward(count: Int)
    }
}
