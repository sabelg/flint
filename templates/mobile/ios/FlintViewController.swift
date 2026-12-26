import AVFAudio
import QuartzCore
import UIKit

/// Production iOS UIKit / `UIWindowScene` / `CAMetalLayer` / `UIKeyInput` + `UITextInput` host
/// scaffold bridging directly to `src/flint/platform/ios_window.mojo` (`FlintIosAppDelegate` &
/// `FlintIosMetalView` responders and MoltenVK `VK_EXT_metal_surface`).
///
/// The compiled Pure-Mojo static/dynamic engine library exposes the ObjC runtime bridge
/// (`FlintIosAppDelegate`, `FlintIosMetalView`) and non-blocking C-ABI hooks (`flint_ios_main`,
/// `flint_ios_tick`, drawable resize, IME, keyboard height, and audio interruption).
@_silgen_name("flint_ios_main")
private func flint_ios_main(_ metalLayerPtr: UnsafeMutableRawPointer?)

@_silgen_name("flint_ios_tick")
private func flint_ios_tick(_ timestampSec: Double)

@_silgen_name("flint_ios_on_drawable_resize")
private func flint_ios_on_drawable_resize(_ widthPx: Int32, _ heightPx: Int32, _ scale: Float)

@_silgen_name("flint_ios_on_ime_text_commit")
private func flint_ios_on_ime_text_commit(_ utf8Ptr: UnsafePointer<UInt8>?, _ byteLen: Int32)

@_silgen_name("flint_ios_on_ime_delete_backward")
private func flint_ios_on_ime_delete_backward(_ count: Int32)

@_silgen_name("flint_ios_on_keyboard_height")
private func flint_ios_on_keyboard_height(_ heightPx: Float, _ visible: Int32)

@_silgen_name("flint_ios_on_audio_interruption")
private func flint_ios_on_audio_interruption(_ began: Int32, _ shouldResume: Int32)

// MARK: - FlintMetalHostView (`CAMetalLayer` + `UIKeyInput` + `UITextInput`)

final class FlintMetalHostView: UIView, UIKeyInput, UITextInput {

    override class var layerClass: AnyClass {
        return CAMetalLayer.self
    }

    var metalLayer: CAMetalLayer {
        return layer as! CAMetalLayer
    }

    // Callbacks forwarded to Flint's Pure-Mojo `IosWindow` responder bridge.
    var onTextCommit: ((String) -> Void)?
    var onMarkedTextChanged: ((String, NSRange) -> Void)?
    var onDeleteBackward: (() -> Void)?
    var onTouchEvent: ((UITouch, UITouch.Phase, CGPoint) -> Void)?
    var onDrawableResize: ((CGSize, CGFloat) -> Void)?

    // MARK: - UITextInputTraits
    var keyboardType: UIKeyboardType = .default
    var isSecureTextEntry: Bool = false
    var autocorrectionType: UITextAutocorrectionType = .no
    var autocapitalizationType: UITextAutocapitalizationType = .none
    var spellCheckingType: UITextSpellCheckingType = .no

    // MARK: - Backing Text / Marked-Text State for `UITextInput` IME Composition
    private var backingText: String = ""
    private var markedTextRangeStorage: FlintTextRange?
    private var selectedTextRangeStorage: FlintTextRange = FlintTextRange(startOffset: 0, endOffset: 0)
    private lazy var tokenizerStorage: UITextInputStringTokenizer = UITextInputStringTokenizer(textInput: self)

    weak var inputDelegate: UITextInputDelegate?
    var markedTextStyle: [NSAttributedString.Key: Any]?

    override init(frame: CGRect) {
        super.init(frame: frame)
        configureMetalSurface()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        configureMetalSurface()
    }

    private func configureMetalSurface() {
        isMultipleTouchEnabled = true
        isUserInteractionEnabled = true
        contentScaleFactor = UIScreen.main.nativeScale
        metalLayer.contentsScale = contentScaleFactor
        metalLayer.pixelFormat = .bgra8Unorm
        metalLayer.framebufferOnly = true
        syncDrawableSize()
    }

    override var canBecomeFirstResponder: Bool {
        return true
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        syncDrawableSize()
    }

    func syncDrawableSize() {
        let scale = window?.screen.nativeScale ?? UIScreen.main.nativeScale
        contentScaleFactor = scale
        metalLayer.contentsScale = scale
        let drawableSize = CGSize(width: max(1.0, bounds.width * scale), height: max(1.0, bounds.height * scale))
        if metalLayer.drawableSize != drawableSize {
            metalLayer.drawableSize = drawableSize
            onDrawableResize?(drawableSize, scale)
        }
    }

    // MARK: - UIKeyInput

    var hasText: Bool {
        // Always return `true` so software backspace (`deleteBackward`) reaches Flint even on empty buffers.
        return true
    }

    private func replaceUtf16Range(_ lo: Int, _ hi: Int, with replacement: String) -> Int {
        let utf16 = backingText.utf16
        let count = utf16.count
        let clampedLo = max(0, min(count, lo))
        let clampedHi = max(clampedLo, min(count, hi))
        let startIdx = utf16.index(utf16.startIndex, offsetBy: clampedLo)
        let endIdx = utf16.index(utf16.startIndex, offsetBy: clampedHi)
        let prefix = String(utf16[utf16.startIndex..<startIdx]) ?? ""
        let suffix = String(utf16[endIdx..<utf16.endIndex]) ?? ""
        backingText = prefix + replacement + suffix
        return clampedLo + replacement.utf16.count
    }

    func insertText(_ text: String) {
        inputDelegate?.selectionWillChange(self)
        inputDelegate?.textWillChange(self)
        let target = markedTextRangeStorage ?? selectedTextRangeStorage
        let newCaret = replaceUtf16Range(target.startOffset, target.endOffset, with: text)
        markedTextRangeStorage = nil
        selectedTextRangeStorage = FlintTextRange(startOffset: newCaret, endOffset: newCaret)
        inputDelegate?.textDidChange(self)
        inputDelegate?.selectionDidChange(self)
        onTextCommit?(text)
    }

    func deleteBackward() {
        inputDelegate?.selectionWillChange(self)
        inputDelegate?.textWillChange(self)
        let count = backingText.utf16.count
        let lo = max(0, min(count, selectedTextRangeStorage.startOffset))
        let hi = max(lo, min(count, selectedTextRangeStorage.endOffset))
        if hi > lo {
            let newCaret = replaceUtf16Range(lo, hi, with: "")
            selectedTextRangeStorage = FlintTextRange(startOffset: newCaret, endOffset: newCaret)
        } else if lo > 0 {
            let utf16 = backingText.utf16
            let endIdx = utf16.index(utf16.startIndex, offsetBy: lo)
            let prefix = String(utf16[utf16.startIndex..<endIdx]) ?? ""
            let suffix = String(utf16[endIdx..<utf16.endIndex]) ?? ""
            var trimmed = prefix
            if !trimmed.isEmpty {
                trimmed.removeLast()
            }
            backingText = trimmed + suffix
            let newCaret = trimmed.utf16.count
            selectedTextRangeStorage = FlintTextRange(startOffset: newCaret, endOffset: newCaret)
        }
        markedTextRangeStorage = nil
        inputDelegate?.textDidChange(self)
        inputDelegate?.selectionDidChange(self)
        onDeleteBackward?()
    }

    // MARK: - UITextInput (CJK / Dead-Key IME Composition Support)

    var beginningOfDocument: UITextPosition { FlintTextPosition(offset: 0) }
    var endOfDocument: UITextPosition { FlintTextPosition(offset: backingText.utf16.count) }

    var selectedTextRange: UITextRange? {
        get { selectedTextRangeStorage }
        set {
            if let r = newValue as? FlintTextRange {
                let count = backingText.utf16.count
                let lo = max(0, min(count, r.startOffset))
                let hi = max(lo, min(count, r.endOffset))
                inputDelegate?.selectionWillChange(self)
                selectedTextRangeStorage = FlintTextRange(startOffset: lo, endOffset: hi)
                inputDelegate?.selectionDidChange(self)
            }
        }
    }

    var markedTextRange: UITextRange? { markedTextRangeStorage }
    var tokenizer: UITextInputTokenizer { tokenizerStorage }

    func text(in range: UITextRange) -> String? {
        guard let r = range as? FlintTextRange else { return nil }
        let utf16 = backingText.utf16
        let lo = max(0, min(utf16.count, r.startOffset))
        let hi = max(lo, min(utf16.count, r.endOffset))
        let startIdx = utf16.index(utf16.startIndex, offsetBy: lo)
        let endIdx = utf16.index(utf16.startIndex, offsetBy: hi)
        return String(utf16[startIdx..<endIdx])
    }

    func replace(_ range: UITextRange, withText text: String) {
        guard let r = range as? FlintTextRange else { return }
        inputDelegate?.selectionWillChange(self)
        inputDelegate?.textWillChange(self)
        let newCaret = replaceUtf16Range(r.startOffset, r.endOffset, with: text)
        markedTextRangeStorage = nil
        selectedTextRangeStorage = FlintTextRange(startOffset: newCaret, endOffset: newCaret)
        inputDelegate?.textDidChange(self)
        inputDelegate?.selectionDidChange(self)
        onTextCommit?(text)
    }

    func setMarkedText(_ markedText: String?, selectedRange: NSRange) {
        let text = markedText ?? ""
        inputDelegate?.selectionWillChange(self)
        inputDelegate?.textWillChange(self)
        let target = markedTextRangeStorage ?? selectedTextRangeStorage
        let startOffset = max(0, min(backingText.utf16.count, target.startOffset))
        let endOffset = replaceUtf16Range(target.startOffset, target.endOffset, with: text)
        if text.isEmpty {
            markedTextRangeStorage = nil
            selectedTextRangeStorage = FlintTextRange(startOffset: startOffset, endOffset: startOffset)
        } else {
            markedTextRangeStorage = FlintTextRange(startOffset: startOffset, endOffset: endOffset)
            let textLen = text.utf16.count
            let selLoc = selectedRange.location == NSNotFound ? textLen : max(0, min(textLen, selectedRange.location))
            let selEnd = max(selLoc, min(textLen, selLoc + selectedRange.length))
            selectedTextRangeStorage = FlintTextRange(startOffset: startOffset + selLoc, endOffset: startOffset + selEnd)
        }
        inputDelegate?.textDidChange(self)
        inputDelegate?.selectionDidChange(self)
        onMarkedTextChanged?(text, selectedRange)
    }

    func unmarkText() {
        inputDelegate?.selectionWillChange(self)
        inputDelegate?.textWillChange(self)
        markedTextRangeStorage = nil
        let count = backingText.utf16.count
        let lo = max(0, min(count, selectedTextRangeStorage.startOffset))
        let hi = max(lo, min(count, selectedTextRangeStorage.endOffset))
        selectedTextRangeStorage = FlintTextRange(startOffset: lo, endOffset: hi)
        inputDelegate?.textDidChange(self)
        inputDelegate?.selectionDidChange(self)
        onMarkedTextChanged?("", NSRange(location: 0, length: 0))
    }

    func textRange(from fromPosition: UITextPosition, to toPosition: UITextPosition) -> UITextRange? {
        guard let a = fromPosition as? FlintTextPosition, let b = toPosition as? FlintTextPosition else { return nil }
        return FlintTextRange(startOffset: min(a.offset, b.offset), endOffset: max(a.offset, b.offset))
    }

    func position(from position: UITextPosition, offset: Int) -> UITextPosition? {
        guard let p = position as? FlintTextPosition else { return nil }
        let next = p.offset + offset
        guard next >= 0 && next <= backingText.utf16.count else { return nil }
        return FlintTextPosition(offset: next)
    }

    func position(from position: UITextPosition, in direction: UITextLayoutDirection, offset: Int) -> UITextPosition? {
        let delta = (direction == .left || direction == .up) ? -offset : offset
        return self.position(from: position, offset: delta)
    }

    func compare(_ position: UITextPosition, to other: UITextPosition) -> ComparisonResult {
        guard let a = position as? FlintTextPosition, let b = other as? FlintTextPosition else { return .orderedSame }
        if a.offset < b.offset { return .orderedAscending }
        if a.offset > b.offset { return .orderedDescending }
        return .orderedSame
    }

    func offset(from: UITextPosition, to toPosition: UITextPosition) -> Int {
        guard let a = from as? FlintTextPosition, let b = toPosition as? FlintTextPosition else { return 0 }
        return b.offset - a.offset
    }

    func position(within range: UITextRange, farthestIn direction: UITextLayoutDirection) -> UITextPosition? {
        guard let r = range as? FlintTextRange else { return nil }
        return (direction == .left || direction == .up)
            ? FlintTextPosition(offset: r.startOffset)
            : FlintTextPosition(offset: r.endOffset)
    }

    func characterRange(byExtending position: UITextPosition, in direction: UITextLayoutDirection) -> UITextRange? {
        guard let p = position as? FlintTextPosition else { return nil }
        return FlintTextRange(startOffset: p.offset, endOffset: p.offset)
    }

    func baseWritingDirection(for position: UITextPosition, in direction: UITextStorageDirection) -> NSWritingDirection {
        return .natural
    }

    func setBaseWritingDirection(_ writingDirection: NSWritingDirection, for range: UITextRange) {}

    func firstRect(for range: UITextRange) -> CGRect { CGRect(x: 0, y: 0, width: 1, height: 18) }
    func caretRect(for position: UITextPosition) -> CGRect { CGRect(x: 0, y: 0, width: 2, height: 18) }
    func selectionRects(for range: UITextRange) -> [UITextSelectionRect] { [] }
    func closestPosition(to point: CGPoint) -> UITextPosition? { endOfDocument }
    func closestPosition(to point: CGPoint, within range: UITextRange) -> UITextPosition? { endOfDocument }
    func characterRange(at point: CGPoint) -> UITextRange? { nil }

    // MARK: - Multi-Touch Responder Forwarding

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        forwardTouches(touches, phase: .began)
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        forwardTouches(touches, phase: .moved)
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        forwardTouches(touches, phase: .ended)
    }

    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        forwardTouches(touches, phase: .cancelled)
    }

    private func forwardTouches(_ touches: Set<UITouch>, phase: UITouch.Phase) {
        let scale = contentScaleFactor
        for touch in touches {
            let pt = touch.location(in: self)
            onTouchEvent?(touch, phase, CGPoint(x: pt.x * scale, y: pt.y * scale))
        }
    }
}

private final class FlintTextPosition: UITextPosition {
    let offset: Int
    init(offset: Int) { self.offset = offset }
}

private final class FlintTextRange: UITextRange {
    let startOffset: Int
    let endOffset: Int
    init(startOffset: Int, endOffset: Int) {
        self.startOffset = startOffset
        self.endOffset = endOffset
    }
    override var start: UITextPosition { FlintTextPosition(offset: startOffset) }
    override var end: UITextPosition { FlintTextPosition(offset: endOffset) }
    override var isEmpty: Bool { startOffset == endOffset }
}

// MARK: - Weak DisplayLink Proxy (breaks CADisplayLink -> target strong retain cycle)

private final class WeakDisplayLinkProxy: NSObject {
    weak var target: FlintViewController?

    init(target: FlintViewController) {
        self.target = target
        super.init()
    }

    @objc func onTick(_ link: CADisplayLink) {
        target?.onDisplayLinkTick(link)
    }
}

// MARK: - FlintViewController (`CADisplayLink` ProMotion + Keyboard + `AVAudioSession` Interruption)

final class FlintViewController: UIViewController {

    private var metalView: FlintMetalHostView {
        return view as! FlintMetalHostView
    }

    private var displayLink: CADisplayLink?
    private var engineBooted: Bool = false

    override var prefersStatusBarHidden: Bool { true }
    override var prefersHomeIndicatorAutoHidden: Bool { true }
    override var preferredScreenEdgesDeferringSystemGestures: UIRectEdge { .all }

    override func loadView() {
        let frame = UIScreen.main.bounds
        let hostView = FlintMetalHostView(frame: frame)
        hostView.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        view = hostView
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        wireMetalViewCallbacks()
        configureAudioSession()
        registerNotifications()
        startDisplayLink()
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        startDisplayLink()
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        metalView.syncDrawableSize()
        if !engineBooted {
            engineBooted = true
            let rawLayer = Unmanaged.passUnretained(metalView.metalLayer).toOpaque()
            flint_ios_main(rawLayer)
        }
    }

    override func viewDidDisappear(_ animated: Bool) {
        super.viewDidDisappear(animated)
        stopDisplayLink()
    }

    override func viewSafeAreaInsetsDidChange() {
        super.viewSafeAreaInsetsDidChange()
        metalView.syncDrawableSize()
    }

    deinit {
        stopDisplayLink()
        NotificationCenter.default.removeObserver(self)
    }

    private func wireMetalViewCallbacks() {
        metalView.onDrawableResize = { drawableSize, scale in
            let w = Int32(max(1.0, drawableSize.width.rounded()))
            let h = Int32(max(1.0, drawableSize.height.rounded()))
            flint_ios_on_drawable_resize(w, h, Float(scale))
        }
        metalView.onTextCommit = { text in
            let utf8 = Array(text.utf8)
            guard !utf8.isEmpty else { return }
            utf8.withUnsafeBufferPointer { buf in
                flint_ios_on_ime_text_commit(buf.baseAddress, Int32(buf.count))
            }
        }
        metalView.onDeleteBackward = {
            flint_ios_on_ime_delete_backward(1)
        }
    }

    private func configureAudioSession() {
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playback, mode: .default, options: [.mixWithOthers])
            try session.setActive(true)
        } catch {
            NSLog("FlintViewController: AVAudioSession setup failed: \(error.localizedDescription)")
        }
    }

    private func registerNotifications() {
        let center = NotificationCenter.default
        center.addObserver(
            self,
            selector: #selector(handleAudioSessionInterruption(_:)),
            name: AVAudioSession.interruptionNotification,
            object: AVAudioSession.sharedInstance()
        )
        center.addObserver(
            self,
            selector: #selector(handleKeyboardFrameChange(_:)),
            name: UIResponder.keyboardWillChangeFrameNotification,
            object: nil
        )
    }

    private func startDisplayLink() {
        guard displayLink == nil else { return }
        let proxy = WeakDisplayLinkProxy(target: self)
        let link = CADisplayLink(target: proxy, selector: #selector(WeakDisplayLinkProxy.onTick(_:)))
        if #available(iOS 15.0, *) {
            let maxFps = Float(UIScreen.main.maximumFramesPerSecond)
            link.preferredFrameRateRange = CAFrameRateRange(
                minimum: min(60.0, maxFps),
                maximum: maxFps,
                preferred: maxFps
            )
        } else {
            link.preferredFramesPerSecond = UIScreen.main.maximumFramesPerSecond
        }
        link.add(to: .main, forMode: .common)
        displayLink = link
    }

    private func stopDisplayLink() {
        displayLink?.invalidate()
        displayLink = nil
    }

    fileprivate func onDisplayLinkTick(_ link: CADisplayLink) {
        guard engineBooted else { return }
        flint_ios_tick(link.timestamp)
    }

    @objc private func handleAudioSessionInterruption(_ notification: Notification) {
        guard
            let userInfo = notification.userInfo,
            let rawType = userInfo[AVAudioSessionInterruptionTypeKey] as? UInt,
            let type = AVAudioSession.InterruptionType(rawValue: rawType)
        else { return }

        let session = AVAudioSession.sharedInstance()
        switch type {
        case .began:
            try? session.setActive(false)
            flint_ios_on_audio_interruption(1, 0)
        case .ended:
            let rawOpts = (userInfo[AVAudioSessionInterruptionOptionKey] as? UInt) ?? 0
            let options = AVAudioSession.InterruptionOptions(rawValue: rawOpts)
            let shouldResume = options.contains(.shouldResume)
            if shouldResume {
                try? session.setActive(true)
            }
            flint_ios_on_audio_interruption(0, shouldResume ? 1 : 0)
        @unknown default:
            break
        }
    }

    @objc private func handleKeyboardFrameChange(_ notification: Notification) {
        guard
            let userInfo = notification.userInfo,
            let frameValue = userInfo[UIResponder.keyboardFrameEndUserInfoKey] as? NSValue
        else { return }
        let kbFrame = frameValue.cgRectValue
        let intersection = view.bounds.intersection(view.convert(kbFrame, from: nil))
        let heightPx = Float(max(0.0, intersection.height * metalView.contentScaleFactor))
        flint_ios_on_keyboard_height(heightPx, heightPx > 0.5 ? 1 : 0)
    }
}

// MARK: - Modern `UIWindowScene` / `UIWindowSceneDelegate` Host

final class FlintSceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?

    func scene(
        _ scene: UIScene,
        willConnectTo session: UISceneSession,
        options connectionOptions: UIScene.ConnectionOptions
    ) {
        guard let windowScene = scene as? UIWindowScene else { return }
        let win = UIWindow(windowScene: windowScene)
        win.rootViewController = FlintViewController()
        win.makeKeyAndVisible()
        window = win
    }
}
