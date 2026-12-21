// audiocap: захватывает весь звук системы на macOS 13+ через ScreenCaptureKit
// и пишет его в stdout как PCM: моно, 16 кГц, int16 little-endian.
// Нужно разрешение «Запись экрана и системного звука».

import Foundation
import ScreenCaptureKit
import CoreMedia
import AVFoundation

final class Capturer: NSObject, SCStreamOutput, SCStreamDelegate {
    var stream: SCStream?
    let out = FileHandle.standardOutput
    let audioQueue = DispatchQueue(label: "audiocap.audio")
    let videoQueue = DispatchQueue(label: "audiocap.video")

    func start() async throws {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        guard let display = content.displays.first else {
            throw NSError(domain: "audiocap", code: 1, userInfo: [NSLocalizedDescriptionKey: "no display"])
        }
        let filter = SCContentFilter(display: display, excludingWindows: [])
        let cfg = SCStreamConfiguration()
        cfg.capturesAudio = true
        cfg.excludesCurrentProcessAudio = true
        cfg.sampleRate = 16000
        cfg.channelCount = 1
        // Видео нам не нужно: делаем его крошечным и редким.
        cfg.width = 2
        cfg.height = 2
        cfg.minimumFrameInterval = CMTime(value: 1, timescale: 1)

        let s = SCStream(filter: filter, configuration: cfg, delegate: self)
        try s.addStreamOutput(self, type: .audio, sampleHandlerQueue: audioQueue)
        try s.addStreamOutput(self, type: .screen, sampleHandlerQueue: videoQueue)
        try await s.startCapture()
        stream = s
        FileHandle.standardError.write("STARTED\n".data(using: .utf8)!)
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio, sampleBuffer.isValid else { return }

        var isFloat = true
        if let fd = CMSampleBufferGetFormatDescription(sampleBuffer),
           let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(fd)?.pointee {
            isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        }

        var abl = AudioBufferList()
        var block: CMBlockBuffer?
        let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: &abl,
            bufferListSize: MemoryLayout<AudioBufferList>.size,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: 0,
            blockBufferOut: &block)
        guard status == noErr, let raw = abl.mBuffers.mData else { return }
        let bytes = Int(abl.mBuffers.mDataByteSize)

        if isFloat {
            let n = bytes / 4
            let f = raw.bindMemory(to: Float.self, capacity: n)
            var pcm = [Int16](repeating: 0, count: n)
            for i in 0..<n {
                pcm[i] = Int16(max(-1.0, min(1.0, f[i])) * 32767.0)
            }
            pcm.withUnsafeBytes { out.write(Data($0)) }
        } else {
            out.write(Data(bytes: raw, count: bytes))
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        FileHandle.standardError.write("STOPPED \(error.localizedDescription)\n".data(using: .utf8)!)
        exit(2)
    }
}

signal(SIGPIPE, SIG_DFL)  // программа закрылась -> выходим и мы
let capturer = Capturer()
Task {
    do {
        try await capturer.start()
    } catch {
        FileHandle.standardError.write("PERMISSION or start error: \(error.localizedDescription)\n".data(using: .utf8)!)
        exit(3)
    }
}
dispatchMain()
