import Foundation
import RealityKit
@main struct Reconstruction {
 static func main() async throws {
  guard CommandLine.arguments.count == 3 else { print("usage: reconstruct <input-directory> <output.usdz>"); return }
  guard PhotogrammetrySession.isSupported else { print("Object Capture unsupported on this Mac"); return }
  let input = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory:true)
  let output = URL(fileURLWithPath: CommandLine.arguments[2])
  var cfg = PhotogrammetrySession.Configuration()
  cfg.sampleOrdering = .unordered
  cfg.featureSensitivity = .high
  let session = try PhotogrammetrySession(input:input, configuration:cfg)
  try session.process(requests:[.modelFile(url:output,detail:.preview)])
  var requestFailed = false
  do { for try await event in session.outputs {
    print(event); fflush(stdout)
    if case .requestError(_, _) = event { requestFailed = true }
    if case .processingComplete = event { break }
  } }
  catch { print("Object Capture error: \(error)"); throw error }
  if requestFailed { throw NSError(domain:"AutoGenialObjectCapture", code:1, userInfo:[NSLocalizedDescriptionKey:"Reconstruction request failed; no valid model was produced."]) }
 }
}
