import Foundation
import Vision
import CoreImage
import ImageIO
import UniformTypeIdentifiers
let args=CommandLine.arguments
if args.count != 3 { fputs("usage: cutout input output\n",stderr); exit(2) }
let src=URL(fileURLWithPath:args[1]), dst=URL(fileURLWithPath:args[2])
guard let source=CGImageSourceCreateWithURL(src as CFURL,nil), let cg=CGImageSourceCreateImageAtIndex(source,0,nil) else {fputs("image read failed\n",stderr);exit(1)}
let handler=VNImageRequestHandler(cgImage:cg)
let req=VNGenerateForegroundInstanceMaskRequest()
do {
 try handler.perform([req]); guard let obs=req.results?.first else {fputs("no subject\n",stderr);exit(1)}
 let mask=try obs.generateScaledMaskForImage(forInstances:obs.allInstances,from:handler)
 let image=CIImage(cgImage:cg), maskImage=CIImage(cvPixelBuffer:mask)
 let filter=CIFilter(name:"CIBlendWithMask")!; filter.setValue(image,forKey:kCIInputImageKey); filter.setValue(CIImage(color:.clear).cropped(to:image.extent),forKey:kCIInputBackgroundImageKey); filter.setValue(maskImage,forKey:kCIInputMaskImageKey)
 let context=CIContext();guard let out=filter.outputImage,let result=context.createCGImage(out,from:image.extent), let dest=CGImageDestinationCreateWithURL(dst as CFURL,UTType.png.identifier as CFString,1,nil) else {exit(1)}
 CGImageDestinationAddImage(dest,result,nil);if !CGImageDestinationFinalize(dest){exit(1)}
} catch { fputs("\(error)\n",stderr);exit(1) }
