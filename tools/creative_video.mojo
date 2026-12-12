"""Local LTX-Video 2B text-conditioned sampling and H.264 export."""
from std.sys import argv
from flint.assets.image import write_png
from flint.ml.ltx_dit import caption, ltx_angles, predict_velocity
from flint.ml.ltx_layers import LtxWeights, bf
from flint.ml.ltx_guide import encode_guide
from flint.ml.ltx_text import ltx_text
from flint.ml.ltx_vae import decode_video
from flint.ml.safetensors import SafeTensorWeights, write_safetensors
from flint.ml.tensor import Tensor
from flint.ml.torch_random import TorchCpuRandom
from flint.studio.mp4_muxer import write_mp4_avc1_video


struct VideoNoise(Movable):
    var rng: TorchCpuRandom
    var fixtures: List[SafeTensorWeights]
    var record: Bool
    var keys: List[String]
    var values: List[Tensor]

    def __init__(out self, seed: Int, replay: String, record: Bool) raises:
        self.rng = TorchCpuRandom(UInt32(seed))
        self.fixtures = List[SafeTensorWeights]()
        if replay:
            self.fixtures.append(SafeTensorWeights(replay, 1 << 29))
        self.record = record
        self.keys = List[String]()
        self.values = List[Tensor]()

    def draw(mut self, key: String, rows: Int) raises -> Tensor:
        if len(self.fixtures):
            return self.fixtures[0].tensor(key, [rows, 128])
        var z = Tensor.zeros([rows, 128])
        z.f = self.rng.randn(rows * 128)
        if self.record:
            self.keys.append(key.copy())
            self.values.append(z.copy())
        return z^


def main() raises:
    var args = argv()
    if len(args) < 8:
        raise Error(
            "usage: flint-creative-video MODEL_DIR PROMPT OUTPUT_DIR WIDTH HEIGHT FRAMES SEED [--dev] [--guide GRID.png STEPS] [--fps N] [--cfg SCALE] [--negative PROMPT] [--replay NOISE.safetensors | --record-noise]"
        )
    var width = Int(String(args[4]))
    var height = Int(String(args[5]))
    var frames = Int(String(args[6]))
    var seed = Int(String(args[7]))
    if (
        width < 64
        or width > 768
        or height < 64
        or height > 768
        or width % 32
        or height % 32
        or frames < 9
        or frames > 121
        or (frames - 1) % 8
        or (width // 32) * (height // 32) * ((frames - 1) // 8 + 1) > 6144
        or seed < 0
        or seed > 2147483647
    ):
        raise Error(
            "Expected dimensions 64–768 divisible by 32, 8n+1 frames from 9 to 121, up to 6144 latent tokens, and a nonnegative 31-bit seed"
        )
    var first_step = 0
    var guide = Tensor()
    var replay = String("")
    var fps = 12
    var cfg = Float32(1)
    var cfg_supplied = False
    var negative = String("")
    var dev = False
    var record = False
    var arg = 8
    if len(args) == 9 and not String(args[8]).startswith("--"):
        replay = String(args[8])
        arg += 1
    while arg < len(args):
        if (
            String(args[arg]) == "--guide"
            and arg + 2 < len(args)
            and not first_step
        ):
            var steps = Int(String(args[arg + 2]))
            if steps < 1 or steps > 7:
                raise Error("Motion guide denoising steps must be in 1..7")
            first_step = 8 - steps
            guide = encode_guide(
                String(args[1]), String(args[arg + 1]), frames, height, width
            )
            arg += 3
        elif String(args[arg]) == "--dev":
            dev = True
            arg += 1
        elif String(args[arg]) == "--record-noise" and not record:
            record = True
            arg += 1
        elif String(args[arg]) == "--cfg" and arg + 1 < len(args):
            cfg_supplied = True
            cfg = Float32(atof(String(args[arg + 1])))
            if not (cfg >= 1 and cfg <= 8):
                raise Error("Text guidance scale must be in 1..8")
            arg += 2
        elif String(args[arg]) == "--negative" and arg + 1 < len(args):
            negative = String(args[arg + 1])
            arg += 2
        elif String(args[arg]) == "--fps" and arg + 1 < len(args):
            fps = Int(String(args[arg + 1]))
            if fps < 1 or fps > 60:
                raise Error("Video frame rate must be in 1..60")
            arg += 2
        elif (
            String(args[arg]) == "--replay"
            and arg + 1 < len(args)
            and not replay
        ):
            replay = String(args[arg + 1])
            arg += 2
        else:
            raise Error("Invalid video worker option")
    if dev and first_step:
        raise Error("The dev sampler requires a prompt-only run")
    if dev and not cfg_supplied:
        cfg = 3
    if record and replay:
        raise Error("Select either replay or recording for the noise stream")
    if negative and cfg == 1:
        raise Error("A negative prompt requires a guidance scale above one")
    var text = ltx_text(String(args[1]), String(args[2]))
    var subdir = "/dev" if dev else ""
    var weights = LtxWeights(String(args[1]) + subdir + "/video.safetensors")
    var context = caption(weights, text)
    var unconditioned = Tensor()
    if cfg > 1:
        unconditioned = caption(weights, ltx_text(String(args[1]), negative))
    var t = (frames - 1) // 8 + 1
    var h = height // 32
    var w = width // 32
    var angles = ltx_angles(t, h, w, fps)
    var stream = VideoNoise(seed, replay, record)
    var z = stream.draw("initial", t * h * w)
    var sigmas: List[Float32] = [
        1,
        0.99375,
        0.9875,
        0.98125,
        0.975,
        0.909375,
        0.725,
        0.421875,
        0,
    ]
    if dev:
        # The checkpoint uses a 40-step linear-quadratic rectified-flow schedule.
        sigmas = List[Float32]()
        for i in range(41):
            var x = Float64(i) / 20
            var noise = 0.025 * x
            if i >= 20:
                var u = x - 1
                noise = 0.025 + 0.025 * u + 0.95 * u * u
            sigmas.append(Float32(1 - noise))
    for j in range(len(z.f)):
        z.f[j] = bf(z.f[j])
        if first_step:
            var sigma = sigmas[first_step]
            z.f[j] = bf(bf(sigma * z.f[j]) + bf((1 - sigma) * guide.f[j]))
    var steps = len(sigmas) - 1
    for i in range(first_step, steps):
        var v = predict_velocity(weights, z, context, angles, sigmas[i])
        if cfg > 1:
            var base = predict_velocity(weights, z, unconditioned, angles, sigmas[i])
            for j in range(len(v.f)):
                v.f[j] = bf(base.f[j] + bf(cfg * bf(v.f[j] - base.f[j])))
        if dev:
            var dt = sigmas[i] - sigmas[i + 1]
            for j in range(len(z.f)):
                z.f[j] -= dt * v.f[j]
        else:
            var n = stream.draw("noise." + String(i), t * h * w)
            for j in range(len(z.f)):
                var fresh = bf(n.f[j]) if i == first_step else n.f[j]
                z.f[j] = (z.f[j] - sigmas[i] * v.f[j]) * (
                    1 - sigmas[i + 1]
                ) + sigmas[i + 1] * fresh
        print("Denoising step", i - first_step + 1, "of", steps - first_step)
    var n = stream.draw("decode", t * h * w)
    for j in range(len(z.f)):
        z.f[j] = z.f[j] * 0.975 + n.f[j] * 0.025
    var images = decode_video(weights, z, t, h, w)
    var dir = String(args[3])
    if record:
        write_safetensors(dir + "/noise.safetensors", stream.keys, stream.values)
    var cover = images[0].copy()
    if not write_png(dir + "/preview.png", cover, width, height, False):
        raise Error("Could not save video preview")
    var pcm = List[Int16]()
    if not write_mp4_avc1_video(
        dir + "/movie.mp4", images, width, height, fps, pcm, 22050, False
    )[0]:
        raise Error("Could not encode video")
