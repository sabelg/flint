"""Per-speaker animation state and the interface for an optional inference provider."""
from flint.ecs.world import Resource
from flint.anim.facial_clip import A2fClip

struct A2fEntityStreamState(Copyable, Movable):
    """Per-entity isolated `Audio2Face` streaming state (audio ring, dual-EMA filters,
    BVLS temporal priors, and live saccade clock) so concurrent speakers never cross-contaminate."""
    var su1: List[Float32]
    var su2: List[Float32]
    var sl1: List[Float32]
    var sl2: List[Float32]
    var started: Bool
    var live: Float32
    var sbuf: List[Float32]
    var sbase: Int
    var snext: Int
    var skin_prev: List[Float32]
    var tongue_prev: List[Float32]
    var frames_inferred: Int
    var total_samples_pushed: Int

    def __init__(out self, skin_k: Int = 0, tongue_k: Int = 0):
        self.su1 = List[Float32]()
        self.su2 = List[Float32]()
        self.sl1 = List[Float32]()
        self.sl2 = List[Float32]()
        self.started = False
        self.live = Float32(0.0)
        self.sbuf = List[Float32]()
        self.sbase = 0
        self.snext = 0
        self.skin_prev = List[Float32](length=max(0, skin_k), fill=Float32(0.0))
        self.tongue_prev = List[Float32](length=max(0, tongue_k), fill=Float32(0.0))
        self.frames_inferred = 0
        self.total_samples_pushed = 0

    def __init__(out self, *, copy: Self):
        self.su1 = copy.su1.copy()
        self.su2 = copy.su2.copy()
        self.sl1 = copy.sl1.copy()
        self.sl2 = copy.sl2.copy()
        self.started = copy.started
        self.live = copy.live
        self.sbuf = copy.sbuf.copy()
        self.sbase = copy.sbase
        self.snext = copy.snext
        self.skin_prev = copy.skin_prev.copy()
        self.tongue_prev = copy.tongue_prev.copy()
        self.frames_inferred = copy.frames_inferred
        self.total_samples_pushed = copy.total_samples_pushed

    def reset(mut self, skin_k: Int = 0, tongue_k: Int = 0):
        self.su1.clear()
        self.su2.clear()
        self.sl1.clear()
        self.sl2.clear()
        self.started = False
        self.live = Float32(0.0)
        self.sbuf.clear()
        self.sbase = 0
        self.snext = 0
        self.skin_prev = List[Float32](length=max(0, skin_k), fill=Float32(0.0))
        self.tongue_prev = List[Float32](length=max(0, tongue_k), fill=Float32(0.0))
        self.frames_inferred = 0
        self.total_samples_pushed = 0

trait FacialStreamModel(Resource):
    @staticmethod
    def load(dir: String, gpu: Bool, fps: Int, batch: Int) raises -> Self: ...
    def stream_info(self) -> Tuple[String, List[String], Int, Int]: ...
    def stream_reset(mut self): ...
    def infer(mut self, mut state: A2fEntityStreamState, pcm: List[Float32], finish: Bool) raises -> A2fClip: ...
