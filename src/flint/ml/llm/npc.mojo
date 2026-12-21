"""An LLM that drives a BehaviorTree (`flint.ml.llm.npc`).

`NpcBrain` turns what an NPC perceives (a short text observation) into one of a fixed set of
BehaviorTree actions. The model sees a persona, the action list with descriptions and the
allowed targets, and must answer with exactly

    {"action": "<action name>", "target": "<target>", "say": "<one spoken line>"}

Decoding is grammar-constrained (`flint.ml.llm.constrain`), so the reply is always valid JSON
with an action and a target from the lists; there is nothing to parse defensively. The
system prompt is identical every turn, so its KV cache is reused and a decision costs only the
observation plus the reply.

`decide` returns an `NpcDecision`; `write_blackboard` stores the chosen action's index under a
blackboard key, and `build_choice_tree` makes the matching tree: a selector whose branch i is
`Sequence(BlackboardCmp(key == i), Action(actions[i].id))`. Designers can wrap those branches
with their own guards and cooldowns; the LLM only chooses, the tree still executes.
"""

from std.math import isfinite, max, min
from std.time import perf_counter_ns
from flint.ai.behavior_tree import Blackboard, BehaviorTree, BT_CMP_EQ
from flint.assets.json import parse_json
from flint.ecs.world import (
    STORAGE_TABLE,
    Component,
    Entity,
    Resource,
    World,
    comp_hash64,
)
from flint.ml.llm.tokenizer import BpeTokenizer
from flint.ml.llm.model import LlmModel
from flint.ml.llm.sample import Sampler
from flint.ml.llm.chat import ChatMessage, ChatTemplate, generate_constrained
from flint.ml.llm.constrain import JsonGrammar, GrammarMatcher


@fieldwise_init
struct NpcAction(Copyable, Movable):
    var id: Int              # the BehaviorTree action id
    var name: String         # what the model writes, e.g. "attack"
    var description: String  # one line for the prompt


struct NpcDecision(Copyable, Movable):
    var index: Int           # into NpcBrain.actions (-1 if generation ran out of tokens)
    var action_id: Int
    var action: String
    var target: String
    var say: String
    var json: String
    var tokens: Int
    var prompt_tokens: Int
    var reused_tokens: Int
    var seconds: Float64

    def __init__(out self):
        self.index = -1
        self.action_id = -1
        self.action = ""
        self.target = ""
        self.say = ""
        self.json = ""
        self.tokens = 0
        self.prompt_tokens = 0
        self.reused_tokens = 0
        self.seconds = 0


struct NpcBrain(Movable):
    var persona: String
    var actions: List[NpcAction]
    var targets: List[String]
    var max_say: Int
    var max_tokens: Int
    var memory_turns: Int
    var sampler: Sampler
    var history: List[ChatMessage]
    var grammar: JsonGrammar

    def __init__(out self, persona: String, var actions: List[NpcAction], var targets: List[String],
                 max_say: Int = 160, memory_turns: Int = 0, var sampler: Sampler = Sampler.greedy()) raises:
        self.persona = persona
        self.actions = actions^
        self.targets = targets^
        self.max_say = max_say
        self.max_tokens = 96
        self.memory_turns = memory_turns
        self.sampler = sampler^
        self.history = List[ChatMessage]()
        var names = List[String]()
        names.append("action")
        names.append("target")
        names.append("say")
        var enums = List[List[String]]()
        var an = List[String]()
        for a in self.actions:
            an.append(a.name)
        enums.append(an^)
        enums.append(self.targets.copy())
        enums.append(List[String]())
        var lens = List[Int]()
        lens.append(0)
        lens.append(0)
        lens.append(max_say)
        self.grammar = JsonGrammar.object_of_fields(names, enums, lens)

    def system_prompt(self) -> String:
        var s = self.persona + "\n\nYou control this character in a game. Each message describes what the character" \
            + " perceives right now. Decide what the character does next.\nActions:\n"
        for a in self.actions:
            s += "- " + a.name + ": " + a.description + "\n"
        s += "Targets: "
        for i in range(len(self.targets)):
            s += ("" if i == 0 else ", ") + self.targets[i]
        s += "\nReply with one JSON object only: {\"action\": \"<action>\", \"target\": \"<target>\", \"say\": " \
            + "\"<one short line the character says out loud>\"}"
        return s

    def prompt_messages(self, observation: String) -> List[ChatMessage]:
        var msgs = List[ChatMessage]()
        msgs.append(ChatMessage("system", self.system_prompt()))
        for m in self.history:
            msgs.append(m.copy())
        msgs.append(ChatMessage("user", sanitize_npc_prompt(observation, NPC_MAX_PROMPT_BYTES)))
        return msgs^

    def decide(mut self, mut model: LlmModel, mut tok: BpeTokenizer, tmpl: ChatTemplate, observation: String) raises -> NpcDecision:
        var t0 = perf_counter_ns()
        var safe_obs = sanitize_npc_prompt(observation, NPC_MAX_PROMPT_BYTES)
        var ids = tmpl.render(tok, self.prompt_messages(safe_obs), True)
        var matcher = GrammarMatcher(self.grammar.copy())
        var g = generate_constrained(model, tok, ids, self.sampler, max(1, min(NPC_MAX_TOKENS_CAP, self.max_tokens)), tmpl.stops, matcher)
        var d = NpcDecision()
        d.json = g.text
        d.tokens = len(g.tokens)
        d.prompt_tokens = g.prompt_tokens
        d.reused_tokens = g.reused_tokens
        if matcher.complete():
            var doc = parse_json(List[UInt8](g.text.as_bytes()))
            d.action = doc.text(doc.object_get(doc.root, "action"))
            d.target = doc.text(doc.object_get(doc.root, "target"))
            d.say = doc.text(doc.object_get(doc.root, "say"))
            for i in range(len(self.actions)):
                if self.actions[i].name == d.action:
                    d.index = i
                    d.action_id = self.actions[i].id
        if self.memory_turns > 0:
            self.history.append(ChatMessage("user", safe_obs))
            self.history.append(ChatMessage("assistant", g.text))
            while len(self.history) > 2 * self.memory_turns:
                _ = self.history.pop(0)
        d.seconds = Float64(perf_counter_ns() - t0) / 1e9
        return d^

    def write_blackboard(self, d: NpcDecision, mut bb: Blackboard, key: Int):
        bb.set_float(key, Float32(d.index))

    def build_choice_tree(self, bb_key: Int) -> BehaviorTree:
        """Selector over `Sequence(BlackboardCmp(bb_key == i), Action(actions[i].id))`."""
        var bt = BehaviorTree()
        _ = bt.begin_selector()
        for i in range(len(self.actions)):
            _ = bt.begin_sequence()
            _ = bt.add_blackboard_cmp(bb_key, BT_CMP_EQ, Float32(i))
            _ = bt.add_action(self.actions[i].id)
            bt.end_composite()
        bt.end_composite()
        return bt^


# ============================================================================
# Non-Blocking Async NPC Dialogue Queue (`NpcBrainQueue`)
# ============================================================================

comptime NPC_REQ_PENDING: Int = 0
comptime NPC_REQ_STREAMING: Int = 1
comptime NPC_REQ_DONE: Int = 2
comptime NPC_REQ_CANCELLED: Int = 3

comptime NPC_MAX_PROMPT_BYTES: Int = 4096
comptime NPC_MAX_TOKENS_CAP: Int = 2048
comptime NPC_MAX_ACCUM_TEXT_BYTES: Int = 16384


def _npc_strip_substring(s: String, needle: String) -> String:
    var nlen = needle.byte_length()
    var slen = s.byte_length()
    if nlen == 0 or slen < nlen:
        return s
    var out = String("")
    var i = 0
    while i < slen:
        var pos = s.find(needle, i).or_else(-1)
        if pos < 0:
            out += String(s[byte=i:slen])
            break
        if pos > i:
            out += String(s[byte=i:pos])
        i = pos + nlen
    return out^


def _npc_truncate_utf8(s: String, max_bytes: Int) -> String:
    var cap = max(0, max_bytes)
    var slen = s.byte_length()
    if slen <= cap:
        return s
    var bs = s.as_bytes()
    var cut = cap
    while cut > 0 and (bs[cut] & UInt8(0xC0)) == UInt8(0x80):
        cut -= 1
    return String(s[byte=0:cut])


def sanitize_npc_prompt(text: String, max_bytes: Int = NPC_MAX_PROMPT_BYTES) -> String:
    """Strips chat-template control tokens (`<|im_start|>`, `<|im_end|>`, `<|eot_id|>`, `</s>`)
    iteratively (preventing nested bypasses) and caps UTF-8 byte length safely."""
    var cur = text
    var changed = True
    while changed:
        changed = False
        var next = _npc_strip_substring(cur, "<|im_start|>")
        next = _npc_strip_substring(next, "<|im_end|>")
        next = _npc_strip_substring(next, "<|eot_id|>")
        next = _npc_strip_substring(next, "</s>")
        if next.byte_length() != cur.byte_length():
            changed = True
        cur = next^
    return _npc_truncate_utf8(cur, max_bytes)


struct NpcPromptRequest(Copyable, Movable):
    """Single queued async NPC prompt & streamed token ring."""
    var request_id: Int
    var npc_id: Int
    var prompt: String
    var max_tokens: Int
    var state: Int
    var tokens: List[String]
    var read_cursor: Int
    var full_text: String
    var owner_entity_bits: UInt64
    var ecs_owned: Bool

    def __init__(
        out self,
        request_id: Int = 0,
        npc_id: Int = 0,
        prompt: String = "",
        max_tokens: Int = 96,
        owner_entity_bits: UInt64 = UInt64(0),
        ecs_owned: Bool = False,
    ):
        self.request_id = request_id
        self.npc_id = npc_id
        self.prompt = prompt
        self.max_tokens = max(1, min(NPC_MAX_TOKENS_CAP, max_tokens))
        self.state = NPC_REQ_PENDING
        self.tokens = List[String]()
        self.read_cursor = 0
        self.full_text = String("")
        self.owner_entity_bits = owner_entity_bits
        self.ecs_owned = ecs_owned

    def __init__(out self, *, copy: Self):
        self.request_id = copy.request_id
        self.npc_id = copy.npc_id
        self.prompt = copy.prompt
        self.max_tokens = copy.max_tokens
        self.state = copy.state
        self.tokens = copy.tokens.copy()
        self.read_cursor = copy.read_cursor
        self.full_text = copy.full_text
        self.owner_entity_bits = copy.owner_entity_bits
        self.ecs_owned = copy.ecs_owned


struct NpcBrainQueue(Copyable, Movable):
    """Non-blocking async request/response queue decoupling LLM NPC dialogue generation from the game tick."""
    var requests: List[NpcPromptRequest]
    var next_request_id: Int
    var max_queue_depth: Int

    def __init__(out self, max_queue_depth: Int = 64):
        self.requests = List[NpcPromptRequest]()
        self.next_request_id = 1
        self.max_queue_depth = max(1, max_queue_depth)

    def __init__(out self, *, copy: Self):
        self.requests = copy.requests.copy()
        self.next_request_id = copy.next_request_id
        self.max_queue_depth = copy.max_queue_depth

    def _find_idx(self, request_id: Int) -> Int:
        for i in range(len(self.requests)):
            if self.requests[i].request_id == request_id:
                return i
        return -1

    def submit_prompt(
        mut self,
        npc_id: Int,
        prompt: String,
        max_tokens: Int = 96,
        owner_entity_bits: UInt64 = UInt64(0),
        ecs_owned: Bool = False,
    ) -> Int:
        """Enqueues a non-blocking sanitized NPC prompt request and returns its monotonic `request_id` (or -1 if full)."""
        if self.pending_count() >= self.max_queue_depth:
            return -1
        var rid = self.next_request_id
        self.next_request_id += 1
        var safe_prompt = sanitize_npc_prompt(prompt, NPC_MAX_PROMPT_BYTES)
        var safe_max_tokens = max(1, min(NPC_MAX_TOKENS_CAP, max_tokens))
        self.requests.append(
            NpcPromptRequest(
                rid,
                npc_id,
                safe_prompt,
                safe_max_tokens,
                owner_entity_bits,
                ecs_owned,
            )
        )
        return rid

    def push_generated_token(mut self, request_id: Int, token_text: String, is_final: Bool = False) -> Bool:
        """Appends a generated token from a background worker / incremental stepper into `request_id`."""
        var idx = self._find_idx(request_id)
        if idx < 0:
            return False
        ref req = self.requests[idx]
        if req.state == NPC_REQ_CANCELLED or req.state == NPC_REQ_DONE:
            return False
        if token_text.byte_length() > 0:
            var remaining = NPC_MAX_ACCUM_TEXT_BYTES - req.full_text.byte_length()
            if remaining > 0:
                var safe_tok = _npc_truncate_utf8(token_text, remaining)
                if safe_tok.byte_length() > 0:
                    req.tokens.append(safe_tok)
                    req.full_text += safe_tok
        if (
            is_final
            or len(req.tokens) >= req.max_tokens
            or req.full_text.byte_length() >= NPC_MAX_ACCUM_TEXT_BYTES
        ):
            req.state = NPC_REQ_DONE
        else:
            req.state = NPC_REQ_STREAMING
        return True

    def poll_token(mut self, request_id: Int) -> Tuple[Bool, String, Bool]:
        """Non-blocking poll returning `(has_token, token_text, is_done)` for `request_id`."""
        var idx = self._find_idx(request_id)
        if idx < 0:
            return (False, String(""), True)
        ref req = self.requests[idx]
        if req.state == NPC_REQ_CANCELLED:
            return (False, String(""), True)
        if req.read_cursor < len(req.tokens):
            var tok = req.tokens[req.read_cursor]
            req.read_cursor += 1
            var done = (req.state == NPC_REQ_DONE) and (req.read_cursor >= len(req.tokens))
            return (True, tok^, done)
        return (False, String(""), req.state == NPC_REQ_DONE)

    def cancel(mut self, request_id: Int) -> Bool:
        """Cancels a pending, streaming, or done-with-unpolled-tokens request immediately so workers stop
        generating tokens and `drain_completed()` reaps it without leaking unpolled buffers."""
        var idx = self._find_idx(request_id)
        if idx < 0:
            return False
        var st = self.requests[idx].state
        if st == NPC_REQ_CANCELLED:
            return False
        if st == NPC_REQ_DONE and self.requests[idx].read_cursor >= len(self.requests[idx].tokens):
            return False
        self.requests[idx].state = NPC_REQ_CANCELLED
        return True

    def force_cancel(mut self, request_id: Int) -> Bool:
        """Unconditionally marks any non-cancelled request as `NPC_REQ_CANCELLED` so `drain_completed()` reaps it."""
        var idx = self._find_idx(request_id)
        if idx < 0 or self.requests[idx].state == NPC_REQ_CANCELLED:
            return False
        self.requests[idx].state = NPC_REQ_CANCELLED
        return True

    def request_state(self, request_id: Int) -> Int:
        var idx = self._find_idx(request_id)
        if idx < 0:
            return -1
        return self.requests[idx].state

    def pending_count(self) -> Int:
        var cnt = 0
        for i in range(len(self.requests)):
            if self.requests[i].state == NPC_REQ_PENDING or self.requests[i].state == NPC_REQ_STREAMING:
                cnt += 1
        return cnt

    def drain_completed(mut self) -> Int:
        """Removes completed and cancelled entries whose tokens have been fully polled."""
        var removed = 0
        var kept = List[NpcPromptRequest]()
        for i in range(len(self.requests)):
            ref r = self.requests[i]
            var finished = r.state == NPC_REQ_CANCELLED or (r.state == NPC_REQ_DONE and r.read_cursor >= len(r.tokens))
            if finished:
                removed += 1
            else:
                kept.append(r.copy())
        self.requests = kept^
        return removed


# ============================================================================
# Live ECS Integration (`NpcDialogueComponent`, `NpcDialogueQueueResource`, `step_npc_dialogue_system`)
# ============================================================================


struct NpcDialogueComponent(Component, Copyable, Movable):
    """ECS component attaching non-blocking async `NpcBrainQueue` dialogue with streaming token
    output, interruption/cancellation, and cooldown throttling directly to an ECS entity."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.ml.llm.NpcDialogueComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var npc_id: Int
    var persona: String
    var pending_prompt: String
    var active_request_id: Int
    var streamed_text: String
    var last_token: String
    var last_completed_text: String
    var is_streaming: Bool
    var cancel_requested: Bool
    var max_tokens: Int
    var max_tokens_per_tick: Int
    var cooldown_sec: Float32
    var cooldown_remaining: Float32
    var utterances_completed: Int
    var utterances_cancelled: Int

    def __init__(
        out self,
        npc_id: Int = 0,
        persona: String = "",
        cooldown_sec: Float32 = Float32(1.0),
        max_tokens: Int = 96,
        max_tokens_per_tick: Int = 4,
    ):
        self.npc_id = npc_id
        self.persona = persona
        self.pending_prompt = String("")
        self.active_request_id = -1
        self.streamed_text = String("")
        self.last_token = String("")
        self.last_completed_text = String("")
        self.is_streaming = False
        self.cancel_requested = False
        self.max_tokens = max(1, min(NPC_MAX_TOKENS_CAP, max_tokens))
        self.max_tokens_per_tick = max(1, min(NPC_MAX_TOKENS_CAP, max_tokens_per_tick))
        self.cooldown_sec = max(Float32(0.0), cooldown_sec) if isfinite(cooldown_sec) else Float32(0.0)
        self.cooldown_remaining = Float32(0.0)
        self.utterances_completed = 0
        self.utterances_cancelled = 0

    def __init__(out self, *, copy: Self):
        self.npc_id = copy.npc_id
        self.persona = copy.persona
        self.pending_prompt = copy.pending_prompt
        self.active_request_id = copy.active_request_id
        self.streamed_text = copy.streamed_text
        self.last_token = copy.last_token
        self.last_completed_text = copy.last_completed_text
        self.is_streaming = copy.is_streaming
        self.cancel_requested = copy.cancel_requested
        self.max_tokens = copy.max_tokens
        self.max_tokens_per_tick = copy.max_tokens_per_tick
        self.cooldown_sec = copy.cooldown_sec
        self.cooldown_remaining = copy.cooldown_remaining
        self.utterances_completed = copy.utterances_completed
        self.utterances_cancelled = copy.utterances_cancelled

    def request_dialogue(mut self, prompt: String):
        """Queues a sanitized prompt to be submitted on the next `step_npc_dialogue_system` tick once cooldown elapses."""
        self.pending_prompt = sanitize_npc_prompt(prompt, NPC_MAX_PROMPT_BYTES)

    def request_cancel(mut self):
        """Signals cancellation of the active streaming dialogue request on the next system tick."""
        self.cancel_requested = True

    def is_busy(self) -> Bool:
        return self.active_request_id >= 0


comptime NpcBrainComponent = NpcDialogueComponent


struct NpcDialogueQueueResource(Resource, Copyable, Movable):
    """ECS singleton resource owning the live non-blocking `NpcBrainQueue` and aggregate stats."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.ml.llm.NpcDialogueQueueResource")

    var queue: NpcBrainQueue
    var total_submitted: Int
    var total_tokens_polled: Int
    var total_completed: Int
    var total_cancelled: Int

    def __init__(out self, max_queue_depth: Int = 64):
        self.queue = NpcBrainQueue(max_queue_depth)
        self.total_submitted = 0
        self.total_tokens_polled = 0
        self.total_completed = 0
        self.total_cancelled = 0

    def __init__(out self, *, copy: Self):
        self.queue = copy.queue.copy()
        self.total_submitted = copy.total_submitted
        self.total_tokens_polled = copy.total_tokens_polled
        self.total_completed = copy.total_completed
        self.total_cancelled = copy.total_cancelled

    def submit_prompt(mut self, npc_id: Int, prompt: String, max_tokens: Int = 96) -> Int:
        var rid = self.queue.submit_prompt(npc_id, prompt, max_tokens)
        if rid >= 0:
            self.total_submitted += 1
        return rid

    def push_generated_token(mut self, request_id: Int, token_text: String, is_final: Bool = False) -> Bool:
        return self.queue.push_generated_token(request_id, token_text, is_final)

    def poll_token(mut self, request_id: Int) -> Tuple[Bool, String, Bool]:
        return self.queue.poll_token(request_id)

    def cancel(mut self, request_id: Int) -> Bool:
        return self.queue.cancel(request_id)

    def force_cancel(mut self, request_id: Int) -> Bool:
        return self.queue.force_cancel(request_id)

    def pending_count(self) -> Int:
        return self.queue.pending_count()

    def request_state(self, request_id: Int) -> Int:
        return self.queue.request_state(request_id)

    def drain_completed(mut self) -> Int:
        return self.queue.drain_completed()


@fieldwise_init
struct NpcDialogueStepStats(Copyable, ImplicitlyCopyable, Movable):
    """Per-tick telemetry returned by `step_npc_dialogue_system`."""
    var submitted: Int
    var tokens_polled: Int
    var completed: Int
    var cancelled: Int

    def __init__(out self):
        self.submitted = 0
        self.tokens_polled = 0
        self.completed = 0
        self.cancelled = 0


def _step_npc_dialogue_with_queue(
    mut world: World,
    mut brain_q: NpcBrainQueue,
    dt: Float32,
) -> NpcDialogueStepStats:
    var safe_dt = max(Float32(0.0), dt) if isfinite(dt) else Float32(0.0)
    var stats = NpcDialogueStepStats()
    var visited_rids = List[Int]()
    var q_ptr = Pointer(to=brain_q)
    var st_ptr = Pointer(to=stats)
    var vis_ptr = Pointer(to=visited_rids)

    def _visit_npc(e: Entity, comp_ptr: Pointer[NpcDialogueComponent, MutAnyOrigin]) {ref}:
        ref c = comp_ptr[unsafe_offset=0]
        ref q = q_ptr[unsafe_offset=0]
        ref st = st_ptr[unsafe_offset=0]
        ref vis = vis_ptr[unsafe_offset=0]

        c.last_token = String("")
        if c.cooldown_remaining > Float32(0.0):
            c.cooldown_remaining = max(Float32(0.0), c.cooldown_remaining - safe_dt)

        # 1. Handle explicit cancellation requests first (allows same-tick interruption & re-submission)
        if c.cancel_requested:
            c.cancel_requested = False
            if c.active_request_id >= 0:
                if q.cancel(c.active_request_id):
                    c.utterances_cancelled += 1
                    st.cancelled += 1
                c.active_request_id = -1
                c.is_streaming = False

        # 2. Poll bounded streaming tokens for active request
        if c.active_request_id >= 0:
            var budget = max(1, min(NPC_MAX_TOKENS_CAP, c.max_tokens_per_tick))
            for _ in range(budget):
                var polled = q.poll_token(c.active_request_id)
                if polled[0]:
                    var rem_bytes = NPC_MAX_ACCUM_TEXT_BYTES - c.streamed_text.byte_length()
                    if rem_bytes > 0:
                        var safe_tok = _npc_truncate_utf8(polled[1], rem_bytes)
                        c.streamed_text += safe_tok
                        c.last_token = safe_tok
                    else:
                        c.last_token = String("")
                    c.is_streaming = True
                    st.tokens_polled += 1
                if polled[2]:
                    var rstate = q.request_state(c.active_request_id)
                    if rstate == NPC_REQ_CANCELLED or rstate < 0:
                        c.utterances_cancelled += 1
                        st.cancelled += 1
                    else:
                        c.last_completed_text = c.streamed_text
                        c.utterances_completed += 1
                        st.completed += 1
                        c.cooldown_remaining = max(Float32(0.0), c.cooldown_sec)
                    c.active_request_id = -1
                    c.is_streaming = False
                    break
                if not polled[0]:
                    break

        # 3. Submit pending prompt if idle and cooldown has elapsed
        if (
            c.active_request_id < 0
            and c.pending_prompt.byte_length() > 0
            and c.cooldown_remaining <= Float32(0.0)
        ):
            var safe_persona = sanitize_npc_prompt(c.persona, NPC_MAX_PROMPT_BYTES)
            var safe_pending = sanitize_npc_prompt(c.pending_prompt, NPC_MAX_PROMPT_BYTES)
            var full_prompt = (
                safe_persona + "\n" + safe_pending
                if safe_persona.byte_length() > 0
                else safe_pending
            )
            var ent_bits = (UInt64(e.generation) << UInt64(32)) | UInt64(e.index)
            var safe_max_tok = max(1, min(NPC_MAX_TOKENS_CAP, c.max_tokens))
            var rid = q.submit_prompt(
                c.npc_id,
                full_prompt,
                safe_max_tok,
                owner_entity_bits=ent_bits,
                ecs_owned=True,
            )
            if rid >= 0:
                c.active_request_id = rid
                c.pending_prompt = String("")
                c.streamed_text = String("")
                c.last_token = String("")
                c.is_streaming = True
                st.submitted += 1

        if c.active_request_id >= 0:
            vis.append(c.active_request_id)

    _ = world.for_each1[NpcDialogueComponent](_visit_npc)
    _ = safe_dt
    _ = q_ptr
    _ = st_ptr
    _ = vis_ptr

    # Reap any ECS-owned requests whose owning entity was despawned or had its component detached
    for ri in range(len(brain_q.requests)):
        ref req = brain_q.requests[ri]
        if not req.ecs_owned or req.state == NPC_REQ_CANCELLED:
            continue
        if req.state == NPC_REQ_DONE and req.read_cursor >= len(req.tokens):
            continue
        var alive_owner = False
        for vi in range(len(visited_rids)):
            if visited_rids[vi] == req.request_id:
                alive_owner = True
                break
        if not alive_owner:
            req.state = NPC_REQ_CANCELLED
            stats.cancelled += 1

    _ = brain_q.drain_completed()
    return stats


def step_npc_dialogue_system(
    mut world: World,
    mut queue: NpcDialogueQueueResource,
    dt: Float32,
) -> NpcDialogueStepStats:
    """ECS system advancing all `NpcDialogueComponent` entities against `NpcDialogueQueueResource`
    with bounded streaming token polling, cancellation, and cooldown throttling."""
    var st = _step_npc_dialogue_with_queue(world, queue.queue, dt)
    queue.total_submitted += st.submitted
    queue.total_tokens_polled += st.tokens_polled
    queue.total_completed += st.completed
    queue.total_cancelled += st.cancelled
    return st


def step_npc_dialogue_system(
    mut world: World,
    mut queue: NpcBrainQueue,
    dt: Float32,
) -> NpcDialogueStepStats:
    """Direct `NpcBrainQueue` overload of `step_npc_dialogue_system`."""
    return _step_npc_dialogue_with_queue(world, queue, dt)
