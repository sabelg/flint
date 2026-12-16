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

from std.time import perf_counter_ns
from flint.ai.behavior_tree import Blackboard, BehaviorTree, BT_CMP_EQ
from flint.assets.json import parse_json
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
        msgs.append(ChatMessage("user", observation))
        return msgs^

    def decide(mut self, mut model: LlmModel, mut tok: BpeTokenizer, tmpl: ChatTemplate, observation: String) raises -> NpcDecision:
        var t0 = perf_counter_ns()
        var ids = tmpl.render(tok, self.prompt_messages(observation), True)
        var matcher = GrammarMatcher(self.grammar.copy())
        var g = generate_constrained(model, tok, ids, self.sampler, self.max_tokens, tmpl.stops, matcher)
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
            self.history.append(ChatMessage("user", observation))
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

    def __init__(out self, request_id: Int = 0, npc_id: Int = 0, prompt: String = "", max_tokens: Int = 96):
        self.request_id = request_id
        self.npc_id = npc_id
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.state = NPC_REQ_PENDING
        self.tokens = List[String]()
        self.read_cursor = 0
        self.full_text = String("")

    def __init__(out self, *, copy: Self):
        self.request_id = copy.request_id
        self.npc_id = copy.npc_id
        self.prompt = copy.prompt
        self.max_tokens = copy.max_tokens
        self.state = copy.state
        self.tokens = copy.tokens.copy()
        self.read_cursor = copy.read_cursor
        self.full_text = copy.full_text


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

    def submit_prompt(mut self, npc_id: Int, prompt: String, max_tokens: Int = 96) -> Int:
        """Enqueues a non-blocking NPC prompt request and returns its monotonic `request_id` (or -1 if full)."""
        if self.pending_count() >= self.max_queue_depth:
            return -1
        var rid = self.next_request_id
        self.next_request_id += 1
        self.requests.append(NpcPromptRequest(rid, npc_id, prompt, max(1, max_tokens)))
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
            req.tokens.append(token_text)
            req.full_text += token_text
        if is_final or len(req.tokens) >= req.max_tokens:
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
        """Cancels a pending or streaming request immediately so workers stop generating tokens."""
        var idx = self._find_idx(request_id)
        if idx < 0:
            return False
        if self.requests[idx].state == NPC_REQ_DONE or self.requests[idx].state == NPC_REQ_CANCELLED:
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
