"""Unified Tactical AI Compatibility Shim (`flint.ai.tactical_plugin`, v8).

`TacticalAiResource`, `BtTaskLibrary`, `BtAgentContext`, and Perception-to-Blackboard sync
are now folded directly onto `BehaviorTreeComponent` and `AiPlugin` (`flint.ai.behavior_tree`).
`TacticalAgentComponent` is retired as a duplicate component and aliased directly to
`BehaviorTreeComponent`; `TacticalAiPlugin` delegates to `AiPlugin` and binds the
`PerceptionResource.sync_to_blackboard` hook.
"""
from flint.ai.behavior_tree import (
    AiPlugin,
    BehaviorTreeComponent,
    Blackboard,
    TacticalAiResource,
)
from flint.ai.perception_plugin import PerceptionResource
from flint.app.engine_app import EngineApp, EnginePlugin, Resources

comptime TacticalAgentComponent = BehaviorTreeComponent


def _sync_perception_to_bb_hook(res_addr: Int, entity_bits: UInt64, bb_addr: Int) -> Bool:
    ref resources = Pointer[Resources, MutAnyOrigin](unsafe_from_address=res_addr)[unsafe_offset=0]
    var perc_opt = resources.get_ptr[PerceptionResource]()
    if not perc_opt:
        return False
    ref pres = perc_opt.value()[unsafe_offset=0]
    var p_idx_opt = pres.entity_to_perceiver.get(entity_bits)
    if not p_idx_opt:
        return False
    ref bb = Pointer[Blackboard, MutAnyOrigin](unsafe_from_address=bb_addr)[unsafe_offset=0]
    pres.system.sync_to_blackboard(p_idx_opt.value(), bb)
    return True


struct TacticalAiPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Delegates to `AiPlugin` (single unified `BehaviorTreeComponent` + `TacticalAiResource`
    + `flint.ai.behavior_tree_tick`) and binds `PerceptionResource.sync_to_blackboard`."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        AiPlugin().build(app)
        var tac_opt = app.resources.get_ptr_mut[TacticalAiResource]()
        if tac_opt:
            tac_opt.value()[unsafe_offset=0].set_perception_sync_hook(_sync_perception_to_bb_hook)
