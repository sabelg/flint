"""Unified Tactical AI Compatibility Shim (`flint.ai.tactical_plugin`, v18).

`TacticalAiResource`, `BtTaskLibrary`, `BtAgentContext`, and Perception-to-Blackboard sync
are folded directly onto `BehaviorTreeComponent`, `AiPlugin` (`flint.ai.behavior_tree`), and
zero-alloc `PerceptionPlugin` (`flint.ai.perception_plugin`, `#086`).
`TacticalAgentComponent` is aliased directly to `BehaviorTreeComponent`; `TacticalAiPlugin`
delegates to `AiPlugin` and binds `PerceptionResource.sync_to_blackboard`.
"""
from flint.ai.behavior_tree import (
    AiPlugin,
    BehaviorTreeComponent,
    TacticalAiResource,
)
from flint.ai.perception_plugin import _sync_perception_to_bb_hook
from flint.app.engine_app import EngineApp, EnginePlugin

comptime TacticalAgentComponent = BehaviorTreeComponent


struct TacticalAiPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Delegates to `AiPlugin` (single unified `BehaviorTreeComponent` + `TacticalAiResource`
    + zero-alloc `flint.ai.behavior_tree_tick`) and binds `PerceptionResource.sync_to_blackboard`."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        AiPlugin().build(app)
        var tac_opt = app.resources.get_ptr_mut[TacticalAiResource]()
        if tac_opt:
            tac_opt.value()[unsafe_offset=0].set_perception_sync_hook(_sync_perception_to_bb_hook)
