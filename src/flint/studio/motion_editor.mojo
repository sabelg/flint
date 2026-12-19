"""Thin compatibility forwarding shim for Flint Studio's unified Motion Timeline (`#102`, `#103`).

The legacy 614-line standalone CPU/IDE motion editor loop has been retired; all motion cue
authoring, `.flseq` v3 serialization, headless preview, and verification now live in
`flint.studio.timeline_panel.TimelinePanelState`.
"""
from flint.studio.timeline_panel import (
    MOTION_TIMELINE_BAR as BAR,
    MOTION_VIEW_H as H,
    MOTION_VIEW_W as W,
    FollowCamera,
    MotionCamera,
    bind_motion_to_timeline,
    clip_index,
    commit_motion_from_timeline,
    contact_self_check,
    draw_mesh,
    frame,
    next_clip,
    point,
    relative_to,
    render_motion,
    run_motion_timeline_cli,
    timing_click,
    verify,
)


def run_motion_editor[C: MotionCamera]() raises:
    """Thin forwarding shim delegating directly to `TimelinePanelState`'s unified motion CLI."""
    run_motion_timeline_cli[C]()
