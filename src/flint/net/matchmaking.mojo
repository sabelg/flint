"""Party-Preserving Skill/Region Matchmaking Queue (`flint.net.matchmaking`).

100% Pure-Mojo matchmaking & lobby formation service ready for dedicated-server or relay hosts:
  - `PartyTicket`: single player or pre-made party with skill MMR, region tag, and enqueue time.
  - Dynamic MMR tolerance window expanding smoothly with wait duration (`base_mmr_window + wait * expand_per_sec`).
  - Region-isolated matching with party-preserving snake-draft team balancing (`team_a`, `team_b`).
  - Automatic stale-ticket expiration.
"""
from std.collections import List
from std.math import abs, isfinite, max, min
from flint.core.detsort import mix64
from flint.net.room import ROOM_MAX_DYNAMIC_PEERS, ROOM_MAX_PEERS, RoomCode, RoomDirectoryRelay
from flint.net.socket_udp import NetTransport

comptime MATCHMAKING_MAX_TEAM_SIZE: Int = 64
comptime MATCHMAKING_MAX_QUEUE_TICKETS: Int = 4096
comptime MATCHMAKING_MAX_REGION_BYTES: Int = 32
comptime MATCHMAKING_MAX_ABS_MMR: Float32 = 100000.0
comptime MATCHMAKING_DEFAULT_MAX_ENQUEUES_PER_SEC: Int = 256


def _is_valid_region(region: String) -> Bool:
    var n = region.byte_length()
    if n <= 0 or n > MATCHMAKING_MAX_REGION_BYTES:
        return False
    for b in region.as_bytes():
        var ok = (
            (b >= UInt8(48) and b <= UInt8(57))    # 0-9
            or (b >= UInt8(65) and b <= UInt8(90))  # A-Z
            or (b >= UInt8(97) and b <= UInt8(122)) # a-z
            or b == UInt8(45)                       # '-'
            or b == UInt8(95)                       # '_'
            or b == UInt8(46)                       # '.'
        )
        if not ok:
            return False
    return True


struct PartyTicket(Copyable, Movable):
    var ticket_id: UInt64
    var player_ids: List[UInt64]
    var mmr: Float32
    var region: String
    var queued_at_sec: Float64

    def __init__(
        out self,
        ticket_id: UInt64 = 0,
        var player_ids: List[UInt64] = List[UInt64](),
        mmr: Float32 = 1000.0,
        region: String = "us-west",
        queued_at_sec: Float64 = 0.0,
    ):
        self.ticket_id = ticket_id
        self.player_ids = player_ids^
        self.mmr = mmr
        self.region = region
        self.queued_at_sec = queued_at_sec

    def __init__(out self, *, copy: Self):
        self.ticket_id = copy.ticket_id
        self.player_ids = copy.player_ids.copy()
        self.mmr = copy.mmr
        self.region = copy.region
        self.queued_at_sec = copy.queued_at_sec

    def size(self) -> Int:
        return len(self.player_ids)


struct MatchLobby(Copyable, Movable):
    var match_id: UInt64
    var region: String
    var team_a: List[UInt64]
    var team_b: List[UInt64]
    var avg_mmr_a: Float32
    var avg_mmr_b: Float32

    def __init__(out self, match_id: UInt64 = 0, region: String = ""):
        self.match_id = match_id
        self.region = region
        self.team_a = List[UInt64]()
        self.team_b = List[UInt64]()
        self.avg_mmr_a = Float32(0.0)
        self.avg_mmr_b = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.match_id = copy.match_id
        self.region = copy.region
        self.team_a = copy.team_a.copy()
        self.team_b = copy.team_b.copy()
        self.avg_mmr_a = copy.avg_mmr_a
        self.avg_mmr_b = copy.avg_mmr_b

    def total_players(self) -> Int:
        return len(self.team_a) + len(self.team_b)


struct MatchmakingQueue(Copyable, Movable):
    """Skill-window expanding, party-preserving matchmaking queue with input & rate bounds."""
    var team_size: Int
    var base_mmr_window: Float32
    var mmr_expand_per_sec: Float32
    var max_mmr_window: Float32
    var ticket_timeout_sec: Float64
    var max_tickets: Int
    var max_enqueues_per_sec: Int
    var rate_window_start_sec: Float64
    var rate_window_enqueues: Int
    var next_ticket_id: UInt64
    var next_match_id: UInt64
    var tickets: List[PartyTicket]
    var tickets_expired: Int
    var tickets_rejected: Int
    var rate_limited_enqueues: Int

    def __init__(
        out self,
        team_size: Int = 2,
        base_mmr_window: Float32 = 100.0,
        mmr_expand_per_sec: Float32 = 25.0,
        max_mmr_window: Float32 = 600.0,
        ticket_timeout_sec: Float64 = 120.0,
        max_tickets: Int = MATCHMAKING_MAX_QUEUE_TICKETS,
        max_enqueues_per_sec: Int = MATCHMAKING_DEFAULT_MAX_ENQUEUES_PER_SEC,
    ):
        self.team_size = max(1, min(MATCHMAKING_MAX_TEAM_SIZE, team_size))
        var safe_base = base_mmr_window if isfinite(base_mmr_window) else Float32(100.0)
        var safe_expand = mmr_expand_per_sec if isfinite(mmr_expand_per_sec) else Float32(25.0)
        var safe_max = max_mmr_window if isfinite(max_mmr_window) else Float32(600.0)
        var safe_timeout = ticket_timeout_sec if isfinite(ticket_timeout_sec) else 120.0
        self.base_mmr_window = max(Float32(0.0), min(MATCHMAKING_MAX_ABS_MMR, safe_base))
        self.mmr_expand_per_sec = max(Float32(0.0), min(MATCHMAKING_MAX_ABS_MMR, safe_expand))
        self.max_mmr_window = max(self.base_mmr_window, min(MATCHMAKING_MAX_ABS_MMR * Float32(2.0), safe_max))
        self.ticket_timeout_sec = max(1.0, min(86400.0, safe_timeout))
        self.max_tickets = max(1, min(MATCHMAKING_MAX_QUEUE_TICKETS, max_tickets))
        self.max_enqueues_per_sec = max(1, max_enqueues_per_sec)
        self.rate_window_start_sec = -1.0
        self.rate_window_enqueues = 0
        self.next_ticket_id = UInt64(1)
        self.next_match_id = UInt64(1)
        self.tickets = List[PartyTicket]()
        self.tickets_expired = 0
        self.tickets_rejected = 0
        self.rate_limited_enqueues = 0

    def __init__(out self, *, copy: Self):
        self.team_size = copy.team_size
        self.base_mmr_window = copy.base_mmr_window
        self.mmr_expand_per_sec = copy.mmr_expand_per_sec
        self.max_mmr_window = copy.max_mmr_window
        self.ticket_timeout_sec = copy.ticket_timeout_sec
        self.max_tickets = copy.max_tickets
        self.max_enqueues_per_sec = copy.max_enqueues_per_sec
        self.rate_window_start_sec = copy.rate_window_start_sec
        self.rate_window_enqueues = copy.rate_window_enqueues
        self.next_ticket_id = copy.next_ticket_id
        self.next_match_id = copy.next_match_id
        self.tickets = copy.tickets.copy()
        self.tickets_expired = copy.tickets_expired
        self.tickets_rejected = copy.tickets_rejected
        self.rate_limited_enqueues = copy.rate_limited_enqueues

    def _has_queued_player(self, pid: UInt64) -> Bool:
        for i in range(len(self.tickets)):
            ref p_ids = self.tickets[i].player_ids
            for j in range(len(p_ids)):
                if p_ids[j] == pid:
                    return True
        return False

    def enqueue_party(
        mut self, var player_ids: List[UInt64], mmr: Float32, region: String, now_sec: Float64
    ) -> UInt64:
        if len(player_ids) == 0 or len(player_ids) > self.team_size:
            self.tickets_rejected += 1
            return UInt64(0)
        if not _is_valid_region(region):
            self.tickets_rejected += 1
            return UInt64(0)
        if not isfinite(mmr) or abs(mmr) > MATCHMAKING_MAX_ABS_MMR:
            self.tickets_rejected += 1
            return UInt64(0)
        if not isfinite(now_sec) or now_sec < 0.0:
            self.tickets_rejected += 1
            return UInt64(0)
        if (
            self.rate_window_start_sec < 0.0
            or (now_sec - self.rate_window_start_sec) >= 1.0
            or now_sec < self.rate_window_start_sec
        ):
            self.rate_window_start_sec = now_sec
            self.rate_window_enqueues = 0
        if self.rate_window_enqueues >= self.max_enqueues_per_sec:
            self.rate_limited_enqueues += 1
            self.tickets_rejected += 1
            return UInt64(0)
        if len(self.tickets) >= self.max_tickets:
            self.tickets_rejected += 1
            return UInt64(0)
        # Reject duplicate player IDs within the party or already queued
        for i in range(len(player_ids)):
            var pid = player_ids[i]
            for j in range(i + 1, len(player_ids)):
                if player_ids[j] == pid:
                    self.tickets_rejected += 1
                    return UInt64(0)
            if self._has_queued_player(pid):
                self.tickets_rejected += 1
                return UInt64(0)
        self.rate_window_enqueues += 1
        var tid = self.next_ticket_id
        self.next_ticket_id += 1
        self.tickets.append(PartyTicket(tid, player_ids^, mmr, region, now_sec))
        return tid

    def cancel_ticket(mut self, ticket_id: UInt64) -> Bool:
        for i in range(len(self.tickets)):
            if self.tickets[i].ticket_id == ticket_id:
                _ = self.tickets.pop(i)
                return True
        return False

    def allowed_window(self, ticket: PartyTicket, now_sec: Float64) -> Float32:
        var wait = max(0.0, now_sec - ticket.queued_at_sec)
        return min(
            self.max_mmr_window,
            self.base_mmr_window + Float32(wait) * self.mmr_expand_per_sec,
        )

    def poll_matches(mut self, now_sec: Float64) -> List[MatchLobby]:
        """Evicts expired tickets and forms balanced `MatchLobby` instances preserving party cohesion."""
        if not isfinite(now_sec):
            return List[MatchLobby]()
        # 1. Expire timed-out tickets
        var live = List[PartyTicket]()
        for i in range(len(self.tickets)):
            if (now_sec - self.tickets[i].queued_at_sec) > self.ticket_timeout_sec:
                self.tickets_expired += 1
            else:
                live.append(self.tickets[i].copy())
        self.tickets = live^

        var matches = List[MatchLobby]()
        var used = List[Bool](length=len(self.tickets), fill=False)
        var target_players = self.team_size * 2

        for seed_idx in range(len(self.tickets)):
            if used[seed_idx]:
                continue
            ref seed = self.tickets[seed_idx]
            var seed_win = self.allowed_window(seed, now_sec)

            # Gather compatible candidates in the same region within mutual MMR window
            var group = List[Int]()
            group.append(seed_idx)
            var count_a = seed.size()
            var count_b = 0
            var sum_mmr_a = seed.mmr * Float32(seed.size())
            var sum_mmr_b = Float32(0.0)
            var team_of = List[Int]()
            team_of.append(0)

            for cand_idx in range(seed_idx + 1, len(self.tickets)):
                if count_a + count_b >= target_players:
                    break
                if used[cand_idx]:
                    continue
                ref cand = self.tickets[cand_idx]
                if cand.region != seed.region:
                    continue
                var cand_win = self.allowed_window(cand, now_sec)
                if abs(cand.mmr - seed.mmr) > min(seed_win, cand_win):
                    continue
                var sz = cand.size()
                var fits_a = (count_a + sz) <= self.team_size
                var fits_b = (count_b + sz) <= self.team_size
                if not fits_a and not fits_b:
                    continue
                var put_b = False
                if fits_a and fits_b:
                    # Place on team with lower current MMR sum (or fewer players)
                    if count_b < count_a:
                        put_b = True
                    elif count_a == count_b and sum_mmr_b < sum_mmr_a:
                        put_b = True
                elif fits_b:
                    put_b = True
                group.append(cand_idx)
                if put_b:
                    team_of.append(1)
                    count_b += sz
                    sum_mmr_b += cand.mmr * Float32(sz)
                else:
                    team_of.append(0)
                    count_a += sz
                    sum_mmr_a += cand.mmr * Float32(sz)

            if count_a == self.team_size and count_b == self.team_size:
                var lobby = MatchLobby(self.next_match_id, seed.region)
                self.next_match_id += 1
                for gi in range(len(group)):
                    var tidx = group[gi]
                    used[tidx] = True
                    ref t = self.tickets[tidx]
                    for pi in range(len(t.player_ids)):
                        if team_of[gi] == 0:
                            lobby.team_a.append(t.player_ids[pi])
                        else:
                            lobby.team_b.append(t.player_ids[pi])
                lobby.avg_mmr_a = sum_mmr_a / Float32(self.team_size)
                lobby.avg_mmr_b = sum_mmr_b / Float32(self.team_size)
                matches.append(lobby^)

        var remaining = List[PartyTicket]()
        for i in range(len(self.tickets)):
            if not used[i]:
                remaining.append(self.tickets[i].copy())
        self.tickets = remaining^
        return matches^

    def poll_and_provision_rooms[
        T: NetTransport & Deinitable
    ](
        mut self,
        now_sec: Float64,
        mut relay: RoomDirectoryRelay[T],
        seed_salt: UInt64 = UInt64(0x4D4D3652),
    ) -> List[ProvisionedMatchRoom]:
        """Polls balanced matches and auto-provisions dynamic `RoomDirectoryRelay` rooms for each match."""
        var lobbies = self.poll_matches(now_sec)
        var out = List[ProvisionedMatchRoom](capacity=len(lobbies))
        for i in range(len(lobbies)):
            var prov = provision_room_from_match(
                lobbies[i], relay, seed_salt=seed_salt, now_ms=now_sec * 1000.0
            )
            out.append(prov^)
        return out^


struct ProvisionedMatchRoom(Copyable, Movable):
    """Auto-provisioned room allocation emitted when matchmaking forms a `MatchLobby`."""
    var match_id: UInt64
    var region: String
    var room_code: RoomCode
    var room_slot: Int
    var max_peers: Int
    var session_token: UInt64
    var team_a: List[UInt64]
    var team_b: List[UInt64]
    var provisioned: Bool

    def __init__(out self):
        self.match_id = 0
        self.region = String("")
        self.room_code = RoomCode()
        self.room_slot = -1
        self.max_peers = ROOM_MAX_PEERS
        self.session_token = 0
        self.team_a = List[UInt64]()
        self.team_b = List[UInt64]()
        self.provisioned = False

    def __init__(out self, *, copy: Self):
        self.match_id = copy.match_id
        self.region = copy.region
        self.room_code = copy.room_code
        self.room_slot = copy.room_slot
        self.max_peers = copy.max_peers
        self.session_token = copy.session_token
        self.team_a = copy.team_a.copy()
        self.team_b = copy.team_b.copy()
        self.provisioned = copy.provisioned


def provision_room_from_match[
    T: NetTransport & Deinitable
](
    lobby: MatchLobby,
    mut relay: RoomDirectoryRelay[T],
    seed_salt: UInt64 = UInt64(0x4D4D3652),
    now_ms: Float64 = 0.0,
) -> ProvisionedMatchRoom:
    """Deterministically derives a `RoomCode` from `lobby` and pre-provisions a dynamic room slot on `relay`."""
    var seed = mix64(lobby.match_id ^ seed_salt)
    var code = RoomCode.from_seed(seed)
    var needed = max(ROOM_MAX_PEERS, min(ROOM_MAX_DYNAMIC_PEERS, lobby.total_players()))
    var ridx = relay.provision_room(code, max_peers=needed, now_ms=now_ms)
    var out = ProvisionedMatchRoom()
    out.match_id = lobby.match_id
    out.region = lobby.region
    out.room_code = code
    out.room_slot = ridx
    out.max_peers = needed
    out.session_token = code.session_token()
    out.team_a = lobby.team_a.copy()
    out.team_b = lobby.team_b.copy()
    out.provisioned = ridx >= 0
    return out^
