"""
PUBG Tactical Assistant Bot — /stats Command
Architecture: API Layer → Transform Layer → Analytics Layer → Presentation Layer
Python 3.11+ | discord.py 2.x | aiohttp | SQLite
"""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import aiohttp
import discord
from discord import app_commands
from discord.ext import commands
from dotenv import load_dotenv

# ──────────────────────────────────────────────────────────────────────────────
# ENV & CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────
load_dotenv()

PUBG_API_KEY: str = os.getenv("PUBG_API_KEY", "")
PLATFORM: str     = os.getenv("PLATFORM", "steam")
GUILD_ID: int     = int(os.getenv("GUILD_ID", "0"))
TOKEN: str        = os.getenv("TOKEN", "")
OWNER_ID: int     = int(os.getenv("OWNER_ID", "0"))

PUBG_BASE_URL  = f"https://api.pubg.com/shards/{PLATFORM}"
PUBG_HEADERS   = {"Authorization": f"Bearer {PUBG_API_KEY}", "Accept": "application/vnd.api+json"}
CACHE_TTL      = 300          # 5 minutes
DB_PATH        = Path("pubg_stats.db")
BASE_MODES     = ("solo", "duo", "squad")

log = logging.getLogger("pubg_tactical")

# ──────────────────────────────────────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# ──────────────────────────────────────────────────────────────────────────────
# SAFE MATH HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def safe_int(v: object) -> int:
    try:
        return max(0, int(float(v or 0)))
    except (TypeError, ValueError):
        return 0

def safe_float(v: object) -> float:
    try:
        return max(0.0, float(v or 0))
    except (TypeError, ValueError):
        return 0.0

def safe_div(numerator: float, denominator: float, decimals: int = 2) -> float:
    """Always safe division. Returns 0.0 on zero-denominator. Never returns inf."""
    n = safe_float(numerator)
    d = safe_float(denominator)
    if d <= 0:
        return 0.0
    return round(n / d, decimals)

# ──────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class RawStats:
    """Summed raw values from the PUBG API after TPP+FPP merge."""
    kills: int          = 0
    assists: int        = 0
    revives: int        = 0
    headshot_kills: int = 0
    wins: int           = 0
    rounds_played: int  = 0
    damage_dealt: float = 0.0
    deaths: int         = 0
    top10s: int         = 0
    survival_time: float = 0.0   # seconds (API returns seconds)


@dataclass
class ComputedMetrics:
    """All derived, display-ready metrics."""
    # raw pass-through
    matches: int
    wins: int
    kills: int
    deaths: int
    assists: int
    revives: int
    # computed
    losses: int
    kd: float
    kda: float
    adr: float
    kpm: float
    headshot_pct: float
    win_rate: float
    top10_pct: float
    avg_survival_min: float
    # analytics
    tier: str
    playstyle: str


# ──────────────────────────────────────────────────────────────────────────────
# SQLITE CACHE LAYER
# ──────────────────────────────────────────────────────────────────────────────
class SQLiteCache:
    """
    Persistent LRU-style cache backed by SQLite.
    Falls back gracefully on any DB error so the bot never crashes from cache issues.
    """

    def __init__(self, db_path: Path, ttl: int = CACHE_TTL) -> None:
        self.ttl = ttl
        self._db  = str(db_path)
        self._mem: OrderedDict[str, tuple[object, float]] = OrderedDict()
        self._mem_max = 200
        self._init_db()

    # ── SQLite bootstrap ──────────────────────────────────────────────────────
    def _init_db(self) -> None:
        try:
            with sqlite3.connect(self._db) as con:
                con.execute("""
                    CREATE TABLE IF NOT EXISTS cache (
                        key        TEXT PRIMARY KEY,
                        value      TEXT NOT NULL,
                        expires_at REAL NOT NULL
                    )
                """)
                con.execute("CREATE INDEX IF NOT EXISTS idx_expires ON cache(expires_at)")
                con.commit()
        except sqlite3.Error as e:
            log.error("Cache DB init failed: %s", e)

    # ── Public API ────────────────────────────────────────────────────────────
    def get(self, key: str) -> Optional[str]:
        # L1 — in-process memory
        entry = self._mem.get(key)
        if entry:
            value, exp = entry
            if time.monotonic() < exp:
                self._mem.move_to_end(key)
                return value          # type: ignore[return-value]
            del self._mem[key]

        # L2 — SQLite
        try:
            with sqlite3.connect(self._db) as con:
                row = con.execute(
                    "SELECT value FROM cache WHERE key=? AND expires_at>?",
                    (key, time.time())
                ).fetchone()
                if row:
                    self._mem_set(key, row[0])
                    return row[0]
        except sqlite3.Error as e:
            log.warning("Cache read error: %s", e)
        return None

    def set(self, key: str, value: str) -> None:
        expires_at = time.time() + self.ttl
        self._mem_set(key, value)
        try:
            with sqlite3.connect(self._db) as con:
                con.execute(
                    "INSERT OR REPLACE INTO cache(key, value, expires_at) VALUES (?,?,?)",
                    (key, value, expires_at)
                )
                con.commit()
        except sqlite3.Error as e:
            log.warning("Cache write error: %s", e)

    def purge_expired(self) -> int:
        try:
            with sqlite3.connect(self._db) as con:
                cur = con.execute("DELETE FROM cache WHERE expires_at<=?", (time.time(),))
                con.commit()
                return cur.rowcount
        except sqlite3.Error as e:
            log.warning("Cache purge error: %s", e)
            return 0

    # ── Internal ──────────────────────────────────────────────────────────────
    def _mem_set(self, key: str, value: str) -> None:
        exp = time.monotonic() + self.ttl
        self._mem[key] = (value, exp)
        self._mem.move_to_end(key)
        if len(self._mem) > self._mem_max:
            self._mem.popitem(last=False)


# ──────────────────────────────────────────────────────────────────────────────
# TRANSFORM LAYER
# ──────────────────────────────────────────────────────────────────────────────
_API_STAT_KEYS = (
    "kills", "assists", "revives", "headshotKills",
    "wins", "roundsPlayed", "damageDealt",
    "losses", "top10s", "timeSurvived",
)


def merge_modes(game_mode_stats: dict, base_mode: Optional[str] = None) -> Optional[RawStats]:
    """
    Accumulate raw PUBG API stats across all TPP + FPP variants of a given base mode.

    Args:
        game_mode_stats: dict keyed 'solo', 'solo-fpp', 'squad', 'squad-fpp', etc.
        base_mode: filter prefix ('solo' | 'duo' | 'squad') or None for all modes.

    Returns:
        RawStats or None when no matching keys contain data.
    """
    if not game_mode_stats:
        return None

    keys = (
        [k for k in game_mode_stats if k.startswith(base_mode)]
        if base_mode
        else list(game_mode_stats.keys())
    )
    if not keys:
        return None

    acc: dict[str, float] = {k: 0.0 for k in _API_STAT_KEYS}
    found = False

    for k in keys:
        md = game_mode_stats.get(k)
        if not isinstance(md, dict):
            continue
        for stat in _API_STAT_KEYS:
            acc[stat] += safe_float(md.get(stat))
        found = True

    if not found:
        return None

    # "losses" in the API is not reliable for all platforms — recompute from wins
    rounds  = safe_int(acc["roundsPlayed"])
    wins    = safe_int(acc["wins"])
    kills   = safe_int(acc["kills"])

    return RawStats(
        kills          = kills,
        assists        = safe_int(acc["assists"]),
        revives        = safe_int(acc["revives"]),
        headshot_kills = safe_int(acc["headshotKills"]),
        wins           = wins,
        rounds_played  = rounds,
        damage_dealt   = safe_float(acc["damageDealt"]),
        deaths         = max(0, rounds - wins),   # derived: every non-win = a death for K/D purposes
        top10s         = safe_int(acc["top10s"]),
        survival_time  = safe_float(acc["timeSurvived"]),   # seconds
    )


def auto_detect_best_mode(game_mode_stats: dict) -> Optional[str]:
    """Return the base mode with the most rounds played (tpp + fpp combined)."""
    best_mode:    Optional[str] = None
    best_matches: int           = 0

    for mode in BASE_MODES:
        rs = merge_modes(game_mode_stats, mode)
        if rs and rs.rounds_played > best_matches:
            best_matches = rs.rounds_played
            best_mode    = mode

    return best_mode


def extract_game_mode_stats(raw_data: dict) -> Optional[dict]:
    """Null-safe extraction of gameModeStats from the raw API payload."""
    try:
        gms = raw_data["data"]["attributes"]["gameModeStats"]
        return gms if isinstance(gms, dict) and gms else None
    except (TypeError, KeyError):
        return None

# ──────────────────────────────────────────────────────────────────────────────
# ANALYTICS LAYER
# ──────────────────────────────────────────────────────────────────────────────
def calculate_metrics(rs: RawStats) -> ComputedMetrics:
    """
    Convert raw summed stats into all display-ready metrics.
    Every formula is zero-division safe.
    """
    m = rs.rounds_played

    kd              = safe_div(rs.kills,                       max(1, rs.deaths))
    kda             = safe_div(rs.kills + rs.assists,          max(1, rs.deaths))
    adr             = safe_div(rs.damage_dealt,                max(1, m))
    kpm             = safe_div(rs.kills,                       max(1, m))
    headshot_pct    = safe_div(rs.headshot_kills * 100,        max(1, rs.kills))
    win_rate        = safe_div(rs.wins * 100,                  max(1, m))
    top10_pct       = safe_div(rs.top10s * 100,                max(1, m))
    avg_survival_s  = safe_div(rs.survival_time,               max(1, m))
    avg_survival_min = round(avg_survival_s / 60, 2)

    tier      = calculate_tier(adr=adr, kd=kd, win_rate=win_rate)
    playstyle = detect_playstyle(
        adr=adr, kpm=kpm,
        revives=rs.revives, matches=m,
        win_rate=win_rate, assists=rs.assists,
        avg_survival_min=avg_survival_min,
    )

    return ComputedMetrics(
        matches         = m,
        wins            = rs.wins,
        kills           = rs.kills,
        deaths          = rs.deaths,
        assists         = rs.assists,
        revives         = rs.revives,
        losses          = max(0, m - rs.wins),
        kd              = kd,
        kda             = kda,
        adr             = adr,
        kpm             = kpm,
        headshot_pct    = headshot_pct,
        win_rate        = win_rate,
        top10_pct       = top10_pct,
        avg_survival_min = avg_survival_min,
        tier            = tier,
        playstyle       = playstyle,
    )


def calculate_tier(adr: float, kd: float, win_rate: float) -> str:
    if adr >= 400 and kd >= 3.0 and win_rate >= 15.0:
        return "S"
    if adr >= 300 and kd >= 2.0:
        return "A"
    if adr >= 200 and kd >= 1.2:
        return "B"
    return "C"


def detect_playstyle(
    adr: float,
    kpm: float,
    revives: int,
    matches: int,
    win_rate: float,
    assists: int,
    avg_survival_min: float,
) -> str:
    """
    Heuristic playstyle detection.
    Uses per-match averages to normalise across player sample sizes.
    """
    revives_pm = safe_div(revives, max(1, matches))
    assists_pm = safe_div(assists, max(1, matches))

    if adr >= 300 and kpm >= 1.2:
        return "🔫 นักล่า"               # Fragger
    if kpm >= 1.5 and avg_survival_min < 15:
        return "⚡ บุกหน้า"              # Entry Fragger — ดุดัน เข้าปะทะเร็ว ตายเร็ว
    if revives_pm >= 0.4 and adr < 250:
        return "🩹 ซัพพอร์ต"            # Support — ปั้มเพื่อน ไม่เน้นยิง
    if win_rate >= 12.0 and assists_pm >= 1.0:
        return "🧠 ผู้นำทีม"            # IGL / Strategist — ชนะบ่อย ช่วยทีมเยอะ
    return "⚖️ รอบด้าน"                 # Balanced

# ──────────────────────────────────────────────────────────────────────────────
# EMBED (PRESENTATION LAYER)
# ──────────────────────────────────────────────────────────────────────────────
_TIER_COLORS = {
    "S": discord.Color.from_rgb(255, 215, 0),    # Gold
    "A": discord.Color.from_rgb(163, 73, 230),   # Purple
    "B": discord.Color.from_rgb(32, 102, 220),   # Blue
    "C": discord.Color.from_rgb(130, 130, 130),  # Grey
}
_TIER_BADGE = {"S": "🥇 S-Tier", "A": "💜 A-Tier", "B": "🔵 B-Tier", "C": "⚪ C-Tier"}
_COL = "` "    # closing backtick + space for monospaced label rows


def _row(label: str, value: str, width: int = 18) -> str:
    """Produce a monospaced label-value row for consistent embed alignment."""
    return f"`{label:<{width}}{_COL}**{value}**\n"


def build_stats_embed(
    player_name: str,
    mode_label: str,
    m: ComputedMetrics,
    avatar_url: str,
    from_cache: bool = False,
) -> discord.Embed:

    color  = _TIER_COLORS.get(m.tier, _TIER_COLORS["C"])
    badge  = _TIER_BADGE.get(m.tier, "⚪ C-Tier")

    embed = discord.Embed(
        title       = f"📊  {player_name}  ·  {mode_label.upper()}",
        description = f"{badge}  ·  {m.playstyle}",
        color       = color,
        timestamp   = discord.utils.utcnow(),
    )
    embed.set_thumbnail(url=avatar_url)

    # ── 🔥 Combat ─────────────────────────────────────────────────────────────
    embed.add_field(
        name="🔥  Combat",
        value=(
            _row("Kills",        f"{m.kills:,}")
          + _row("Deaths",       f"{m.deaths:,}")
          + _row("K/D",          f"{m.kd}")
          + _row("KDA",          f"{m.kda}")
          + _row("Headshot %",   f"{m.headshot_pct}%")
        ),
        inline=True,
    )

    # ── 🧠 Tactical ───────────────────────────────────────────────────────────
    embed.add_field(
        name="🧠  Tactical",
        value=(
            _row("ADR",            f"{m.adr:,.1f}")
          + _row("KPM",            f"{m.kpm}")
          + _row("Assists",        f"{m.assists:,}")
          + _row("Revives",        f"{m.revives:,}")
          + _row("Avg Survival",   f"{m.avg_survival_min} min")
        ),
        inline=True,
    )

    # ── spacer ────────────────────────────────────────────────────────────────
    embed.add_field(name="\u200b", value="\u200b", inline=False)

    # ── 🏆 Performance ────────────────────────────────────────────────────────
    embed.add_field(
        name="🏆  Performance",
        value=(
            _row("Matches",    f"{m.matches:,}")
          + _row("Wins",       f"{m.wins:,}")
          + _row("Losses",     f"{m.losses:,}")
          + _row("Win Rate",   f"{m.win_rate}%")
          + _row("Top 10 %",   f"{m.top10_pct}%")
        ),
        inline=False,
    )

    cache_note = "Cached data" if from_cache else "Live data"
    embed.set_footer(text=f"{cache_note}  ·  PUBG Tactical Engine v2")
    return embed

# ──────────────────────────────────────────────────────────────────────────────
# API LAYER
# ──────────────────────────────────────────────────────────────────────────────
_url_locks: dict[str, asyncio.Lock] = {}


async def fetch_pubg_data(
    session: aiohttp.ClientSession,
    url: str,
    retries: int = 3,
) -> Optional[dict]:
    """
    HTTP GET with:
    - Per-URL asyncio.Lock to prevent duplicate in-flight requests
    - Retry-on-429 with Retry-After respect
    - 404 short-circuit (no retry)
    - Exponential back-off on other failures
    """
    if url not in _url_locks:
        _url_locks[url] = asyncio.Lock()

    async with _url_locks[url]:
        for attempt in range(retries):
            try:
                async with session.get(url, headers=PUBG_HEADERS) as resp:
                    if resp.status == 429:
                        delay = int(resp.headers.get("Retry-After", 2))
                        log.warning("Rate-limited; retrying in %ds", delay)
                        await asyncio.sleep(delay)
                        continue
                    if resp.status == 404:
                        return None
                    if resp.status != 200:
                        log.warning("HTTP %d on attempt %d for %s", resp.status, attempt + 1, url)
                        await asyncio.sleep(2 ** attempt)
                        continue
                    return await resp.json()
            except asyncio.TimeoutError:
                log.warning("Timeout on attempt %d for %s", attempt + 1, url)
                await asyncio.sleep(2 ** attempt)
            except aiohttp.ClientError as exc:
                log.warning("ClientError on attempt %d: %s", attempt + 1, exc)
                await asyncio.sleep(2 ** attempt)
            except Exception as exc:
                log.exception("Unexpected error fetching %s: %s", url, exc)
                await asyncio.sleep(1)
    return None


async def resolve_player_id(
    session: aiohttp.ClientSession,
    cache: SQLiteCache,
    player_name: str,
) -> Optional[str]:
    key    = f"player_id:{player_name.lower()}"
    cached = cache.get(key)
    if cached:
        return cached

    url  = f"{PUBG_BASE_URL}/players?filter[playerNames]={player_name}"
    data = await fetch_pubg_data(session, url)

    try:
        pid: str = data["data"][0]["id"]
    except (TypeError, KeyError, IndexError):
        return None

    cache.set(key, pid)
    return pid


async def get_cached_stats(
    session: aiohttp.ClientSession,
    cache: SQLiteCache,
    player_id: str,
) -> Optional[dict]:
    import json as _json

    key    = f"lifetime:{player_id}"
    cached = cache.get(key)
    if cached:
        try:
            return _json.loads(cached)
        except _json.JSONDecodeError:
            pass   # corrupted entry; re-fetch

    url  = f"{PUBG_BASE_URL}/players/{player_id}/seasons/lifetime"
    data = await fetch_pubg_data(session, url)
    if data:
        cache.set(key, _json.dumps(data))
    return data

# ──────────────────────────────────────────────────────────────────────────────
# COG
# ──────────────────────────────────────────────────────────────────────────────
GUILD_OBJ = discord.Object(id=GUILD_ID)


class StatsCog(commands.Cog):
    """PUBG Tactical stats cog — /stats command."""

    def __init__(self, bot: commands.Bot) -> None:
        self.bot    = bot
        self.cache  = SQLiteCache(DB_PATH, ttl=CACHE_TTL)
        self.session: Optional[aiohttp.ClientSession] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    async def cog_load(self) -> None:
        timeout        = aiohttp.ClientTimeout(total=10, connect=5)
        connector      = aiohttp.TCPConnector(limit=20)
        self.session   = aiohttp.ClientSession(timeout=timeout, connector=connector)
        self._cleaner  = asyncio.create_task(self._cache_cleaner())
        log.info("StatsCog loaded.")

    async def cog_unload(self) -> None:
        self._cleaner.cancel()
        if self.session and not self.session.closed:
            await self.session.close()
        log.info("StatsCog unloaded.")

    async def _cache_cleaner(self) -> None:
        while True:
            await asyncio.sleep(300)
            evicted = self.cache.purge_expired()
            if evicted:
                log.debug("Cache purged %d expired rows", evicted)

    # ── /stats ────────────────────────────────────────────────────────────────
    @app_commands.command(name="stats", description="ดูสถิติ PUBG lifetime")
    @app_commands.guilds(GUILD_OBJ)
    @app_commands.describe(
        player_name = "ชื่อในเกม PUBG",
        mode        = "เลือกโหมด (default: Auto)",
    )
    @app_commands.choices(mode=[
        app_commands.Choice(name="Auto",    value="auto"),
        app_commands.Choice(name="Overall", value="overall"),
        app_commands.Choice(name="Solo",    value="solo"),
        app_commands.Choice(name="Duo",     value="duo"),
        app_commands.Choice(name="Squad",   value="squad"),
    ])
    async def stats(
        self,
        interaction: discord.Interaction,
        player_name: str,
        mode: app_commands.Choice[str] = None,
    ) -> None:

        await interaction.response.defer()

        selected = mode.value if mode else "auto"

        # ── 1. Resolve player ─────────────────────────────────────────────────
        player_id = await resolve_player_id(self.session, self.cache, player_name)
        if not player_id:
            await self._err(interaction, "ไม่พบผู้เล่น — กรุณาตรวจสอบชื่อ")
            return

        # ── 2. Fetch stats ────────────────────────────────────────────────────
        cache_key  = f"lifetime:{player_id}"
        from_cache = self.cache.get(cache_key) is not None

        raw_data = await get_cached_stats(self.session, self.cache, player_id)
        if not raw_data:
            await self._err(interaction, "ดึงข้อมูลสถิติไม่สำเร็จ — โปรดลองใหม่ภายหลัง")
            return

        # ── 3. Extract game mode stats ────────────────────────────────────────
        gms = extract_game_mode_stats(raw_data)
        if not gms:
            await self._err(interaction, "ยังไม่มีสถิติสำหรับผู้เล่นนี้")
            return

        # ── 4. Resolve mode & merge ───────────────────────────────────────────
        mode_label = selected

        if selected == "auto":
            mode_label = auto_detect_best_mode(gms) or ""
            if not mode_label:
                await self._err(interaction, "ไม่พบข้อมูลโหมดใดเลย")
                return
            raw_stats = merge_modes(gms, mode_label)

        elif selected == "overall":
            mode_label = "Overall"
            raw_stats  = merge_modes(gms, base_mode=None)

        else:
            raw_stats = merge_modes(gms, selected)

        if not raw_stats:
            await self._err(interaction, f"ไม่มีข้อมูลสำหรับโหมด **{selected}**")
            return

        if raw_stats.rounds_played == 0:
            await self._err(interaction, "ผู้เล่นนี้ยังไม่มีแมทช์ในโหมดที่เลือก")
            return

        # ── 5. Compute & render ───────────────────────────────────────────────
        metrics = calculate_metrics(raw_stats)
        embed   = build_stats_embed(
            player_name = player_name,
            mode_label  = mode_label,
            m           = metrics,
            avatar_url  = interaction.user.display_avatar.url,
            from_cache  = from_cache,
        )
        await interaction.followup.send(embed=embed)

    # ── Dev: cache diagnostics ────────────────────────────────────────────────
    @app_commands.command(name="dev_cache", description="[Dev] Cache diagnostics")
    @app_commands.guilds(GUILD_OBJ)
    async def dev_cache(self, interaction: discord.Interaction) -> None:
        if interaction.user.id != OWNER_ID:
            await interaction.response.send_message("❌ Dev only.", ephemeral=True)
            return
        evicted = self.cache.purge_expired()
        await interaction.response.send_message(
            f"🧠 **SQLite Cache**\n"
            f"L1 (memory): `{len(self.cache._mem)}` entries\n"
            f"Expired evicted now: `{evicted}`\n"
            f"TTL: `{self.cache.ttl}s`",
            ephemeral=True,
        )

    # ── Helper ────────────────────────────────────────────────────────────────
    @staticmethod
    async def _err(interaction: discord.Interaction, msg: str) -> None:
        await interaction.followup.send(f"❌ {msg}", ephemeral=True)


# ──────────────────────────────────────────────────────────────────────────────
# BOT BOOTSTRAP
# ──────────────────────────────────────────────────────────────────────────────
class TacticalBot(commands.Bot):
    def __init__(self) -> None:
        intents = discord.Intents.default()
        super().__init__(command_prefix="!", intents=intents)

    async def setup_hook(self) -> None:
        await self.add_cog(StatsCog(self))
        await self.tree.sync(guild=GUILD_OBJ)
        log.info("Commands synced to guild %d", GUILD_ID)

    async def on_ready(self) -> None:
        log.info("Logged in as %s (id=%d)", self.user, self.user.id)


bot = TacticalBot()

if __name__ == "__main__":
    bot.run(TOKEN, log_handler=None)