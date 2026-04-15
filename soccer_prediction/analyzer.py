"""
Data Analyzer for UCL Soccer Prediction
Processes scraped lineup data and enriches with betting-relevant context:
- Team attack/defense strength
- Home/away advantage factors
- Player availability impact
- Lineup completeness assessment
"""

import re
from dataclasses import dataclass, field, asdict
from typing import Optional


# UCL historical home advantage factor (goals scored differential)
UCL_HOME_ADVANTAGE = 0.35  # ~0.35 more goals scored at home in UCL knockout stages


@dataclass
class PlayerStatus:
    name: str
    position: str = "Unknown"
    status: str = "AVAILABLE"  # AVAILABLE, OUT, QUESTIONABLE, DOUBTFUL, SUSPENDED, GTD
    injury_note: str = ""
    impact_score: float = 0.0  # 0-1, how much this player impacts the team


@dataclass
class TeamMatchData:
    team_name: str
    is_home: bool
    lineup: list[str] = field(default_factory=list)
    injured_players: list[PlayerStatus] = field(default_factory=list)
    formation: str = "Unknown"
    # Computed fields
    lineup_strength: float = 0.0       # 0-1, relative lineup completeness
    availability_score: float = 1.0    # 1.0 = fully fit, lower = more absences
    home_advantage_bonus: float = 0.0  # added expected goals from home advantage


@dataclass
class MatchAnalysis:
    home_team: TeamMatchData
    away_team: TeamMatchData
    match_time: str = ""
    venue: str = ""
    # Betting model outputs
    home_win_probability: float = 0.0
    draw_probability: float = 0.0
    away_win_probability: float = 0.0
    predicted_home_goals: float = 0.0
    predicted_away_goals: float = 0.0
    over_under_line: float = 2.5
    over_probability: float = 0.0
    # Context flags
    key_absences: list[str] = field(default_factory=list)
    betting_notes: list[str] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────
# Player position/impact keywords
# ──────────────────────────────────────────────────────────────

POSITION_PATTERNS = {
    "GK": ["goalkeeper", "keeper", "gk"],
    "CB": ["center back", "centre back", "cb", "defender"],
    "FB": ["fullback", "full back", "lb", "rb", "wingback", "wing back"],
    "DM": ["defensive mid", "holding mid", "dm", "cdm"],
    "CM": ["central mid", "midfielder", "cm", "mid"],
    "AM": ["attacking mid", "am", "cam", "trequartista"],
    "WI": ["winger", "wide", "lw", "rw"],
    "ST": ["striker", "forward", "centre forward", "st", "cf", "ss"],
}

# Rough impact weights by position for lineup strength
POSITION_IMPACT = {
    "GK": 0.15,
    "CB": 0.12,
    "FB": 0.08,
    "DM": 0.14,
    "CM": 0.10,
    "AM": 0.13,
    "WI": 0.09,
    "ST": 0.19,
}


def infer_position(player_text: str) -> str:
    text_lower = player_text.lower()
    for pos, keywords in POSITION_PATTERNS.items():
        if any(kw in text_lower for kw in keywords):
            return pos
    return "CM"  # default


def compute_availability_score(injured_players: list[PlayerStatus]) -> float:
    """
    Returns a score between 0 and 1 representing team fitness.
    OUT players have full impact, QUESTIONABLE/DOUBTFUL have partial.
    """
    if not injured_players:
        return 1.0

    total_impact = 0.0
    status_weights = {
        "OUT": 1.0,
        "SUSPENDED": 1.0,
        "DOUBTFUL": 0.7,
        "QUESTIONABLE": 0.5,
        "GTD": 0.4,
        "PROBABLE": 0.1,
    }

    for p in injured_players:
        weight = status_weights.get(p.status, 0.3)
        pos_impact = POSITION_IMPACT.get(p.position, 0.10)
        total_impact += weight * pos_impact

    # Cap deduction at 0.5 (even worst-case lineup still plays)
    deduction = min(total_impact, 0.5)
    return round(1.0 - deduction, 3)


def parse_injured_players(injury_lines: list[str], player_statuses: list[dict]) -> list[PlayerStatus]:
    """
    Build PlayerStatus objects from injury report lines and extracted statuses.
    """
    players = []
    seen = set()

    all_entries = [{"player": line, "status": "OUT", "raw": line} for line in injury_lines]
    all_entries.extend(player_statuses)

    for entry in all_entries:
        name = entry.get("player", "").strip()
        if not name or name in seen:
            continue
        seen.add(name)

        raw = entry.get("raw", "")
        position = infer_position(raw)
        status_str = entry.get("status", "OUT")
        impact = POSITION_IMPACT.get(position, 0.10)

        players.append(
            PlayerStatus(
                name=name,
                position=position,
                status=status_str,
                injury_note=raw,
                impact_score=impact,
            )
        )

    return players


def assess_lineup_strength(lineup: list[str]) -> float:
    """
    Rate lineup completeness 0-1 based on number of players listed.
    A full starting XI = 11 players.
    """
    if not lineup:
        return 0.5  # unknown — assume average

    count = len([p for p in lineup if len(p.strip()) > 2])
    # Normalize: 11 players = 1.0, fewer = proportionally lower
    return round(min(count / 11.0, 1.0), 3)


def compute_win_probabilities(
    home_avail: float,
    away_avail: float,
    home_lineup_str: float,
    away_lineup_str: float,
) -> tuple[float, float, float]:
    """
    Simple Elo-inspired probability model using availability and lineup strength.
    Returns (home_win_prob, draw_prob, away_win_prob).
    """
    # Base UCL home win rate ~45%, draw ~27%, away ~28%
    base_home = 0.45
    base_draw = 0.27
    base_away = 0.28

    # Adjust by relative availability
    avail_diff = home_avail - away_avail
    lineup_diff = home_lineup_str - away_lineup_str

    adjustment = (avail_diff * 0.15) + (lineup_diff * 0.10) + (UCL_HOME_ADVANTAGE * 0.05)

    home_p = base_home + adjustment
    away_p = base_away - adjustment
    draw_p = base_draw

    # Normalize to sum to 1
    total = home_p + draw_p + away_p
    home_p = round(home_p / total, 3)
    draw_p = round(draw_p / total, 3)
    away_p = round(1.0 - home_p - draw_p, 3)

    return home_p, draw_p, away_p


def compute_expected_goals(
    is_home: bool,
    avail_score: float,
    lineup_strength: float,
    ucl_avg_goals_per_team: float = 1.35,
) -> float:
    """
    Estimate expected goals for one team.
    UCL average is ~2.7 goals/match total, ~1.35 per team.
    """
    base = ucl_avg_goals_per_team
    home_bonus = UCL_HOME_ADVANTAGE * 0.3 if is_home else 0.0
    strength_factor = avail_score * lineup_strength

    xg = base * strength_factor + home_bonus
    return round(max(xg, 0.3), 2)


def analyze_match(match: dict, player_statuses: list[dict] | None = None) -> MatchAnalysis:
    """
    Build a full MatchAnalysis from a parsed match dict.

    Args:
        match: dict from scraper.parse_matches()
        player_statuses: optional list from scraper.extract_player_statuses()

    Returns:
        MatchAnalysis dataclass
    """
    player_statuses = player_statuses or []

    # Build team data
    home = TeamMatchData(
        team_name=match.get("home_team", "Home Team"),
        is_home=True,
        lineup=match.get("home_lineup", []),
    )
    away = TeamMatchData(
        team_name=match.get("away_team", "Away Team"),
        is_home=False,
        lineup=match.get("away_lineup", []),
    )

    # Injury processing
    all_injuries = parse_injured_players(match.get("injury_report", []), player_statuses)

    # Simple heuristic: first half of injuries = home, second half = away
    mid = len(all_injuries) // 2
    home.injured_players = all_injuries[:mid]
    away.injured_players = all_injuries[mid:]

    # Compute scores
    home.lineup_strength = assess_lineup_strength(home.lineup)
    away.lineup_strength = assess_lineup_strength(away.lineup)
    home.availability_score = compute_availability_score(home.injured_players)
    away.availability_score = compute_availability_score(away.injured_players)
    home.home_advantage_bonus = UCL_HOME_ADVANTAGE

    # Win probabilities
    home_p, draw_p, away_p = compute_win_probabilities(
        home.availability_score,
        away.availability_score,
        home.lineup_strength,
        away.lineup_strength,
    )

    # Expected goals
    home_xg = compute_expected_goals(True, home.availability_score, home.lineup_strength)
    away_xg = compute_expected_goals(False, away.availability_score, away.lineup_strength)
    total_xg = home_xg + away_xg
    over_prob = round(1 / (1 + (2.5 / max(total_xg, 0.1)) ** 2), 3)

    # Key absence flags
    key_absences = []
    for p in home.injured_players + away.injured_players:
        if p.status in ("OUT", "SUSPENDED") and p.impact_score >= 0.12:
            key_absences.append(f"{p.name} ({p.status}, {home.team_name if p in home.injured_players else away.team_name})")

    # Betting notes
    betting_notes = []
    if home.availability_score < 0.8:
        betting_notes.append(f"{home.team_name} significantly weakened by injuries/suspensions")
    if away.availability_score < 0.8:
        betting_notes.append(f"{away.team_name} significantly weakened by injuries/suspensions")
    if abs(home_p - away_p) < 0.05:
        betting_notes.append("Very evenly matched — draw value possible")
    if total_xg > 3.0:
        betting_notes.append("High-scoring match expected — consider OVER 2.5")
    elif total_xg < 2.0:
        betting_notes.append("Low-scoring match expected — consider UNDER 2.5")

    return MatchAnalysis(
        home_team=home,
        away_team=away,
        match_time=match.get("match_time", "TBD"),
        home_win_probability=home_p,
        draw_probability=draw_p,
        away_win_probability=away_p,
        predicted_home_goals=home_xg,
        predicted_away_goals=away_xg,
        over_under_line=2.5,
        over_probability=over_prob,
        key_absences=key_absences,
        betting_notes=betting_notes,
    )


def format_analysis_for_claude(analyses: list[MatchAnalysis]) -> str:
    """
    Format all match analyses into a structured text prompt for Claude AI.

    Args:
        analyses: list of MatchAnalysis objects

    Returns:
        Formatted string ready to send to Claude
    """
    sections = []

    for i, m in enumerate(analyses, 1):
        home = m.home_team
        away = m.away_team

        section = f"""
## Match {i}: {home.team_name} vs {away.team_name}
**Kickoff:** {m.match_time}

### Team Availability & Strength
| Factor | {home.team_name} (Home) | {away.team_name} (Away) |
|--------|------------------------|------------------------|
| Availability Score | {home.availability_score:.1%} | {away.availability_score:.1%} |
| Lineup Strength | {home.lineup_strength:.1%} | {away.lineup_strength:.1%} |
| Home Advantage Bonus | +{home.home_advantage_bonus:.2f} xG | — |

### Starting Lineup
**{home.team_name}:** {', '.join(home.lineup[:11]) if home.lineup else 'Not yet confirmed'}
**{away.team_name}:** {', '.join(away.lineup[:11]) if away.lineup else 'Not yet confirmed'}

### Injury / Suspension Report
**{home.team_name} absentees:**
{chr(10).join(f'  - {p.name}: {p.status} ({p.injury_note[:80]})' for p in home.injured_players) or '  None reported'}

**{away.team_name} absentees:**
{chr(10).join(f'  - {p.name}: {p.status} ({p.injury_note[:80]})' for p in away.injured_players) or '  None reported'}

### Model Estimates
- Win Probabilities: **{home.team_name} {m.home_win_probability:.1%}** | Draw {m.draw_probability:.1%} | **{away.team_name} {m.away_win_probability:.1%}**
- Expected Goals: {home.team_name} **{m.predicted_home_goals}** — {away.team_name} **{m.predicted_away_goals}** (Total: {m.predicted_home_goals + m.predicted_away_goals:.2f})
- Over {m.over_under_line} Probability: **{m.over_probability:.1%}**

### Key Absences
{chr(10).join(f'  - {a}' for a in m.key_absences) or '  None identified'}

### Preliminary Betting Notes
{chr(10).join(f'  - {n}' for n in m.betting_notes) or '  No specific flags'}
"""
        sections.append(section.strip())

    header = f"""# UCL Match Analysis Report
*Generated for betting prediction — {len(analyses)} match(es) found*
*Data source: RotoWire UCL Lineups*

---
"""
    return header + "\n\n---\n\n".join(sections)


def analyses_to_dict(analyses: list[MatchAnalysis]) -> list[dict]:
    """Serialize MatchAnalysis objects to plain dicts for JSON output."""
    result = []
    for m in analyses:
        d = asdict(m)
        result.append(d)
    return result
