"""
RotoWire UCL Lineup Scraper using Firecrawl
Scrapes team lineups, player status, and match data from RotoWire
"""

import os
import json
import re
from datetime import datetime
from firecrawl import FirecrawlApp


ROTOWIRE_UCL_URL = "https://www.rotowire.com/soccer/lineups.php?league=UCL"


def scrape_ucl_lineups(api_key: str) -> dict:
    """
    Scrape UCL lineup data from RotoWire using Firecrawl.

    Args:
        api_key: Firecrawl API key

    Returns:
        dict with raw scraped data including markdown content and metadata
    """
    app = FirecrawlApp(api_key=api_key)

    print(f"[Scraper] Fetching UCL lineups from RotoWire...")
    result = app.scrape_url(
        ROTOWIRE_UCL_URL,
        formats=["markdown", "html"],
        actions=[
            {"type": "wait", "milliseconds": 3000},
        ],
    )

    if not result or not result.markdown:
        raise ValueError("Firecrawl returned empty result")

    print(f"[Scraper] Successfully scraped {len(result.markdown)} characters")
    return {
        "url": ROTOWIRE_UCL_URL,
        "scraped_at": datetime.utcnow().isoformat(),
        "markdown": result.markdown,
        "html": result.html if hasattr(result, "html") else None,
    }


def parse_matches(raw_data: dict) -> list[dict]:
    """
    Parse match data from scraped markdown content.
    Extracts teams, lineups, injuries, and match context.

    Args:
        raw_data: dict from scrape_ucl_lineups()

    Returns:
        list of match dicts
    """
    markdown = raw_data.get("markdown", "")
    matches = []

    # Split content into match blocks
    # RotoWire typically uses team name headers and lineup sections
    lines = markdown.split("\n")

    current_match = None
    current_section = None
    home_team_lines = []
    away_team_lines = []
    injury_lines = []

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Detect match header patterns: "Team A vs Team B" or "Team A at Team B"
        vs_match = re.search(
            r"^#+\s*(.+?)\s+(?:vs\.?|@|at)\s+(.+?)(?:\s*[-|].*)?$", line, re.IGNORECASE
        )
        if vs_match:
            # Save previous match
            if current_match:
                current_match["home_lineup"] = home_team_lines
                current_match["away_lineup"] = away_team_lines
                current_match["injury_report"] = injury_lines
                matches.append(current_match)

            home_team = vs_match.group(1).strip().strip("#").strip()
            away_team = vs_match.group(2).strip()
            current_match = {
                "home_team": home_team,
                "away_team": away_team,
                "match_time": "",
                "venue": "",
                "home_lineup": [],
                "away_lineup": [],
                "injury_report": [],
                "raw_lines": [],
            }
            home_team_lines = []
            away_team_lines = []
            injury_lines = []
            current_section = None

        elif current_match:
            current_match["raw_lines"].append(line)

            # Detect time/venue info
            time_match = re.search(
                r"(\d{1,2}:\d{2}\s*[AP]M|\d{1,2}:\d{2})\s*(?:ET|CT|MT|PT)?", line
            )
            if time_match and not current_match["match_time"]:
                current_match["match_time"] = time_match.group(0)

            # Detect section headers
            line_lower = line.lower()
            if any(kw in line_lower for kw in ["lineup", "starting xi", "formation"]):
                current_section = "lineup"
            elif any(kw in line_lower for kw in ["injur", "doubtful", "questionable", "out ", "gtd"]):
                current_section = "injury"

            # Collect player entries (lines with player-like patterns)
            if re.search(r"^[-*•]\s+\w", line) or re.search(r"^\d+\.\s+\w", line):
                player_entry = line.lstrip("-*•0123456789. ")
                if current_section == "injury":
                    injury_lines.append(player_entry)
                else:
                    # Alternate home/away based on position or just append to current
                    home_team_lines.append(player_entry)

        i += 1

    # Save last match
    if current_match:
        current_match["home_lineup"] = home_team_lines
        current_match["away_lineup"] = away_team_lines
        current_match["injury_report"] = injury_lines
        matches.append(current_match)

    print(f"[Scraper] Parsed {len(matches)} matches from scraped content")
    return matches


def extract_player_statuses(markdown: str) -> list[dict]:
    """
    Extract individual player status entries (injuries, suspensions, etc.)

    Args:
        markdown: raw markdown text

    Returns:
        list of player status dicts
    """
    statuses = []
    status_keywords = {
        "out": "OUT",
        "questionable": "QUESTIONABLE",
        "doubtful": "DOUBTFUL",
        "gtd": "GAME-TIME DECISION",
        "probable": "PROBABLE",
        "suspended": "SUSPENDED",
        "injured": "INJURED",
    }

    for line in markdown.split("\n"):
        line_lower = line.lower()
        for keyword, label in status_keywords.items():
            if keyword in line_lower:
                # Try to extract player name (usually first capitalized word group)
                name_match = re.search(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", line)
                if name_match:
                    statuses.append(
                        {
                            "player": name_match.group(1),
                            "status": label,
                            "raw": line.strip(),
                        }
                    )
                    break

    return statuses


def save_raw_data(raw_data: dict, output_dir: str = ".") -> str:
    """Save raw scraped data to a JSON file for caching/debugging."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"ucl_raw_{timestamp}.json")
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(raw_data, f, ensure_ascii=False, indent=2)
    print(f"[Scraper] Raw data saved to {filename}")
    return filename
