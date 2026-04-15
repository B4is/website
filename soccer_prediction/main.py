"""
UCL Soccer Prediction System — Main Entry Point
Usage:
    python main.py [--stream] [--save] [--context "your notes"]

Environment variables required:
    FIRECRAWL_API_KEY   — your Firecrawl API key
    ANTHROPIC_API_KEY   — your Anthropic API key

Options:
    --stream            Stream Claude's response in real-time (default: False)
    --save              Save outputs to files (default: False)
    --context TEXT      Extra context to pass to Claude (e.g. current odds)
    --model MODEL       Claude model to use (default: claude-opus-4-6)
    --cache             Use cached raw data file instead of scraping live
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()

from scraper import scrape_ucl_lineups, parse_matches, extract_player_statuses, save_raw_data
from analyzer import analyze_match, format_analysis_for_claude, analyses_to_dict
from predictor import (
    get_predictions,
    get_predictions_stream,
    save_predictions,
    format_prediction_report,
)


OUTPUT_DIR = Path(__file__).parent / "output"


def parse_args():
    parser = argparse.ArgumentParser(
        description="UCL Soccer Prediction System powered by Firecrawl + Claude AI"
    )
    parser.add_argument("--stream", action="store_true", help="Stream Claude response")
    parser.add_argument("--save", action="store_true", help="Save outputs to files")
    parser.add_argument("--context", type=str, default="", help="Extra betting context")
    parser.add_argument("--model", type=str, default="claude-opus-4-6", help="Claude model")
    parser.add_argument("--cache", type=str, default=None, help="Path to cached raw JSON file")
    return parser.parse_args()


def load_cached_data(cache_path: str) -> dict:
    with open(cache_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[Main] Loaded cached data from {cache_path}")
    return data


def run(args):
    # ── API Keys ──────────────────────────────────────────────────────────────
    firecrawl_key = os.environ.get("FIRECRAWL_API_KEY")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")  # optional — uses env if None

    if not firecrawl_key and not args.cache:
        print(
            "ERROR: FIRECRAWL_API_KEY is not set.\n"
            "Set it in your .env file or as an environment variable.\n"
            "Or use --cache <path> to load previously scraped data."
        )
        sys.exit(1)

    # ── Step 1: Scrape or load cache ──────────────────────────────────────────
    if args.cache:
        raw_data = load_cached_data(args.cache)
    else:
        raw_data = scrape_ucl_lineups(api_key=firecrawl_key)
        if args.save:
            save_raw_data(raw_data, str(OUTPUT_DIR))

    # ── Step 2: Parse matches ─────────────────────────────────────────────────
    matches = parse_matches(raw_data)
    player_statuses = extract_player_statuses(raw_data.get("markdown", ""))

    if not matches:
        print("\n[Main] No matches found in scraped data.")
        print("[Main] This may happen when:")
        print("  - No UCL matches are scheduled today")
        print("  - Lineups haven't been released yet")
        print("  - The page structure has changed")
        print("\n[Main] Falling back to raw markdown preview:\n")
        print(raw_data.get("markdown", "")[:2000])
        sys.exit(0)

    print(f"\n[Main] Found {len(matches)} match(es) and {len(player_statuses)} player statuses\n")

    # ── Step 3: Analyze ───────────────────────────────────────────────────────
    analyses = [analyze_match(m, player_statuses) for m in matches]
    formatted = format_analysis_for_claude(analyses)

    print("\n" + "=" * 70)
    print("MATCH ANALYSIS SUMMARY")
    print("=" * 70)
    print(formatted)

    # ── Step 4: Claude Prediction ─────────────────────────────────────────────
    print("\n[Main] Requesting AI predictions from Claude...\n")

    if args.stream:
        predictions_text = ""
        for chunk in get_predictions_stream(
            formatted,
            anthropic_api_key=anthropic_key,
            additional_context=args.context,
            model=args.model,
        ):
            print(chunk, end="", flush=True)
            predictions_text += chunk
        print()
    else:
        predictions_text = get_predictions(
            formatted,
            anthropic_api_key=anthropic_key,
            additional_context=args.context,
            model=args.model,
        )
        print("\n" + "=" * 70)
        print("CLAUDE AI PREDICTIONS")
        print("=" * 70)
        print(predictions_text)

    # ── Step 5: Save outputs ──────────────────────────────────────────────────
    if args.save:
        OUTPUT_DIR.mkdir(exist_ok=True)
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        # Save prediction text
        pred_path = OUTPUT_DIR / f"predictions_{timestamp}.md"
        save_predictions(predictions_text, str(pred_path))

        # Save full report JSON
        report = format_prediction_report(
            raw_markdown=raw_data.get("markdown", ""),
            analyses_dict=analyses_to_dict(analyses),
            predictions=predictions_text,
            scraped_at=raw_data.get("scraped_at", ""),
        )
        report_path = OUTPUT_DIR / f"report_{timestamp}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[Main] Full report saved to {report_path}")

    print("\n[Main] Done.")


if __name__ == "__main__":
    args = parse_args()
    run(args)
