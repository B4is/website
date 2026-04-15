"""
Claude AI Prediction Engine
Sends analyzed UCL match data to Claude for expert betting predictions.
Uses streaming for real-time output and prompt caching for efficiency.
"""

import anthropic
import json
from typing import Generator


SYSTEM_PROMPT = """You are an expert soccer betting analyst specializing in UEFA Champions League (UCL) matches.
You have deep knowledge of:
- European football team tactics and playing styles
- Player importance and positional value in modern football
- UCL-specific patterns (home/away dynamics, two-leg ties, group vs knockout differences)
- Asian handicap, 1X2, Over/Under, and Both Teams to Score (BTTS) markets
- How injuries and suspensions affect team performance and market value

When given match data including lineups, injury reports, and model estimates, you will:
1. Analyze the tactical impact of key absences
2. Assess home/away advantage in the specific context
3. Identify market inefficiencies or value bets
4. Provide clear, structured predictions with confidence levels
5. Flag any caveats or uncertainties

Always provide:
- Overall match verdict (Home Win / Draw / Away Win)
- Recommended bet(s) with stake sizing (1-5 units, 5 = highest confidence)
- Over/Under recommendation
- BTTS recommendation
- Key risk factors

Be concise but comprehensive. Use data-driven reasoning."""


def build_prediction_prompt(formatted_analysis: str, additional_context: str = "") -> str:
    """
    Build the user prompt for Claude with the match analysis.

    Args:
        formatted_analysis: output from analyzer.format_analysis_for_claude()
        additional_context: any extra context (odds, recent form, etc.)

    Returns:
        Full user prompt string
    """
    prompt = f"""Please analyze the following UCL matches and provide betting predictions.

{formatted_analysis}
"""
    if additional_context:
        prompt += f"""
## Additional Context
{additional_context}
"""

    prompt += """
---

Based on the above data, please provide:

1. **For each match:** A detailed prediction covering:
   - Tactical analysis of lineups and absences
   - Match result prediction (1X2) with confidence %
   - Asian Handicap recommendation
   - Over/Under 2.5 goals recommendation
   - Both Teams to Score (BTTS) Yes/No
   - Best Value Bet with stake (1-5 units)

2. **Summary Table** at the end with all recommendations

3. **Risk Warnings** for any matches with high uncertainty

Format your response clearly with match headers and structured sections.
"""
    return prompt


def get_predictions_stream(
    analysis_text: str,
    anthropic_api_key: str | None = None,
    additional_context: str = "",
    model: str = "claude-opus-4-6",
) -> Generator[str, None, None]:
    """
    Stream predictions from Claude AI.
    Uses prompt caching on the system prompt for efficiency.

    Args:
        analysis_text: formatted analysis from analyzer.format_analysis_for_claude()
        anthropic_api_key: Anthropic API key (uses ANTHROPIC_API_KEY env var if None)
        additional_context: extra context to include
        model: Claude model to use

    Yields:
        str chunks of the Claude response as they stream
    """
    client = anthropic.Anthropic(api_key=anthropic_api_key) if anthropic_api_key else anthropic.Anthropic()

    user_prompt = build_prediction_prompt(analysis_text, additional_context)

    print(f"\n[Predictor] Sending data to Claude ({model}) for predictions...")
    print("[Predictor] Streaming response:\n")
    print("=" * 70)

    with client.messages.stream(
        model=model,
        max_tokens=4096,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},  # cache system prompt
            }
        ],
        messages=[
            {
                "role": "user",
                "content": user_prompt,
            }
        ],
    ) as stream:
        for text in stream.text_stream:
            yield text

    print("\n" + "=" * 70)


def get_predictions(
    analysis_text: str,
    anthropic_api_key: str | None = None,
    additional_context: str = "",
    model: str = "claude-opus-4-6",
) -> str:
    """
    Get full predictions from Claude AI (non-streaming).
    Returns complete response text.

    Args:
        analysis_text: formatted analysis from analyzer.format_analysis_for_claude()
        anthropic_api_key: Anthropic API key
        additional_context: extra context to include
        model: Claude model to use

    Returns:
        Complete prediction text from Claude
    """
    client = anthropic.Anthropic(api_key=anthropic_api_key) if anthropic_api_key else anthropic.Anthropic()

    user_prompt = build_prediction_prompt(analysis_text, additional_context)

    print(f"[Predictor] Sending data to Claude ({model}) for predictions...")

    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {
                "role": "user",
                "content": user_prompt,
            }
        ],
    )

    result = response.content[0].text
    print(f"[Predictor] Received {len(result)} character response")

    # Log cache usage if available
    if hasattr(response, "usage"):
        usage = response.usage
        print(f"[Predictor] Tokens — input: {usage.input_tokens}, output: {usage.output_tokens}", end="")
        if hasattr(usage, "cache_read_input_tokens") and usage.cache_read_input_tokens:
            print(f", cache_read: {usage.cache_read_input_tokens}", end="")
        if hasattr(usage, "cache_creation_input_tokens") and usage.cache_creation_input_tokens:
            print(f", cache_created: {usage.cache_creation_input_tokens}", end="")
        print()

    return result


def save_predictions(predictions: str, output_path: str) -> None:
    """Save prediction text to a file."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(predictions)
    print(f"[Predictor] Predictions saved to {output_path}")


def format_prediction_report(
    raw_markdown: str,
    analyses_dict: list[dict],
    predictions: str,
    scraped_at: str,
) -> dict:
    """
    Bundle everything into a final report dict.

    Args:
        raw_markdown: original scraped markdown
        analyses_dict: serialized MatchAnalysis list
        predictions: Claude's prediction text
        scraped_at: ISO timestamp of scrape

    Returns:
        Full report dict
    """
    return {
        "report_type": "UCL Betting Prediction",
        "scraped_at": scraped_at,
        "matches_analyzed": len(analyses_dict),
        "analyses": analyses_dict,
        "claude_predictions": predictions,
    }
