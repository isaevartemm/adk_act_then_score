#!/usr/bin/env python3
"""
Generate HTML trajectory reports from trajectory JSON data and ADK evaluation results.

This script combines:
- Trajectory data (screenshots, page descriptions, actions) from my_agent/trajectory_logger.py
- ADK conversation history (reasoning, tool calls) from eval results

Output: Clean HTML files with visual step-by-step execution logs.
"""

import json
import os
import glob
import html
import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


# HTML template with simple, clean styling
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Trajectory Report - {eval_id}</title>
    <style>
        :root {{
            --bg-primary: #1a1b26;
            --bg-secondary: #24283b;
            --bg-tertiary: #2f334d;
            --text-primary: #c0caf5;
            --text-secondary: #9aa5ce;
            --text-muted: #565f89;
            --accent-blue: #7aa2f7;
            --accent-green: #9ece6a;
            --accent-red: #f7768e;
            --accent-yellow: #e0af68;
            --accent-purple: #bb9af7;
            --border-color: #3b4261;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
            background-color: var(--bg-primary);
            color: var(--text-primary);
            line-height: 1.6;
            padding: 20px;
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}

        header {{
            background: linear-gradient(135deg, var(--bg-secondary), var(--bg-tertiary));
            padding: 24px;
            border-radius: 12px;
            margin-bottom: 24px;
            border: 1px solid var(--border-color);
        }}

        header h1 {{
            color: var(--accent-blue);
            font-size: 1.8em;
            margin-bottom: 12px;
        }}

        .question-answer-section {{
            background: var(--bg-primary);
            padding: 16px;
            border-radius: 8px;
            margin-bottom: 16px;
            border-left: 3px solid var(--accent-blue);
        }}

        .question-answer-label {{
            color: var(--text-muted);
            font-size: 0.8em;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
        }}

        .question-answer-text {{
            color: var(--text-primary);
            font-size: 1em;
            line-height: 1.6;
        }}

        .submit-plan-section {{
            background: var(--bg-primary);
            padding: 16px;
            border-radius: 8px;
            margin-bottom: 16px;
            border-left: 3px solid var(--accent-green);
        }}

        .submit-plan-section .section-title::before {{
            content: '▣';
        }}

        .submit-plan-kv {{
            margin-bottom: 12px;
        }}

        .submit-plan-kv:last-child {{
            margin-bottom: 0;
        }}

        .submit-plan-k {{
            color: var(--text-muted);
            font-size: 0.8em;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 4px;
        }}

        .submit-plan-v {{
            color: var(--text-primary);
            font-size: 0.95em;
            line-height: 1.5;
            white-space: pre-wrap;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }}

        .meta-info {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 12px;
            font-size: 0.9em;
        }}
        .validation-section {{
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 16px 20px;
            margin-top: 24px;
        }}

        .validation-title {{
            color: var(--accent-blue);
            font-size: 0.95em;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 12px;
        }}

        .validation-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9em;
        }}

        .validation-table th,
        .validation-table td {{
            text-align: left;
            padding: 10px 12px;
            border-bottom: 1px solid var(--border-color);
            vertical-align: top;
        }}

        .validation-table th {{
            color: var(--text-muted);
            font-weight: 600;
            width: 160px;
        }}

        .validation-table tr:last-child th,
        .validation-table tr:last-child td {{
            border-bottom: none;
        }}

        .meta-item {{
            background: var(--bg-primary);
            padding: 8px 12px;
            border-radius: 6px;
            border-left: 3px solid var(--accent-purple);
        }}

        .meta-label {{
            color: var(--text-muted);
            font-size: 0.8em;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}

        .meta-value {{
            color: var(--text-primary);
            font-weight: 500;
        }}

        .status-passed {{
            color: var(--accent-green);
        }}

        .status-failed {{
            color: var(--accent-red);
        }}

        .timeline {{
            position: relative;
            padding-left: 30px;
        }}

        .timeline::before {{
            content: '';
            position: absolute;
            left: 10px;
            top: 0;
            bottom: 0;
            width: 2px;
            background: var(--border-color);
        }}

        .step {{
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            margin-bottom: 20px;
            position: relative;
            overflow: hidden;
        }}

        .step::before {{
            content: '';
            position: absolute;
            left: -24px;
            top: 24px;
            width: 12px;
            height: 12px;
            background: var(--accent-blue);
            border-radius: 50%;
            border: 2px solid var(--bg-primary);
        }}

        .step.step-action::before {{
            background: var(--accent-yellow);
        }}

        .step.step-error::before {{
            background: var(--accent-red);
        }}

        .step-header {{
            background: var(--bg-tertiary);
            padding: 16px 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            cursor: pointer;
            border-bottom: 1px solid var(--border-color);
        }}

        .step-header:hover {{
            background: #353a54;
        }}

        .step-title {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}

        .step-number {{
            background: var(--accent-blue);
            color: var(--bg-primary);
            width: 28px;
            height: 28px;
            border-radius: 6px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: bold;
            font-size: 0.85em;
        }}

        .step-type {{
            font-weight: 600;
            text-transform: capitalize;
        }}

        .step-type.type-initial_page {{
            color: var(--accent-purple);
        }}

        .step-type.type-page_description {{
            color: var(--accent-blue);
        }}

        .step-type.type-action {{
            color: var(--accent-yellow);
        }}

        .step-type.type-submit_plan {{
            color: var(--accent-green);
        }}

        .step-type.type-reflect_step {{
            color: #6adecd;
        }}

        .step-reasoning {{
            border-left: 3px solid rgba(154, 120, 255, 0.45);
        }}

        .reasoning-json {{
            white-space: pre-wrap;
            font-size: 0.85em;
            line-height: 1.5;
            margin: 0;
            padding: 12px;
            background: var(--bg-tertiary);
            border-radius: 6px;
            overflow-x: auto;
        }}

        .step-timestamp {{
            color: var(--text-muted);
            font-size: 0.85em;
        }}

        .step-content {{
            padding: 20px;
        }}

        .step-section {{
            margin-bottom: 20px;
        }}

        .step-section:last-child {{
            margin-bottom: 0;
        }}

        .section-title {{
            color: var(--accent-blue);
            font-size: 0.9em;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 10px;
            display: flex;
            align-items: center;
            gap: 8px;
        }}

        .section-title::before {{
            content: '▸';
        }}

        .url-display {{
            background: var(--bg-primary);
            padding: 10px 14px;
            border-radius: 6px;
            font-family: monospace;
            font-size: 0.9em;
            word-break: break-all;
            color: var(--accent-green);
        }}

        .screenshot-container {{
            background: var(--bg-primary);
            padding: 12px;
            border-radius: 8px;
            text-align: center;
        }}

        .screenshot {{
            max-width: 100%;
            max-height: 500px;
            border-radius: 6px;
            border: 1px solid var(--border-color);
            cursor: pointer;
            transition: transform 0.2s;
        }}

        .screenshot:hover {{
            transform: scale(1.02);
        }}

        .screenshot.fullscreen {{
            position: fixed;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            max-width: 95vw;
            max-height: 95vh;
            z-index: 1000;
        }}

        .overlay {{
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.9);
            z-index: 999;
        }}

        .overlay.active {{
            display: block;
        }}

        .actions-list {{
            background: var(--bg-primary);
            border-radius: 8px;
            padding: 12px;
            max-height: 300px;
            overflow-y: auto;
        }}

        .actions-summary {{
            display: flex;
            gap: 16px;
            flex-wrap: wrap;
            margin-bottom: 12px;
            padding-bottom: 12px;
            border-bottom: 1px solid var(--border-color);
        }}

        .action-count {{
            background: var(--bg-tertiary);
            padding: 4px 10px;
            border-radius: 4px;
            font-size: 0.85em;
        }}

        .action-item {{
            padding: 8px 12px;
            border-left: 2px solid var(--border-color);
            margin-bottom: 8px;
            font-size: 0.85em;
        }}

        .action-item:hover {{
            background: var(--bg-tertiary);
            border-left-color: var(--accent-blue);
        }}

        .action-type {{
            color: var(--accent-purple);
            font-weight: 500;
            margin-right: 8px;
        }}

        .action-target {{
            color: var(--accent-yellow);
        }}

        .action-value {{
            color: var(--accent-green);
        }}

        .action-status {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.8em;
            font-weight: 600;
        }}

        .action-status.success {{
            background: rgba(158, 206, 106, 0.2);
            color: var(--accent-green);
        }}

        .action-status.error {{
            background: rgba(247, 118, 142, 0.2);
            color: var(--accent-red);
        }}

        .reasoning-box {{
            background: var(--bg-primary);
            border-radius: 8px;
            padding: 16px;
            border-left: 3px solid var(--accent-purple);
        }}

        .reasoning-text {{
            white-space: pre-wrap;
            font-size: 0.9em;
            line-height: 1.7;
        }}

        .markdown-content {{
            background: var(--bg-primary);
            border-radius: 8px;
            padding: 16px;
            max-height: 400px;
            overflow-y: auto;
            font-size: 0.85em;
        }}

        .markdown-content pre {{
            background: var(--bg-tertiary);
            padding: 12px;
            border-radius: 6px;
            overflow-x: auto;
        }}

        .collapsible {{
            cursor: pointer;
        }}

        .collapsible-content {{
            max-height: 0;
            overflow: hidden;
            transition: max-height 0.3s ease-out;
        }}

        .collapsible-content.expanded {{
            max-height: none;
        }}

        .expand-btn {{
            background: var(--bg-tertiary);
            border: 1px solid var(--border-color);
            color: var(--text-secondary);
            padding: 6px 12px;
            border-radius: 4px;
            cursor: pointer;
            font-size: 0.8em;
            margin-top: 10px;
        }}

        .expand-btn:hover {{
            background: var(--accent-blue);
            color: var(--bg-primary);
        }}

        footer {{
            text-align: center;
            padding: 20px;
            color: var(--text-muted);
            font-size: 0.85em;
        }}

        /* Scrollbar styling */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}

        ::-webkit-scrollbar-track {{
            background: var(--bg-primary);
        }}

        ::-webkit-scrollbar-thumb {{
            background: var(--border-color);
            border-radius: 4px;
        }}

        ::-webkit-scrollbar-thumb:hover {{
            background: var(--text-muted);
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🔍 Trajectory Report</h1>
            <div class="meta-info">
                <div class="meta-item">
                    <div class="meta-label">Eval ID</div>
                    <div class="meta-value">{eval_id}</div>
                </div>
                <div class="meta-item">
                    <div class="meta-label">Task ID</div>
                    <div class="meta-value">{task_id}</div>
                </div>
                <div class="meta-item">
                    <div class="meta-label">Status</div>
                    <div class="meta-value {status_class}">{status}</div>
                </div>
                <div class="meta-item">
                    <div class="meta-label">Start Time</div>
                    <div class="meta-value">{start_time}</div>
                </div>
                <div class="meta-item">
                    <div class="meta-label">End Time</div>
                    <div class="meta-value">{end_time}</div>
                </div>
                <div class="meta-item">
                    <div class="meta-label">Total Steps</div>
                    <div class="meta-value">{total_steps}</div>
                </div>
                <div class="meta-item">
                    <div class="meta-label">Initial Question</div>
                    <div class="meta-value">{initial_question}</div>
                </div>
            </div>
        </header>

        {initial_question_section}

        {submit_plan_section}

        <div class="timeline">
            {steps_html}
        </div>

        {validation_section}

        <footer>
            Generated on {generation_time} | ADK WebArena Agent Trajectory Logger
        </footer>
    </div>

    <div class="overlay" id="overlay"></div>

    <script>
        // Toggle collapsible sections
        document.querySelectorAll('.step-header').forEach(header => {{
            header.addEventListener('click', () => {{
                const content = header.nextElementSibling;
                content.classList.toggle('expanded');
            }});
        }});

        // Screenshot fullscreen toggle
        document.querySelectorAll('.screenshot').forEach(img => {{
            img.addEventListener('click', (e) => {{
                e.stopPropagation();
                const overlay = document.getElementById('overlay');
                if (img.classList.contains('fullscreen')) {{
                    img.classList.remove('fullscreen');
                    overlay.classList.remove('active');
                }} else {{
                    img.classList.add('fullscreen');
                    overlay.classList.add('active');
                }}
            }});
        }});

        document.getElementById('overlay').addEventListener('click', () => {{
            document.querySelectorAll('.screenshot.fullscreen').forEach(img => {{
                img.classList.remove('fullscreen');
            }});
            document.getElementById('overlay').classList.remove('active');
        }});

        // Expand all content on page load
        document.querySelectorAll('.collapsible-content').forEach(content => {{
            content.classList.add('expanded');
        }});
    </script>
</body>
</html>
"""


STEP_TEMPLATE = """
<div class="step {step_class}">
    <div class="step-header">
        <div class="step-title">
            <span class="step-number">{step_number}</span>
            <span class="step-type type-{step_type}">{step_type_display}</span>
            {action_badge}
        </div>
        <span class="step-timestamp">{timestamp}</span>
    </div>
    <div class="step-content collapsible-content expanded">
        {url_section}
        {screenshot_section}
        {selected_action_section}
        {action_section}
        {reasoning_section}
        {actions_list_section}
        {page_content_section}
    </div>
</div>
"""


def escape_html(text: str) -> str:
    """Escape HTML special characters."""
    if text is None:
        return ""
    return html.escape(str(text))


def format_timestamp(iso_timestamp: str) -> str:
    """Format ISO timestamp to readable format."""
    try:
        dt = datetime.fromisoformat(iso_timestamp.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, AttributeError):
        return iso_timestamp or "N/A"


def get_submit_plan_from_trajectory(
    trajectory_data: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Return the submit_plan payload: top-level key from new saves, or the first
    submit_plan step's model_tool_result for older trajectory JSON.
    """
    if not isinstance(trajectory_data, dict):
        return None
    sp = trajectory_data.get("submit_plan")
    if isinstance(sp, dict) and sp:
        return sp
    for step in trajectory_data.get("steps") or []:
        if not isinstance(step, dict) or step.get("step_type") != "submit_plan":
            continue
        meta = step.get("metadata")
        if not isinstance(meta, dict):
            continue
        mtr = meta.get("model_tool_result")
        if isinstance(mtr, dict) and mtr:
            return mtr
    return None


def generate_submit_plan_section(
    submit_payload: Optional[Dict[str, Any]],
) -> str:
    """Render a summary block for submit_plan (reasoning mode) above the step timeline."""
    if not submit_payload:
        return ""
    goal = submit_payload.get("goal") or ""
    steps = submit_payload.get("steps") or ""
    assumptions = submit_payload.get("assumptions") or ""
    status = submit_payload.get("status")
    parts: List[str] = [
        '<div class="submit-plan-section">',
        '<div class="section-title" style="color: var(--accent-green);">'
        "Initial plan (submit_plan)</div>",
    ]
    if status is not None and str(status) != "":
        parts.append(
            '<div class="submit-plan-kv"><div class="submit-plan-k">status</div>'
            f'<div class="submit-plan-v">{escape_html(str(status))}</div></div>'
        )
    parts.append(
        '<div class="submit-plan-kv"><div class="submit-plan-k">goal</div>'
        f'<div class="submit-plan-v">{escape_html(str(goal))}</div></div>'
    )
    parts.append(
        '<div class="submit-plan-kv"><div class="submit-plan-k">steps</div>'
        f'<div class="submit-plan-v">{escape_html(str(steps))}</div></div>'
    )
    if assumptions:
        parts.append(
            '<div class="submit-plan-kv"><div class="submit-plan-k">assumptions</div>'
            f'<div class="submit-plan-v">{escape_html(str(assumptions))}</div></div>'
        )
    parts.append("</div>")
    return "\n" + "\n".join(parts) + "\n"


def format_step_type(step_type: str) -> str:
    """Format step type for display."""
    type_map = {
        "initial_page": "Initial Page Load",
        "page_description": "Page Description",
        "action": "Action Execution",
        "submit_plan": "Plan (submit_plan)",
        "reflect_step": "Reflection (reflect_step)",
    }
    return type_map.get(step_type, step_type.replace("_", " ").title())


def generate_url_section(url: str) -> str:
    """Generate URL display section."""
    if not url:
        return ""
    return f"""
    <div class="step-section">
        <div class="section-title">URL</div>
        <div class="url-display">{escape_html(url)}</div>
    </div>
    """


def _screenshot_img_src(
    screenshot_base64: Optional[str],
    screenshot_path: Optional[str],
    html_output_path: Optional[str],
) -> Optional[str]:
    if screenshot_base64:
        return f"data:image/png;base64,{screenshot_base64}"
    if not screenshot_path:
        return None
    path = screenshot_path
    if html_output_path:
        html_dir = os.path.dirname(os.path.abspath(html_output_path))
        if not os.path.isabs(path):
            abs_img = os.path.normpath(os.path.join(html_dir, path))
        else:
            abs_img = os.path.normpath(path)
        if os.path.isfile(abs_img):
            return os.path.relpath(abs_img, html_dir).replace("\\", "/")
    if os.path.isfile(path):
        return path.replace("\\", "/")
    return None


def generate_screenshot_section(
    screenshot_base64: Optional[str],
    screenshot_path: Optional[str],
    html_output_path: Optional[str] = None,
) -> str:
    """Inline screenshot for a step (same placement as before, no separate titled section)."""
    src = _screenshot_img_src(screenshot_base64, screenshot_path, html_output_path)
    if not src:
        return ""
    return f"""
        <div class="screenshot-container">
            <img class="screenshot" src="{escape_html(src)}" alt="Page screenshot" />
        </div>
        """


def generate_action_section(action_details: Optional[Dict]) -> str:
    """Generate action execution details section."""
    if not action_details:
        return ""

    target = escape_html(action_details.get("target", ""))
    value = action_details.get("value")
    status = action_details.get("status", "unknown")
    error_message = action_details.get("error_message")

    status_class = "success" if status == "success" else "error"

    value_html = ""
    if value is not None:
        value_html = f'<span class="action-value">→ "{escape_html(value)}"</span>'

    error_html = ""
    if error_message:
        error_html = f'<div style="color: var(--accent-red); margin-top: 8px;">{escape_html(error_message)}</div>'

    return f"""
    <div class="step-section">
        <div class="section-title">Action Executed</div>
        <div class="action-item" style="border-left-color: var(--accent-yellow);">
            <span class="action-target">{target}</span>
            {value_html}
            <span class="action-status {status_class}">{status.upper()}</span>
            {error_html}
        </div>
    </div>
    """


def generate_action_badge(action_details: Optional[Dict]) -> str:
    """Generate action badge for step header."""
    if not action_details:
        return ""

    status = action_details.get("status", "unknown")
    status_class = "success" if status == "success" else "error"
    return f'<span class="action-status {status_class}">{status.upper()}</span>'


def generate_reasoning_section(reasoning: Optional[str]) -> str:
    """Generate reasoning section from conversation history."""
    if not reasoning:
        return ""

    return f"""
    <div class="step-section">
        <div class="section-title">Agent Reasoning (ADK thought)</div>
        <div class="reasoning-box">
            <div class="reasoning-text">{escape_html(reasoning)}</div>
        </div>
    </div>
    """


def generate_trajectory_reasoning_metadata_section(
    metadata: Optional[Dict[str, Any]],
) -> str:
    """Render submit_plan / reflect_step payload from trajectory JSON metadata."""
    if not isinstance(metadata, dict):
        return ""
    rtool = metadata.get("reasoning_tool")
    if rtool not in ("submit_plan", "reflect_step"):
        return ""
    args = metadata.get("tool_arguments")
    mtr = metadata.get("model_tool_result")
    parts: List[str] = []
    if args is not None:
        try:
            aj = json.dumps(args, ensure_ascii=False, indent=2)
        except (TypeError, ValueError):
            aj = str(args)
        parts.append(
            '<div class="section-title">Reasoning tool arguments</div>'
            f'<pre class="reasoning-json">{escape_html(aj)}</pre>'
        )
    if mtr is not None:
        try:
            rj = json.dumps(mtr, ensure_ascii=False, indent=2)
        except (TypeError, ValueError):
            rj = str(mtr)
        parts.append(
            '<div class="section-title">Tool result (to model)</div>'
            f'<pre class="reasoning-json">{escape_html(rj)}</pre>'
        )
    if not parts:
        return ""
    inner = "".join(parts)
    return f"""
    <div class="step-section">
        <div class="reasoning-box" style="border-left-color: #6adecd;">
            {inner}
        </div>
    </div>
    """


def generate_actions_list_section(actions: Optional[List[Dict]]) -> str:
    """Generate available actions list section."""
    if not actions:
        return ""

    # Count action types
    type_counts = {}
    for action in actions:
        action_type = action.get("type", "unknown")
        type_counts[action_type] = type_counts.get(action_type, 0) + 1

    # Generate summary
    summary_html = ""
    for action_type, count in sorted(type_counts.items()):
        summary_html += f'<span class="action-count">{action_type}: {count}</span>'

    # Generate action items (limited to first 50 for performance)
    items_html = ""
    for action in actions[:50]:
        action_type = action.get("type", "unknown")

        # Build display text based on action type
        display_parts = []
        if action.get("text"):
            display_parts.append(f'text="{escape_html(action["text"][:50])}"')
        if action.get("id"):
            display_parts.append(f'id="{escape_html(action["id"])}"')
        if action.get("href"):
            display_parts.append(f'href="{escape_html(action["href"][:50])}"')
        if action.get("name"):
            display_parts.append(f'name="{escape_html(action["name"])}"')
        if action.get("placeholder"):
            display_parts.append(f'placeholder="{escape_html(action["placeholder"][:30])}"')

        display_text = " ".join(display_parts) if display_parts else "(no identifier)"

        items_html += f"""
        <div class="action-item">
            <span class="action-type">[{action_type}]</span>
            {display_text}
        </div>
        """

    if len(actions) > 50:
        items_html += f'<div class="action-item" style="color: var(--text-muted);">... and {len(actions) - 50} more actions</div>'

    return f"""
    <div class="step-section">
        <div class="section-title">Available Actions ({len(actions)} total)</div>
        <div class="actions-list">
            <div class="actions-summary">{summary_html}</div>
            {items_html}
        </div>
    </div>
    """


def generate_page_content_section(page_description: Optional[Dict]) -> str:
    """Generate page content section (markdown preview)."""
    if not page_description:
        return ""

    markdown = page_description.get("markdown", "")
    if not markdown:
        return ""

    # Truncate long markdown content
    if len(markdown) > 5000:
        markdown = markdown[:5000] + "\n\n... (truncated)"

    return f"""
    <div class="step-section">
        <div class="section-title">Page Content (Markdown)</div>
        <div class="markdown-content">
            <pre>{escape_html(markdown)}</pre>
        </div>
    </div>
    """


def generate_selected_action_section(selected_action: Optional[str]) -> str:
    """Generate selected action section for a step."""
    if not selected_action:
        return ""

    return f"""
    <div class="step-section">
        <div class="section-title">Selected Action</div>
        <div class="action-item" style="border-left-color: var(--accent-yellow); background: var(--bg-primary); padding: 12px;">
            <span class="action-target" style="font-family: monospace; color: var(--accent-yellow);">{escape_html(selected_action)}</span>
        </div>
    </div>
    """


def generate_step_html(
    step: Dict,
    step_index: int,
    reasoning: Optional[str] = None,
    selected_action: Optional[str] = None,
    html_output_path: Optional[str] = None,
) -> str:
    """Generate HTML for a single trajectory step."""
    step_type = step.get("step_type", "unknown")
    action_details = step.get("action_details")

    # Determine step class
    step_class = f"step-{step_type}"
    if action_details and action_details.get("status") == "error":
        step_class += " step-error"
    elif step_type == "action":
        step_class += " step-action"
    elif step_type in ("submit_plan", "reflect_step"):
        step_class += " step-reasoning"

    meta = step.get("metadata")
    traj_reasoning = generate_trajectory_reasoning_metadata_section(
        meta if isinstance(meta, dict) else None
    )
    reasoning_section = traj_reasoning + generate_reasoning_section(reasoning)

    return STEP_TEMPLATE.format(
        step_class=step_class,
        step_number=step_index + 1,
        step_type=step_type,
        step_type_display=format_step_type(step_type),
        timestamp=format_timestamp(step.get("timestamp", "")),
        action_badge=generate_action_badge(action_details),
        url_section=generate_url_section(step.get("url", "")),
        screenshot_section=generate_screenshot_section(
            step.get("screenshot_base64"),
            step.get("screenshot_path"),
            html_output_path=html_output_path,
        ),
        selected_action_section=generate_selected_action_section(selected_action),
        action_section=generate_action_section(action_details),
        reasoning_section=reasoning_section,
        actions_list_section=generate_actions_list_section(
            step.get("page_description", {}).get("actions") if step.get("page_description") else None
        ),
        page_content_section=generate_page_content_section(step.get("page_description"))
    )


def _load_adk_result_file(result_file: str) -> Optional[Dict[str, Any]]:
    """Load ADK result file, handling double-encoded JSON."""
    if not os.path.exists(result_file):
        return None
    try:
        with open(result_file, "r") as f:
            data = json.load(f)
        # Some ADK result files store JSON as a string
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                return None
        if not isinstance(data, dict):
            return None
        return data
    except Exception:
        return None


def _extract_text_from_parts(parts: Any) -> Optional[str]:
    """Extract the first non-empty text or thought from parts."""
    if not isinstance(parts, list):
        return None
    for part in parts:
        if not isinstance(part, dict):
            continue
        text = part.get("text") or part.get("thought")
        if text:
            return text
    return None


def parse_adk_results(result_file: str) -> Dict[str, Any]:
    """
    Parse ADK evaluation result file to extract conversation history and reasoning.

    Args:
        result_file: Path to ADK evalset_result.json file

    Returns:
        Dictionary with eval_id -> reasoning mapping
    """
    data = _load_adk_result_file(result_file)
    if not data:
        return {}

    result = {
        "eval_status": data.get("overall_status", "unknown"),
        "cases": {},
        "by_eval_id": {}
    }

    eval_results = data.get("eval_case_results", [])
    if not isinstance(eval_results, list):
        eval_results = []

    for eval_result in eval_results:
        if not isinstance(eval_result, dict):
            continue

        session_id = eval_result.get("session_id")
        eval_id = eval_result.get("eval_id")

        case_data = {
            "session_id": session_id,
            "eval_id": eval_id,
            "initial_question": None,
            "final_answer": None,
            "reasoning_by_step": [],
            "selected_actions": [],
            "selected_perform_actions": [],
        }

        invocations = eval_result.get("eval_metric_result_per_invocation", [])
        if not isinstance(invocations, list):
            invocations = []

        for invocation in invocations:
            if not isinstance(invocation, dict):
                continue
            actual_invocation = invocation.get("actual_invocation", {})
            if not isinstance(actual_invocation, dict):
                continue

            user_content = actual_invocation.get("user_content", {})
            if isinstance(user_content, dict) and not case_data["initial_question"]:
                question_text = _extract_text_from_parts(user_content.get("parts", []))
                if question_text:
                    case_data["initial_question"] = question_text

            final_response = actual_invocation.get("final_response", {})
            if isinstance(final_response, dict):
                final_text = _extract_text_from_parts(final_response.get("parts", []))
                if final_text:
                    case_data["final_answer"] = final_text

            intermediate_data = actual_invocation.get("intermediate_data", {})
            if isinstance(intermediate_data, dict):
                events = intermediate_data.get("invocation_events", [])
                if isinstance(events, list):
                    for event in events:
                        if not isinstance(event, dict):
                            continue
                        content = event.get("content", {})
                        if not isinstance(content, dict):
                            continue
                        parts = content.get("parts", [])
                        if not isinstance(parts, list):
                            continue
                        for part in parts:
                            if not isinstance(part, dict):
                                continue
                            thought = part.get("thought")
                            if thought:
                                case_data["reasoning_by_step"].append(thought)
                            function_call = part.get("function_call")
                            if isinstance(function_call, dict):
                                tool_name = function_call.get("name", "")
                                tool_args = function_call.get("args", {}) or {}
                                if tool_name == "perform_action":
                                    target = tool_args.get("target", "")
                                    value = tool_args.get("value")
                                    if value is not None and value != "":
                                        action_str = f"{tool_name}(target='{target}', value='{value}')"
                                    else:
                                        action_str = f"{tool_name}(target='{target}')"
                                    case_data["selected_actions"].append(action_str)
                                    case_data["selected_perform_actions"].append(action_str)
                                elif tool_name == "submit_plan":
                                    goal_raw = tool_args.get("goal") or ""
                                    preview = goal_raw[:77] + "..." if len(goal_raw) > 80 else goal_raw
                                    case_data["selected_actions"].append(f"submit_plan(goal={preview!r})")
                                elif tool_name == "reflect_step":
                                    case_data["selected_actions"].append(
                                        f"{tool_name}(can_answer_yet={tool_args.get('can_answer_yet')}, "
                                        f"target={tool_args.get('target')!r})"
                                    )

        if session_id:
            result["cases"][session_id] = case_data
        if eval_id:
            result["by_eval_id"][eval_id] = case_data

    return result


def find_latest_adk_result(agent_dir: str = "my_agent", eval_id: Optional[str] = None) -> Optional[str]:
    """
    Find the latest ADK evaluation result file.

    Args:
        agent_dir: Path to agent directory
        eval_id: Optional eval ID to filter by

    Returns:
        Path to result file or None
    """
    eval_history_dir = os.path.join(agent_dir, ".adk", "eval_history")
    if not os.path.exists(eval_history_dir):
        return None

    pattern = os.path.join(eval_history_dir, "*.evalset_result.json")
    result_files = glob.glob(pattern)

    if not result_files:
        return None

    # Sort by modification time (newest first)
    result_files.sort(key=os.path.getmtime, reverse=True)

    # If eval_id specified, try to find matching file
    if eval_id:
        for result_file in result_files:
            if eval_id in os.path.basename(result_file):
                return result_file

    # Return the newest file
    return result_files[0]


def generate_trajectory_html(
    trajectory_data: Dict[str, Any],
    adk_results: Optional[Dict[str, Any]] = None,
    output_path: Optional[str] = None,
    status: str = "unknown"
) -> str:
    """
    Generate HTML trajectory report.

    Args:
        trajectory_data: Trajectory data from trajectory_logger
        adk_results: Parsed ADK evaluation results
        output_path: Optional output file path
        status: Evaluation status (passed/failed)

    Returns:
        Path to generated HTML file
    """
    session_id = trajectory_data.get("session_id", "unknown")
    task_id = trajectory_data.get("task_id", "unknown")
    steps = trajectory_data.get("steps", [])

    # Select ADK results for this session/task
    case_results = {}
    if adk_results:
        case_results = (adk_results.get("cases", {}) or {}).get(session_id, {})
        if not case_results:
            eval_id = task_id if str(task_id).startswith("task_") else f"task_{task_id}"
            case_results = (adk_results.get("by_eval_id", {}) or {}).get(eval_id, {})

    # Get initial question and final answer
    initial_question = trajectory_data.get("initial_question") or case_results.get("initial_question")
    final_answer = trajectory_data.get("final_answer") or case_results.get("final_answer")

    # Get reasoning and selected actions from ADK results
    reasoning_list = case_results.get("reasoning_by_step", []) or []
    selected_actions_list = case_results.get("selected_actions", []) or []
    perform_actions_list: List[str] = list(
        case_results.get("selected_perform_actions") or []
    )
    if not perform_actions_list:
        perform_actions_list = [
            s
            for s in selected_actions_list
            if isinstance(s, str) and s.startswith("perform_action")
        ]

    if output_path is None:
        output_dir = os.path.join("eval_sets", "trajectories")
        os.makedirs(output_dir, exist_ok=True)
        session_id = trajectory_data.get("session_id", "unknown")
        output_path = os.path.join(
            output_dir, f"trajectory_{session_id}_{task_id}.html"
        )
    else:
        out_parent = os.path.dirname(os.path.abspath(output_path))
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)

    # Generate steps HTML
    steps_html = ""
    perform_action_index = 0
    for i, step in enumerate(steps):
        # Try to match reasoning and selected action to step
        reasoning = reasoning_list[i] if i < len(reasoning_list) else None
        selected_action = None
        if (
            step.get("step_type") == "action"
            and perform_action_index < len(perform_actions_list)
        ):
            selected_action = perform_actions_list[perform_action_index]
            perform_action_index += 1
        steps_html += generate_step_html(
            step, i, reasoning, selected_action, html_output_path=output_path
        )

    # Determine status class
    status_class = "status-passed" if status.lower() in ["passed", "success"] else "status-failed"

    # Prominent initial question section (from trajectory JSON or ADK results)
    initial_question_display = escape_html(initial_question or "N/A")
    initial_question_section = f"""
        <div class="question-answer-section">
            <div class="question-answer-label">Initial question / Task</div>
            <div class="question-answer-text">{initial_question_display}</div>
        </div>
    """

    submit_plan_section = generate_submit_plan_section(
        get_submit_plan_from_trajectory(trajectory_data)
    )

    # Generate full HTML
    final_answer_display = escape_html(final_answer or "N/A")
    validation_section = f"""
        <div class="validation-section">
            <div class="validation-title">Validation Summary</div>
            <table class="validation-table">
                <tr>
                    <th>Status</th>
                    <td>{escape_html(status.upper())}</td>
                </tr>
                <tr>
                    <th>Final Answer</th>
                    <td>{final_answer_display}</td>
                </tr>
            </table>
        </div>
    """

    html_content = HTML_TEMPLATE.format(
        eval_id=escape_html(f"{session_id}_{task_id}"),
        task_id=escape_html(task_id),
        status=escape_html(status.upper()),
        status_class=status_class,
        start_time=format_timestamp(trajectory_data.get("start_time", "")),
        end_time=format_timestamp(trajectory_data.get("end_time", "")),
        total_steps=len(steps),
        initial_question=escape_html(initial_question or "N/A"),
        initial_question_section=initial_question_section,
        submit_plan_section=submit_plan_section,
        validation_section=validation_section,
        steps_html=steps_html,
        generation_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"✓ Trajectory HTML generated: {output_path}")
    return output_path


def strip_screenshot_data_from_trajectory(data: Dict[str, Any]) -> bool:
    """
    Remove inline base64 screenshot payloads from a trajectory dict.

    Mutates ``data`` in place. Keeps ``screenshot_path`` so JSON still references on-disk PNGs.
    """
    if not isinstance(data, dict):
        return False
    changed = False
    if "screenshots_dir" in data:
        del data["screenshots_dir"]
        changed = True
    for step in data.get("steps") or []:
        if not isinstance(step, dict):
            continue
        if "screenshot_base64" in step:
            del step["screenshot_base64"]
            changed = True
    return changed


def load_trajectory_json(trajectory_path: str) -> Dict[str, Any]:
    """Load trajectory data from JSON file."""
    with open(trajectory_path, "r") as f:
        return json.load(f)


def trajectory_html_output_path(
    trajectory_file: str,
    trajectory_data: Dict[str, Any],
    output_dir: str,
) -> str:
    """Derive a unique HTML path from the trajectory JSON name or session id."""
    stem = Path(trajectory_file).stem
    if stem.startswith("trajectory_"):
        filename = f"{stem}.html"
    else:
        session_id = trajectory_data.get("session_id", "unknown")
        task_id = trajectory_data.get("task_id", "unknown")
        filename = f"trajectory_{session_id}_{task_id}.html"
    return os.path.join(output_dir, filename)


def find_trajectory_files(trajectory_dir: str = "eval_sets/trajectories") -> List[str]:
    """Find all trajectory JSON files in directory."""
    if not os.path.exists(trajectory_dir):
        return []

    pattern = os.path.join(trajectory_dir, "trajectory_*.json")
    return sorted(glob.glob(pattern))


def main():
    """Main entry point for HTML generation."""
    parser = argparse.ArgumentParser(
        description="Generate HTML trajectory reports from trajectory JSON data"
    )
    parser.add_argument(
        "--trajectory-file",
        type=str,
        help="Path to trajectory JSON file"
    )
    parser.add_argument(
        "--trajectory-dir",
        type=str,
        default="eval_sets/trajectories",
        help="Directory containing trajectory JSON files"
    )
    parser.add_argument(
        "--adk-result",
        type=str,
        help="Path to ADK evalset_result.json file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eval_sets/trajectories",
        help="Output directory for HTML files"
    )
    parser.add_argument(
        "--status",
        type=str,
        default="unknown",
        help="Evaluation status (passed/failed)"
    )

    args = parser.parse_args()

    # Find trajectory files
    trajectory_files = []
    if args.trajectory_file:
        trajectory_files = [args.trajectory_file]
    else:
        trajectory_files = find_trajectory_files(args.trajectory_dir)

    if not trajectory_files:
        print("No trajectory files found.")
        return 1

    # Parse ADK results if provided
    adk_results = None
    if args.adk_result:
        adk_results = parse_adk_results(args.adk_result)
    elif not args.trajectory_file:
        # Try to find latest ADK result
        latest_result = find_latest_adk_result()
        if latest_result:
            adk_results = parse_adk_results(latest_result)
            print(f"Using ADK result: {latest_result}")

    # Generate HTML for each trajectory
    os.makedirs(args.output_dir, exist_ok=True)

    for trajectory_file in trajectory_files:
        try:
            trajectory_data = load_trajectory_json(trajectory_file)
            output_path = trajectory_html_output_path(
                trajectory_file, trajectory_data, args.output_dir
            )

            generate_trajectory_html(
                trajectory_data=trajectory_data,
                adk_results=adk_results,
                output_path=output_path,
                status=args.status
            )
            strip_screenshot_data_from_trajectory(trajectory_data)
            with open(trajectory_file, "w", encoding="utf-8") as f:
                json.dump(trajectory_data, f, indent=2)
        except Exception as e:
            print(f"Error processing {trajectory_file}: {e}")

    return 0


if __name__ == "__main__":
    exit(main())
