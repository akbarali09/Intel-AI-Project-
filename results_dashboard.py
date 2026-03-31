"""
Results Dashboard Generator.
Creates a comprehensive HTML report with all metrics, plots, and comparisons.
"""

import os
import json
import base64
from datetime import datetime


OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
METRICS_DIR = os.path.join(OUTPUT_DIR, "metrics")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
DASHBOARD_PATH = os.path.join(OUTPUT_DIR, "dashboard.html")


def img_to_base64(path):
    """Convert image file to base64 data URI."""
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{data}"


def generate_dashboard():
    """Generate a self-contained HTML dashboard."""

    # Load metrics
    test_metrics = {}
    test_path = os.path.join(METRICS_DIR, "test_metrics.json")
    if os.path.exists(test_path):
        with open(test_path) as f:
            test_metrics = json.load(f)

    training_summary = {}
    summary_path = os.path.join(METRICS_DIR, "training_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            training_summary = json.load(f)

    # Load training histories for individual stats
    histories = {}
    for name in ["CustomCNN", "HybridCNN_BiLSTM", "EfficientNet_B0"]:
        hp = os.path.join(METRICS_DIR, f"{name}_history.json")
        if os.path.exists(hp):
            with open(hp) as f:
                histories[name] = json.load(f)

    # Embed images
    images = {}
    for fname in os.listdir(PLOTS_DIR) if os.path.exists(PLOTS_DIR) else []:
        if fname.endswith(".png"):
            images[fname] = img_to_base64(os.path.join(PLOTS_DIR, fname))

    # Build comparison table rows
    model_rows = ""
    for name in ["CustomCNN", "HybridCNN_BiLSTM", "EfficientNet_B0"]:
        tm = test_metrics.get(name, {})
        ts = training_summary.get(name, {})
        if not tm:
            continue

        best_badge = ""
        # Find best accuracy model
        best_model = max(test_metrics.keys(),
                         key=lambda k: test_metrics[k].get("accuracy", 0))
        if name == best_model:
            best_badge = '<span class="badge badge-best">★ BEST</span>'

        model_rows += f"""
        <tr>
            <td class="model-name">{name} {best_badge}</td>
            <td class="metric-val">{tm.get('accuracy', 0):.2f}%</td>
            <td class="metric-val">{tm.get('top5_accuracy', 0):.2f}%</td>
            <td class="metric-val">{tm.get('f1_macro', 0):.2f}%</td>
            <td class="metric-val">{tm.get('f1_weighted', 0):.2f}%</td>
            <td class="metric-val">{tm.get('precision_macro', 0):.2f}%</td>
            <td class="metric-val">{tm.get('recall_macro', 0):.2f}%</td>
            <td class="metric-val">{ts.get('trainable_params', 0):,}</td>
            <td class="metric-val">{ts.get('total_time_seconds', 0):.1f}s</td>
        </tr>
        """

    # Build image sections
    def img_section(title, filename):
        if filename in images and images[filename]:
            return f"""
            <div class="plot-section">
                <h3>{title}</h3>
                <img src="{images[filename]}" alt="{title}">
            </div>
            """
        return ""

    # Per-model detail cards
    model_cards = ""
    for name in ["CustomCNN", "HybridCNN_BiLSTM", "EfficientNet_B0"]:
        tm = test_metrics.get(name, {})
        hist = histories.get(name, {})
        if not tm:
            continue

        color = {"CustomCNN": "#58a6ff", "HybridCNN_BiLSTM": "#f97583",
                 "EfficientNet_B0": "#56d364"}.get(name, "#fff")

        # Load classification report
        report_text = ""
        rp = os.path.join(METRICS_DIR, f"classification_report_{name}.txt")
        if os.path.exists(rp):
            with open(rp) as f:
                report_text = f.read()

        model_cards += f"""
        <div class="model-card" style="border-left: 4px solid {color};">
            <h3 style="color: {color};">{name}</h3>
            <div class="stats-grid">
                <div class="stat-box">
                    <div class="stat-value">{tm.get('accuracy', 0):.2f}%</div>
                    <div class="stat-label">Accuracy</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value">{tm.get('top5_accuracy', 0):.2f}%</div>
                    <div class="stat-label">Top-5 Accuracy</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value">{tm.get('f1_macro', 0):.2f}%</div>
                    <div class="stat-label">F1 (Macro)</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value">{hist.get('best_epoch', 'N/A')}</div>
                    <div class="stat-label">Best Epoch</div>
                </div>
            </div>

            {img_section(f"Confusion Matrix", f"confusion_matrix_{name}.png")}
            {img_section(f"Per-Class F1 Scores", f"per_class_f1_{name}.png")}
            {img_section(f"Sample Predictions", f"sample_predictions_{name}.png")}

            <details class="report-details">
                <summary>📋 Full Classification Report</summary>
                <pre>{report_text}</pre>
            </details>
        </div>
        """

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Handwritten Prescription OCR — Results Dashboard</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
            background: #0d1117;
            color: #c9d1d9;
            line-height: 1.6;
            padding: 2rem;
        }}

        .container {{ max-width: 1400px; margin: 0 auto; }}

        /* Header */
        .header {{
            text-align: center;
            padding: 3rem 0;
            background: linear-gradient(135deg, #161b22 0%, #1a2332 50%, #161b22 100%);
            border-radius: 16px;
            border: 1px solid #30363d;
            margin-bottom: 2rem;
        }}
        .header h1 {{
            font-size: 2.5rem;
            background: linear-gradient(90deg, #58a6ff, #56d364, #f97583);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }}
        .header p {{ color: #8b949e; font-size: 1.1rem; }}
        .timestamp {{ color: #484f58; font-size: 0.85rem; margin-top: 0.5rem; }}

        /* Comparison Table */
        .comparison-section {{
            background: #161b22;
            border-radius: 12px;
            border: 1px solid #30363d;
            padding: 2rem;
            margin-bottom: 2rem;
            overflow-x: auto;
        }}
        .comparison-section h2 {{
            color: #f0f6fc;
            margin-bottom: 1.5rem;
            font-size: 1.5rem;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th {{
            background: #21262d;
            color: #8b949e;
            padding: 12px 16px;
            text-align: center;
            font-weight: 600;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            border-bottom: 2px solid #30363d;
        }}
        td {{
            padding: 14px 16px;
            text-align: center;
            border-bottom: 1px solid #21262d;
        }}
        tr:hover {{ background: #1c2128; }}
        .model-name {{
            text-align: left;
            font-weight: 600;
            color: #f0f6fc;
        }}
        .metric-val {{ font-family: 'SF Mono', 'Fira Code', monospace; }}
        .badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 0.7rem;
            font-weight: 700;
            margin-left: 8px;
        }}
        .badge-best {{
            background: rgba(86, 211, 100, 0.15);
            color: #56d364;
            border: 1px solid rgba(86, 211, 100, 0.3);
        }}

        /* Plot sections */
        .plot-section {{
            margin: 1.5rem 0;
        }}
        .plot-section h3 {{
            color: #8b949e;
            font-size: 1rem;
            margin-bottom: 0.75rem;
        }}
        .plot-section img {{
            width: 100%;
            max-width: 100%;
            border-radius: 8px;
            border: 1px solid #30363d;
        }}

        /* Model cards */
        .model-card {{
            background: #161b22;
            border-radius: 12px;
            border: 1px solid #30363d;
            padding: 2rem;
            margin-bottom: 2rem;
        }}
        .model-card h3 {{
            font-size: 1.5rem;
            margin-bottom: 1.5rem;
        }}

        /* Stats grid */
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }}
        .stat-box {{
            background: #0d1117;
            border-radius: 8px;
            padding: 1rem;
            text-align: center;
            border: 1px solid #21262d;
        }}
        .stat-value {{
            font-size: 1.8rem;
            font-weight: 700;
            color: #f0f6fc;
            font-family: 'SF Mono', 'Fira Code', monospace;
        }}
        .stat-label {{
            font-size: 0.8rem;
            color: #8b949e;
            margin-top: 0.25rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}

        /* Classification report */
        .report-details {{
            margin-top: 1rem;
        }}
        .report-details summary {{
            cursor: pointer;
            color: #58a6ff;
            font-size: 0.95rem;
            padding: 0.5rem 0;
        }}
        .report-details pre {{
            background: #0d1117;
            padding: 1rem;
            border-radius: 8px;
            border: 1px solid #21262d;
            overflow-x: auto;
            font-size: 0.8rem;
            line-height: 1.5;
            margin-top: 0.75rem;
            color: #8b949e;
        }}

        /* Global plot area */
        .global-plots {{
            background: #161b22;
            border-radius: 12px;
            border: 1px solid #30363d;
            padding: 2rem;
            margin-bottom: 2rem;
        }}
        .global-plots h2 {{
            color: #f0f6fc;
            margin-bottom: 1.5rem;
            font-size: 1.5rem;
        }}

        @media (max-width: 768px) {{
            body {{ padding: 1rem; }}
            .header h1 {{ font-size: 1.5rem; }}
            .stats-grid {{ grid-template-columns: repeat(2, 1fr); }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🩺 Handwritten Prescription OCR</h1>
            <p>Doctor's Handwritten Prescription BD Dataset — Model Evaluation Dashboard</p>
            <p class="timestamp">Generated: {timestamp}</p>
        </div>

        <!-- Comparison Table -->
        <div class="comparison-section">
            <h2>📊 Model Comparison</h2>
            <table>
                <thead>
                    <tr>
                        <th style="text-align:left">Model</th>
                        <th>Accuracy</th>
                        <th>Top-5 Acc</th>
                        <th>F1 (Macro)</th>
                        <th>F1 (Weight)</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>Params</th>
                        <th>Time</th>
                    </tr>
                </thead>
                <tbody>
                    {model_rows}
                </tbody>
            </table>
        </div>

        <!-- Global Plots -->
        <div class="global-plots">
            <h2>📈 Training Overview</h2>
            {img_section("Training Curves — All Models", "training_curves.png")}
            {img_section("Model Comparison — Test Metrics", "model_comparison.png")}
        </div>

        <!-- Per-Model Details -->
        <h2 style="color: #f0f6fc; margin-bottom: 1.5rem; font-size: 1.5rem;">
            🔍 Detailed Results Per Model
        </h2>
        {model_cards}

    </div>
</body>
</html>
"""

    with open(DASHBOARD_PATH, "w") as f:
        f.write(html)
    print(f"\n✅ Dashboard saved to: {DASHBOARD_PATH}")
    return DASHBOARD_PATH


if __name__ == "__main__":
    generate_dashboard()
