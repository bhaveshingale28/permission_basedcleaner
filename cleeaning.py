"""
Permission-Based Data Cleaning App  (with Tabs)
================================================
Run:   python data_cleaner.py
Open:  http://localhost:8050
"""

import io, base64, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, dash_table, Input, Output, State, no_update, ctx
import dash_bootstrap_components as dbc

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.CYBORG],
                suppress_callback_exceptions=True)
app.title = "Data Cleaner"

# ── Palette ───────────────────────────────────────────────────────────────────
BG     = "#0d1117"
SURF   = "#161b22"
CARD   = "#21262d"
BDR    = "#30363d"
BLUE   = "#58a6ff"
GREEN  = "#3fb950"
ORANGE = "#f0883e"
RED    = "#f85149"
YELLOW = "#e3b341"
PURPLE = "#bc8cff"
TEXT   = "#c9d1d9"
MUTED  = "#8b949e"
WHITE  = "#ffffff"
COLORS = [BLUE, GREEN, ORANGE, PURPLE, YELLOW, RED, "#79c0ff", "#56d364"]

LAY = dict(
    paper_bgcolor=CARD, plot_bgcolor=CARD,
    font=dict(color=TEXT, size=12, family="system-ui"),
    title=dict(font=dict(color=WHITE, size=14)),
    xaxis=dict(gridcolor=BDR, zerolinecolor=BDR, color=MUTED),
    yaxis=dict(gridcolor=BDR, zerolinecolor=BDR, color=MUTED),
    legend=dict(bgcolor=SURF, bordercolor=BDR),
    colorway=COLORS,
    margin=dict(l=50, r=30, t=55, b=50),
)

# ── Helpers ───────────────────────────────────────────────────────────────────
def df_to_json(df):   return df.to_json(date_format="iso", orient="split")
def json_to_df(j):    return pd.read_json(io.StringIO(j), orient="split")
def num_cols(df):     return df.select_dtypes(include="number").columns.tolist()

def parse_upload(contents):
    _, b64 = contents.split(",")
    return pd.read_csv(io.StringIO(base64.b64decode(b64).decode("utf-8")))

def alrt(msg, color=GREEN):
    return html.Div(msg, style={
        "background": color + "18", "border": f"1px solid {color}55",
        "borderRadius": "8px", "padding": "10px 16px",
        "color": color, "fontSize": "13px",
        "fontWeight": "500", "marginTop": "10px",
    })

def crd(children, extra=None):
    s = {"background": CARD, "border": f"1px solid {BDR}",
         "borderRadius": "12px", "padding": "20px", "marginBottom": "16px"}
    if extra: s.update(extra)
    return html.Div(children, style=s)

def sec(title, sub=None):
    return html.Div([
        html.H5(title, style={"color": WHITE, "fontWeight": "700",
                               "marginBottom": "2px", "fontSize": "15px"}),
        html.P(sub, style={"color": MUTED, "fontSize": "12px",
                             "marginBottom": "12px"}) if sub else None,
    ])

def stat_box(label, value, color=BLUE):
    return html.Div([
        html.Div(str(value), style={"fontSize": "22px","fontWeight":"700","color":color}),
        html.Div(label,      style={"fontSize":"11px","color":MUTED,"marginTop":"2px"}),
    ], style={"background":SURF,"borderRadius":"10px","padding":"14px 18px",
               "border":f"1px solid {BDR}","flex":"1","minWidth":"100px","textAlign":"center"})

def perm_box(question, detail, yes_id, skip_id):
    return html.Div([
        html.Div([
            html.Span("⚠  ", style={"color": YELLOW, "fontSize": "16px"}),
            html.Span(question, style={"color": WHITE, "fontWeight": "600", "fontSize": "14px"}),
        ]),
        html.Div(detail, style={"color": MUTED, "fontSize": "12px", "marginTop": "4px"}),
        html.Div([
            html.Button("✅  Yes, Apply Changes", id=yes_id, n_clicks=0, style={
                "background": GREEN, "color": "#0d1117", "border": "none",
                "borderRadius": "8px", "padding": "9px 20px", "fontWeight": "700",
                "fontSize": "13px", "cursor": "pointer", "marginRight": "10px",
                "marginTop": "12px",
            }),
            html.Button("⏭  Skip This Step", id=skip_id, n_clicks=0, style={
                "background": BDR, "color": TEXT, "border": "none",
                "borderRadius": "8px", "padding": "9px 20px", "fontWeight": "600",
                "fontSize": "13px", "cursor": "pointer", "marginTop": "12px",
            }),
        ]),
    ], style={
        "background": YELLOW + "10", "border": f"1px solid {YELLOW}44",
        "borderRadius": "10px", "padding": "16px 18px", "marginTop": "14px",
    })

HIDE = {"display": "none"}
SHOW = {"display": "block"}

def step_pill(n, label, state="pending"):
    bg   = {" pending": BDR,  "active": BLUE,  "done": GREEN }[f" {state}"]
    tc   = {"pending": MUTED, "active": WHITE,  "done": "#0d1117"}[state]
    ic   = {"pending": str(n), "active": str(n), "done": "✓"}[state]
    lc   = {"pending": MUTED, "active": WHITE,   "done": TEXT}[state]
    fw   = {"pending": "400",  "active": "700",  "done": "500"}[state]
    bar  = {"active": f"2px solid {BLUE}", "done": f"2px solid {GREEN}",
             "pending": "2px solid transparent"}[state]
    return html.Div([
        html.Span(ic,    style={"display":"inline-flex","alignItems":"center",
                                 "justifyContent":"center","width":"22px","height":"22px",
                                 "borderRadius":"50%","background":bg,"color":tc,
                                 "fontSize":"11px","fontWeight":"700","marginRight":"8px",
                                 "flexShrink":"0"}),
        html.Span(label, style={"fontSize":"13px","color":lc,"fontWeight":fw}),
    ], style={"display":"flex","alignItems":"center","padding":"8px 12px",
               "borderRadius":"8px","marginBottom":"4px",
               "borderLeft": bar,
               "background": BLUE+"18" if state=="active" else "transparent"})


# ── Tab builder helper ────────────────────────────────────────────────────────
TAB_STYLE = {
    "background": SURF,
    "color": MUTED,
    "border": f"1px solid {BDR}",
    "borderBottom": "none",
    "borderRadius": "8px 8px 0 0",
    "padding": "8px 18px",
    "fontSize": "13px",
    "fontWeight": "500",
    "cursor": "pointer",
}
TAB_SELECTED_STYLE = {
    **TAB_STYLE,
    "background": CARD,
    "color": WHITE,
    "borderTop": f"2px solid {BLUE}",
    "fontWeight": "700",
}

def info_tab(icon, title, bullets):
    """Reusable 'What it does' tab content."""
    return html.Div([
        html.Div([
            html.Div(f"{icon}  {title}",
                     style={"color":WHITE,"fontWeight":"700","fontSize":"14px",
                             "marginBottom":"14px"}),
            *[html.Div([
                html.Span("▸  ", style={"color":BLUE,"fontWeight":"700"}),
                html.Span(b, style={"color":TEXT,"fontSize":"13px"}),
              ], style={"marginBottom":"8px"})
              for b in bullets],
        ], style={"background":SURF,"borderRadius":"10px","padding":"18px",
                   "border":f"1px solid {BDR}","marginTop":"4px"}),
    ])

def code_tab(formula_lines):
    """Reusable 'Formula / Code' tab content."""
    return html.Div([
        html.Pre("\n".join(formula_lines), style={
            "background": "#0d1117",
            "color": GREEN,
            "borderRadius": "10px",
            "padding": "18px 20px",
            "fontSize": "13px",
            "fontFamily": "'Courier New', monospace",
            "border": f"1px solid {BDR}",
            "marginTop": "4px",
            "overflowX": "auto",
            "lineHeight": "1.7",
        }),
    ])

def when_tab(use_cases, avoid_cases):
    """When to use / not use tab."""
    def row(icon, color, text):
        return html.Div([
            html.Span(icon + "  ", style={"color":color,"fontSize":"15px"}),
            html.Span(text, style={"color":TEXT,"fontSize":"13px"}),
        ], style={"marginBottom":"8px"})

    return html.Div([
        html.Div([
            html.Div("✅  Use this step when:", style={"color":GREEN,"fontWeight":"700",
                                                        "marginBottom":"10px","fontSize":"13px"}),
            *[row("•", GREEN, t) for t in use_cases],
        ], style={"background":SURF,"borderRadius":"10px","padding":"16px",
                   "border":f"1px solid {BDR}","marginTop":"4px","marginBottom":"12px"}),
        html.Div([
            html.Div("⛔  Skip / avoid when:", style={"color":RED,"fontWeight":"700",
                                                        "marginBottom":"10px","fontSize":"13px"}),
            *[row("•", RED, t) for t in avoid_cases],
        ], style={"background":SURF,"borderRadius":"10px","padding":"16px",
                   "border":f"1px solid {BDR}"}),
    ])


# ── Static info panels for each step ──────────────────────────────────────────

OUTLIER_INFO = info_tab("📦", "How Outlier Detection Works", [
    "Uses the IQR (Inter-Quartile Range) method — a classic, robust technique.",
    "Q1 = 25th percentile,  Q3 = 75th percentile,  IQR = Q3 − Q1.",
    "Lower fence = Q1 − 1.5 × IQR   |   Upper fence = Q3 + 1.5 × IQR.",
    "Any row with a value outside those fences in ANY numeric column is flagged.",
    "Red dots on the box plot are the flagged outlier points.",
    "Null values in a column are ignored during detection (not counted as outliers).",
])

OUTLIER_CODE = code_tab([
    "# IQR Outlier Detection (applied per numeric column)",
    "",
    "Q1  = df[col].quantile(0.25)",
    "Q3  = df[col].quantile(0.75)",
    "IQR = Q3 - Q1",
    "",
    "lower_fence = Q1 - 1.5 * IQR",
    "upper_fence = Q3 + 1.5 * IQR",
    "",
    "# Keep only rows within both fences",
    "df = df[(df[col] >= lower_fence) & (df[col] <= upper_fence)]",
])

OUTLIER_WHEN = when_tab(
    use_cases=[
        "Your data has measurement errors (sensor spikes, typos like age=999).",
        "You're training a machine-learning model sensitive to extreme values.",
        "Statistical summaries (mean, std) are being skewed by a few extreme rows.",
        "You need cleaner, tighter distributions for visualization.",
    ],
    avoid_cases=[
        "Outliers are real & meaningful (e.g. fraud detection — those ARE the signal).",
        "Small datasets where losing even one row hurts significantly.",
        "Data with natural heavy tails (income, city populations) — IQR will over-remove.",
        "Domain requires keeping all original data points for audit/compliance.",
    ]
)

DUP_INFO = info_tab("🔁", "How Duplicate Detection Works", [
    "Checks every row against every other row for an exact match across ALL columns.",
    "The first occurrence of a duplicate group is always kept.",
    "The correlation heatmap shows column-level linear similarity (Pearson r).",
    "Values near +1 mean two columns move together; near −1 they move inversely.",
    "Highly correlated columns may be redundant — useful context before cleaning.",
    "Null values in a row are included in the exact-match comparison.",
])

DUP_CODE = code_tab([
    "# Duplicate Row Removal",
    "",
    "n_before = len(df)",
    "",
    "# keep='first' → first occurrence stays, rest are dropped",
    "df = df.drop_duplicates(keep='first')",
    "",
    "n_removed = n_before - len(df)",
    "print(f'Removed {n_removed} duplicate rows')",
    "",
    "# Correlation heatmap (numeric columns only)",
    "corr_matrix = df.select_dtypes('number').corr()",
])

DUP_WHEN = when_tab(
    use_cases=[
        "Data was collected from multiple sources and rows may overlap.",
        "ETL pipelines sometimes re-insert the same records on re-runs.",
        "Spreadsheets merged manually often produce accidental copies.",
        "Survey data where the same person submitted the form multiple times.",
    ],
    avoid_cases=[
        "Duplicates are intentional (e.g. time-series where same values at different times).",
        "Each row is expected to be unique by design (unique transaction IDs, etc.).",
        "You only have a few hundred rows — manually verify instead of auto-dropping.",
    ]
)

NORM_INFO = info_tab("📏", "How Min-Max Normalization Works", [
    "Rescales every numeric column to the range [0, 1].",
    "The column minimum maps to 0; the column maximum maps to 1.",
    "All relative distances between values are preserved — the shape of the data doesn't change.",
    "Null (NaN) values are left completely unchanged — they are NOT filled.",
    "If a column is constant (min == max), it is set to 0.0 to avoid division by zero.",
    "The 'Before' chart shows original scales; 'After' shows all columns on 0–1.",
])

NORM_CODE = code_tab([
    "# Min-Max Normalization (applied to every numeric column)",
    "",
    "for col in numeric_columns:",
    "    X_min = df[col].min()   # ignores NaN automatically",
    "    X_max = df[col].max()",
    "",
    "    if X_max != X_min:          # avoid division by zero",
    "        df[col] = (df[col] - X_min) / (X_max - X_min)",
    "    else:",
    "        df[col] = 0.0           # constant column → set to 0",
    "",
    "# Result: all numeric values now lie in [0.0 , 1.0]",
    "# NaN values remain NaN — they are not imputed",
])

NORM_WHEN = when_tab(
    use_cases=[
        "Feeding data into distance-based ML models (KNN, SVM, K-Means) — they're scale-sensitive.",
        "Neural networks converge much faster when inputs are in [0, 1].",
        "Comparing columns with completely different units (e.g. age vs salary vs height).",
        "Creating visualizations where you want all lines on the same plot scale.",
    ],
    avoid_cases=[
        "Tree-based models (Random Forest, XGBoost) — they don't care about scale.",
        "If you'll add new data later, the min/max will shift and old norms become invalid.",
        "Linear regression with interpretable coefficients — scaling hides the real units.",
        "When outliers exist and haven't been removed yet — they'll compress all other values.",
    ]
)


def make_tabs(tab_id, info_content, code_content, when_content, data_content):
    """Build a dcc.Tabs block with 4 tabs for a given step."""
    return dcc.Tabs(id=tab_id, value="data", children=[
        dcc.Tab(label="📊  Results & Visuals", value="data",
                style=TAB_STYLE, selected_style=TAB_SELECTED_STYLE,
                children=[html.Div(data_content, style={"paddingTop":"14px"})]),
        dcc.Tab(label="💡  What It Does", value="info",
                style=TAB_STYLE, selected_style=TAB_SELECTED_STYLE,
                children=[html.Div(info_content, style={"paddingTop":"14px"})]),
        dcc.Tab(label="</> Formula & Code", value="code",
                style=TAB_STYLE, selected_style=TAB_SELECTED_STYLE,
                children=[html.Div(code_content, style={"paddingTop":"14px"})]),
        dcc.Tab(label="🤔  When To Use", value="when",
                style=TAB_STYLE, selected_style=TAB_SELECTED_STYLE,
                children=[html.Div(when_content, style={"paddingTop":"14px"})]),
    ], style={"marginBottom":"0"})


# ── Layout ────────────────────────────────────────────────────────────────────
app.layout = html.Div([

    dcc.Store(id="s-raw"),
    dcc.Store(id="s-work"),
    dcc.Store(id="s-step", data=0),
    dcc.Download(id="dl-csv"),

    html.Div([
        html.Span("🧹  Permission-Based Data Cleaner",
                  style={"fontSize":"17px","fontWeight":"700","color":WHITE}),
        html.Span("Every change needs your approval before it happens",
                  style={"fontSize":"12px","color":MUTED}),
    ], style={"background":SURF,"borderBottom":f"1px solid {BDR}",
              "padding":"12px 28px","display":"flex",
              "justifyContent":"space-between","alignItems":"center"}),

    html.Div([
        html.Div([

            # sidebar
            html.Div([
                crd([
                    html.P("PIPELINE", style={"color":MUTED,"fontSize":"10px",
                                               "fontWeight":"700","letterSpacing":"1px",
                                               "marginBottom":"12px"}),
                    html.Div(id="sidebar"),
                    html.Hr(style={"borderColor":BDR,"margin":"16px 0"}),
                    html.P("TABS GUIDE", style={"color":MUTED,"fontSize":"10px",
                                                 "fontWeight":"700","letterSpacing":"1px",
                                                 "marginBottom":"10px"}),
                    *[html.Div([
                        html.Span(icon + "  ", style={"fontSize":"13px"}),
                        html.Div([
                            html.Div(name, style={"color":WHITE,"fontSize":"12px","fontWeight":"600"}),
                            html.Div(desc, style={"color":MUTED,"fontSize":"11px","marginTop":"1px"}),
                        ])
                      ], style={"display":"flex","alignItems":"flex-start","gap":"4px",
                                 "marginBottom":"10px"})
                      for icon, name, desc in [
                          ("📊", "Results & Visuals", "Live data, charts, stats"),
                          ("💡", "What It Does",      "Plain-English explanation"),
                          ("</> ", "Formula & Code",    "Exact Python code used"),
                          ("🤔", "When To Use",       "Guidance on applicability"),
                      ]],
                ], {"position":"sticky","top":"20px"}),
            ], style={"width":"210px","flexShrink":"0"}),

            # main
            html.Div([

                # ══ STEP 1 — UPLOAD ══════════════════════════════════════════
                crd([
                    sec("📂  Step 1 — Upload Dataset",
                        "Upload a CSV. Null values will be shown but NEVER replaced or removed."),
                    dcc.Upload(id="upload", accept=".csv",
                        children=html.Div([
                            html.Div("⬆", style={"fontSize":"30px","color":BLUE}),
                            html.Div("Drag & Drop  or  Click to Browse",
                                     style={"color":TEXT,"fontWeight":"500","marginTop":"6px"}),
                            html.Div("CSV files only", style={"color":MUTED,"fontSize":"12px"}),
                        ], style={"textAlign":"center","padding":"28px"}),
                        style={"border":f"2px dashed {BLUE}44","borderRadius":"10px",
                               "background":BLUE+"08","cursor":"pointer"},
                    ),
                    html.Div(id="upload-msg"),
                ]),
                html.Div(id="overview"),

                # ══ STEP 2 — OUTLIERS ════════════════════════════════════════
                html.Div(id="outlier-wrap", style=HIDE, children=[
                    crd([
                        sec("📦  Step 2 — Outlier Detection"),
                        make_tabs(
                            tab_id       = "tabs-outlier",
                            info_content = OUTLIER_INFO,
                            code_content = OUTLIER_CODE,
                            when_content = OUTLIER_WHEN,
                            data_content = html.Div(id="outlier-content"),
                        ),
                        perm_box(
                            question = "Remove all detected outlier rows?",
                            detail   = "Rows where any numeric column falls outside IQR fences will be dropped.",
                            yes_id   = "yes-outlier",
                            skip_id  = "skip-outlier",
                        ),
                        html.Div(id="outlier-msg"),
                    ]),
                ]),

                # ══ STEP 3 — DUPLICATES ══════════════════════════════════════
                html.Div(id="dup-wrap", style=HIDE, children=[
                    crd([
                        sec("🔁  Step 3 — Duplicate Row Removal"),
                        make_tabs(
                            tab_id       = "tabs-dup",
                            info_content = DUP_INFO,
                            code_content = DUP_CODE,
                            when_content = DUP_WHEN,
                            data_content = html.Div(id="dup-content"),
                        ),
                        perm_box(
                            question = "Remove all duplicate rows?",
                            detail   = "Exact duplicate rows will be dropped (first occurrence kept).",
                            yes_id   = "yes-dup",
                            skip_id  = "skip-dup",
                        ),
                        html.Div(id="dup-msg"),
                    ]),
                ]),

                # ══ STEP 4 — NORMALIZATION ═══════════════════════════════════
                html.Div(id="norm-wrap", style=HIDE, children=[
                    crd([
                        sec("📏  Step 4 — Normalization"),
                        make_tabs(
                            tab_id       = "tabs-norm",
                            info_content = NORM_INFO,
                            code_content = NORM_CODE,
                            when_content = NORM_WHEN,
                            data_content = html.Div(id="norm-content"),
                        ),
                        perm_box(
                            question = "Apply Min-Max normalization to all numeric columns?",
                            detail   = "Formula: X_norm = (X − X_min) / (X_max − X_min). Null values unchanged.",
                            yes_id   = "yes-norm",
                            skip_id  = "skip-norm",
                        ),
                        html.Div(id="norm-msg"),
                    ]),
                ]),

                # ══ STEP 5 — DOWNLOAD ════════════════════════════════════════
                html.Div(id="dl-wrap", style=HIDE, children=[
                    crd([
                        sec("✅  Step 5 — Download Cleaned Dataset"),
                        html.Div(id="dl-content"),
                        html.Button("⬇  Download cleaned_data.csv", id="btn-dl",
                                     n_clicks=0, style={
                                         "background":BLUE,"color":WHITE,"border":"none",
                                         "borderRadius":"8px","padding":"10px 22px",
                                         "fontWeight":"700","fontSize":"14px",
                                         "cursor":"pointer","marginTop":"14px",
                                     }),
                        html.Div("⚠  Null values were preserved as-is throughout all steps.",
                                 style={"color":YELLOW,"fontSize":"12px",
                                         "marginTop":"12px","fontStyle":"italic"}),
                    ]),
                ]),

            ], style={"flex":"1","minWidth":"0"}),

        ], style={"display":"flex","gap":"20px","alignItems":"flex-start"}),
    ], style={"maxWidth":"1200px","margin":"0 auto","padding":"20px 16px"}),

], style={"fontFamily":"system-ui,-apple-system,sans-serif",
           "background":BG,"minHeight":"100vh","color":TEXT})


# ═══════════════════════════════════════════════════════════════════════════════
# Callbacks (unchanged logic — only content placement moved into tabs)
# ═══════════════════════════════════════════════════════════════════════════════

@app.callback(Output("sidebar","children"), Input("s-step","data"))
def update_sidebar(step):
    labels = ["Upload Dataset","Outlier Detection",
              "Duplicate Removal","Normalization","Download"]
    items  = []
    for i, label in enumerate(labels):
        if   i <  step: state = "done"
        elif i == step: state = "active"
        else:           state = "pending"
        items.append(step_pill(i+1, label, state))
    return items


@app.callback(
    Output("s-raw",      "data"),
    Output("s-work",     "data"),
    Output("s-step",     "data"),
    Output("upload-msg", "children"),
    Output("overview",   "children"),
    Input("upload","contents"),
    State("upload","filename"),
    prevent_initial_call=True,
)
def do_upload(contents, filename):
    if not contents:
        return [no_update]*5
    try:
        df = parse_upload(contents)
    except Exception as e:
        return no_update, no_update, no_update, alrt(f"❌ {e}", RED), no_update

    j   = df_to_json(df)
    nc  = num_cols(df)
    cc  = df.select_dtypes(exclude="number").columns.tolist()
    mis = int(df.isnull().sum().sum())
    dup = int(df.duplicated().sum())

    msg = alrt(f"✅  '{filename}' — {df.shape[0]:,} rows × {df.shape[1]} cols loaded", GREEN)

    stats = html.Div([
        stat_box("Rows",          f"{df.shape[0]:,}"),
        stat_box("Columns",       df.shape[1]),
        stat_box("Numeric Cols",  len(nc), BLUE),
        stat_box("Category Cols", len(cc), PURPLE),
        stat_box("Null Values",   mis, ORANGE if mis>0 else GREEN),
        stat_box("Duplicates",    dup, RED    if dup>0 else GREEN),
    ], style={"display":"flex","gap":"10px","flexWrap":"wrap","marginBottom":"14px"})

    null_rows = [(c, int(df[c].isnull().sum()),
                  round(df[c].isnull().sum()/len(df)*100,1))
                 for c in df.columns if df[c].isnull().sum()>0]

    null_section = html.Div()
    if null_rows:
        trows = [html.Tr([
            html.Td(c,           style={"fontFamily":"monospace","color":WHITE,
                                         "fontSize":"13px","padding":"5px 10px"}),
            html.Td(f"{n:,}",    style={"color":ORANGE,"fontWeight":"600","padding":"5px 10px"}),
            html.Td(f"{p:.1f}%", style={"color":MUTED,"fontSize":"12px","padding":"5px 10px"}),
        ]) for c,n,p in null_rows]

        null_section = crd([
            html.Div([
                html.Span("🔍  Null Value Report  ",
                          style={"color":WHITE,"fontWeight":"600"}),
                html.Span("(kept as-is — will NOT be changed)",
                          style={"color":ORANGE,"fontSize":"12px","fontStyle":"italic"}),
            ], style={"marginBottom":"10px"}),
            html.Table([
                html.Thead(html.Tr([
                    html.Th(h, style={"color":MUTED,"fontSize":"11px",
                                      "padding":"0 10px 8px","textAlign":"left"})
                    for h in ["Column","Null Count","Percent"]
                ])),
                html.Tbody(trows),
            ], style={"width":"100%","borderCollapse":"collapse"}),
            alrt("ℹ  Null values are displayed for awareness only. "
                 "No imputation or replacement will be performed.", YELLOW),
        ])

    preview = crd([
        sec("Dataset Preview","First 8 rows"),
        dash_table.DataTable(
            data    = df.head(8).to_dict("records"),
            columns = [{"name":c,"id":c} for c in df.columns],
            style_table  = {"overflowX":"auto"},
            style_header = {"background":SURF,"color":WHITE,"fontWeight":"600",
                            "border":f"1px solid {BDR}","fontSize":"12px"},
            style_cell   = {"background":CARD,"color":TEXT,"border":f"1px solid {BDR}",
                            "fontFamily":"monospace","fontSize":"12px","padding":"7px 10px",
                            "maxWidth":"160px","overflow":"hidden","textOverflow":"ellipsis"},
            style_data_conditional=[
                {"if":{"row_index":"odd"},"background":SURF},
            ],
        ),
    ])

    return j, j, 1, msg, html.Div([stats, null_section, preview])


@app.callback(
    Output("outlier-wrap",    "style"),
    Output("outlier-content", "children"),
    Input("s-step","data"),
    State("s-work","data"),
)
def show_outlier_section(step, j):
    if step < 1 or not j:
        return HIDE, no_update
    df = json_to_df(j)
    nc = num_cols(df)

    outs = {}
    for col in nc:
        q1,q3 = df[col].quantile(.25), df[col].quantile(.75)
        iqr   = q3 - q1
        lo,hi = q1 - 1.5*iqr, q3 + 1.5*iqr
        mask  = (df[col] < lo) | (df[col] > hi)
        if mask.sum()>0:
            outs[col] = {"n":int(mask.sum()),"lo":lo,"hi":hi,
                          "pct":round(mask.sum()/len(df)*100,1)}

    if not outs:
        return SHOW, alrt("✅  No outliers detected in any numeric column.", GREEN)

    fig = make_subplots(rows=1, cols=len(outs), subplot_titles=list(outs.keys()))
    for i,(col,info) in enumerate(outs.items(),1):
        fig.add_trace(go.Box(
            y=df[col], name=col,
            marker=dict(color=RED, size=5, opacity=0.8),
            line=dict(color=BLUE),
            boxpoints="outliers", jitter=0.4,
        ), row=1, col=i)
        fig.add_hline(y=info["hi"], line_dash="dash", line_color=ORANGE,
                       annotation_text="↑ fence", row=1, col=i)
        fig.add_hline(y=info["lo"], line_dash="dash", line_color=ORANGE,
                       annotation_text="↓ fence", row=1, col=i)

    l = dict(LAY); l["height"]=380
    l["title"] = "Outlier Detection — Red dots are outliers (outside IQR×1.5 fences)"
    fig.update_layout(**l)

    trows = [html.Tr([
        html.Td(col,               style={"fontFamily":"monospace","color":WHITE,
                                          "fontSize":"13px","padding":"6px 10px"}),
        html.Td(f"{info['n']:,}",  style={"color":RED,"fontWeight":"700","padding":"6px 10px"}),
        html.Td(f"{info['pct']}%", style={"color":ORANGE,"padding":"6px 10px"}),
        html.Td(f"{info['lo']:.3f}",style={"fontFamily":"monospace","fontSize":"12px","padding":"6px 10px"}),
        html.Td(f"{info['hi']:.3f}",style={"fontFamily":"monospace","fontSize":"12px","padding":"6px 10px"}),
    ]) for col,info in outs.items()]

    content = html.Div([
        html.Table([
            html.Thead(html.Tr([
                html.Th(h, style={"color":MUTED,"fontSize":"11px",
                                  "padding":"0 10px 8px","textAlign":"left"})
                for h in ["Column","Outlier Rows","% of Data","Lower Fence","Upper Fence"]
            ])),
            html.Tbody(trows),
        ], style={"width":"100%","borderCollapse":"collapse","marginBottom":"16px"}),
        dcc.Graph(figure=fig, config={"displayModeBar":False}),
    ])
    return SHOW, content


@app.callback(
    Output("s-work",      "data",   allow_duplicate=True),
    Output("s-step",      "data",   allow_duplicate=True),
    Output("outlier-msg", "children"),
    Input("yes-outlier",  "n_clicks"),
    Input("skip-outlier", "n_clicks"),
    State("s-work","data"),
    prevent_initial_call=True,
)
def handle_outlier(yes, skip, j):
    if not j or not ctx.triggered_id: return [no_update]*3
    if ctx.triggered_id == "skip-outlier":
        return no_update, 2, alrt("⏭  Outlier removal skipped.", MUTED)

    df = json_to_df(j)
    nc = num_cols(df)
    b  = len(df)
    for col in nc:
        q1,q3 = df[col].quantile(.25), df[col].quantile(.75)
        iqr   = q3 - q1
        df    = df[(df[col] >= q1-1.5*iqr) & (df[col] <= q3+1.5*iqr)]

    removed = b - len(df)
    return df_to_json(df), 2, alrt(
        f"✅  {removed:,} outlier rows removed. {len(df):,} rows remaining.", GREEN)


@app.callback(
    Output("dup-wrap",    "style"),
    Output("dup-content", "children"),
    Input("s-step","data"),
    State("s-work","data"),
)
def show_dup_section(step, j):
    if step < 2 or not j:
        return HIDE, no_update
    df  = json_to_df(j)
    nc  = num_cols(df)
    dup = df.duplicated()
    n   = int(dup.sum())

    parts = []

    if len(nc) >= 2:
        corr    = df[nc].corr().round(2)
        fig_h   = px.imshow(corr, text_auto=True,
                             color_continuous_scale="RdBu_r",
                             zmin=-1, zmax=1, aspect="auto")
        lh = dict(LAY)
        lh["height"] = max(360, len(nc)*50 + 100)
        lh["title"]  = "Correlation Heatmap — values near ±1 = highly similar columns"
        fig_h.update_layout(**lh)
        parts.append(html.Div([
            html.P("📊  Pearson correlation between numeric columns.",
                   style={"color":MUTED,"fontSize":"13px","marginBottom":"10px"}),
            dcc.Graph(figure=fig_h, config={"displayModeBar":False}),
        ]))

    if n == 0:
        parts.append(alrt("✅  No duplicate rows found.", GREEN))
    else:
        dup_df = df[dup].head(5)
        parts.append(html.Div([
            html.Div([
                html.Span("Found ", style={"color":TEXT}),
                html.Span(f"{n:,} duplicate rows ",
                          style={"color":RED,"fontWeight":"700"}),
                html.Span(f"({round(n/len(df)*100,1)}% of data)",
                          style={"color":MUTED,"fontSize":"12px"}),
            ], style={"margin":"14px 0 8px"}),
            html.P("Sample duplicate rows (first 5):",
                   style={"color":MUTED,"fontSize":"12px","marginBottom":"8px"}),
            dash_table.DataTable(
                data    = dup_df.to_dict("records"),
                columns = [{"name":c,"id":c} for c in df.columns],
                style_table  = {"overflowX":"auto"},
                style_header = {"background":SURF,"color":WHITE,"fontWeight":"600",
                                "border":f"1px solid {BDR}","fontSize":"12px"},
                style_cell   = {"background":CARD,"color":TEXT,"border":f"1px solid {BDR}",
                                "fontFamily":"monospace","fontSize":"12px","padding":"6px 10px"},
            ),
        ]))

    return SHOW, html.Div(parts)


@app.callback(
    Output("s-work",   "data",   allow_duplicate=True),
    Output("s-step",   "data",   allow_duplicate=True),
    Output("dup-msg",  "children"),
    Input("yes-dup",  "n_clicks"),
    Input("skip-dup", "n_clicks"),
    State("s-work","data"),
    prevent_initial_call=True,
)
def handle_dup(yes, skip, j):
    if not j or not ctx.triggered_id: return [no_update]*3
    if ctx.triggered_id == "skip-dup":
        return no_update, 3, alrt("⏭  Duplicate removal skipped.", MUTED)

    df  = json_to_df(j)
    b   = len(df)
    df  = df.drop_duplicates()
    return df_to_json(df), 3, alrt(
        f"✅  {b-len(df):,} duplicate rows removed. {len(df):,} rows remaining.", GREEN)


@app.callback(
    Output("norm-wrap",    "style"),
    Output("norm-content", "children"),
    Input("s-step","data"),
    State("s-work","data"),
)
def show_norm_section(step, j):
    if step < 3 or not j:
        return HIDE, no_update
    df = json_to_df(j)
    nc = num_cols(df)

    if not nc:
        return SHOW, alrt("No numeric columns available to normalize.", MUTED)

    cols_to_show = nc[:8]

    fig_b = go.Figure()
    for i,col in enumerate(cols_to_show):
        s = df[col].dropna().reset_index(drop=True)
        fig_b.add_trace(go.Scatter(
            x=list(range(len(s))), y=s.values,
            mode="lines", name=col,
            line=dict(width=1.8, color=COLORS[i%len(COLORS)]),
        ))
    lb = dict(LAY); lb["height"]=340
    lb["title"] = "BEFORE Normalization — notice different Y-axis scales"
    fig_b.update_layout(**lb)

    df_n = df.copy()
    for col in nc:
        mn,mx = df[col].min(), df[col].max()
        if mx != mn:
            df_n[col] = (df[col]-mn)/(mx-mn)
        else:
            df_n[col] = 0.0

    fig_a = go.Figure()
    for i,col in enumerate(cols_to_show):
        s = df_n[col].dropna().reset_index(drop=True)
        fig_a.add_trace(go.Scatter(
            x=list(range(len(s))), y=s.values,
            mode="lines", name=col,
            line=dict(width=1.8, color=COLORS[i%len(COLORS)]),
        ))
    la = dict(LAY); la["height"]=340
    la["title"] = "AFTER Normalization — all columns on the same 0–1 scale"
    fig_a.update_layout(**la)

    content = html.Div([
        html.Div([
            html.Span("Formula: ", style={"color":MUTED,"fontSize":"13px"}),
            html.Code("X_norm = (X − X_min) / (X_max − X_min)",
                      style={"background":SURF,"color":BLUE,"padding":"2px 10px",
                              "borderRadius":"4px","fontSize":"13px"}),
        ], style={"marginBottom":"16px"}),
        dcc.Graph(figure=fig_b, config={"displayModeBar":False}),
        html.P("↑ Before: each column has a different scale",
               style={"color":ORANGE,"fontSize":"12px","textAlign":"center",
                       "marginBottom":"16px","marginTop":"4px"}),
        dcc.Graph(figure=fig_a, config={"displayModeBar":False}),
        html.P("↑ After: all columns share the 0–1 range",
               style={"color":GREEN,"fontSize":"12px","textAlign":"center",
                       "marginBottom":"4px","marginTop":"4px"}),
    ])
    return SHOW, content


@app.callback(
    Output("s-work",   "data",   allow_duplicate=True),
    Output("s-step",   "data",   allow_duplicate=True),
    Output("norm-msg", "children"),
    Input("yes-norm",  "n_clicks"),
    Input("skip-norm", "n_clicks"),
    State("s-work","data"),
    prevent_initial_call=True,
)
def handle_norm(yes, skip, j):
    if not j or not ctx.triggered_id: return [no_update]*3
    if ctx.triggered_id == "skip-norm":
        return no_update, 4, alrt("⏭  Normalization skipped. Proceed to download.", MUTED)

    df = json_to_df(j)
    nc = num_cols(df)
    for col in nc:
        mn,mx = df[col].min(), df[col].max()
        if mx != mn:
            df[col] = (df[col]-mn)/(mx-mn)
        else:
            df[col] = 0.0

    return df_to_json(df), 4, alrt(
        f"✅  {len(nc)} column(s) normalized to [0, 1].", GREEN)


@app.callback(
    Output("dl-wrap",   "style"),
    Output("dl-content","children"),
    Input("s-step","data"),
    State("s-work","data"),
    State("s-raw", "data"),
)
def show_dl_section(step, work, raw):
    if step < 4 or not work:
        return HIDE, no_update
    df_w = json_to_df(work)
    df_r = json_to_df(raw) if raw else df_w

    summary = html.Div([
        stat_box("Original Rows", f"{df_r.shape[0]:,}"),
        stat_box("Final Rows",    f"{df_w.shape[0]:,}", GREEN),
        stat_box("Rows Removed",  f"{df_r.shape[0]-df_w.shape[0]:,}",
                  ORANGE if df_r.shape[0]!=df_w.shape[0] else GREEN),
        stat_box("Columns",       df_w.shape[1], BLUE),
    ], style={"display":"flex","gap":"10px","flexWrap":"wrap","marginBottom":"10px"})

    return SHOW, summary


@app.callback(
    Output("dl-csv","data"),
    Input("btn-dl","n_clicks"),
    State("s-work","data"),
    prevent_initial_call=True,
)
def download(_, j):
    if not j: return no_update
    return dcc.send_data_frame(json_to_df(j).to_csv, "cleaned_data.csv", index=False)


if __name__ == "__main__":
    print("\n══════════════════════════════════════")
    print("  Data Cleaner  →  http://localhost:8050")
    print("══════════════════════════════════════\n")
    app.run(debug=False, host="0.0.0.0", port=8050)