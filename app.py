import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import wraps
import hashlib
import json
import io
import time
from typing import Dict, List, Any, Callable

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Multi-Agent Financial Research Terminal",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Multi-Agent Financial Research Terminal")
st.caption(
    "Streamlit prototype: multi-agent research, scenario analysis, backtesting, "
    "factor attribution, notebook + report export."
)

# -----------------------------
# Utilities: Cache + Rate Limit
# -----------------------------
class SimpleRateLimiter:
    def __init__(self, calls_per_minute: int = 30):
        self.calls_per_minute = calls_per_minute
        self.call_timestamps = []

    def allow(self) -> bool:
        now = time.time()
        window_start = now - 60
        self.call_timestamps = [t for t in self.call_timestamps if t > window_start]
        if len(self.call_timestamps) < self.calls_per_minute:
            self.call_timestamps.append(now)
            return True
        return False


def cache_result(ttl_seconds: int = 120):
    """
    Lightweight in-memory cache using Streamlit session_state.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if "cache_store" not in st.session_state:
                st.session_state.cache_store = {}

            key_base = f"{func.__name__}:{json.dumps([str(args), str(kwargs)])}"
            key = hashlib.md5(key_base.encode()).hexdigest()
            now = time.time()

            entry = st.session_state.cache_store.get(key)
            if entry and now - entry["ts"] < ttl_seconds:
                return entry["value"]

            value = func(*args, **kwargs)
            st.session_state.cache_store[key] = {"value": value, "ts": now}
            return value
        return wrapper
    return decorator


# -----------------------------
# Data Models
# -----------------------------
@dataclass
class Citation:
    source: str
    url: str
    claim: str
    confidence: float  # 0..1


@dataclass
class AgentOutput:
    agent_name: str
    summary: str
    data: pd.DataFrame = field(default_factory=pd.DataFrame)
    citations: List[Citation] = field(default_factory=list)
    confidence: float = 0.0


# -----------------------------
# Plugin Architecture
# -----------------------------
class BaseAgentPlugin:
    name = "base"

    def run(self, query: str) -> AgentOutput:
        raise NotImplementedError


class NewsAgent(BaseAgentPlugin):
    name = "news_agent"

    @cache_result(ttl_seconds=90)
    def run(self, query: str) -> AgentOutput:
        # Mocked data (no API key needed)
        headlines = [
            f"{query} gains traction as market rotates into quality",
            f"Analysts revise outlook on {query} amid earnings season",
            f"Global sentiment mixed: implications for {query}",
        ]
        df = pd.DataFrame({
            "timestamp": [datetime.now() - timedelta(hours=i * 3) for i in range(3)],
            "headline": headlines,
            "sentiment_score": [0.24, 0.11, -0.05],
        })

        citations = [
            Citation(
                source="Reuters (example)",
                url="https://www.reuters.com/",
                claim="Market sentiment and analyst revisions are affecting positioning.",
                confidence=0.74,
            ),
            Citation(
                source="Bloomberg (example)",
                url="https://www.bloomberg.com/",
                claim="Rotation dynamics suggest changing risk appetite.",
                confidence=0.68,
            ),
        ]
        return AgentOutput(
            agent_name=self.name,
            summary=f"News scan for '{query}' indicates mixed but improving tone.",
            data=df,
            citations=citations,
            confidence=0.71,
        )


class SECFilingsAgent(BaseAgentPlugin):
    name = "sec_filings_agent"

    @cache_result(ttl_seconds=180)
    def run(self, query: str) -> AgentOutput:
        df = pd.DataFrame({
            "filing_date": pd.to_datetime(
                ["2026-06-28", "2026-05-16", "2026-04-02"]
            ),
            "form": ["10-Q", "8-K", "10-K"],
            "issuer": [query.upper(), query.upper(), query.upper()],
            "note": [
                "Quarterly revenue growth and margin commentary",
                "Management update and strategic actions",
                "Annual risk disclosures and segment breakdown",
            ],
        })

        citations = [
            Citation(
                source="SEC EDGAR (example)",
                url="https://www.sec.gov/edgar/searchedgar/companysearch",
                claim="Latest filings provide updated risk and earnings context.",
                confidence=0.83,
            )
        ]
        return AgentOutput(
            agent_name=self.name,
            summary=f"Recent SEC filing cadence for '{query}' is normal; disclosures updated.",
            data=df,
            citations=citations,
            confidence=0.82,
        )


class MacroAgent(BaseAgentPlugin):
    name = "macro_agent"

    @cache_result(ttl_seconds=120)
    def run(self, query: str) -> AgentOutput:
        periods = pd.date_range(end=datetime.today(), periods=24, freq="M")
        cpi = np.cumsum(np.random.normal(0.2, 0.15, len(periods))) + 100
        unemployment = np.clip(np.random.normal(4.1, 0.25, len(periods)), 3.2, 6.0)
        rates = np.clip(np.random.normal(4.5, 0.35, len(periods)), 2.0, 6.0)

        df = pd.DataFrame({
            "date": periods,
            "CPI_Index": cpi,
            "Unemployment_Rate": unemployment,
            "Policy_Rate": rates,
        })

        citations = [
            Citation(
                source="FRED (example)",
                url="https://fred.stlouisfed.org/",
                claim="Inflation, labor, and rates are key macro drivers for valuation.",
                confidence=0.79,
            )
        ]
        return AgentOutput(
            agent_name=self.name,
            summary=f"Macro regime appears late-cycle disinflation with steady labor backdrop for '{query}'.",
            data=df,
            citations=citations,
            confidence=0.78,
        )


class QuantSignalsAgent(BaseAgentPlugin):
    name = "quant_signals_agent"

    @cache_result(ttl_seconds=60)
    def run(self, query: str) -> AgentOutput:
        dates = pd.date_range(end=datetime.today(), periods=252, freq="B")
        returns = np.random.normal(0.0005, 0.012, len(dates))
        px_series = 100 * np.exp(np.cumsum(returns))
        df = pd.DataFrame({"date": dates, "price": px_series})
        df["ret"] = df["price"].pct_change().fillna(0)
        df["mom_20"] = df["price"].pct_change(20).fillna(0)
        df["vol_20"] = df["ret"].rolling(20).std().fillna(df["ret"].std())
        df["signal"] = np.where(df["mom_20"] > 0, 1, -1)

        citations = [
            Citation(
                source="Internal Quant Model (example)",
                url="https://example.com/quant-methodology",
                claim="Trend and volatility-adjusted signals currently favor risk-on posture.",
                confidence=0.66,
            )
        ]
        return AgentOutput(
            agent_name=self.name,
            summary=f"Quant composite for '{query}' is mildly bullish with moderate volatility.",
            data=df,
            citations=citations,
            confidence=0.67,
        )


class PluginRegistry:
    def __init__(self):
        self.plugins: Dict[str, BaseAgentPlugin] = {}

    def register(self, plugin: BaseAgentPlugin):
        self.plugins[plugin.name] = plugin

    def run_all(self, query: str, limiter: SimpleRateLimiter) -> Dict[str, AgentOutput]:
        outputs = {}
        for name, plugin in self.plugins.items():
            if limiter.allow():
                outputs[name] = plugin.run(query)
            else:
                outputs[name] = AgentOutput(
                    agent_name=name,
                    summary="Rate-limited: agent execution deferred.",
                    confidence=0.0,
                )
        return outputs


# -----------------------------
# Analytics: Scenario / Monte Carlo
# -----------------------------
def run_stress_tests(base_return: float, base_vol: float) -> pd.DataFrame:
    scenarios = [
        ("Soft Landing", base_return * 1.15, base_vol * 0.9),
        ("Mild Recession", base_return * 0.5, base_vol * 1.4),
        ("Stagflation", base_return * 0.35, base_vol * 1.8),
        ("Liquidity Shock", base_return * -0.6, base_vol * 2.2),
    ]
    return pd.DataFrame(scenarios, columns=["Scenario", "ExpectedReturn", "Volatility"])


def monte_carlo_paths(
    s0: float = 100,
    mu: float = 0.08,
    sigma: float = 0.20,
    years: float = 1.0,
    steps: int = 252,
    n_paths: int = 200,
) -> pd.DataFrame:
    dt = years / steps
    paths = np.zeros((steps + 1, n_paths))
    paths[0] = s0
    for t in range(1, steps + 1):
        z = np.random.standard_normal(n_paths)
        paths[t] = paths[t - 1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
    return pd.DataFrame(paths)


# -----------------------------
# Analytics: Backtest + Attribution
# -----------------------------
def run_backtest(prices: pd.Series, signal: pd.Series) -> pd.DataFrame:
    ret = prices.pct_change().fillna(0)
    strat_ret = ret * signal.shift(1).fillna(0)
    equity = (1 + strat_ret).cumprod()
    benchmark = (1 + ret).cumprod()
    out = pd.DataFrame(
        {"ret": ret, "strat_ret": strat_ret, "equity": equity, "benchmark": benchmark}
    )
    return out


def factor_attribution(returns: pd.Series) -> pd.DataFrame:
    # Synthetic factor exposures for demo
    np.random.seed(7)
    factors = pd.DataFrame({
        "MKT": np.random.normal(0.0004, 0.01, len(returns)),
        "SMB": np.random.normal(0.0001, 0.007, len(returns)),
        "HML": np.random.normal(0.0001, 0.006, len(returns)),
        "MOM": np.random.normal(0.0002, 0.008, len(returns)),
    }, index=returns.index)
    exposures = []
    for col in factors.columns:
        beta = np.cov(returns, factors[col])[0, 1] / (np.var(factors[col]) + 1e-9)
        contrib = beta * factors[col].mean() * 252
        exposures.append((col, beta, contrib))
    return pd.DataFrame(exposures, columns=["Factor", "Beta", "AnnualizedContribution"])


# -----------------------------
# State Init
# -----------------------------
if "registry" not in st.session_state:
    reg = PluginRegistry()
    reg.register(NewsAgent())
    reg.register(SECFilingsAgent())
    reg.register(MacroAgent())
    reg.register(QuantSignalsAgent())
    st.session_state.registry = reg

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "notebook_cells" not in st.session_state:
    st.session_state.notebook_cells = []

if "last_outputs" not in st.session_state:
    st.session_state.last_outputs = {}

# -----------------------------
# Sidebar Controls
# -----------------------------
with st.sidebar:
    st.header("⚙️ Controls")
    query = st.text_input("Research Ticker / Topic", value="AAPL")
    calls_per_min = st.slider("Rate Limit (calls/min)", 5, 120, 30)
    run_agents = st.button("Run Multi-Agent Research", type="primary")
    st.divider()
    st.subheader("Report")
    export_btn = st.button("Export Report (Markdown)")

# -----------------------------
# Main Tabs
# -----------------------------
tabs = st.tabs(
    ["Agent Research", "Scenario Engine", "Backtesting & Attribution", "Chat", "Notebook"]
)

# ---- Tab 1: Agent Research ----
with tabs[0]:
    st.subheader("🧠 Multi-Agent Outputs")
    limiter = SimpleRateLimiter(calls_per_minute=calls_per_min)

    if run_agents:
        outputs = st.session_state.registry.run_all(query, limiter)
        st.session_state.last_outputs = outputs
    else:
        outputs = st.session_state.last_outputs

    if outputs:
        conf_rows = []
        for name, out in outputs.items():
            with st.expander(f"{name} — confidence: {out.confidence:.2f}", expanded=True):
                st.write(out.summary)
                if not out.data.empty:
                    st.dataframe(out.data, use_container_width=True)
                if out.citations:
                    st.markdown("**Citations & claim confidence**")
                    for c in out.citations:
                        st.markdown(
                            f"- **Source:** {c.source} | [Link]({c.url})  \n"
                            f"  **Claim:** {c.claim}  \n"
                            f"  **Confidence:** `{c.confidence:.2f}`"
                        )
                else:
                    st.info("No citations available.")
            conf_rows.append((name, out.confidence))

        conf_df = pd.DataFrame(conf_rows, columns=["Agent", "Confidence"])
        fig = px.bar(conf_df, x="Agent", y="Confidence", title="Agent Confidence Scores")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run the agents from the sidebar to populate outputs.")

# ---- Tab 2: Scenario Engine ----
with tabs[1]:
    st.subheader("🧪 Portfolio Scenario Engine")
    c1, c2 = st.columns(2)
    with c1:
        base_return = st.number_input("Base Expected Return", value=0.09, step=0.01, format="%.2f")
        base_vol = st.number_input("Base Volatility", value=0.18, step=0.01, format="%.2f")
    with c2:
        mc_mu = st.number_input("Monte Carlo μ", value=0.08, step=0.01, format="%.2f")
        mc_sigma = st.number_input("Monte Carlo σ", value=0.20, step=0.01, format="%.2f")

    stress_df = run_stress_tests(base_return, base_vol)
    st.dataframe(stress_df, use_container_width=True)

    mc = monte_carlo_paths(mu=mc_mu, sigma=mc_sigma, n_paths=200)
    fig_mc = go.Figure()
    for i in range(min(50, mc.shape[1])):
        fig_mc.add_trace(go.Scatter(y=mc.iloc[:, i], mode="lines", line=dict(width=1), opacity=0.3, showlegend=False))
    fig_mc.update_layout(title="Monte Carlo Price Paths (sample)", xaxis_title="Step", yaxis_title="Portfolio Value")
    st.plotly_chart(fig_mc, use_container_width=True)

# ---- Tab 3: Backtesting & Attribution ----
with tabs[2]:
    st.subheader("📊 Backtesting & Factor Attribution")
    dates = pd.date_range(end=datetime.today(), periods=300, freq="B")
    returns = np.random.normal(0.0004, 0.012, len(dates))
    prices = pd.Series(100 * np.exp(np.cumsum(returns)), index=dates)
    signal = pd.Series(np.where(prices.pct_change(20).fillna(0) > 0, 1, -1), index=dates)

    bt = run_backtest(prices, signal)
    fig_bt = go.Figure()
    fig_bt.add_trace(go.Scatter(x=bt.index, y=bt["equity"], name="Strategy Equity"))
    fig_bt.add_trace(go.Scatter(x=bt.index, y=bt["benchmark"], name="Benchmark"))
    fig_bt.update_layout(title="Strategy vs Benchmark")
    st.plotly_chart(fig_bt, use_container_width=True)

    ann_ret = (bt["strat_ret"].mean() * 252)
    ann_vol = (bt["strat_ret"].std() * np.sqrt(252))
    sharpe = ann_ret / (ann_vol + 1e-9)
    st.metric("Annualized Return", f"{ann_ret:.2%}")
    st.metric("Annualized Volatility", f"{ann_vol:.2%}")
    st.metric("Sharpe (rf=0)", f"{sharpe:.2f}")

    attr = factor_attribution(bt["strat_ret"])
    st.dataframe(attr, use_container_width=True)

# ---- Tab 4: Chat ----
with tabs[3]:
    st.subheader("💬 Research Chat")
    user_msg = st.text_area("Ask a question about the current research context", height=100)
    if st.button("Send Chat"):
        response = (
            f"Assistant summary for '{query}':\n"
            f"- Integrated signals from News, SEC, Macro, and Quant agents.\n"
            f"- Use Scenario Engine for downside stress and Monte Carlo range.\n"
            f"- Validate every claim via source citations and confidence scores."
        )
        st.session_state.chat_history.append(("User", user_msg))
        st.session_state.chat_history.append(("Assistant", response))

    for role, msg in st.session_state.chat_history[-12:]:
        st.markdown(f"**{role}:** {msg}")

# ---- Tab 5: Notebook ----
with tabs[4]:
    st.subheader("📓 Notebook Workspace")
    note = st.text_area("Add analysis note", height=140, key="note_input")
    if st.button("Save Note Cell"):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.notebook_cells.append({"timestamp": ts, "text": note})
        st.success("Note saved.")

    if st.session_state.notebook_cells:
        for i, cell in enumerate(st.session_state.notebook_cells, 1):
            st.markdown(f"**Cell {i} — {cell['timestamp']}**")
            st.write(cell["text"])
            st.divider()
    else:
        st.info("No notebook cells yet.")

# -----------------------------
# Report Export
# -----------------------------
def build_markdown_report(query: str, outputs: Dict[str, AgentOutput]) -> str:
    lines = [
        f"# Financial Research Report: {query}",
        f"_Generated: {datetime.now().isoformat()}_",
        "",
        "## Executive Summary",
        "This report combines multi-agent insights, scenario analysis, and strategy diagnostics.",
        "",
        "## Agent Findings",
    ]
    if outputs:
        for _, out in outputs.items():
            lines.append(f"### {out.agent_name}")
            lines.append(f"- Summary: {out.summary}")
            lines.append(f"- Confidence: {out.confidence:.2f}")
            if out.citations:
                lines.append("- Citations:")
                for c in out.citations:
                    lines.append(
                        f"  - {c.source} ({c.url}) | Claim: {c.claim} | Confidence: {c.confidence:.2f}"
                    )
            lines.append("")
    else:
        lines.append("No agent outputs captured.\n")

    lines.extend(
        [
            "## Notes",
            "Use this prototype with real data connectors (news, SEC, macro APIs, market data) in production.",
        ]
    )
    return "\n".join(lines)


if export_btn:
    md = build_markdown_report(query, st.session_state.last_outputs)
    st.download_button(
        label="Download Markdown Report",
        data=md.encode("utf-8"),
        file_name=f"financial_report_{query}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown",
    )

# Footer note on architecture assumptions
st.caption(
    "Architecture note: This prototype demonstrates plugin interfaces, rate-limiting, and caching in-app. "
    "For production with FastAPI + React + PostgreSQL, use this as a reference implementation for core logic."
)