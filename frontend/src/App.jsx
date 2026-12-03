import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { aquaApi } from "./api.js";

const MAIN_AGENTS = [
  { id: "router_agent", name: "Router", icon: "⌁", color: "cyan" },
  { id: "collector_agent", name: "Collector", icon: "◉", color: "blue" },
  { id: "analysis_agent", name: "Analysis", icon: "⌬", color: "violet" },
  { id: "alert_agent", name: "Alert", icon: "!", color: "coral" },
  { id: "summarizer_agent", name: "Summarizer", icon: "≡", color: "green" },
];

const NAV_ITEMS = [
  { id: "assistant", label: "AI Assistant", icon: "✦" },
  { id: "anomalies", label: "Anomaly explorer", icon: "⌁" },
  { id: "incidents", label: "Incident queue", icon: "!" },
  { id: "agents", label: "Agent network", icon: "⬡" },
];

const EXAMPLES = [
  "Show the latest reservoir and rainfall readings for West",
  "Detect anomaly in Central on 2023-10-23",
  "Create a weekly water usage report for North",
  "Report a major pipe leak near Sensor S7 in East",
];

function humanize(value = "") {
  return value.replace(/_agent$/, "").replace(/[._]/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function formatNumber(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: digits });
}

function AgentFlow({ result }) {
  const used = new Set(result.agents_used || ["router_agent"]);
  const subagents = result.subagents_used || [];
  const grouped = subagents.reduce((groups, name) => {
    const [parent, child = name] = name.split(".");
    groups[parent] = [...(groups[parent] || []), humanize(child)];
    return groups;
  }, {});

  return (
    <section className="execution-card">
      <div className="section-heading compact-heading">
        <div>
          <span className="eyebrow">ORCHESTRATION TRACE</span>
          <h3>Agents used for this request</h3>
        </div>
        <span className="route-badge">{humanize(result.intent || "completed")}</span>
      </div>

      <div className="agent-flow" aria-label="Agent communication flow">
        {(result.agents_used || []).map((id, index, all) => {
          const agent = MAIN_AGENTS.find((item) => item.id === id) || { name: humanize(id), icon: "•", color: "cyan" };
          return (
            <span className="flow-part" key={`${id}-${index}`}>
              <span className={`flow-node ${agent.color}`}>{agent.icon} {agent.name}</span>
              {index < all.length - 1 && <span className="flow-arrow">→</span>}
            </span>
          );
        })}
      </div>

      <div className="agent-grid">
        {MAIN_AGENTS.map((agent) => (
          <div className={`agent-tile ${used.has(agent.id) ? `used ${agent.color}` : "idle"}`} key={agent.id}>
            <span className="agent-icon">{agent.icon}</span>
            <span><strong>{agent.name}</strong><small>{used.has(agent.id) ? "Executed" : "Not used"}</small></span>
          </div>
        ))}
      </div>

      {subagents.length > 0 && (
        <div className="subagent-section">
          <span className="field-label">Subagents executed</span>
          <div className="subagent-groups">
            {Object.entries(grouped).map(([parent, children]) => (
              <div className="subagent-group" key={parent}>
                <b>{humanize(parent)}</b>
                {children.map((child) => <span key={`${parent}-${child}`}>{child}</span>)}
              </div>
            ))}
          </div>
        </div>
      )}

      <details className="trace-details">
        <summary>Decision trace and structured result</summary>
        <div className="trace-list">
          {(result.trace || []).map((step, index) => <p key={index}><i>{index + 1}</i>{step}</p>)}
        </div>
        <pre>{JSON.stringify(result.data, null, 2)}</pre>
      </details>
    </section>
  );
}

function AssistantPage({ execute }) {
  const [messages, setMessages] = useState([]);
  const [prompt, setPrompt] = useState("");
  const [busy, setBusy] = useState(false);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  async function submit(message) {
    const clean = message.trim();
    if (!clean || busy) return;
    setPrompt("");
    setMessages((items) => [...items, { role: "user", text: clean }]);
    setBusy(true);
    try {
      const result = await execute(clean);
      setMessages((items) => [...items, { role: "assistant", text: result.answer, result }]);
    } catch (error) {
      setMessages((items) => [...items, { role: "error", text: error.message }]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="page assistant-page">
      <div className="page-intro">
        <div><span className="eyebrow">LANGGRAPH OPERATIONS CONSOLE</span><h1>Water intelligence, coordinated.</h1></div>
        <p>Ask for official readings, forecasts, anomaly scans, grounded reports, or file a public incident.</p>
      </div>

      {messages.length === 0 && (
        <div className="welcome-panel">
          <div className="water-orbit"><span>◈</span></div>
          <h2>What should AquaSentinel investigate?</h2>
          <p>The Router will classify your request and delegate it to the right main agent and supervised specialists.</p>
          <div className="suggestion-grid">
            {EXAMPLES.map((example, index) => (
              <button key={example} onClick={() => submit(example)}>
                <span>{["◉", "⌬", "≡", "!"][index]}</span>{example}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="conversation" aria-live="polite">
        {messages.map((message, index) => (
          <div className={`message-row ${message.role}`} key={index}>
            <div className="message-avatar">{message.role === "user" ? "U" : message.role === "error" ? "!" : "A"}</div>
            <div className="message-content">
              <span className="message-name">{message.role === "user" ? "You" : message.role === "error" ? "Connection error" : "AquaSentinel"}</span>
              <div className="message-bubble">{message.text}</div>
              {message.result && <AgentFlow result={message.result} />}
            </div>
          </div>
        ))}
        {busy && <div className="message-row assistant"><div className="message-avatar">A</div><div className="typing"><i /><i /><i /></div></div>}
        <div ref={endRef} />
      </div>

      <form className="prompt-bar" onSubmit={(event) => { event.preventDefault(); submit(prompt); }}>
        <span className="prompt-mark">✦</span>
        <input value={prompt} onChange={(event) => setPrompt(event.target.value)} maxLength={1000}
          placeholder="Ask AquaSentinel about Sri Lankan water operations…" disabled={busy} />
        <button type="submit" disabled={busy || !prompt.trim()} aria-label="Send request">↑</button>
      </form>
      <p className="responsibility-note">AI predictions require human review before operational action.</p>
    </div>
  );
}

function Stat({ label, value, accent = "" }) {
  return <div className={`stat-card ${accent}`}><span>{label}</span><strong>{value}</strong></div>;
}

function AnomaliesPage({ apiKey, execute, scheduler }) {
  const [events, setEvents] = useState([]);
  const [loading, setLoading] = useState(true);
  const [scanning, setScanning] = useState("");
  const [error, setError] = useState("");
  const [lastScan, setLastScan] = useState(null);
  const [zone, setZone] = useState("all");
  const [severity, setSeverity] = useState("all");
  const [scanType, setScanType] = useState("all");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const data = await aquaApi.anomalies(apiKey);
      setEvents(data.anomalies || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [apiKey]);

  useEffect(() => { load(); }, [load]);

  async function scan(label, prompt) {
    setScanning(label);
    setError("");
    try {
      const result = await execute(prompt, "anomaly-scan");
      setLastScan(result);
      await load();
    } catch (err) {
      setError(err.message);
    } finally {
      setScanning("");
    }
  }

  const options = (field) => [...new Set(events.map((item) => item[field]).filter(Boolean))].sort();
  const filtered = useMemo(() => events.filter((item) =>
    (zone === "all" || item.zone === zone) &&
    (severity === "all" || item.severity === severity) &&
    (scanType === "all" || item.scan_type === scanType)
  ), [events, zone, severity, scanType]);

  return (
    <div className="page">
      <div className="page-intro split-intro">
        <div><span className="eyebrow">PERSISTENT DETECTION HISTORY</span><h1>Anomaly explorer</h1><p>Run scans manually or inspect events retained in SQLite. {scheduler?.enabled ? `Automatic scans: ${scheduler.times?.join(", ")} ${scheduler.timezone}.` : "Automatic scans are disabled."}</p></div>
        <button className="secondary-button" onClick={load}>↻ Refresh archive</button>
      </div>

      <div className="scan-grid">
        {[
          ["Today", "Scan today's anomalies across all zones", "Live official feeds"],
          ["Last 5 years", "Show rainfall anomalies in Sri Lanka for the last 5 years", "Historical reanalysis"],
        ].map(([label, prompt, note]) => (
          <button className="scan-card" key={label} onClick={() => scan(label, prompt)} disabled={Boolean(scanning)}>
            <span className="scan-icon">{scanning === label ? "…" : "⌁"}</span><b>Scan {label.toLowerCase()}</b><small>{note}</small><em>Run workflow →</em>
          </button>
        ))}
      </div>

      {error && <div className="error-banner">{error}</div>}
      {lastScan && <div className="scan-result"><strong>Latest scan</strong><p>{lastScan.answer}</p><AgentFlow result={lastScan} /></div>}

      <div className="stats-grid">
        <Stat label="Stored anomalies" value={filtered.length.toLocaleString()} />
        <Stat label="Critical" value={filtered.filter((item) => item.severity === "critical").length} accent="critical" />
        <Stat label="High" value={filtered.filter((item) => item.severity === "high").length} accent="high" />
        <Stat label="Zones affected" value={new Set(filtered.map((item) => item.zone)).size} accent="blue" />
      </div>

      <section className="data-panel">
        <div className="filter-row">
          <label>Zone<select value={zone} onChange={(e) => setZone(e.target.value)}><option value="all">All zones</option>{options("zone").map((v) => <option key={v}>{v}</option>)}</select></label>
          <label>Severity<select value={severity} onChange={(e) => setSeverity(e.target.value)}><option value="all">All severities</option>{options("severity").map((v) => <option key={v}>{v}</option>)}</select></label>
          <label>Scan type<select value={scanType} onChange={(e) => setScanType(e.target.value)}><option value="all">All scan types</option>{options("scan_type").map((v) => <option key={v}>{humanize(v)}</option>)}</select></label>
          <span className="result-count">{filtered.length.toLocaleString()} results</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Date</th><th>Zone</th><th>Severity</th><th>Category</th><th>Rainfall</th><th>Source</th><th>Reason</th></tr></thead>
            <tbody>
              {filtered.map((item) => <tr key={item.event_id}>
                <td>{item.observed_date}</td><td>{item.zone}</td>
                <td><span className={`severity ${item.severity}`}>{item.severity}</span></td>
                <td>{humanize(item.category)}</td><td>{formatNumber(item.metrics?.rainfall_mm)} mm</td>
                <td><span className="source-tag">{humanize(item.source)}</span></td><td className="reason-cell">{item.reason}</td>
              </tr>)}
              {!loading && filtered.length === 0 && <tr><td colSpan="7" className="empty-cell">No anomalies match these filters.</td></tr>}
              {loading && <tr><td colSpan="7" className="empty-cell">Loading anomaly archive…</td></tr>}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function IncidentsPage({ apiKey }) {
  const [incidents, setIncidents] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true); setError("");
    try { setIncidents((await aquaApi.incidents(apiKey)).incidents || []); }
    catch (err) { setError(err.message); }
    finally { setLoading(false); }
  }, [apiKey]);
  useEffect(() => { load(); }, [load]);

  return <div className="page">
    <div className="page-intro split-intro"><div><span className="eyebrow">HUMAN REVIEW QUEUE</span><h1>Operational incidents</h1><p>Alerts remain open for utility staff verification and action.</p></div><button className="secondary-button" onClick={load}>↻ Refresh queue</button></div>
    {error && <div className="error-banner">{error}</div>}
    <div className="stats-grid"><Stat label="Open incidents" value={incidents.length} /><Stat label="Critical" value={incidents.filter((x) => x.severity === "critical").length} accent="critical" /><Stat label="High priority" value={incidents.filter((x) => x.severity === "high").length} accent="high" /><Stat label="Zones affected" value={new Set(incidents.map((x) => x.zone).filter(Boolean)).size} accent="blue" /></div>
    <section className="incident-list">
      {incidents.map((item) => <article className="incident-card" key={item.incident_id}>
        <div className={`incident-mark ${item.severity}`}>!</div>
        <div className="incident-body"><div className="incident-title"><h3>{humanize(item.category)}</h3><span className={`severity ${item.severity}`}>{item.severity}</span></div><p>{item.summary}</p><div className="incident-meta"><span>Zone <b>{item.zone || "Unspecified"}</b></span><span>Sensor <b>{item.sensor_id || "—"}</b></span><span>Source <b>{humanize(item.source)}</b></span><span>Created <b>{item.created_at?.slice(0, 16).replace("T", " ")}</b></span></div></div>
        <span className="review-pill">Human review</span>
      </article>)}
      {!loading && !incidents.length && <div className="empty-state"><span>✓</span><h3>No open incidents</h3><p>The review queue is currently clear.</p></div>}
      {loading && <div className="empty-state"><p>Loading incident queue…</p></div>}
    </section>
  </div>;
}

function AgentNetworkPage({ health, reloadHealth }) {
  const agents = health?.agents || {};
  return <div className="page">
    <div className="page-intro split-intro"><div><span className="eyebrow">SUPERVISED MULTI-AGENT SYSTEM</span><h1>Agent network</h1><p>Five main agents coordinate fifteen bounded, single-purpose subagents.</p></div><button className="secondary-button" onClick={reloadHealth}>↻ Check health</button></div>
    <div className="network-summary"><div><strong>5</strong><span>Main agents</span></div><i>+</i><div><strong>15</strong><span>Supervised subagents</span></div><i>=</i><div><strong>20</strong><span>Agent components</span></div></div>
    <div className="network-grid">
      {MAIN_AGENTS.map((meta) => {
        const info = agents[meta.id] || {};
        const subagents = info.subagents || {};
        const entries = Array.isArray(subagents)
          ? subagents.map((sub) => [sub.name, sub])
          : Object.entries(subagents);
        return <article className={`network-card ${meta.color}`} key={meta.id}>
          <div className="network-head"><span className="large-agent-icon">{meta.icon}</span><div><span className="eyebrow">MAIN AGENT</span><h2>{meta.name}</h2></div><span className="health-pill"><i />{info.status || "checking"}</span></div>
          <p>{(info.capabilities || []).map(humanize).join(" · ") || (meta.id === "router_agent" ? "Intent routing · Agent orchestration" : "Specialized water operations")}</p>
          <div className="subagent-list"><span className="field-label">{entries.length} supervised subagents</span>{entries.map(([name, detail]) => <div className="subagent-row" key={name}><span className="subagent-dot" /><div><b>{humanize(name.split(".").pop())}</b><small>{(detail.capabilities || []).map(humanize).join(" · ") || detail.role || "Ready"}</small></div><em>{detail.status || "ready"}</em></div>)}</div>
        </article>;
      })}
    </div>
    <section className="protocol-strip"><div><span>↔</span><b>Communication protocol</b><small>LangGraph typed state internally · REST/JSON externally</small></div><div><span>▣</span><b>Persistent memory</b><small>Thread checkpoints · SQLite operational history</small></div><div><span>◇</span><b>Responsible AI</b><small>Source provenance · Human verification required</small></div></section>
  </div>;
}

export default function App() {
  const [active, setActive] = useState("assistant");
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [apiKey, setApiKey] = useState(() => sessionStorage.getItem("aquasentinel-api-key") || "");
  const threadId = useRef(`react-${crypto.randomUUID().slice(0, 12)}`);

  const reloadHealth = useCallback(async () => {
    try { setHealth(await aquaApi.health()); setHealthError(""); }
    catch (error) { setHealthError(error.message); }
  }, []);

  useEffect(() => {
    reloadHealth();
    const timer = window.setInterval(reloadHealth, 30000);
    return () => window.clearInterval(timer);
  }, [reloadHealth]);

  function updateKey(value) {
    setApiKey(value);
    if (value) sessionStorage.setItem("aquasentinel-api-key", value);
    else sessionStorage.removeItem("aquasentinel-api-key");
  }

  const execute = useCallback((message, suffix = "chat") =>
    aquaApi.chat(message, `${threadId.current}-${suffix}`.slice(0, 64), apiKey), [apiKey]);

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-drop">◈</div><div><strong>AquaSentinel</strong><span>AI WATER OPERATIONS</span></div></div>
      <nav>{NAV_ITEMS.map((item) => <button className={active === item.id ? "active" : ""} key={item.id} onClick={() => setActive(item.id)}><span>{item.icon}</span>{item.label}{item.id === "incidents" && <i />}</button>)}</nav>
      <div className="sidebar-spacer" />
      <div className="connection-card"><div className="connection-title"><span className={health ? "online-dot" : "offline-dot"} /><b>{health ? "System online" : "API offline"}</b></div><small>{health ? `${Object.keys(health.agents || {}).length} main agents ready` : healthError}</small><div className="mode-row"><span>LLM</span><b>{health?.llm?.enabled ? "Groq enabled" : "Fallback mode"}</b></div><div className="mode-row"><span>Data</span><b>{health?.agents?.collector_agent?.data_mode === "live" ? "Live Sri Lanka" : "Historical demo"}</b></div></div>
      <label className="key-field"><span>Staff API key</span><input type="password" value={apiKey} onChange={(e) => updateKey(e.target.value)} placeholder="Optional in demo mode" autoComplete="off" /></label>
      <div className="sidebar-footer"><span>v1.0</span><span>Responsible decision support</span></div>
    </aside>

    <main className="main-content">
      <header className="topbar"><div className="mobile-brand">◈ AquaSentinel</div><div className="breadcrumb"><span>Operations</span><b>/</b><strong>{NAV_ITEMS.find((item) => item.id === active)?.label}</strong></div><div className="top-status"><span className={health ? "online-dot" : "offline-dot"} />{health ? "API connected" : "API unavailable"}</div></header>
      {active === "assistant" && <AssistantPage execute={execute} />}
      {active === "anomalies" && <AnomaliesPage apiKey={apiKey} execute={execute} scheduler={health?.automatic_anomaly_scans} />}
      {active === "incidents" && <IncidentsPage apiKey={apiKey} />}
      {active === "agents" && <AgentNetworkPage health={health} reloadHealth={reloadHealth} />}
    </main>
  </div>;
}
