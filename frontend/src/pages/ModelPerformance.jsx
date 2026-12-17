import { useEffect, useState } from "react";
import {
  Activity,
  BrainCircuit,
  Target,
  Database,
  RefreshCw,
  AlertTriangle,
} from "lucide-react";

const API = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

function MetricCard({ icon: Icon, label, value, detail }) {
  return (
    <div className="fact-card">
      <div className="module-status">
        <Icon size={19} />
        <span>{label}</span>
      </div>
      <h2>{value}</h2>
      <p>{detail}</p>
    </div>
  );
}

function ConfusionMatrix({ title, matrix, classes }) {
  const max = Math.max(1, ...matrix.flat());

  return (
    <section className="module-workspace">
      <div className="panel-heading">
        <h3>{title}</h3>
        <span className="chart-chip">
          {matrix.length} × {matrix.length}
        </span>
      </div>

      <p className="caption">
        Rows represent actual classes; columns represent predicted classes.
      </p>

      <div style={{ overflow: "auto", maxHeight: 440 }}>
        <table style={{
          borderCollapse: "collapse",
          fontSize: 11,
          minWidth: "100%",
          textAlign: "center"
        }}>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                <th style={{
                  padding: 5,
                  position: "sticky",
                  left: 0,
                  background: "#101c2c",
                  color: "#b9d5e8"
                }}>
                  {classes[i]?.name ?? i}
                </th>
                {row.map((value, j) => (
                  <td
                    key={j}
                    title={`Actual: ${classes[i]?.name ?? i}, Predicted: ${classes[j]?.name ?? j}, Count: ${value}`}
                    style={{
                      padding: 5,
                      minWidth: 25,
                      background: `rgba(0, 220, 210, ${0.05 + 0.75 * value / max})`,
                      color: value / max > 0.5 ? "#06151d" : "#d8faff"
                    }}
                  >
                    {value}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function ModelPerformance() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");

  async function loadPerformance() {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(`${API}/api/performance`);
      if (!response.ok) throw new Error(`API returned ${response.status}`);
      const result = await response.json();
      setData(result);
    } catch (err) {
      setError(err.message || "Unable to load model performance.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadPerformance();
  }, []);

  if (loading) {
    return <div className="page-content">Loading model evaluation...</div>;
  }

  if (error || !data) {
    return (
      <div className="page-content">
        <h1>Model Performance</h1>
        <p className="inline-message">{error}</p>
        <button className="secondary-button" onClick={loadPerformance}>
          <RefreshCw size={16} /> Retry
        </button>
      </div>
    );
  }

  const family = data.family;
  const binary = data.binary;

  const filteredClasses = family.classes.filter((item) =>
    item.name.toLowerCase().includes(search.toLowerCase())
  );

  const percent = (value) => `${(value * 100).toFixed(2)}%`;

  return (
    <main className="page-content">
      <div className="module-page-heading">
        <div className="module-page-icon">
          <BrainCircuit size={25} />
        </div>
        <div>
          <h1>Model Performance</h1>
          <p>MalCL · Held-out test evaluation</p>
        </div>
        <button className="secondary-button" onClick={loadPerformance}>
          <RefreshCw size={15} /> Refresh
        </button>
      </div>

      <div className="module-status">
        <span className="online-dot" />
        Evaluation data loaded · {data.evaluation_source}
      </div>

      <h2>Model comparison</h2>

      <div className="dataset-facts">
        <MetricCard
          icon={Target}
          label="Binary accuracy"
          value={percent(binary.accuracy)}
          detail={`${binary.test_samples.toLocaleString()} test samples`}
        />
        <MetricCard
          icon={Activity}
          label="Binary Macro F1"
          value={percent(binary.macro_f1)}
          detail="Binary classification"
        />
        <MetricCard
          icon={BrainCircuit}
          label="Family accuracy"
          value={percent(family.accuracy)}
          detail={`${family.test_samples.toLocaleString()} test samples`}
        />
        <MetricCard
          icon={Database}
          label="Family Macro F1"
          value={percent(family.macro_f1)}
          detail={`${family.classes.length} malware families`}
        />
      </div>

      <section className="module-workspace">
        <div className="panel-heading">
          <h3>Accuracy comparison</h3>
          <span className="chart-chip">Test set</span>
        </div>

        {[["Binary CNN", binary.accuracy], ["Family CNN", family.accuracy]].map(
          ([name, value]) => (
            <div key={name} style={{ margin: "20px 0" }}>
              <div style={{
                display: "flex",
                justifyContent: "space-between",
                marginBottom: 8
              }}>
                <span>{name}</span>
                <strong>{percent(value)}</strong>
              </div>
              <div style={{
                height: 10,
                background: "#17283b",
                borderRadius: 20,
                overflow: "hidden"
              }}>
                <div style={{
                  width: percent(value),
                  height: "100%",
                  background: "linear-gradient(90deg,#00c6c8,#6b9cff)",
                  borderRadius: 20
                }} />
              </div>
            </div>
          )
        )}
      </section>

      <div className="inline-message">
        <AlertTriangle size={17} />
        Binary class semantics are unverified. Class 0 and Class 1 are displayed
        without assigning benign or malicious meanings.
      </div>

      <h2>Family-level evaluation</h2>

      <section className="module-workspace">
        <div className="panel-heading">
          <h3>Per-family metrics</h3>
          <span className="chart-chip">{filteredClasses.length} families</span>
        </div>

        <input
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search malware family..."
        />

        <div style={{ overflowX: "auto", marginTop: 15 }}>
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr>
                {["Family", "Precision", "Recall", "F1", "Support"].map((label) => (
                  <th key={label} style={{ textAlign: "left", padding: 10 }}>
                    {label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {filteredClasses.map((item) => (
                <tr key={item.class_id}>
                  <td style={{ padding: 10 }}>{item.name}</td>
                  <td style={{ padding: 10 }}>{percent(item.precision)}</td>
                  <td style={{ padding: 10 }}>{percent(item.recall)}</td>
                  <td style={{ padding: 10 }}>{percent(item.f1)}</td>
                  <td style={{ padding: 10 }}>{item.support}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <h2>Confusion matrices</h2>

      <ConfusionMatrix
        title="Binary CNN"
        matrix={binary.confusion_matrix}
        classes={binary.classes}
      />

      <ConfusionMatrix
        title="Family CNN"
        matrix={family.confusion_matrix}
        classes={family.classes}
      />

      <p className="caption">
        Source: saved held-out test predictions and labels. Saved confusion
        matrices match the independently calculated matrices.
      </p>
    </main>
  );
}
