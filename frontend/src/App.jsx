import { useState, useEffect } from 'react';
import { RotateCw, ArrowUpRight, AlertCircle } from 'lucide-react';
import './App.css';

const API_BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000';

const BRANDS = [
  'HP', 'Asus', 'Lenovo', 'Dell', 'Acer',
  'Apple', 'MSI', 'Samsung', 'Infinix', 'Xiaomi', 'Other'
];

const PROCESSORS = [
  'Intel Core i3', 'Intel Core i5', 'Intel Core i7', 'Intel Core i9',
  'AMD Ryzen 3', 'AMD Ryzen 5', 'AMD Ryzen 7', 'AMD Ryzen 9',
  'Apple M-Series', 'Other / Budget'
];

const RAM_OPTIONS = [4, 8, 16, 32, 64];
const ROM_OPTIONS = [128, 256, 512, 1024, 2048];
const RESOLUTIONS = [
  { label: '1920 × 1080 (FHD)', width: 1920, height: 1080 },
  { label: '2560 × 1440 (QHD)', width: 2560, height: 1440 },
  { label: '2560 × 1600 (WQXGA)', width: 2560, height: 1600 },
  { label: '3840 × 2160 (4K UHD)', width: 3840, height: 2160 },
  { label: '1366 × 768 (HD)', width: 1366, height: 768 }
];

export default function App() {
  const [formData, setFormData] = useState({
    brand: 'Asus',
    processor_tier: 'Intel Core i5',
    ram_gb: 16,
    rom_gb: 512,
    Ram_type: 'DDR4',
    ROM_type: 'SSD',
    display_size: 15.6,
    res_index: 0,
    OS: 'Windows 11 OS',
    is_dedicated_gpu: true,
    warranty: 1
  });

  const [predictedPrice, setPredictedPrice] = useState(null);
  const [latencyMs, setLatencyMs] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);
  const [loadingHistory, setLoadingHistory] = useState(false);

  const fetchHistory = async () => {
    setLoadingHistory(true);
    try {
      const res = await fetch(`${API_BASE}/history?limit=6`);
      if (res.ok) {
        const data = await res.json();
        setHistory(data);
      }
    } catch (err) {
      console.warn('Could not fetch history:', err);
    } finally {
      setLoadingHistory(false);
    }
  };

  useEffect(() => {
    let cancelled = false;

    async function loadInitialHistory() {
      try {
        const res = await fetch(`${API_BASE}/history?limit=6`);
        if (res.ok && !cancelled) {
          const data = await res.json();
          setHistory(data);
        }
      } catch (err) {
        console.warn('Could not fetch history:', err);
      }
    }

    loadInitialHistory();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleChange = (e) => {
    const { name, value, type, checked } = e.target;
    setFormData((prev) => ({
      ...prev,
      [name]: type === 'checkbox' ? checked : value
    }));
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);

    const selectedRes = RESOLUTIONS[formData.res_index];
    const payload = {
      ram_gb: Number(formData.ram_gb),
      rom_gb: Number(formData.rom_gb),
      display_size: Number(formData.display_size),
      resolution_width: selectedRes.width,
      resolution_height: selectedRes.height,
      warranty: Number(formData.warranty),
      brand: formData.brand,
      processor_tier: formData.processor_tier,
      Ram_type: formData.Ram_type,
      ROM_type: formData.ROM_type,
      OS: formData.OS,
      is_dedicated_gpu: Boolean(formData.is_dedicated_gpu)
    };

    const start = performance.now();
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!res.ok) {
        throw new Error(`Server returned ${res.status}`);
      }

      const data = await res.json();
      setPredictedPrice(data.predicted_price_inr);
      setLatencyMs(Math.round(performance.now() - start));
      fetchHistory();
    } catch {
      setError("Could not reach FastAPI. Start the backend on port 8000.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      {/* Top Bar Block */}
      <header className="topbar block">
        <div className="brand-mark">
          <span className="status-dot" aria-hidden="true" />
          <div>
            <h1>InsightML</h1>
            <p className="muted">Laptop Price Valuation</p>
          </div>
        </div>

        <div className="stat-strip">
          <div className="stat-chip">
            <span className="stat-label">Model</span>
            <span className="stat-value">XGBoost</span>
          </div>
          <div className="stat-chip">
            <span className="stat-label">Test R²</span>
            <span className="stat-value mono">0.85</span>
          </div>
          <div className="stat-chip">
            <span className="stat-label">MAE</span>
            <span className="stat-value mono">₹12.8k</span>
          </div>
        </div>
      </header>

      {/* Responsive Bento Grid */}
      <main className="bento-grid">
        {/* Block 1: Configuration Form */}
        <section className="block block-form">
          <div className="block-head">
            <h2>Specifications</h2>
            <span className="tag">11 Features</span>
          </div>

          <form onSubmit={handlePredict} className="spec-form">
            <div className="sub-block">
              <span className="sub-label">Compute</span>
              <div className="fields-grid">
                <div className="field">
                  <label htmlFor="brand">Brand</label>
                  <select id="brand" name="brand" value={formData.brand} onChange={handleChange}>
                    {BRANDS.map((b) => (
                      <option key={b} value={b}>{b}</option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="processor_tier">Processor</label>
                  <select
                    id="processor_tier"
                    name="processor_tier"
                    value={formData.processor_tier}
                    onChange={handleChange}
                  >
                    {PROCESSORS.map((p) => (
                      <option key={p} value={p}>{p}</option>
                    ))}
                  </select>
                </div>
              </div>
            </div>

            <div className="sub-block">
              <span className="sub-label">Memory &amp; Storage</span>
              <div className="fields-grid">
                <div className="field">
                  <label htmlFor="ram_gb">RAM</label>
                  <select id="ram_gb" name="ram_gb" value={formData.ram_gb} onChange={handleChange}>
                    {RAM_OPTIONS.map((r) => (
                      <option key={r} value={r}>{r} GB</option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="Ram_type">RAM Type</label>
                  <select id="Ram_type" name="Ram_type" value={formData.Ram_type} onChange={handleChange}>
                    <option value="DDR4">DDR4</option>
                    <option value="DDR5">DDR5</option>
                    <option value="LPDDR4">LPDDR4</option>
                    <option value="LPDDR5">LPDDR5</option>
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="rom_gb">Storage</label>
                  <select id="rom_gb" name="rom_gb" value={formData.rom_gb} onChange={handleChange}>
                    {ROM_OPTIONS.map((r) => (
                      <option key={r} value={r}>
                        {r >= 1024 ? `${r / 1024} TB` : `${r} GB`}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="ROM_type">Drive</label>
                  <select id="ROM_type" name="ROM_type" value={formData.ROM_type} onChange={handleChange}>
                    <option value="SSD">SSD</option>
                    <option value="Hard-Disk">HDD</option>
                  </select>
                </div>
              </div>
            </div>

            <div className="sub-block">
              <span className="sub-label">Display &amp; System</span>
              <div className="fields-grid">
                <div className="field">
                  <label htmlFor="display_size">Screen (in)</label>
                  <input
                    id="display_size"
                    type="number"
                    step="0.1"
                    min="10"
                    max="20"
                    name="display_size"
                    value={formData.display_size}
                    onChange={handleChange}
                  />
                </div>

                <div className="field">
                  <label htmlFor="res_index">Resolution</label>
                  <select id="res_index" name="res_index" value={formData.res_index} onChange={handleChange}>
                    {RESOLUTIONS.map((r, i) => (
                      <option key={r.label} value={i}>{r.label}</option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="OS">OS</label>
                  <select id="OS" name="OS" value={formData.OS} onChange={handleChange}>
                    <option value="Windows 11 OS">Windows 11</option>
                    <option value="Windows 10 OS">Windows 10</option>
                    <option value="Mac OS">macOS</option>
                    <option value="DOS OS">DOS</option>
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="warranty">Warranty</label>
                  <select id="warranty" name="warranty" value={formData.warranty} onChange={handleChange}>
                    <option value="1">1 Year</option>
                    <option value="2">2 Years</option>
                    <option value="3">3 Years</option>
                  </select>
                </div>
              </div>
            </div>

            <label className="toggle-row" htmlFor="is_dedicated_gpu">
              <div>
                <span className="toggle-title">Dedicated GPU</span>
                <span className="toggle-sub">NVIDIA GeForce / RTX or AMD Radeon RX</span>
              </div>
              <span className="switch">
                <input
                  id="is_dedicated_gpu"
                  type="checkbox"
                  name="is_dedicated_gpu"
                  checked={formData.is_dedicated_gpu}
                  onChange={handleChange}
                />
                <span className="switch-track" />
              </span>
            </label>

            <button type="submit" className="submit-btn" disabled={loading}>
              <span>{loading ? 'Estimating...' : 'Estimate Price'}</span>
              {loading ? <RotateCw size={16} className="spin" /> : <ArrowUpRight size={16} />}
            </button>

            {error && (
              <div className="error-box" role="alert">
                <AlertCircle size={15} />
                <span>{error}</span>
              </div>
            )}
          </form>
        </section>

        {/* Block 2: Valuation Output */}
        <section className="block block-result">
          <div className="block-head">
            <h2>Estimate</h2>
            {latencyMs !== null && <span className="tag mono">{latencyMs} ms</span>}
          </div>

          {predictedPrice !== null ? (
            <div className="result-body">
              <div className="price-figure mono">
                ₹{Number(predictedPrice).toLocaleString('en-IN', {
                  minimumFractionDigits: 0,
                  maximumFractionDigits: 0
                })}
              </div>
              <div className="spec-pills">
                <span>{formData.brand}</span>
                <span>{formData.processor_tier}</span>
                <span>{formData.ram_gb}GB</span>
                <span>{formData.rom_gb >= 1024 ? `${formData.rom_gb / 1024}TB` : `${formData.rom_gb}GB`}</span>
                <span>{formData.is_dedicated_gpu ? 'Dedicated GPU' : 'Integrated'}</span>
              </div>
            </div>
          ) : (
            <div className="result-empty">
              <div className="price-placeholder mono">₹ ——</div>
              <p className="muted">Select specifications and run an estimate.</p>
            </div>
          )}
        </section>

        {/* Block 3: Prediction History */}
        <section className="block block-history">
          <div className="block-head">
            <h2>Recent Logs</h2>
            <button
              type="button"
              onClick={fetchHistory}
              className="icon-btn"
              aria-label="Refresh logs"
              title="Refresh logs"
            >
              <RotateCw size={14} className={loadingHistory ? 'spin' : ''} />
            </button>
          </div>

          {history.length === 0 ? (
            <p className="muted empty-note">No logged predictions yet.</p>
          ) : (
            <div className="history-grid">
              {history.map((item) => (
                <div key={item.id} className="history-tile">
                  <div className="history-top">
                    <span className="history-brand">{item.brand}</span>
                    <span className="history-val mono">
                      ₹{Number(item.predicted_price).toLocaleString('en-IN', {
                        maximumFractionDigits: 0
                      })}
                    </span>
                  </div>
                  <div className="history-sub">
                    {item.processor_tier} · {item.ram_gb}GB · {item.is_dedicated_gpu ? 'dGPU' : 'iGPU'}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
