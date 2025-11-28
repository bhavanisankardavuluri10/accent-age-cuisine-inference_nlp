import { useRef, useState } from "react";

const API_URL = import.meta.env.VITE_API_URL || "/api/predict";

const ACCENT_DISHES = {
  andhra_pradesh: ["Andhra biryani", "Gongura pachadi", "Pulasa pulusu"],
  tamil: ["Chettinad chicken", "Pongal", "Kothu parotta"],
  kerala: ["Karimeen pollichathu", "Appam & stew", "Prawn moilee"],
  karnataka: ["Bisi bele bath", "Mysore masala dosa", "Coorg pandi curry"],
  jharkhand: ["Handia", "Dhooska", "Chilka roti"],
  gujrat: ["Khaman dhokla", "Undhiyu", "Thepla"],
};

const formatAccent = (label) =>
  label
    ? label
        .split(/[_\s]/)
        .map((chunk) => chunk.charAt(0).toUpperCase() + chunk.slice(1))
        .join(" ")
    : "Unknown";

const formatConfidence = (value) => (typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "n/a");

const confidenceRating = (value) => {
  if (typeof value !== "number") {
    return { label: "Confidence unavailable", tone: "neutral" };
  }
  if (value >= 0.8) {
    return { label: "High confidence", tone: "good" };
  }
  if (value >= 0.55) {
    return { label: "Medium confidence", tone: "caution" };
  }
  return { label: "Low confidence", tone: "warn" };
};

const dishesForAccent = (label) => {
  if (!label) return [];
  const key = label.toLowerCase().replace(/\s+/g, "_");
  return ACCENT_DISHES[key] || [];
};

export default function App() {
  const [file, setFile] = useState(null);
  const [status, setStatus] = useState("Idle");
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);
  const accentConfidence = confidenceRating(result?.accent_confidence);
  const ageConfidence = confidenceRating(result?.age_confidence);
  const accentDishList = dishesForAccent(result?.accent);

  const resetResultState = () => {
    setResult(null);
    setStatus("Idle");
  };

  const assignFile = (candidate) => {
    if (!candidate) {
      setFile(null);
      return;
    }
    const isWav = candidate.type === "audio/wav" || candidate.name?.toLowerCase().endsWith(".wav");
    if (!isWav) {
      setError("Please upload a 16 kHz mono .wav file.");
      setFile(null);
      resetResultState();
      return;
    }
    setError(null);
    setFile(candidate);
    setStatus("Ready to upload");
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (!file) {
      setError("Please select a WAV file first.");
      return;
    }
    setError(null);
    setStatus("Uploading...");

    const formData = new FormData();
    formData.append("audio", file);

    try {
      const response = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        const payload = await response.json();
        throw new Error(payload.error || "Request failed");
      }
      const payload = await response.json();
      setResult(payload);
      setStatus("Prediction complete");
    } catch (err) {
      setStatus("Failed");
      setResult(null);
      setError(err.message);
    }
  };

  const handleFileChange = (event) => {
    const candidate = event.target.files?.[0];
    assignFile(candidate ?? null);
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    const candidate = event.dataTransfer.files?.[0];
    assignFile(candidate ?? null);
  };

  const removeFile = () => {
    setFile(null);
    resetResultState();
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  return (
    <main className="app">
      <header className="hero">
        <p className="pretitle motion-fade">AI-powered food concierge</p>
        <h1 className="headline motion-slide">Speak, detect, dine.</h1>
        <p className="subhead motion-fade-delay">
          Drop a short 16 kHz mono WAV sample and we will infer the regional accent, estimate whether the speaker
          sounds like an adult or child, and recommend dishes tied to that culture.
        </p>
        <p className="subhead secondary motion-fade-delay">
          HuBERT + BiLSTM embeddings meet MFCC prosody features—ideal for hackathon demos, kiosks, or playful food-tech experiments.
        </p>
      </header>

      <form onSubmit={handleSubmit} className="card upload-card">
        <div
          className={`dropzone ${isDragging ? "dropzone--active" : ""} ${file ? "dropzone--file" : ""}`}
          onDragEnter={handleDragOver}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              fileInputRef.current?.click();
            }
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="audio/wav"
            onChange={handleFileChange}
            hidden
          />
          {file ? (
            <>
              <p className="dropzone__label">Ready to upload</p>
              <p className="dropzone__file">{file.name}</p>
              <span className="dropzone__hint">Click or drop another file to replace.</span>
            </>
          ) : (
            <>
              <p className="dropzone__label">Drag & drop your audio</p>
              <p className="dropzone__hint">or click to browse .wav files (≤ 20 MB)</p>
            </>
          )}
        </div>
        <div className="upload-actions">
          <button type="button" className="ghost" onClick={removeFile} disabled={!file}>
            Clear
          </button>
          <button type="submit" disabled={!file || status === "Uploading..."}>
            {status === "Uploading..." ? "Uploading" : "Analyze"}
          </button>
        </div>
        <p className="status">Status: {status}</p>
      </form>

      {error && <p className="error">{error}</p>}

      {result && (
        <section className="card results-card">
          <div className="results-header">
            <div>
              <p className="eyebrow">Model report</p>
              <h2>Prediction details</h2>
            </div>
            <div className="confidence-stack">
              <span className={`confidence-badge ${accentConfidence.tone}`}>
                Accent: {accentConfidence.label}
              </span>
              {typeof result.age_confidence !== "undefined" && (
                <span className={`confidence-badge ${ageConfidence.tone}`}>
                  Age: {ageConfidence.label}
                </span>
              )}
            </div>
          </div>

          <div className="result-grid">
            <div className="result-card">
              <p className="label">Age estimate</p>
              <p className="value">
                {result.age_group ? formatAccent(result.age_group) : "Not available"}
              </p>
              <p className="muted">Confidence {formatConfidence(result.age_confidence)}</p>
            </div>
            <div className="result-card">
              <p className="label">Accent</p>
              <p className="value">{formatAccent(result.accent)}</p>
              <p className="muted">Confidence {formatConfidence(result.accent_confidence)}</p>
            </div>
            <div className="result-card">
              <p className="label">Serving suggestion</p>
              <p className="value">{result.cuisine}</p>
              <p className="muted">Curated for this accent profile</p>
            </div>
          </div>

          <div className="dish-section">
            <p className="label">Regional dishes to try</p>
            <div className="dish-grid">
              {accentDishList.length > 0 ? (
                accentDishList.map((dish) => (
                  <div key={dish} className="dish-chip">
                    {dish}
                  </div>
                ))
              ) : (
                <p className="muted">No curated dishes for this accent yet.</p>
              )}
            </div>
          </div>

          <p className="note">
            Confidence labels are derived from model probabilities. Treat "Medium" or "Low" predictions as
            directional hints rather than final judgments.
          </p>
        </section>
      )}
    </main>
  );
}
