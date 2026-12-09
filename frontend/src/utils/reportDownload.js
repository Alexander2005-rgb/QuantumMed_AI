/**
 * Generates and prints/downloads a formatted Clinical Research Report
 * for Cardiovascular and Alzheimer's predictions (matching ReportView.jsx).
 */

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function buildClinicalReportHtml({
  diseaseTitle,
  predictedLabel,
  isPositive,
  probability,
  threshold,
  modelName,
  framework,
  latencyMs,
  configuration,
  features = {},
  disclaimer,
}) {
  const generatedAt = new Date().toLocaleString();
  const probPct = `${(Number(probability || 0) * 100).toFixed(2)}%`;
  const negPct = `${((1 - Number(probability || 0)) * 100).toFixed(2)}%`;

  const featureRows = Object.entries(features)
    .map(
      ([k, v]) => `
      <tr>
        <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;font-family:monospace;font-size:12px;color:#334155;">${escapeHtml(k)}</td>
        <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;font-family:monospace;font-size:12px;font-weight:700;color:#0f172a;text-align:right;">${escapeHtml(v)}</td>
      </tr>`
    )
    .join('');

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>QuantumMed AI – ${escapeHtml(diseaseTitle)} Report</title>
  <style>
    body { font-family: Inter, system-ui, -apple-system, sans-serif; color: #0f172a; margin: 0; padding: 32px; background: #fff; }
    .container { max-width: 820px; margin: 0 auto; }
    .header { display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #0f172a; padding-bottom: 16px; margin-bottom: 20px; }
    .brand { font-size: 22px; font-weight: 800; letter-spacing: -0.02em; }
    .sub { font-size: 11px; font-family: monospace; color: #475569; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 4px; }
    .meta { text-align: right; font-size: 11px; font-family: monospace; color: #475569; }
    .disclaimer { background: #fffbeb; border: 1px solid #f59e0b; border-radius: 10px; padding: 12px 14px; font-size: 11px; color: #78350f; margin-bottom: 20px; }
    .result-box { border-radius: 12px; padding: 18px 20px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: center; border: 1.5px solid ${isPositive ? '#e11d48' : '#059669'}; background: ${isPositive ? '#fff1f2' : '#ecfdf5'}; }
    .result-label { font-size: 20px; font-weight: 800; color: ${isPositive ? '#be123c' : '#047857'}; }
    .result-prob { font-size: 26px; font-weight: 800; font-family: monospace; color: #0f172a; }
    .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-bottom: 24px; }
    .card { border: 1px solid #cbd5e1; border-radius: 10px; padding: 12px 14px; background: #f8fafc; }
    .card-label { font-size: 10px; font-family: monospace; color: #64748b; text-transform: uppercase; }
    .card-val { font-size: 13px; font-weight: 700; color: #0f172a; margin-top: 4px; font-family: monospace; }
    table { width: 100%; border-collapse: collapse; border: 1px solid #cbd5e1; border-radius: 10px; overflow: hidden; }
    th { background: #f1f5f9; text-align: left; padding: 10px 12px; font-size: 11px; font-family: monospace; text-transform: uppercase; color: #475569; border-bottom: 1px solid #cbd5e1; }
    .footer { margin-top: 28px; padding-top: 12px; border-top: 1px solid #e2e8f0; font-size: 10px; font-family: monospace; color: #64748b; text-align: center; }
    @media print { body { padding: 16px; } }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <div class="brand">QuantumMed AI</div>
        <div class="sub">${escapeHtml(diseaseTitle)} &bull; Clinical Research Report</div>
      </div>
      <div class="meta">
        <div>Generated: ${escapeHtml(generatedAt)}</div>
        ${configuration ? `<div>Config: ${escapeHtml(configuration)}</div>` : ''}
      </div>
    </div>

    <div class="disclaimer">
      <strong>RESEARCH PLATFORM NOTICE:</strong> ${escapeHtml(
        disclaimer ||
          'QuantumMed AI is an academic machine-learning research platform, not an approved clinical diagnostic system. All predictions are for scientific evaluation only.'
      )}
    </div>

    <div class="result-box">
      <div>
        <div style="font-size:11px;font-family:monospace;text-transform:uppercase;color:#475569;">Model Classification Output</div>
        <div class="result-label">${escapeHtml(predictedLabel)}</div>
        <div style="font-size:12px;font-family:monospace;color:#475569;margin-top:4px;">Negative Prob: ${negPct} &bull; Threshold: ${escapeHtml(threshold)}</div>
      </div>
      <div style="text-align:right;">
        <div class="result-prob">${probPct}</div>
        <div style="font-size:11px;font-family:monospace;color:#475569;">Positive Probability</div>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="card-label">Model Architecture</div>
        <div class="card-val">${escapeHtml(modelName)}</div>
      </div>
      <div class="card">
        <div class="card-label">Compute Framework</div>
        <div class="card-val">${escapeHtml(framework || 'PyTorch + PennyLane')}</div>
      </div>
      <div class="card">
        <div class="card-label">Decision Threshold</div>
        <div class="card-val">${escapeHtml(threshold)}</div>
      </div>
      <div class="card">
        <div class="card-label">Inference Latency</div>
        <div class="card-val">${escapeHtml(latencyMs)} ms</div>
      </div>
    </div>

    <h3 style="font-size:13px;font-family:monospace;text-transform:uppercase;color:#334155;margin-bottom:8px;">Submitted Clinical Biomarkers (${Object.keys(features).length} Features)</h3>
    <table>
      <thead>
        <tr>
          <th>Feature Key</th>
          <th style="text-align:right;">Submitted Value</th>
        </tr>
      </thead>
      <tbody>
        ${featureRows}
      </tbody>
    </table>

    <div class="footer">
      QuantumMed AI &copy; 2026 &bull; Hybrid Quantum-Classical Medical Intelligence &bull; Academic Research Artifact
    </div>
  </div>
</body>
</html>`;
}

export function printClinicalReportPdf(reportParams) {
  const html = buildClinicalReportHtml(reportParams);
  const iframe = document.createElement('iframe');
  iframe.style.position = 'fixed';
  iframe.style.right = '0';
  iframe.style.bottom = '0';
  iframe.style.width = '0';
  iframe.style.height = '0';
  iframe.style.border = '0';
  document.body.appendChild(iframe);

  const doc = iframe.contentWindow.document;
  doc.open();
  doc.write(html);
  doc.close();

  setTimeout(() => {
    iframe.contentWindow.focus();
    iframe.contentWindow.print();
    setTimeout(() => {
      document.body.removeChild(iframe);
    }, 1000);
  }, 250);
}

export function downloadClinicalReportFile(reportParams, filePrefix = 'quantummed-report') {
  const html = buildClinicalReportHtml(reportParams);
  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${filePrefix}-${new Date().toISOString().slice(0, 10)}.html`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
