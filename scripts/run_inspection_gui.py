#!/usr/bin/env python3
"""
Interactive Steel Defect Inspection Dashboard & GUI with PDF/JSON Export.

Provides a dependency-free, responsive web-based inspection interface:
- Image Upload (Drag-and-Drop / File selection) & Live Inference execution
- Visualizes specimen images, bounding boxes, defect crops, and diagnostic overlays
- Displays authoritative ML outputs (Severity, MC Dropout std, Conformal CI, QC status)
- Integrates DeepSeek-V3 LLM for structured, cautious metallurgical inspection summaries
- Features professional multi-page PDF and structured JSON export engines
- Zero external web framework dependencies (standard library http.server)
"""

import os
import sys
import json
import base64
import socket
import urllib.parse
import cv2
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger
from src.pipeline.integrated_inference import (
    IntegratedSteelInspectionEngine,
    IntegratedInspectionResult,
    DefectInspectionRecord
)
from src.pipeline.export_engine import export_inspection_json, export_inspection_pdf
from src.assistant.llm_client import create_llm_client
from src.assistant.report_interpreter import DefectReportInterpreter

logger = get_logger("gui.inspection_dashboard")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Steel Surface Defect Inspection Assistant</title>
    <style>
        :root {
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --bg-card: #1e293b;
            --border-color: #334155;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent-blue: #3b82f6;
            --accent-cyan: #06b6d4;
            --accent-green: #10b981;
            --accent-amber: #f59e0b;
            --accent-red: #ef4444;
            --card-radius: 10px;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            padding: 24px;
            line-height: 1.5;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding-bottom: 20px;
            border-bottom: 1px solid var(--border-color);
            margin-bottom: 24px;
        }
        h1 { font-size: 24px; font-weight: 700; color: #fff; display: flex; align-items: center; gap: 10px; }
        .tagline { font-size: 14px; color: var(--text-secondary); margin-top: 4px; }
        .badge {
            display: inline-block;
            padding: 4px 10px;
            font-size: 12px;
            font-weight: 600;
            border-radius: 6px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .badge-frozen { background: #1e3a5f; color: #60a5fa; border: 1px solid #2563eb; }
        .badge-ok { background: #064e3b; color: #34d399; border: 1px solid #059669; }
        .badge-warning { background: #78350f; color: #fbbf24; border: 1px solid #d97706; }
        .badge-critical { background: #7f1d1d; color: #f87171; border: 1px solid #dc2626; }
        
        .controls-bar {
            display: grid;
            grid-template-columns: 1.5fr 1fr 1fr auto auto auto auto;
            gap: 12px;
            background: var(--bg-secondary);
            padding: 16px;
            border-radius: var(--card-radius);
            margin-bottom: 24px;
            border: 1px solid var(--border-color);
            align-items: center;
        }
        select, button, input[type="file"] {
            padding: 9px 12px;
            border-radius: 6px;
            font-size: 13px;
            border: 1px solid var(--border-color);
            background: #0f172a;
            color: #fff;
            outline: none;
            transition: all 0.2s;
        }
        select:focus { border-color: var(--accent-blue); }
        button {
            cursor: pointer;
            font-weight: 600;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            white-space: nowrap;
        }
        .btn-primary { background: var(--accent-blue); border-color: var(--accent-blue); }
        .btn-primary:hover { background: #2563eb; }
        .btn-secondary { background: #334155; border-color: #475569; }
        .btn-secondary:hover { background: #475569; }
        .btn-export { background: #065f46; border-color: #059669; color: #34d399; }
        .btn-export:hover { background: #047857; color: #fff; }
        button:disabled { opacity: 0.5; cursor: not-allowed; }

        .layout-grid {
            display: grid;
            grid-template-columns: 1fr 1.2fr;
            gap: 24px;
        }
        @media (max-width: 1024px) {
            .layout-grid { grid-template-columns: 1fr; }
            .controls-bar { grid-template-columns: 1fr; }
        }

        .card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: var(--card-radius);
            padding: 20px;
            margin-bottom: 24px;
        }
        .card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 16px;
            padding-bottom: 12px;
            border-bottom: 1px solid var(--border-color);
        }
        .card-title {
            font-size: 16px;
            font-weight: 700;
            color: #fff;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* Metric Grid */
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
            margin-bottom: 16px;
        }
        .metric-box {
            background: #0f172a;
            padding: 12px 14px;
            border-radius: 8px;
            border: 1px solid #1e293b;
        }
        .metric-label { font-size: 11px; color: var(--text-secondary); text-transform: uppercase; }
        .metric-value { font-size: 18px; font-weight: 700; color: #fff; margin-top: 4px; }
        .metric-sub { font-size: 11px; color: var(--text-muted); margin-top: 2px; }

        /* Assistant Sections */
        .assistant-section {
            margin-bottom: 14px;
            background: #0f172a;
            padding: 14px;
            border-radius: 8px;
            border-left: 4px solid var(--accent-blue);
        }
        .assistant-section.qc-alert {
            border-left-color: var(--accent-red);
            background: #201115;
        }
        .assistant-section.qc-ok {
            border-left-color: var(--accent-green);
        }
        .assistant-section-title {
            font-size: 12px;
            font-weight: 700;
            color: #93c5fd;
            text-transform: uppercase;
            margin-bottom: 6px;
        }
        .assistant-section.qc-alert .assistant-section-title { color: #fca5a5; }
        .assistant-section.qc-ok .assistant-section-title { color: #86efac; }
        .assistant-text { font-size: 13.5px; color: #e2e8f0; line-height: 1.6; }

        .limitations-box {
            background: #1e1e24;
            border: 1px solid #3f3f46;
            padding: 12px 16px;
            border-radius: 8px;
            margin-top: 16px;
        }
        .limitations-title {
            font-size: 12px;
            font-weight: 700;
            color: #d4d4d8;
            text-transform: uppercase;
            margin-bottom: 8px;
        }
        .limitations-list {
            padding-left: 20px;
            font-size: 11.5px;
            color: #a1a1aa;
        }
        .limitations-list li { margin-bottom: 4px; }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 12px;
            padding: 4px 10px;
            border-radius: 999px;
            font-weight: 500;
        }
        .status-pill.online { background: #064e3b; color: #34d399; }
        .status-pill.fallback { background: #451a03; color: #fcd34d; }

        /* Spinner */
        .spinner {
            display: inline-block;
            width: 14px;
            height: 14px;
            border: 2px solid rgba(255,255,255,0.3);
            border-radius: 50%;
            border-top-color: #fff;
            animation: spin 0.8s linear infinite;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        .image-preview {
            width: 100%;
            border-radius: 8px;
            border: 1px solid var(--border-color);
            background: #000;
            display: flex;
            align-items: center;
            justify-content: center;
            min-height: 240px;
            overflow: hidden;
        }
        .image-preview img {
            max-width: 100%;
            height: auto;
            display: block;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div>
                <h1>
                    <span>Steel Defect Inspection Assistant</span>
                    <span class="badge badge-frozen">Tasks 01–05 Frozen</span>
                </h1>
                <div class="tagline">Unified End-to-End Pipeline & Multimodal Severity Assessment with DeepSeek API & PDF/JSON Export</div>
            </div>
            <div id="provider-badge" class="status-pill fallback">
                ● Local Rule-Based Engine (Fallback)
            </div>
        </header>

        <div class="controls-bar">
            <div>
                <label style="font-size: 11px; text-transform: uppercase; color: var(--text-secondary); display: block; margin-bottom: 4px;">Select Specimen Analysis Report</label>
                <select id="specimen-select" style="width: 100%;" onchange="loadSpecimenData()">
                    <option value="">Loading specimens...</option>
                </select>
            </div>
            <div>
                <label style="font-size: 11px; text-transform: uppercase; color: var(--text-secondary); display: block; margin-bottom: 4px;">Live Image Upload</label>
                <input type="file" id="image-file-input" accept=".jpg,.jpeg,.png" style="width: 100%; font-size: 11px;" onchange="handleImageUpload(event)">
            </div>
            <div>
                <label style="font-size: 11px; text-transform: uppercase; color: var(--text-secondary); display: block; margin-bottom: 4px;">Assistant Provider</label>
                <select id="provider-select" style="width: 100%;">
                    <option value="deepseek">DeepSeek API (deepseek-chat)</option>
                    <option value="rule_based">Local Rule-Based (100% Offline)</option>
                </select>
            </div>
            <button id="btn-generate" class="btn-primary" onclick="generateSummary()">
                <span id="btn-spinner" class="spinner" style="display: none;"></span>
                <span id="btn-label">Generate Summary</span>
            </button>
            <button id="btn-regenerate" class="btn-secondary" onclick="generateSummary(true)">
                <span>Regenerate</span>
            </button>
            <button id="btn-export-pdf" class="btn-export" onclick="exportReport('pdf')">
                <span>📄 Export PDF</span>
            </button>
            <button id="btn-export-json" class="btn-export" onclick="exportReport('json')">
                <span>💾 Export JSON</span>
            </button>
        </div>

        <div class="layout-grid">
            <!-- Left Column: Visual Diagnostics & Authoritative ML Numbers -->
            <div>
                <div class="card">
                    <div class="card-header">
                        <div class="card-title">1. Diagnostic Visual Inspection & Bounding Box</div>
                        <span id="specimen-id-badge" class="badge badge-frozen">SPECIMEN</span>
                    </div>
                    <div class="image-preview" id="image-container">
                        <div id="image-placeholder" style="color: var(--text-muted); font-size: 13px;">No diagnostic image loaded</div>
                    </div>
                    <div style="margin-top: 10px; font-size: 12px; color: var(--text-secondary); display: flex; justify-content: space-between; align-items: center;">
                        <span>Target Layer: <code>features[7]</code> (1280-D, 7x7)</span>
                        <span id="defect-selector-container"></span>
                    </div>
                </div>

                <div class="card" style="border-left: 4px solid var(--accent-cyan);">
                    <div class="card-header">
                        <div class="card-title">2. Authoritative Machine Learning Metrics (Frozen Pipeline)</div>
                        <span id="qc-badge" class="badge badge-ok">HIGH CONFIDENCE</span>
                    </div>
                    <div class="metrics-grid">
                        <div class="metric-box">
                            <div class="metric-label">Defect Class & Conf</div>
                            <div class="metric-value" id="val-class">--</div>
                            <div class="metric-sub" id="val-conf">Confidence: --%</div>
                        </div>
                        <div class="metric-box">
                            <div class="metric-label">Continuous Severity</div>
                            <div class="metric-value" id="val-severity">--</div>
                            <div class="metric-sub" id="val-grade">Grade: --</div>
                        </div>
                        <div class="metric-box">
                            <div class="metric-label">Epistemic Uncertainty</div>
                            <div class="metric-value" id="val-mc-std">--</div>
                            <div class="metric-sub">MC Dropout σ (N=25)</div>
                        </div>
                        <div class="metric-box">
                            <div class="metric-label">95% Conformal Interval</div>
                            <div class="metric-value" id="val-conformal">--</div>
                            <div class="metric-sub" id="val-ci-width">Band Width: -- pts</div>
                        </div>
                    </div>
                    <div style="font-size: 11px; color: var(--text-muted); line-height: 1.4;">
                        * Strict Invariant: All values are computed directly by the Unified Inference Engine (`src/pipeline/integrated_inference.py`).
                        The LLM assistant is explicitly prevented from modifying or recalculating these metrics.
                    </div>
                </div>
            </div>

            <!-- Right Column: AI Inspection Assistant Reporting -->
            <div>
                <div class="card" style="border-top: 4px solid var(--accent-blue);">
                    <div class="card-header">
                        <div class="card-title">3. AI Metallurgical Inspection Assistant</div>
                        <span id="summary-provider-tag" class="badge badge-frozen">READY</span>
                    </div>

                    <div id="assistant-content">
                        <div style="text-align: center; padding: 40px 20px; color: var(--text-muted);">
                            Select a specimen or upload an image and click <strong>"Generate Summary"</strong> to produce a domain-grounded inspection report.
                        </div>
                    </div>

                    <div class="limitations-box">
                        <div class="limitations-title">Mandatory Metallurgical Disclaimers & Boundaries</div>
                        <ul class="limitations-list" id="limitations-list">
                            <li>2D Optical Surface Proxy: Severity score is derived from planar pixels and does NOT measure 3D crack depth or steel thickness loss.</li>
                            <li>Attribution vs Causality: Grad-CAM activations indicate model decision saliency, NOT physical metallurgical failure mechanisms.</li>
                            <li>Definitive Root Cause: Hypotheses reflect literature; confirmation requires physical metallographic sectioning (EN 10163).</li>
                        </ul>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        let currentSpecimen = null;
        let currentDefectIndex = 1;

        async function init() {
            try {
                const res = await fetch('/api/specimens');
                const data = await res.json();
                const sel = document.getElementById('specimen-select');
                sel.innerHTML = '';
                if (data.specimens && data.specimens.length > 0) {
                    data.specimens.forEach((s) => {
                        const opt = document.createElement('option');
                        opt.value = s.id;
                        opt.textContent = `${s.id} (${s.defects_count} defects, QC: ${s.qc_status})`;
                        sel.appendChild(opt);
                    });
                    loadSpecimenData();
                } else {
                    sel.innerHTML = '<option value="">No specimen summaries found</option>';
                }
            } catch (e) {
                console.error("Init error:", e);
            }
        }

        async function loadSpecimenData() {
            const specId = document.getElementById('specimen-select').value;
            if (!specId) return;

            try {
                const res = await fetch(`/api/specimen?id=${encodeURIComponent(specId)}`);
                currentSpecimen = await res.json();
                currentDefectIndex = 1;
                renderSpecimenDetails();
            } catch (e) {
                console.error("Load specimen error:", e);
            }
        }

        async function handleImageUpload(event) {
            const file = event.target.files[0];
            if (!file) return;

            const reader = new FileReader();
            reader.onload = async function(e) {
                const base64Data = e.target.result;
                const btn = document.getElementById('btn-generate');
                btn.disabled = true;
                btn.textContent = 'Running Inference...';

                try {
                    const res = await fetch('/api/upload_and_inspect', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            filename: file.name,
                            image_base64: base64Data
                        })
                    });

                    const data = await res.json();
                    if (data.processing_status === 'CORRUPTED_INPUT') {
                        alert(`Inspection Error: ${data.error_message}`);
                        return;
                    }

                    currentSpecimen = data;
                    currentDefectIndex = 1;

                    // Add to dropdown
                    const sel = document.getElementById('specimen-select');
                    const opt = document.createElement('option');
                    opt.value = data.specimen_id;
                    opt.textContent = `[UPLOAD] ${data.specimen_id} (${data.total_defects_detected} defects)`;
                    sel.insertBefore(opt, sel.firstChild);
                    sel.value = data.specimen_id;

                    renderSpecimenDetails();
                } catch (err) {
                    console.error("Upload & inspect error:", err);
                    alert("Failed to run unified inspection on uploaded image.");
                } finally {
                    btn.disabled = false;
                    btn.textContent = 'Generate Summary';
                }
            };
            reader.readAsDataURL(file);
        }

        function renderSpecimenDetails() {
            if (!currentSpecimen) return;

            document.getElementById('specimen-id-badge').textContent = currentSpecimen.specimen_id;
            const defects = currentSpecimen.defects || [];
            
            // Defect Selector
            const selContainer = document.getElementById('defect-selector-container');
            if (defects.length > 1) {
                let html = '<span>Focus Defect: <select id="defect-subselect" onchange="switchDefect(this.value)">';
                defects.forEach((d, idx) => {
                    const did = d.defect_id || (idx + 1);
                    html += `<option value="${did}" ${did === currentDefectIndex ? 'selected' : ''}>#${did} (${d.predicted_class})</option>`;
                });
                html += '</select></span>';
                selContainer.innerHTML = html;
            } else if (defects.length === 1) {
                selContainer.innerHTML = '<span>Single Defect Specimen</span>';
            } else {
                selContainer.innerHTML = '<span style="color:#10b981; font-weight:600;">Zero Defects Detected (Nominal)</span>';
            }

            const defect = defects.find(d => (d.defect_id || 1) === currentDefectIndex) || defects[0] || {};
            
            // Authoritative ML Metrics
            document.getElementById('val-class').textContent = defect.predicted_class || 'Clean_Surface';
            document.getElementById('val-conf').textContent = `Confidence: ${((defect.detector_confidence || 0) * 100).toFixed(1)}%`;
            document.getElementById('val-severity').textContent = (defect.neural_severity_mean !== undefined ? defect.neural_severity_mean : (defect.severity_score || 0)).toFixed(1);
            document.getElementById('val-grade').textContent = `Grade: ${defect.geometric_severity_grade || defect.severity_grade || 'NOMINAL'}`;
            document.getElementById('val-mc-std').textContent = `σ = ${(defect.neural_severity_std !== undefined ? defect.neural_severity_std : (defect.mc_dropout_std || 0)).toFixed(2)}`;
            
            const cLo = (defect.conformal_interval_lower !== undefined ? defect.conformal_interval_lower : (defect.conformal_interval ? defect.conformal_interval[0] : 0)).toFixed(1);
            const cHi = (defect.conformal_interval_upper !== undefined ? defect.conformal_interval_upper : (defect.conformal_interval ? defect.conformal_interval[1] : 0)).toFixed(1);
            const cWidth = (defect.conformal_interval_width || 0).toFixed(1);
            document.getElementById('val-conformal').textContent = `[${cLo}, ${cHi}]`;
            document.getElementById('val-ci-width').textContent = `Band Width: ${cWidth} pts`;

            // QC Badge
            const qcBadge = document.getElementById('qc-badge');
            const reqHuman = defect.human_triage_required || defect.requires_human_triage || currentSpecimen.requires_human_inspection;
            if (reqHuman) {
                qcBadge.className = 'badge badge-critical';
                qcBadge.textContent = 'MANDATORY HUMAN REVIEW';
            } else if (defect.qc_status === 'MODERATE_CONFIDENCE') {
                qcBadge.className = 'badge badge-warning';
                qcBadge.textContent = 'MODERATE CONFIDENCE';
            } else {
                qcBadge.className = 'badge badge-ok';
                qcBadge.textContent = 'HIGH CONFIDENCE';
            }

            // Diagnostic Image
            const imgContainer = document.getElementById('image-container');
            if (defect.diagnostic_report_path && defect.diagnostic_report_path !== "N/A") {
                imgContainer.innerHTML = `<img src="/diagnostic_image?path=${encodeURIComponent(defect.diagnostic_report_path)}" alt="Diagnostic Visual" />`;
            } else if (currentSpecimen.source_image && currentSpecimen.source_image !== "IN_MEMORY") {
                imgContainer.innerHTML = `<img src="/diagnostic_image?path=${encodeURIComponent(currentSpecimen.source_image)}" alt="Specimen Visual" />`;
            } else {
                imgContainer.innerHTML = `<div style="color: var(--text-muted); font-size: 13px;">Specimen ID: ${currentSpecimen.specimen_id} (Preview unavailable)</div>`;
            }
        }

        function switchDefect(idx) {
            currentDefectIndex = parseInt(idx);
            renderSpecimenDetails();
        }

        async function generateSummary(isRegen = false) {
            if (!currentSpecimen) return;

            const provider = document.getElementById('provider-select').value;
            const btn = document.getElementById('btn-generate');
            const spinner = document.getElementById('btn-spinner');
            const btnLabel = document.getElementById('btn-label');
            const providerBadge = document.getElementById('provider-badge');
            const summaryTag = document.getElementById('summary-provider-tag');

            btn.disabled = true;
            spinner.style.display = 'inline-block';
            btnLabel.textContent = isRegen ? 'Regenerating...' : 'Generating Summary...';

            try {
                const res = await fetch('/api/generate_summary', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        specimen_id: currentSpecimen.specimen_id,
                        defect_index: currentDefectIndex,
                        provider: provider
                    })
                });

                const data = await res.json();
                renderAssistantResponse(data);

                if (data.is_fallback) {
                    providerBadge.className = 'status-pill fallback';
                    providerBadge.textContent = '● Local Rule-Based Engine (Fallback)';
                    summaryTag.textContent = 'RULE-BASED FALLBACK';
                    summaryTag.className = 'badge badge-warning';
                } else {
                    providerBadge.className = 'status-pill online';
                    providerBadge.textContent = '● DeepSeek-V3 API Active';
                    summaryTag.textContent = 'DEEPSEEK-V3';
                    summaryTag.className = 'badge badge-ok';
                }

            } catch (e) {
                console.error("Generate summary error:", e);
                alert("Failed to communicate with assistant service.");
            } finally {
                btn.disabled = false;
                spinner.style.display = 'none';
                btnLabel.textContent = 'Generate Summary';
            }
        }

        function renderAssistantResponse(data) {
            const container = document.getElementById('assistant-content');
            const reqHuman = data.requires_human_review;

            let html = '';

            // Section 1: Executive Summary
            html += `
                <div class="assistant-section">
                    <div class="assistant-section-title">1. Executive Inspection Summary</div>
                    <div class="assistant-text">${data.inspection_summary}</div>
                </div>
            `;

            // Section 2: Defect Interpretation
            html += `
                <div class="assistant-section">
                    <div class="assistant-section-title">2. Defect Morphology & Classification</div>
                    <div class="assistant-text">${data.defect_interpretation}</div>
                </div>
            `;

            // Section 3: Severity Assessment
            html += `
                <div class="assistant-section">
                    <div class="assistant-section-title">3. Continuous Severity Evaluation</div>
                    <div class="assistant-text">${data.severity_interpretation}</div>
                </div>
            `;

            // Section 4: Uncertainty Quantification
            html += `
                <div class="assistant-section">
                    <div class="assistant-section-title">4. Uncertainty & Conformal Coverage</div>
                    <div class="assistant-text">${data.uncertainty_interpretation}</div>
                </div>
            `;

            // Section 5: Explainability Attributions
            html += `
                <div class="assistant-section">
                    <div class="assistant-section-title">5. Grad-CAM & Tabular Feature Attributions</div>
                    <div class="assistant-text">${data.explainability_interpretation}</div>
                </div>
            `;

            // Section 6: QC Recommendation
            const qcClass = reqHuman ? 'qc-alert' : 'qc-ok';
            html += `
                <div class="assistant-section ${qcClass}">
                    <div class="assistant-section-title">6. Quality Control Recommendation & Next Action</div>
                    <div class="assistant-text"><strong>${data.qc_recommendation}</strong></div>
                </div>
            `;

            container.innerHTML = html;

            // Render limitations list
            if (data.limitations && data.limitations.length > 0) {
                const limList = document.getElementById('limitations-list');
                limList.innerHTML = '';
                data.limitations.forEach(lim => {
                    const li = document.createElement('li');
                    li.textContent = lim;
                    limList.appendChild(li);
                });
            }
        }

        function exportReport(format) {
            if (!currentSpecimen) {
                alert("Please select or inspect a specimen first.");
                return;
            }
            const specId = currentSpecimen.specimen_id;
            window.location.href = `/api/export_${format}?id=${encodeURIComponent(specId)}`;
        }

        window.onload = init;
    </script>
</body>
</html>
"""


class InspectionDashboardHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the Unified Inspection Dashboard & Export Engine."""

    specimen_cache: Dict[str, Dict[str, Any]] = {}
    engine: Optional[IntegratedSteelInspectionEngine] = None

    def log_message(self, format: str, *args: Any) -> None:
        pass

    @classmethod
    def get_engine(cls) -> IntegratedSteelInspectionEngine:
        if cls.engine is None:
            cls.engine = IntegratedSteelInspectionEngine(device_name="cpu")
        return cls.engine

    def do_GET(self) -> None:
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)

        if path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_TEMPLATE.encode("utf-8"))
            return

        elif path == "/api/specimens":
            specimens = self._discover_specimens()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"specimens": specimens}).encode("utf-8"))
            return

        elif path == "/api/specimen":
            spec_id = query.get("id", [""])[0]
            if spec_id in self.specimen_cache:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(self.specimen_cache[spec_id]).encode("utf-8"))
            else:
                self.send_error(404, f"Specimen '{spec_id}' not found.")
            return

        elif path == "/api/export_json":
            spec_id = query.get("id", [""])[0]
            if spec_id not in self.specimen_cache:
                self.send_error(404, f"Specimen '{spec_id}' not found.")
                return

            spec_data = self.specimen_cache[spec_id]
            # Convert to IntegratedInspectionResult for export
            engine = self.get_engine()
            # If source_image exists on disk, re-inspect or export directly
            src_img = spec_data.get("source_image")
            if src_img and Path(src_img).exists():
                res = engine.inspect_image(src_img, specimen_id=spec_id, generate_llm_summary=False)
            else:
                # Build mock result from cache
                res = self._specimen_dict_to_result(spec_data)

            export_dir = PROJECT_ROOT / "outputs" / "exports"
            export_dir.mkdir(parents=True, exist_ok=True)
            export_path = export_dir / f"{spec_id}_inspection_report.json"
            export_inspection_json(res, export_path)

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Disposition", f'attachment; filename="{export_path.name}"')
            self.end_headers()
            with open(export_path, "rb") as f:
                self.wfile.write(f.read())
            return

        elif path == "/api/export_pdf":
            spec_id = query.get("id", [""])[0]
            if spec_id not in self.specimen_cache:
                self.send_error(404, f"Specimen '{spec_id}' not found.")
                return

            spec_data = self.specimen_cache[spec_id]
            engine = self.get_engine()
            src_img = spec_data.get("source_image")
            img_bgr = None
            if src_img and Path(src_img).exists():
                img_bgr = cv2.imread(src_img)
                res = engine.inspect_image(src_img, specimen_id=spec_id, generate_llm_summary=True)
            else:
                res = self._specimen_dict_to_result(spec_data)

            export_dir = PROJECT_ROOT / "outputs" / "exports"
            export_dir.mkdir(parents=True, exist_ok=True)
            export_path = export_dir / f"{spec_id}_inspection_report.pdf"
            export_inspection_pdf(res, export_path, image_bgr=img_bgr)

            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Disposition", f'attachment; filename="{export_path.name}"')
            self.end_headers()
            with open(export_path, "rb") as f:
                self.wfile.write(f.read())
            return

        elif path == "/diagnostic_image":
            img_path_str = query.get("path", [""])[0]
            img_p = Path(img_path_str)
            if img_p.exists() and img_p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                mime = "image/png" if img_p.suffix.lower() == ".png" else "image/jpeg"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.end_headers()
                with open(img_p, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, "Image not found.")
            return

        self.send_error(404, "Endpoint not found.")

    def do_POST(self) -> None:
        parsed_url = urllib.parse.urlparse(self.path)

        if parsed_url.path == "/api/upload_and_inspect":
            content_len = int(self.headers.get("Content-Length", 0))
            post_body = self.rfile.read(content_len).decode("utf-8")
            try:
                req_data = json.loads(post_body)
                fname = req_data.get("filename", "uploaded_specimen.jpg")
                base64_str = req_data.get("image_base64", "")
                if "," in base64_str:
                    base64_str = base64_str.split(",")[1]
                img_bytes = base64.b64decode(base64_str)
            except Exception as e:
                self.send_error(400, f"Malformed image upload payload: {e}")
                return

            # Save uploaded image to temp file
            upload_dir = PROJECT_ROOT / "outputs" / "user_uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            saved_path = upload_dir / fname
            with open(saved_path, "wb") as f:
                f.write(img_bytes)

            spec_id = saved_path.stem
            engine = self.get_engine()
            res = engine.inspect_image(
                saved_path,
                specimen_id=spec_id,
                generate_llm_summary=False,
                generate_explanations=True
            )

            # Update cache
            res_summary_dict = res.to_specimen_summary_dict()
            self.specimen_cache[spec_id] = res_summary_dict

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(res.to_dict()).encode("utf-8"))
            return

        elif parsed_url.path == "/api/generate_summary":
            content_len = int(self.headers.get("Content-Length", 0))
            post_body = self.rfile.read(content_len).decode("utf-8")
            try:
                req_data = json.loads(post_body)
            except Exception:
                self.send_error(400, "Invalid JSON payload.")
                return

            spec_id = req_data.get("specimen_id")
            defect_index = int(req_data.get("defect_index", 1))
            provider = str(req_data.get("provider", "deepseek")).lower()

            if spec_id not in self.specimen_cache:
                self.send_error(404, f"Specimen '{spec_id}' not found.")
                return

            specimen_data = self.specimen_cache[spec_id]
            llm_client = create_llm_client(provider=provider, fallback_to_rule_based=True)
            interpreter = DefectReportInterpreter(llm_client=llm_client)

            response_obj = interpreter.generate_structured_inspection(
                report_input=specimen_data,
                defect_index=defect_index
            )

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response_obj.to_dict()).encode("utf-8"))
            return

        self.send_error(404, "Endpoint not found.")

    @classmethod
    def _specimen_dict_to_result(cls, spec_data: Dict[str, Any]) -> IntegratedInspectionResult:
        """Converts cached specimen_summary dict to IntegratedInspectionResult."""
        spec_id = spec_data.get("specimen_id", "specimen")
        raw_defects = spec_data.get("defects", [])
        defect_records = []

        for idx, d in enumerate(raw_defects, start=1):
            rec = DefectInspectionRecord(
                defect_id=f"{spec_id}_defect_{idx:03d}",
                defect_index=idx,
                predicted_class=d.get("predicted_class", "unknown"),
                detector_confidence=float(d.get("detector_confidence", 1.0)),
                bounding_box=[float(x) for x in d.get("bounding_box", [0, 0, 0, 0])],
                defect_area_px=float(d.get("defect_area_px", 0.0)),
                defect_area_percentage=float(d.get("defect_area_percentage", 0.0)),
                aspect_ratio=float(d.get("aspect_ratio", 1.0)),
                circularity=float(d.get("circularity", 0.0)),
                local_contrast=float(d.get("local_contrast", 0.0)),
                glcm_contrast=float(d.get("glcm_contrast", 0.0)),
                geometric_severity=float(d.get("geometric_severity", 0.0)),
                geometric_severity_grade=str(d.get("geometric_severity_grade", "NOMINAL")),
                severity_score=float(d.get("neural_severity_mean", 0.0)),
                severity_grade=str(d.get("geometric_severity_grade", "NOMINAL")),
                mc_dropout_std=float(d.get("neural_severity_std", 0.0)),
                conformal_interval=[float(d.get("conformal_interval_lower", 0.0)), float(d.get("conformal_interval_upper", 0.0))],
                conformal_interval_width=float(d.get("conformal_interval_width", 0.0)),
                qc_status=str(d.get("qc_status", "HIGH_CONFIDENCE")),
                requires_human_triage=bool(d.get("human_triage_required", False)),
                diagnostic_report_path=d.get("diagnostic_report_path")
            )
            defect_records.append(rec)

        return IntegratedInspectionResult(
            specimen_id=spec_id,
            source_image_path=spec_data.get("source_image"),
            image_shape=None,
            processing_status=spec_data.get("processing_status", "SUCCESS"),
            processing_timestamp=spec_data.get("processing_timestamp", datetime.now(timezone.utc).isoformat()),
            total_defects_detected=len(defect_records),
            requires_human_inspection=bool(spec_data.get("requires_human_inspection", False)),
            overall_qc_status="REQUIRES_HUMAN_TRIAGE" if spec_data.get("requires_human_inspection") else "HIGH_CONFIDENCE",
            defects=defect_records
        )

    @classmethod
    def _discover_specimens(cls) -> List[Dict[str, Any]]:
        """Scans the repository for specimen_summary.json files."""
        cls.specimen_cache.clear()
        results = []
        search_dirs = [
            PROJECT_ROOT / "outputs",
            PROJECT_ROOT / "reports"
        ]

        for sdir in search_dirs:
            if not sdir.exists():
                continue
            for summary_file in sdir.glob("**/specimen_summary.json"):
                try:
                    with open(summary_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    spec_id = str(data.get("specimen_id", summary_file.parent.name))
                    defects = data.get("defects", [])
                    qc_stat = "HIGH_CONFIDENCE"
                    if defects:
                        qc_stat = defects[0].get("qc_status", "HIGH_CONFIDENCE")
                    if data.get("requires_human_inspection"):
                        qc_stat = "REQUIRES_HUMAN_TRIAGE"

                    cls.specimen_cache[spec_id] = data
                    results.append({
                        "id": spec_id,
                        "defects_count": len(defects),
                        "qc_status": qc_stat,
                        "path": str(summary_file)
                    })
                except Exception as e:
                    logger.warning(f"Failed to read specimen file {summary_file}: {e}")

        # Also supply sample scratch specimen if none found
        if not results:
            sample_spec = {
                "specimen_id": "single_defect_scratches",
                "original_filename": "single_defect_scratches.jpg",
                "source_image": str(PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg"),
                "processing_timestamp": datetime.now(timezone.utc).isoformat(),
                "processing_status": "SUCCESS",
                "total_defects_detected": 1,
                "requires_human_inspection": False,
                "defects": [
                    {
                        "defect_id": 1,
                        "predicted_class": "scratches",
                        "detector_confidence": 0.88,
                        "bounding_box": [14.6, 1.0, 51.7, 195.8],
                        "defect_area_px": 2400.0,
                        "defect_area_percentage": 6.0,
                        "aspect_ratio": 5.31,
                        "circularity": 0.22,
                        "local_contrast": 0.26,
                        "glcm_contrast": 0.67,
                        "geometric_severity": 61.0,
                        "geometric_severity_grade": "High",
                        "neural_severity_mean": 57.9,
                        "neural_severity_std": 1.21,
                        "conformal_interval_lower": 52.7,
                        "conformal_interval_upper": 63.1,
                        "conformal_interval_width": 10.4,
                        "qc_status": "HIGH_CONFIDENCE",
                        "human_triage_required": False
                    }
                ]
            }
            cls.specimen_cache[sample_spec["specimen_id"]] = sample_spec
            results.append({
                "id": sample_spec["specimen_id"],
                "defects_count": 1,
                "qc_status": "HIGH_CONFIDENCE",
                "path": "in-memory"
            })

        return results


def run_dashboard_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    """Launches the HTTP Inspection Dashboard server."""
    InspectionDashboardHandler._discover_specimens()
    server_address = (host, port)
    
    try:
        httpd = HTTPServer(server_address, InspectionDashboardHandler)
    except OSError as e:
        if port < 8090:
            logger.warning(f"Port {port} in use, trying {port+1}...")
            return run_dashboard_server(host=host, port=port + 1)
        raise e

    print("\n" + "="*70)
    print("STEEL SURFACE DEFECT INSPECTION ASSISTANT - DASHBOARD")
    print("="*70)
    print(f"Server URL            : http://{host}:{port}/")
    print(f"Authoritative Engine  : IntegratedSteelInspectionEngine (src/pipeline/)")
    print(f"Export Formats        : Multi-page PDF + Validated JSON")
    print(f"Assistant LLM Provider: DeepSeek-V3 (deepseek-chat) with Local Rule Fallback")
    print(f"Specimens Discovered  : {len(InspectionDashboardHandler.specimen_cache)}")
    print("="*70)
    print("Press Ctrl+C to terminate dashboard server.\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
        httpd.server_close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Launch Web Inspection Assistant Dashboard.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on")
    args = parser.parse_args()

    run_dashboard_server(host=args.host, port=args.port)
