#!/usr/bin/env python3
"""
FinFindr – Marine species identification
"""

import base64
import contextvars
import fcntl
import hashlib
import hmac
import json
import logging
import math
import os
import random
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import requests
from flask import Flask, Response, copy_current_request_context, g, jsonify, render_template_string, request
from requests.adapters import HTTPAdapter
from PIL import Image, ImageOps
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

import soc_bioclip

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
# Phone photos are often 8–15MB; reject anything larger before it ties up the worker.
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
# Cap decoded pixels so a huge upload cannot exhaust a small instance.
Image.MAX_IMAGE_PIXELS = 50_000_000

MIN_DIMENSION = 32
DEFAULT_MAX_IMAGE_PX = 1024
JPEG_QUALITY = 85
# grok-4.7 is the current flagship and accepts image input (text + image → text).
# https://docs.x.ai/docs/models
DEFAULT_XAI_MODEL = "grok-4.7"

# One connection pool for xAI and iNaturalist so repeat calls reuse TLS.
http = requests.Session()
_http_adapter = HTTPAdapter(pool_connections=8, pool_maxsize=16)
http.mount("https://", _http_adapter)
http.mount("http://", _http_adapter)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FinFindr</title>
<link rel="icon" href="/favicon.ico">
<style>
  :root { --deep: #0a2540; --teal: #0d9488; --aqua: #22d3ee; --white: #f8fafc; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, -apple-system, sans-serif; background: linear-gradient(160deg, var(--deep) 0%, #134e4a 100%); color: var(--white); min-height: 100vh; padding: 1.5rem; overflow-x: hidden; }
  header { text-align: center; margin-bottom: 1.5rem; }
  header h1 { font-size: 2.6rem; background: linear-gradient(90deg, var(--aqua), #67e8f9); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  header p { opacity: 0.8; margin-top: 0.3rem; }
  .upload-zone { width: 100%; max-width: 560px; margin: 0 auto 1.5rem; border: 2px dashed rgba(255,255,255,0.3); border-radius: 20px; padding: 2rem; text-align: center; background: rgba(255,255,255,0.05); transition: border-color 0.15s ease, background 0.15s ease; }
  .upload-zone.dragover { border-color: var(--aqua); background: rgba(34, 211, 238, 0.16); }
  .hint { opacity: 0.8; margin-top: 0.35rem; }
  .upload-zone.dragover .hint { color: var(--aqua); font-weight: 600; }
  .region-panel { width: 100%; max-width: 560px; margin: 0 auto 1rem; text-align: left; }
  .region-panel label { display: block; font-weight: 700; margin: 0.55rem 0 0.35rem; }
  #regionSelect, #speciesListSelect, #modelInput { width: 100%; max-width: 100%; font-size: 16px; line-height: 1.3; min-height: 44px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.35); background: rgba(0,0,0,0.28); color: var(--white); padding: 0.45rem 0.7rem; color-scheme: dark; }
  .location-status { min-height: 1.25rem; margin-top: 0.45rem; font-size: 0.92rem; opacity: 0.9; overflow-wrap: anywhere; }
  .location-status:empty { display: none; }
  .test-options { margin-top: 0.75rem; font-size: 0.85rem; opacity: 0.8; }
  .test-options[hidden] { display: none; }
  .test-options summary { cursor: pointer; min-height: 44px; display: flex; align-items: center; }
  .region-line { margin: 0.15rem 0 0.45rem; color: var(--aqua); font-weight: 600; overflow-wrap: anywhere; }
  .candidates { display: flex; flex-direction: column; gap: 0.75rem; margin-top: 0.75rem; }
  .candidate { border: 1px solid rgba(255,255,255,0.16); border-radius: 12px; overflow: hidden; background: rgba(0,0,0,0.22); }
  .candidate img { width: 100%; max-height: 180px; object-fit: cover; display: block; background: rgba(0,0,0,0.25); }
  .candidate .cap { padding: 0.65rem 0.75rem 0.8rem; }
  .candidate h4 { font-size: 1.05rem; margin-bottom: 0.15rem; }
  .candidate .attr { margin-top: 0.45rem; font-size: 0.75rem; opacity: 0.8; overflow-wrap: anywhere; }
  .candidate a { color: var(--aqua); }
  .unsure-title { color: #fde68a; }
  .discovery-card { margin-top: 0.75rem; padding: 0.9rem 0.85rem; border-radius: 12px; border: 1px solid rgba(255,255,255,0.18); background: rgba(255,255,255,0.04); }
  .discovery-card h3 { font-size: 1.15rem; margin-bottom: 0.35rem; }
  .discovery-card p, .discovery-card li { line-height: 1.45; }
  .discovery-card ul { margin: 0.45rem 0 0.2rem 1.1rem; }
  .discovery-card a { color: var(--aqua); }
  .quiet-note { margin-top: 0.55rem; opacity: 0.85; }
  .not-in-region { margin-top: 0.75rem; padding: 0.7rem 0.8rem; border-radius: 12px; border: 1px solid rgba(255, 196, 80, 0.45); background: rgba(255, 196, 80, 0.08); line-height: 1.45; }
  #fileInput { display: block; width: 100%; max-width: 100%; margin: 1rem auto; font-size: 1rem; color: var(--white); }
  #results { max-width: 800px; margin: 0 auto; }
  .result-card { background: rgba(0,0,0,0.35); border-radius: 16px; margin-bottom: 1.25rem; border: 1px solid rgba(255,255,255,0.1); overflow: hidden; }
  .result-card img.preview { width: 100%; max-height: 70vh; object-fit: contain; object-position: center; display: block; background: rgba(0,0,0,0.35); }
  .result-body { padding: 1rem; }
  .result-body h3 { margin-bottom: 0.3rem; font-size: 1.35rem; overflow-wrap: anywhere; }
  .scientific { margin: 0.45rem 0 0.7rem; padding: 0.55rem 0.75rem; border-radius: 12px; background: rgba(34, 211, 238, 0.12); border: 1px solid rgba(34, 211, 238, 0.45); }
  .scientific[hidden] { display: none; }
  .sci-label { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--aqua); margin-bottom: 0.15rem; }
  .sci-label[hidden] { display: none; }
  .sci { font-style: italic; font-weight: 700; font-size: 1.2rem; line-height: 1.35; color: var(--white); opacity: 1; overflow-wrap: anywhere; }
  .confidence { display: inline-block; background: var(--teal); padding: 0.25rem 0.7rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600; margin: 0.4rem 0; }
  .confidence:empty { display: none; }
  .error { color: #fb7185; overflow-wrap: anywhere; }
  .client-error { margin-top: 0.85rem; }
  .spinner { width: 44px; height: 44px; margin: 0.15rem auto 0.85rem; border-radius: 50%; border: 4px solid rgba(255,255,255,0.22); border-top-color: var(--aqua); animation: spin 0.75s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  @media (prefers-reduced-motion: reduce) {
    .spinner { animation: none; border-color: var(--aqua); }
  }
  .is-loading h3 { color: var(--aqua); }
  .result-actions { padding: 0 1rem 1rem; }
  button { background: var(--teal); color: white; border: 2px solid transparent; padding: 0.8rem 1.25rem; border-radius: 12px; cursor: pointer; font-weight: 600; font-size: 1rem; min-height: 44px; max-width: 100%; white-space: normal; overflow-wrap: anywhere; -webkit-tap-highlight-color: transparent; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button:focus-visible, #fileInput:focus-visible { outline: 2px solid var(--aqua); outline-offset: 2px; }
  .retry-btn { width: 100%; }
  footer { text-align: center; margin-top: 2.5rem; opacity: 0.5; font-size: 0.8rem; }
  @media (max-width: 640px) {
    body { padding: 1rem 0.75rem; }
    header h1 { font-size: 2rem; }
    .upload-zone { padding: 1.25rem 0.9rem; }
    #identifyBtn, .retry-btn { width: 100%; }
    .result-card img.preview { max-height: 50vh; }
    .sci { font-size: 1.05rem; }
    .region-panel { text-align: left; }
  }
</style>
</head>
<body>
<header>
  <h1>FinFindr</h1>
  <p>Upload a photo · Get the species</p>
</header>

<div class="region-panel">
  <label for="regionSelect">Region</label>
  <select id="regionSelect">
    <option value="sea-of-cortez">Sea of Cortez / La Paz</option>
    <option value="caribbean">Caribbean</option>
    <option value="hawaii">Hawaii</option>
    <option value="red-sea">Red Sea</option>
    <option value="great-barrier-reef">Great Barrier Reef</option>
    <option value="mediterranean">Mediterranean</option>
    <option value="other">Other</option>
    <option value="my-location">Use my location</option>
  </select>
  <p id="locationStatus" class="location-status" role="status"></p>
  <details id="speciesListOptions" class="test-options" hidden>
    <summary>Testing: species list size</summary>
    <label for="speciesListSelect">List sent with the photo</label>
    <select id="speciesListSelect">
      <option value="">Server default</option>
      <option value="short">Short — top 250</option>
      <option value="full">Full — all recorded</option>
    </select>
    <label for="modelInput">Model</label>
    <input id="modelInput" type="text" placeholder="Server default" autocomplete="off" spellcheck="false">
    <label for="discoverySelect">Discovery flags</label>
    <select id="discoverySelect">
      <option value="">Server default</option>
      <option value="1">On</option>
      <option value="0">Off</option>
    </select>
    <label for="excludeObservation">Exclude iNat observation id</label>
    <input id="excludeObservation" type="text" inputmode="numeric" placeholder="Optional" autocomplete="off">
    <label for="verifySelect">Reference check</label>
    <select id="verifySelect">
      <option value="">Server default</option>
      <option value="1">On</option>
      <option value="0">Off</option>
    </select>
    <label for="nocacheSelect">Skip answer cache</label>
    <select id="nocacheSelect">
      <option value="">Use cache</option>
      <option value="1">nocache=1</option>
    </select>
  </details>
</div>

<div class="upload-zone" id="uploadZone">
  <h2>Choose a photo</h2>
  <p class="hint" id="dropHint">Drop a photo here, or select one</p>
  <input type="file" id="fileInput" accept="image/*" aria-label="Photo to identify">
  <button type="button" id="identifyBtn" disabled>Identify Photo</button>
  <p id="clientError" class="error client-error" role="alert" hidden></p>
</div>

<div id="results" aria-live="polite"></div>

<footer>FinFindr</footer>

<script>
const fileInput = document.getElementById("fileInput");
const identifyBtn = document.getElementById("identifyBtn");
const results = document.getElementById("results");
const uploadZone = document.getElementById("uploadZone");
const clientError = document.getElementById("clientError");
const dropHint = document.getElementById("dropHint");
const regionSelect = document.getElementById("regionSelect");
const speciesListSelect = document.getElementById("speciesListSelect");
const modelInput = document.getElementById("modelInput");
const verifySelect = document.getElementById("verifySelect");
const discoverySelect = document.getElementById("discoverySelect");
const excludeObservation = document.getElementById("excludeObservation");
const nocacheSelect = document.getElementById("nocacheSelect");
const locationStatus = document.getElementById("locationStatus");
const MIN_DIMENSION = 32;
const MAX_BYTES = 20 * 1024 * 1024;
const NOT_MARINE_MESSAGE = "FinFindr focuses on marine animal identification only. Please upload a photo of a marine animal.";
const REGION_KEY = "finfindr.region";
const LOCATION_KEY = "finfindr.location";
const LIST_KEY = "finfindr.speciesList";
let busy = false;
let validateToken = 0;
let dragDepth = 0;
let browserLat = null;
let browserLng = null;
let debugMode = false;

function resultLines(text) {
  const newline = String.fromCharCode(10);
  const cr = String.fromCharCode(13);
  const slashN = String.fromCharCode(92) + "n";
  let normalized = String(text || "").split(cr + newline).join(newline).split(cr).join(newline);
  if (normalized.indexOf(newline) === -1 && normalized.indexOf(slashN) !== -1) {
    normalized = normalized.split(slashN).join(newline);
  }
  return normalized.split(newline).map(function (line) { return line.trim(); }).filter(Boolean);
}

function setLocationStatus(message) {
  locationStatus.textContent = message || "";
}

function readSavedLocation() {
  try {
    const saved = JSON.parse(localStorage.getItem(LOCATION_KEY) || "null");
    if (!saved || typeof saved.lat !== "number" || typeof saved.lng !== "number") return null;
    return saved;
  } catch (err) {
    return null;
  }
}

function applySavedLocation() {
  const saved = readSavedLocation();
  if (!saved) {
    setLocationStatus("Select Use my location to share your position. Photo GPS is still used when the picture has it.");
    return;
  }
  browserLat = saved.lat;
  browserLng = saved.lng;
  setLocationStatus("Using your saved location (" + saved.lat.toFixed(2) + ", " + saved.lng.toFixed(2) + ").");
}

function requestLocation() {
  applySavedLocation();
  if (!navigator.geolocation) {
    setLocationStatus("Location is not available in this browser. Pick a region, or photos will be identified as Sea of Cortez / La Paz. Photo GPS is still used when the picture has it.");
    return;
  }
  setLocationStatus("Finding your location…");
  navigator.geolocation.getCurrentPosition(function (pos) {
    browserLat = pos.coords.latitude;
    browserLng = pos.coords.longitude;
    try {
      localStorage.setItem(LOCATION_KEY, JSON.stringify({ lat: browserLat, lng: browserLng, ts: Date.now() }));
    } catch (err) {}
    setLocationStatus("Using your location (" + browserLat.toFixed(2) + ", " + browserLng.toFixed(2) + ").");
  }, function () {
    if (browserLat == null) {
      setLocationStatus("Could not read your location. Pick a region, or photos will be identified as Sea of Cortez / La Paz.");
    }
  }, { enableHighAccuracy: false, timeout: 8000, maximumAge: 300000 });
}

function restoreRegionChoice() {
  let stored = null;
  try { stored = localStorage.getItem(REGION_KEY); } catch (err) { stored = null; }
  if (stored && Array.prototype.some.call(regionSelect.options, function (option) { return option.value === stored; })) {
    regionSelect.value = stored;
  }
  const params = new URLSearchParams(window.location.search);
  debugMode = params.get("debug") === "1";
  const speciesListOptions = document.getElementById("speciesListOptions");
  if (debugMode && speciesListOptions) speciesListOptions.hidden = false;
  let listMode = null;
  if (debugMode) {
    try { listMode = sessionStorage.getItem(LIST_KEY); } catch (err) { listMode = null; }
  }
  const fromUrl = params.get("species_list");
  if (fromUrl === "short" || fromUrl === "full") listMode = fromUrl;
  if (listMode === "short" || listMode === "full") {
    speciesListSelect.value = listMode;
    if (debugMode && speciesListOptions) speciesListOptions.open = true;
  }
  if (regionSelect.value === "my-location") applySavedLocation();
}

regionSelect.addEventListener("change", function () {
  try { localStorage.setItem(REGION_KEY, regionSelect.value); } catch (err) {}
  if (regionSelect.value === "my-location") {
    requestLocation();
  } else {
    setLocationStatus("");
  }
});

speciesListSelect.addEventListener("change", function () {
  try {
    if (speciesListSelect.value === "short" || speciesListSelect.value === "full") {
      sessionStorage.setItem(LIST_KEY, speciesListSelect.value);
    } else {
      sessionStorage.removeItem(LIST_KEY);
    }
  } catch (err) {}
});

restoreRegionChoice();

function safeHttpUrl(url) {
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== "https:") return "";
    const host = parsed.hostname;
    const allowed = host === "inaturalist.org" || host.endsWith(".inaturalist.org")
      || host === "inaturalist-open-data.s3.amazonaws.com"
      || host.endsWith(".amazonaws.com");
    return allowed ? parsed.href : "";
  } catch (err) {
    return "";
  }
}

function showCandidates(card, candidates, allowHigh) {
  const list = document.createElement("div");
  list.className = "candidates";
  candidates.slice(0, 3).forEach(function (item) {
    const block = document.createElement("article");
    block.className = "candidate";
    const photo = item.reference_photo || {};
    const imgUrl = safeHttpUrl(photo.url || "");
    if (imgUrl) {
      const img = document.createElement("img");
      img.src = imgUrl;
      img.alt = "Reference photo of " + (item.common_name || item.scientific_name || "a candidate");
      block.appendChild(img);
    }
    const cap = document.createElement("div");
    cap.className = "cap";
    const title = document.createElement("h4");
    title.textContent = item.common_name || "Common name unavailable";
    cap.appendChild(title);
    if (item.scientific_name) {
      const sci = document.createElement("div");
      sci.className = "sci";
      sci.setAttribute("translate", "no");
      sci.textContent = item.scientific_name;
      cap.appendChild(sci);
    }
    if (item.off_list) {
      const off = document.createElement("div");
      off.textContent = "Not on the regional list";
      cap.appendChild(off);
    }
    if (item.confidence && item.confidence !== "high") {
      const conf = document.createElement("div");
      conf.className = "confidence";
      conf.textContent = item.confidence + " confidence";
      cap.appendChild(conf);
    } else if (allowHigh && item.confidence === "high") {
      const conf = document.createElement("div");
      conf.className = "confidence";
      conf.textContent = "high confidence";
      cap.appendChild(conf);
    }
    if (item.trait) {
      const trait = document.createElement("div");
      trait.style.marginTop = "0.35rem";
      trait.textContent = "What to check: " + item.trait;
      cap.appendChild(trait);
    }
    if (photo.attribution || photo.license || photo.source_url) {
      const attr = document.createElement("div");
      attr.className = "attr";
      const link = safeHttpUrl(photo.source_url || "");
      if (link) {
        const a = document.createElement("a");
        a.href = link;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = photo.attribution || "iNaturalist photo";
        attr.appendChild(a);
      } else {
        attr.textContent = photo.attribution || "Reference photo";
      }
      if (photo.license) {
        attr.appendChild(document.createTextNode(" · " + photo.license));
      }
      attr.appendChild(document.createTextNode(" · iNaturalist"));
      cap.appendChild(attr);
    }
    block.appendChild(cap);
    list.appendChild(block);
  });
  card.querySelector(".result-body").appendChild(list);
}

function showNotInRegion(card, data) {
  const flag = data && data.not_in_region;
  if (!flag) return;
  const note = document.createElement("p");
  note.className = "not-in-region";
  note.textContent = flag.display || flag.text || "";
  if (!note.textContent) return;
  card.querySelector(".result-body").appendChild(note);
}

function showRegion(card, label) {
  if (!label) return;
  let line = card.querySelector(".region-line");
  if (!line) {
    line = document.createElement("div");
    line.className = "region-line";
    const title = card.querySelector("h3");
    if (title) title.insertAdjacentElement("afterend", line);
    else card.querySelector(".result-body").prepend(line);
  }
  line.textContent = "Region: " + label;
}

function showClientError(message) {
  clientError.textContent = message;
  clientError.hidden = false;
}

function clearClientError() {
  clientError.textContent = "";
  clientError.hidden = true;
}

function friendlyMessage(message) {
  const fallback = "Something went wrong identifying this photo. Please try again.";
  if (typeof message !== "string") return fallback;
  const trimmed = message.trim();
  if (!trimmed || trimmed.length > 240) return fallback;
  if (/traceback|exception|https?:|client error|<!doctype|<html|errno|stack/i.test(trimmed)) return fallback;
  return trimmed;
}

function validatePhoto(file) {
  return new Promise((resolve) => {
    if (!file) {
      resolve("Please upload a valid photo");
      return;
    }
    if (file.type && !file.type.startsWith("image/")) {
      resolve("Please upload a valid photo");
      return;
    }
    if (!file.size) {
      resolve("Please upload a valid photo");
      return;
    }
    if (file.size > MAX_BYTES) {
      resolve("That photo is too large. Please choose a smaller one.");
      return;
    }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      if (img.naturalWidth < MIN_DIMENSION || img.naturalHeight < MIN_DIMENSION) {
        resolve("Please upload a valid photo");
      } else {
        resolve("");
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      resolve("Please upload a valid photo");
    };
    img.src = url;
  });
}

function resetUI() {
  busy = false;
  dragDepth = 0;
  results.innerHTML = "";
  fileInput.value = "";
  identifyBtn.disabled = true;
  identifyBtn.textContent = "Identify Photo";
  uploadZone.style.display = "";
  uploadZone.classList.remove("dragover");
  dropHint.textContent = "Drop a photo here, or select one";
  clearClientError();
  fileInput.focus();
}

function addRetry(card) {
  if (card.querySelector(".retry-btn")) return;
  const wrap = document.createElement("div");
  wrap.className = "result-actions";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "retry-btn";
  btn.textContent = "Try another photo";
  btn.addEventListener("click", resetUI);
  wrap.appendChild(btn);
  card.appendChild(wrap);
}

function inatSubmitLink() {
  const link = document.createElement("a");
  link.className = "inat-submit";
  link.href = "https://www.inaturalist.org/observations/upload";
  link.target = "_blank";
  link.rel = "noopener";
  link.textContent = "Submit to iNaturalist for expert confirmation";
  return link;
}

function appendNearestRecord(box, discovery) {
  if (discovery.nearest_known_record_km === null || discovery.nearest_known_record_km === undefined || discovery.nearest_known_record_km === "") return;
  const line = document.createElement("p");
  line.className = "nearest-record";
  const source = discovery.nearest_known_record_source || "iNaturalist";
  line.textContent = "Nearest known record: " + discovery.nearest_known_record_km + " km (" + source + ")";
  box.appendChild(line);
}

function appendExternalRange(card, discovery) {
  if (!discovery || !discovery.external_range) return;
  const ext = document.createElement("p");
  ext.className = "external-range";
  const source = discovery.external_range_source || "not checked";
  ext.textContent = "Outside iNaturalist: " + discovery.external_range + " (" + source + ")";
  card.querySelector(".result-body").appendChild(ext);
}

function showNotMarine(card) {
  card.querySelector("h3").textContent = "Marine animals only";
  const sciWrap = card.querySelector(".scientific");
  if (sciWrap) sciWrap.hidden = true;
  const conf = card.querySelector(".confidence");
  if (conf) conf.textContent = "";
  const note = document.createElement("p");
  note.className = "not-marine";
  note.textContent = NOT_MARINE_MESSAGE;
  card.querySelector(".result-body").appendChild(note);
}

function showPhotoRejection(card, data) {
  card.querySelector("h3").textContent = "Can't identify from this photo";
  const sciWrap = card.querySelector(".scientific");
  if (sciWrap) sciWrap.hidden = true;
  const conf = card.querySelector(".confidence");
  if (conf) conf.textContent = "";
  const note = document.createElement("p");
  note.textContent = data.photo_issue || "The animal is not clear enough to identify.";
  card.querySelector(".result-body").appendChild(note);
}

function showUnsure(card, data) {
  card.querySelector("h3").textContent = "Not sure yet";
  card.querySelector("h3").classList.add("unsure-title");
  const sciWrap = card.querySelector(".scientific");
  if (sciWrap) sciWrap.hidden = true;
  const conf = card.querySelector(".confidence");
  if (conf) conf.textContent = "";
  const note = document.createElement("p");
  note.className = "quiet-note";
  note.textContent = data.message || "Not sure from this photo. Please try again.";
  card.querySelector(".result-body").appendChild(note);
}

function showDiscovery(card, data) {
  const discovery = data.discovery;
  const body = card.querySelector(".result-body");
  const sciWrap = card.querySelector(".scientific");
  if (sciWrap) sciWrap.hidden = true;
  const conf = card.querySelector(".confidence");
  if (conf) conf.textContent = "";
  const box = document.createElement("div");
  box.className = "discovery-card";
  const heading = document.createElement("h3");
  const lead = document.createElement("p");
  const why = document.createElement("p");
  why.textContent = "Why we think so";
  const list = document.createElement("ul");
  if (discovery.type === "possible_range_extension") {
    card.querySelector("h3").textContent = discovery.common_name || discovery.scientific_name || "Result";
    heading.textContent = "Possible range extension";
    const area = discovery.radius_km ? "within " + discovery.radius_km + " km" : "in the selected region";
    lead.textContent = (discovery.scientific_name || "This species") + " has " + discovery.records_in_region + " research-grade iNaturalist records " + area + ". The identification matches reference photos, so this may be outside the recorded range.";
    if (discovery.external_range) {
      const ext = document.createElement("p");
      ext.className = "external-range";
      const source = discovery.external_range_source || "not checked";
      ext.textContent = "Outside iNaturalist: " + discovery.external_range + " (" + source + ")";
      box.appendChild(ext);
    }
    (discovery.traits || []).forEach(function (trait) {
      const item = document.createElement("li");
      item.textContent = trait;
      list.appendChild(item);
    });
    if (discovery.nearest_records && discovery.nearest_records.length) {
      const near = document.createElement("p");
      near.textContent = "Nearest known records";
      box.appendChild(heading);
      box.appendChild(lead);
      appendNearestRecord(box, discovery);
      if (list.childNodes.length) {
        box.appendChild(why);
        box.appendChild(list);
      }
      box.appendChild(near);
      const records = document.createElement("ul");
      discovery.nearest_records.forEach(function (record) {
        const item = document.createElement("li");
        const link = document.createElement("a");
        link.href = record.url;
        link.target = "_blank";
        link.rel = "noopener";
        const place = record.place || "location not listed";
        link.textContent = record.distance_km + " km — " + place + (record.date ? " (" + record.date + ")" : "");
        item.appendChild(link);
        records.appendChild(item);
      });
      box.appendChild(records);
    } else {
      box.appendChild(heading);
      box.appendChild(lead);
      appendNearestRecord(box, discovery);
      if (list.childNodes.length) {
        box.appendChild(why);
        box.appendChild(list);
      }
    }
  } else {
    card.querySelector("h3").textContent = discovery.genus ? "Closest group: " + discovery.genus : "No matching species";
    heading.textContent = "No matching species";
    lead.textContent = discovery.note || "The photo does not match the reference photos of the closest named species.";
    (discovery.closest_relatives || []).forEach(function (item) {
      const row = document.createElement("li");
      const name = item.common_name ? item.common_name + " (" + item.scientific_name + ")" : item.scientific_name;
      row.textContent = name + (item.trait ? " — " + item.trait : "");
      list.appendChild(row);
    });
    box.appendChild(heading);
    box.appendChild(lead);
    if (list.childNodes.length) {
      box.appendChild(why);
      box.appendChild(list);
    }
  }
  if (discovery.type === "possible_range_extension" && discovery.rule && discovery.rule.text) {
    const rule = document.createElement("p");
    rule.className = "quiet-note";
    rule.textContent = "Range rule: " + discovery.rule.text + ".";
    box.appendChild(rule);
  }
  box.appendChild(inatSubmitLink());
  body.appendChild(box);
}

function showError(card, message) {
  card.classList.remove("is-loading");
  card.classList.add("is-error");
  card.removeAttribute("aria-busy");
  const preview = card.querySelector(".preview");
  if (preview) preview.remove();
  const confidence = card.querySelector(".confidence");
  if (confidence) confidence.remove();
  const spinner = card.querySelector(".spinner");
  if (spinner) spinner.remove();
  const sci = card.querySelector(".sci");
  if (sci) sci.textContent = "";
  const sciWrap = card.querySelector(".scientific");
  if (sciWrap) sciWrap.hidden = true;
  const sciLabel = card.querySelector(".sci-label");
  if (sciLabel) sciLabel.hidden = true;
  card.querySelector("h3").textContent = "Couldn't identify";
  card.querySelector(".error").textContent = message;
  addRetry(card);
}

async function readJsonResponse(resp) {
  const fallback = "Something went wrong identifying this photo. Please try again.";
  let data = null;
  try {
    const raw = await resp.text();
    data = raw ? JSON.parse(raw) : null;
  } catch (err) {
    return { ok: false, message: fallback };
  }
  if (!resp.ok || !data || data.error) {
    return { ok: false, message: friendlyMessage(data && data.error), region_label: data && data.region_label };
  }
  return { ok: true, data: data, region_label: data.region_label };
}

fileInput.addEventListener("change", async function() {
  const token = ++validateToken;
  clearClientError();
  if (!this.files || !this.files[0]) {
    identifyBtn.disabled = true;
    identifyBtn.textContent = "Identify Photo";
    return;
  }
  const file = this.files[0];
  const problem = await validatePhoto(file);
  if (token !== validateToken) return;
  if (problem) {
    identifyBtn.disabled = true;
    identifyBtn.textContent = "Identify Photo";
    showClientError(problem);
    return;
  }
  identifyBtn.disabled = false;
  identifyBtn.textContent = "Identify: " + file.name;
});

identifyBtn.addEventListener("click", function() {
  if (busy) return;
  if (!fileInput.files || !fileInput.files[0]) return;
  identifyBtn.disabled = true;
  handleFile(fileInput.files[0]);
});

["dragenter", "dragover"].forEach((eventName) => {
  uploadZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    if (eventName === "dragenter") dragDepth += 1;
    uploadZone.classList.add("dragover");
    if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
  });
});

uploadZone.addEventListener("dragleave", (event) => {
  event.preventDefault();
  dragDepth -= 1;
  if (dragDepth <= 0) {
    dragDepth = 0;
    uploadZone.classList.remove("dragover");
  }
});

uploadZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  uploadZone.classList.remove("dragover");
  if (busy) return;
  const files = event.dataTransfer && event.dataTransfer.files;
  if (!files || !files[0]) return;
  identifyBtn.disabled = true;
  handleFile(files[0]);
});

document.addEventListener("dragover", (event) => event.preventDefault());
document.addEventListener("drop", (event) => event.preventDefault());

async function handleFile(file) {
  if (busy) return;
  busy = true;
  identifyBtn.disabled = true;
  clearClientError();
  let progressTimer = null;
  try {
    const problem = await validatePhoto(file);
    if (problem) {
      showClientError(problem);
      identifyBtn.disabled = true;
      identifyBtn.textContent = "Identify Photo";
      return;
    }

    uploadZone.style.display = "none";
    results.innerHTML = "";

    const card = document.createElement("div");
    card.className = "result-card is-loading";
    card.setAttribute("aria-busy", "true");
    card.innerHTML = `
      <img class="preview" alt="Photo being identified" style="width:100%; max-height:70vh; object-fit:contain; object-position:center;">
      <div class="result-body">
        <div class="spinner" role="status" aria-label="Identifying photo"></div>
        <h3 class="progress-title">Identifying…</h3>
        <p class="hint progress-note">Usually 30–90 seconds.</p>
        <div class="scientific" hidden>
          <div class="sci-label" hidden>Scientific name</div>
          <div class="sci" translate="no"></div>
        </div>
        <div class="confidence"></div>
        <div class="error"></div>
      </div>
    `;
    results.appendChild(card);
    const progressStarted = Date.now();
    progressTimer = setInterval(function () {
      const title = card.querySelector(".progress-title");
      if (!title) return;
      const elapsed = Date.now() - progressStarted;
      title.textContent = elapsed < 8000 ? "Identifying…" : "Checking reference photos…";
    }, 1000);

    const reader = new FileReader();
    reader.onload = (e) => {
      const preview = card.querySelector(".preview");
      if (preview) preview.src = e.target.result;
    };
    reader.readAsDataURL(file);

    const formData = new FormData();
    formData.append("image", file);
    formData.append("region", regionSelect.value);
    if (regionSelect.value === "my-location" && browserLat != null && browserLng != null) {
      formData.append("lat", String(browserLat));
      formData.append("lng", String(browserLng));
    }
    if (speciesListSelect.value === "short" || speciesListSelect.value === "full") {
      formData.append("species_list", speciesListSelect.value);
    }
    if (debugMode) {
      formData.append("debug", "1");
      const modelName = modelInput.value.trim();
      if (modelName) formData.append("model", modelName);
      if (verifySelect && (verifySelect.value === "0" || verifySelect.value === "1")) {
        formData.append("verify", verifySelect.value);
      }
      if (discoverySelect && (discoverySelect.value === "0" || discoverySelect.value === "1")) {
        formData.append("discovery", discoverySelect.value);
      }
      if (excludeObservation && excludeObservation.value.trim()) {
        formData.append("exclude_observation_id", excludeObservation.value.trim());
      }
    }
    if (nocacheSelect && nocacheSelect.value === "1") {
      formData.append("nocache", "1");
    }

    const resp = await fetch("/identify", { method: "POST", body: formData });
    let parsed = await readJsonResponse(resp);
    if (parsed.ok && parsed.data && parsed.data.job_id) {
      const statusUrl = parsed.data.status_url || ("/identify/status/" + parsed.data.job_id);
      const waitStarted = Date.now();
      while (Date.now() - waitStarted < 260000) {
        await new Promise(function (resolve) { setTimeout(resolve, 2000); });
        const poll = await fetch(statusUrl);
        const update = await readJsonResponse(poll);
        if (!update.ok) { parsed = update; break; }
        const job = update.data || {};
        const title = card.querySelector(".progress-title");
        if (title && job.progress) title.textContent = job.progress;
        if (job.status === "done" || job.status === "timeout") {
          parsed = { ok: true, data: job.result || {}, region_label: (job.result || {}).region_label };
          break;
        }
      }
    }
    clearInterval(progressTimer);
    const progressNote = card.querySelector(".progress-note");
    if (progressNote) progressNote.remove();
    if (parsed.region_label) showRegion(card, parsed.region_label);
    if (!parsed.ok) {
      showError(card, parsed.message);
      return;
    }
    const data = parsed.data;
    card.classList.remove("is-loading");
    card.removeAttribute("aria-busy");
    const spinner = card.querySelector(".spinner");
    if (spinner) spinner.remove();

    if (data.reason === "not_marine") {
      showNotMarine(card);
      addRetry(card);
      return;
    }
    if ((!data.candidates || !data.candidates.length) && (data.photo_quality === "poor" || data.photo_quality === "invalid" || data.message === "Can't identify from this photo.")) {
      showPhotoRejection(card, data);
      addRetry(card);
      return;
    }
    if (data.discovery && (data.discovery.type === "possible_range_extension" || data.discovery.type === "no_match")) {
      showDiscovery(card, data);
      addRetry(card);
      return;
    }
    if (data.certainty !== "confident") {
      if (data.candidates && data.candidates.length) {
        card.querySelector("h3").textContent = data.certainty === "unsure" ? "Not sure yet" : "Likely — check these";
        card.querySelector("h3").classList.add("unsure-title");
        const sciWrapEarly = card.querySelector(".scientific");
        if (sciWrapEarly) sciWrapEarly.hidden = true;
        const confEarly = card.querySelector(".confidence");
        if (confEarly) confEarly.textContent = "";
        showCandidates(card, data.candidates, false);
        if (data.notable_note) {
          const note = document.createElement("p");
          note.className = "quiet-note";
          note.textContent = data.notable_note;
          card.querySelector(".result-body").appendChild(note);
        }
        if (data.discovery && data.discovery.type === "off_list") appendExternalRange(card, data.discovery);
        showNotInRegion(card, data);
      } else if (data.meta && data.meta.timeout_unsure) {
        showUnsure(card, data);
      } else {
        showPhotoRejection(card, data);
      }
      addRetry(card);
      return;
    }
    const text = data.result_text || "No response";
    const lines = resultLines(text);
    let common = "", scientific = "", group = "", altGroup = "", confidence = "", notes = "";
    lines.forEach(line => {
      const lower = line.toLowerCase();
      if (lower.startsWith("common name:")) common = line.split(":").slice(1).join(":").trim();
      else if (lower.startsWith("scientific name:")) scientific = line.split(":").slice(1).join(":").trim();
      else if (lower.startsWith("group:")) group = line.split(":").slice(1).join(":").trim();
      else if (lower.startsWith("alternative group considered:")) altGroup = line.split(":").slice(1).join(":").trim();
      else if (lower.startsWith("confidence:")) confidence = line.split(":").slice(1).join(":").trim();
      else if (lower.startsWith("notes:")) notes = line.split(":").slice(1).join(":").trim();
    });

    card.querySelector("h3").textContent = common || "Result";
    card.querySelector(".sci").textContent = scientific;
    if (group) {
      const g = document.createElement("div");
      g.style.margin = "0.3rem 0";
      g.textContent = "Group: " + group;
      card.querySelector(".result-body").appendChild(g);
    }
    if (altGroup && altGroup.toLowerCase() !== "none") {
      const a = document.createElement("div");
      a.style.margin = "0.2rem 0";
      a.style.opacity = "0.75";
      a.style.fontSize = "0.9rem";
      a.textContent = "Also considered: " + altGroup;
      card.querySelector(".result-body").appendChild(a);
    }
    if (confidence && confidence.toLowerCase() === "high") {
      card.querySelector(".confidence").textContent = "high confidence";
    }
    if (notes) {
      const n = document.createElement("div");
      n.style.marginTop = "0.5rem";
      n.textContent = notes;
      card.querySelector(".result-body").appendChild(n);
    }
    if (data.discovery && data.discovery.type === "off_list") appendExternalRange(card, data.discovery);
    showNotInRegion(card, data);
    if (!common && !scientific) card.querySelector(".sci").textContent = text;

    const sciWrap = card.querySelector(".scientific");
    const sciLabel = card.querySelector(".sci-label");
    const sciEl = card.querySelector(".sci");
    if (sciLabel) sciLabel.hidden = !scientific;
    if (sciWrap) sciWrap.hidden = !(sciEl && sciEl.textContent.trim());

    const preview = card.querySelector(".preview");
    if (preview && common) preview.alt = common;
    addRetry(card);
  } catch (err) {
    const card = results.querySelector(".result-card");
    if (card) {
      showError(card, "Something went wrong identifying this photo. Please try again.");
    } else {
      uploadZone.style.display = "";
      showClientError("Something went wrong identifying this photo. Please try again.");
    }
  } finally {
    if (progressTimer) clearInterval(progressTimer);
    busy = false;
  }
}
</script>
</body>
</html>
"""


def _to_rgb(img):
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return img.convert("RGB")


def max_image_px():
    """Longest edge sent to the model. MAX_IMAGE_PX overrides the 1536 default."""
    raw = (os.environ.get("MAX_IMAGE_PX") or "").strip()
    if not raw:
        return DEFAULT_MAX_IMAGE_PX
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_IMAGE_PX
    if value < 64 or value > 4096:
        return DEFAULT_MAX_IMAGE_PX
    return value


def prepare_image(image_bytes):
    """Return (JPEG bytes, width, height), or None when the upload is not a photo."""
    if not image_bytes:
        app.logger.warning("Rejected empty upload")
        return None

    img = None
    try:
        img = Image.open(BytesIO(image_bytes))
        transposed = ImageOps.exif_transpose(img)
        if transposed is not None and transposed is not img:
            img.close()
            img = transposed
        img.load()

        width, height = img.size
        if width < MIN_DIMENSION or height < MIN_DIMENSION:
            app.logger.warning("Rejected tiny image %sx%s", width, height)
            return None

        rgb = _to_rgb(img)
        if rgb is not img:
            img.close()
            img = rgb

        limit = max_image_px()
        longest = max(img.size)
        if longest > limit:
            scale = limit / float(longest)
            new_size = (
                max(1, min(limit, int(round(img.size[0] * scale)))),
                max(1, min(limit, int(round(img.size[1] * scale)))),
            )
            resized = img.resize(new_size, Image.Resampling.LANCZOS)
            img.close()
            img = resized

        out = BytesIO()
        img.save(out, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        width, height = img.size
        return out.getvalue(), width, height
    except Exception as exc:
        app.logger.warning("Rejected unreadable image: %s", exc)
        return None
    finally:
        if img is not None:
            try:
                img.close()
            except Exception:
                pass



# Connect + read caps. A 1s read timeout was aborting healthy iNaturalist replies.
INAT_TIMEOUT = (3.0, 8.0)
INAT_CACHE_TTL = 24 * 60 * 60
INAT_ERROR_TTL = 60
_INAT_MIN_INTERVAL_DEFAULT = 1.0
_INAT_URL = "https://api.inaturalist.org/v1/taxa"
_SPECIES_RANKS = {"species", "subspecies", "variety", "form"}
_cache_lock = threading.Lock()
_inat_cache = {}
_INAT_JSON_CACHE = {}
_INAT_JSON_LOCK = threading.Lock()
_INAT_PACE_LOCK = threading.Lock()
_INAT_NEXT_AT = 0.0

# Sea of Cortez names keyed by exact scientific name. Values match iNaturalist's
# preferred English name, except Gymnothorax castaneus: that is the Panamic green
# moray, not the green moray (G. funebris). Phataria unifascialis is the Blue Sea
# Star (iNaturalist and Reef Life Survey); Tan sea star is the other regional name.
CURATED_COMMON_NAMES = {
    'phataria unifascialis': 'Blue Sea Star',
    'pharia pyramidata': 'Pyramid Sea Star',
    'heliaster kubiniji': 'Gulf Sun Star',
    'nidorellia armata': 'Chocolate Chip Sea Star',
    'pentaceraster cumingi': 'Panamic Cushion Star',
    'oreaster occidentalis': 'Panamic Cushion Star',
    'linckia columbiae': 'Tamarisk Sea Star',
    'mithrodia bradleyi': "Bradley's Sea Star",
    'diadema mexicanum': 'Needle Sea Urchin',
    'eucidaris thouarsii': 'slate pencil urchin',
    'toxopneustes roseus': 'Rose Flower Urchin',
    'tripneustes depressus': 'Sea Egg',
    'centrostephanus coronatus': 'Crowned sea urchin',
    'echinometra vanbrunti': 'Central American Rock-boring Urchin',
    'astropyga pulvinata': 'Pin Cushion Sea Urchin',
    'isostichopus fuscus': 'Brown Sea Cucumber',
    'euapta godeffroyi': "Lion's Paw Sea Cucumber",
    'holothuria inornata': 'Sandy Sea Cucumber',
    'rhincodon typus': 'Whale Shark',
    'mobula munkiana': "Munk's Pygmy Devil Ray",
    'mobula birostris': 'Oceanic Manta Ray',
    'mobula thurstoni': 'Bentfin Devil Ray',
    'mobula tarapacana': 'Sicklefin Devil Ray',
    'sphyrna lewini': 'Scalloped Hammerhead',
    'sphyrna corona': 'Scalloped Bonnethead',
    'triaenodon obesus': 'Whitetip Reef Shark',
    'carcharhinus limbatus': 'Common Blacktip Shark',
    'carcharhinus falciformis': 'Silky Shark',
    'galeocerdo cuvier': 'Tiger Shark',
    'ginglymostoma unami': 'Pacific Nurse Shark',
    'heterodontus francisci': 'Horn Shark',
    'mustelus lunulatus': 'Sicklefin Smooth-hound',
    'diodon holocanthus': 'Longspined Porcupinefish',
    'diodon hystrix': 'Spotted Porcupinefish',
    'arothron meleagris': 'Guineafowl Puffer',
    'arothron hispidus': 'White-spotted Puffer',
    'canthigaster punctatissima': 'Spotted Sharpnose Puffer',
    'sufflamen verres': 'Orangeside Triggerfish',
    'balistes polylepis': 'Finescale Triggerfish',
    'pseudobalistes naufragium': 'Stone Triggerfish',
    'cantherhines dumerilii': 'Barred Filefish',
    'aluterus scriptus': 'Scrawled Filefish',
    'melichthys niger': 'Black Triggerfish',
    'holacanthus passer': 'King Angelfish',
    'holacanthus clarionensis': 'Clarión Angelfish',
    'pomacanthus zonipectus': 'Cortez Angelfish',
    'abudefduf troschelii': 'Panamic Sergeant Major',
    'thalassoma lucasanum': 'Cortez Rainbow Wrasse',
    'bodianus diplotaenia': 'Mexican Hogfish',
    'scarus ghobban': 'Blue-barred Parrotfish',
    'scarus perrico': 'Bumphead Parrotfish',
    'scarus rubroviolaceus': 'Redlip Parrotfish',
    'nicholsina denticulata': 'Loosetooth Parrotfish',
    'johnrandallia nigrirostris': 'Black-nosed Butterflyfish',
    'chaetodon humeralis': 'Three-banded Butterflyfish',
    'prionurus punctatus': 'Razor Surgeonfish',
    'prionurus laticlavius': 'Razor Surgeonfish',
    'acanthurus xanthopterus': 'Yellowfin Surgeonfish',
    'microspathodon dorsalis': 'Giant Damselfish',
    'microspathodon bairdii': 'Bumphead Damselfish',
    'chromis atrilobata': 'Scissortail Chromis',
    'azurina atrilobata': 'Scissortail Chromis',
    'stegastes rectifraenum': 'Cortez Damselfish',
    'stegastes flavilatus': 'Beaubrummel',
    'fistularia commersonii': 'Blue-spotted Cornetfish',
    'aulostomus chinensis': 'Pacific Trumpetfish',
    'zanclus cornutus': 'Moorish Idol',
    'hippocampus ingens': 'Giant Seahorse',
    'gymnothorax castaneus': 'Panamic green moray',
    'gymnothorax dovii': 'Fine-spotted Moray',
    'gymnothorax funebris': 'Green Moray',
    'muraena lentiginosa': 'Jewel Moray',
    'gymnomuraena zebra': 'Zebra Moray',
    'echidna nocturna': 'Palenose Moray',
    'ostracion meleagris': 'Spotted Boxfish',
    'lutjanus argentiventris': 'Yellow Snapper',
    'lutjanus novemfasciatus': 'Pacific Cubera Snapper',
    'lutjanus viridis': 'Blue-and-gold Snapper',
    'lutjanus peru': 'South Pacific Red Snapper',
    'mycteroperca rosacea': 'Leopard Grouper',
    'mycteroperca jordani': 'Gulf Grouper',
    'epinephelus labriformis': 'Starry Grouper',
    'epinephelus analogus': 'Spotted Grouper',
    'paranthias colonus': 'Pacific Creolefish',
    'cephalopholis colonus': 'Pacific Creolefish',
    'alphestes immaculatus': 'Pacific Mutton Hamlet',
    'dermatolepis dermatolepis': 'Leather Bass',
    'seriola lalandi': 'Yellowtail Kingfish',
    'caranx sexfasciatus': 'Bigeye Trevally',
    'caranx caballus': 'Green Jack',
    'trachinotus rhodopus': 'Gafftopsail Pompano',
    'mugil curema': 'White Mullet',
    'kyphosus elegans': 'Cortez Sea Chub',
    'kyphosus vaigiensis': 'Brassy Drummer',
    'mulloidichthys dentatus': 'Mexican Goatfish',
    'haemulon sexfasciatum': 'Graybar Grunt',
    'haemulon maculicauda': 'Spottail Grunt',
    'haemulon flaviguttatum': 'Cortez Grunt',
    'anisotremus interruptus': 'Burrito Grunt',
    'anisotremus taeniatus': 'Panamic Porkfish',
    'hoplopagrus guentherii': 'Barred Pargo',
    'sphoeroides annulatus': 'Bullseye Puffer',
    'scorpaena mystes': 'Stone Scorpionfish',
    'cirrhitichthys oxycephalus': 'Pixy Hawkfish',
    'cirrhitus rivulatus': 'Giant Hawkfish',
    'plagiotremus azaleus': 'Sabertooth Blenny',
    'ophioblennius steindachneri': 'Panamic Fanged Blenny',
    'malacoctenus hubbsi': 'Redside Blenny',
    'rypticus bicolor': 'Mottled Soapfish',
    'chelonia mydas': 'Green Sea Turtle',
    'eretmochelys imbricata': 'Hawksbill Sea Turtle',
    'lepidochelys olivacea': 'Olive Ridley Sea Turtle',
    'caretta caretta': 'Loggerhead Sea Turtle',
    'dermochelys coriacea': 'Leatherback Sea Turtle',
    'zalophus californianus': 'California Sea Lion',
    'tursiops truncatus': 'Common Bottlenose Dolphin',
    'stenella longirostris': 'Spinner Dolphin',
    'octopus hubbsorum': "Hubb's Octopus",
    'octopus bimaculatus': "Verrill's Two-spot Octopus",
    'aplysia californica': 'California Seahare',
    'grapsus grapsus': 'Sally Lightfoot Crab',
    'callinectes bellicosus': 'Warrior Swimming Crab',
    'stenorhynchus debilis': 'Panamic Arrow Crab',
    'panulirus inflatus': 'Blue spiny lobster',
    'panulirus gracilis': 'Green Spiny Lobster',
    'panulirus interruptus': 'California Spiny Lobster',
    'hydrophis platurus': 'Yellow-bellied Sea Snake',
    'pelamis platura': 'Yellow-bellied Sea Snake',
    'titanostrombus galeatus': 'Eastern Pacific Giant Conch',
    'hypanus dipterurus': 'Diamond Stingray',
    'hypanus longus': 'Longtail Stingray',
    'dasyatis longa': 'Longtail Stingray',
    'urobatis halleri': "Haller's Round Ray",
    'aetobatus laticeps': 'Pacific Eagle Ray',
    'rhinoptera steindachneri': 'Golden Cownose Ray',
    'narcine entemedor': 'Giant Electric Ray',
    'rhinobatos productus': 'Shovelnose Guitarfish',
    'pseudobatos productus': 'Shovelnose Guitarfish',
    'zapteryx exasperata': 'Banded Guitarfish',
    'acanthaster planci': 'Long-spined Crown-of-Thorns',
}

_UNCERTAIN_NAME = re.compile(r"\b(?:cf\.?|aff\.?|spp?\.?|species|indet)\b|[?]", re.IGNORECASE)


def exact_scientific_name(raw):
    """Return Genus species [subspecies] or None when the name is not exact."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip().strip(" .;*_")
    text = text.replace("*", " ")
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .;,")
    if not text or _UNCERTAIN_NAME.search(text):
        return None
    parts = text.split()
    if len(parts) < 2:
        return None
    genus, epithet = parts[0], parts[1]
    if not re.fullmatch(r"[A-Za-z][A-Za-z-]*", genus):
        return None
    if not re.fullmatch(r"[A-Za-z][A-Za-z-]*", epithet):
        return None
    canonical = [genus[:1].upper() + genus[1:].lower(), epithet.lower()]
    if len(parts) >= 3 and re.fullmatch(r"[a-z][a-z-]*", parts[2]):
        canonical.append(parts[2].lower())
    return " ".join(canonical)


def _select_inat_taxon(results, scientific):
    target = scientific.lower()
    usable = [t for t in results or [] if isinstance(t, dict) and t.get("rank") in _SPECIES_RANKS]
    exact = [t for t in usable if (t.get("name") or "").lower() == target]
    for taxon in exact:
        if (taxon.get("preferred_common_name") or "").strip():
            return taxon
    if exact:
        return None
    synonyms = [
        t for t in usable
        if (t.get("matched_term") or "").lower() == target and (t.get("name") or "").lower() != target
    ]
    if len(synonyms) == 1 and (synonyms[0].get("preferred_common_name") or "").strip():
        return synonyms[0]
    return None


def _cache_get(key):
    now = time.monotonic()
    with _cache_lock:
        hit = _inat_cache.get(key)
        if not hit or hit[0] <= now:
            _inat_cache.pop(key, None)
            return None
        return hit
    return None


def _cache_put(key, value, ttl):
    with _cache_lock:
        if len(_inat_cache) > 512:
            _inat_cache.clear()
        _inat_cache[key] = (time.monotonic() + ttl, value)


def _fetch_inat_common_name_uncached(scientific):
    """Network lookup. Caller already missed the cache. Failures are cached briefly."""
    key = scientific.lower()
    payload = _inat_get(
        _INAT_URL,
        {"q": scientific, "locale": "en", "per_page": 10},
        INAT_TIMEOUT,
        {
            "User-Agent": "FinFindr/1.0 (marine species common-name lookup)",
            "Accept": "application/json",
        },
    )
    if not payload:
        app.logger.warning("iNaturalist lookup failed for %s", scientific)
        _cache_put(key, None, INAT_ERROR_TTL)
        return None
    taxon = _select_inat_taxon(payload.get("results") if isinstance(payload, dict) else None, scientific)
    if not taxon:
        _cache_put(key, None, INAT_CACHE_TTL)
        return None
    common = (taxon.get("preferred_common_name") or "").strip()
    if not common:
        _cache_put(key, None, INAT_CACHE_TTL)
        return None
    _cache_put(key, common, INAT_CACHE_TTL)
    return common


def _listed_common_name(scientific, species):
    target = scientific.lower()
    for item in species or []:
        if not isinstance(item, dict):
            continue
        if (item.get("scientific") or "").lower() == target and (item.get("common") or "").strip():
            return item["common"].strip()
    return None


def resolve_common_names(scientific_names, species=None):
    """Curated, then the regional list, then cached iNaturalist, then parallel lookups."""
    found = {}
    pending = []
    seen_pending = set()
    for scientific in scientific_names:
        if not scientific or scientific in found:
            continue
        curated = CURATED_COMMON_NAMES.get(scientific.lower())
        if curated:
            found[scientific] = curated
            continue
        listed = _listed_common_name(scientific, species)
        if listed:
            _cache_put(scientific.lower(), listed, INAT_CACHE_TTL)
            found[scientific] = listed
            continue
        cached = _cache_get(scientific.lower())
        if cached is not None:
            found[scientific] = cached[1]
            continue
        if scientific.lower() not in seen_pending:
            seen_pending.add(scientific.lower())
            pending.append(scientific)
    if not pending or not nature_data_enabled():
        return found
    workers = min(8, len(pending))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [_submit(pool, _fetch_inat_common_name_uncached, name) for name in pending]
        for name, future in zip(pending, futures):
            try:
                found[name] = future.result()
            except Exception:
                app.logger.warning("common-name lookup failed for %s", name, exc_info=True)
                found[name] = None
    return found


def standard_common_name(scientific, species=None):
    """Authoritative common name for an exact scientific name, or None."""
    if not scientific:
        return None
    return resolve_common_names([scientific], species).get(scientific)


def _result_lines(text):
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\n" not in normalized and "\\n" in normalized:
        normalized = normalized.replace("\\n", "\n")
    return normalized


def _field_value(text, label):
    prefix = label.lower() + ":"
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.lower().startswith(prefix):
            return stripped.split(":", 1)[1].strip()
    return ""


def _set_field(text, label, value):
    prefix = label.lower() + ":"
    found = False
    out = []
    for line in text.split("\n"):
        if line.strip().lower().startswith(prefix):
            if not found:
                out.append(f"{label}: {value}")
                found = True
        else:
            out.append(line)
    if not found:
        out.insert(0, f"{label}: {value}")
    return "\n".join(out)


def apply_standard_names(result_text, species=None):
    """Replace the model's common name when the scientific name resolves."""
    if not result_text:
        return result_text
    text = _result_lines(result_text)
    scientific_raw = _field_value(text, "Scientific name")
    canonical = exact_scientific_name(scientific_raw)
    if not canonical:
        return text
    text = _set_field(text, "Scientific name", canonical)
    common = standard_common_name(canonical, species)
    if not common:
        return text
    app.logger.info("Standard common name for %s: %s", canonical, common)
    return _set_field(text, "Common name", common)

# Regions are data. Adding a coast means adding a place id or a bounding box here,
# not a new code path. place ids are iNaturalist polygons; boxes cover seas that
# do not have a reliable water-body place.
REGIONS = (
    {
        "id": "sea-of-cortez",
        "label": "Sea of Cortez / La Paz",
        "locality": "the Sea of Cortez (Gulf of California), near La Paz, Mexico",
        "place_id": 122897,
        "swlat": 22.5,
        "swlng": -115.5,
        "nelat": 32.2,
        "nelng": -105.5,
        "curated_fallback": True,
        "lookalikes": True,
    },
    {
        "id": "caribbean",
        "label": "Caribbean",
        "locality": "the Caribbean Sea",
        "swlat": 9.0,
        "swlng": -89.0,
        "nelat": 27.5,
        "nelng": -59.0,
    },
    {
        "id": "hawaii",
        "label": "Hawaii",
        "locality": "Hawaii",
        "place_id": 11,
        "swlat": 18.8,
        "swlng": -178.5,
        "nelat": 28.6,
        "nelng": -154.7,
    },
    {
        "id": "red-sea",
        "label": "Red Sea",
        "locality": "the Red Sea",
        "swlat": 12.0,
        "swlng": 32.0,
        "nelat": 30.0,
        "nelng": 44.0,
    },
    {
        "id": "great-barrier-reef",
        "label": "Great Barrier Reef",
        "locality": "the Great Barrier Reef, Australia",
        "place_id": 50423,
        "swlat": -24.5,
        "swlng": 142.5,
        "nelat": -10.0,
        "nelng": 154.5,
    },
    {
        "id": "mediterranean",
        "label": "Mediterranean",
        "locality": "the Mediterranean Sea",
        "swlat": 30.0,
        "swlng": -6.0,
        "nelat": 46.0,
        "nelng": 36.5,
    },
    {
        "id": "other",
        "label": "Other",
        "locality": "an unspecified coast or ocean",
    },
    {
        "id": "my-location",
        "label": "Use my location",
        "locality": "the photographer's location",
    },
)
_REGIONS_BY_ID = {region["id"]: region for region in REGIONS}

# Actinopterygii, Mollusca, and the catch-all Animalia iconic taxon (sharks,
# rays, corals, echinoderms, crustaceans, and other invertebrates). Birds,
# insects, reptiles, and mammals are separate iconic taxa, so terrestrial
# groups in those classes stay out. The exclusions drop land snails, land
# hermit crabs, land crabs, centipedes, and millipedes that still share an
# included iconic taxon.
MARINE_ICONIC = "Actinopterygii,Mollusca,Animalia"
EXCLUDED_TAXA = "47485,54927,51731,51074,49556,47735"
# Marine groups whose iconic taxon is Reptilia or Mammalia.
SUPPLEMENT_TAXA = (
    372234,  # sea turtles
    152871,  # whales and dolphins
    492346,  # sea snakes
    41736,   # sea lions and fur seals
    41687,   # true seals
    46306,   # manatees and dugongs
)
SPECIES_COUNTS_URL = "https://api.inaturalist.org/v1/observations/species_counts"
_SPECIES_HEADERS = {
    "User-Agent": "FinFindr/1.0 (regional marine species list)",
    "Accept": "application/json",
}
SHORT_LIMIT = 250
# Short lists are per-group quotas, not the global top 250. Observation counts
# are dominated by fishes, which previously pushed sea snakes, urchins, and
# other non-fish groups out of the hint list. Quotas sum to SHORT_LIMIT.
# Non-fish groups are listed first so a token trim keeps them.
SHORT_GROUPS = (
    {"label": "Marine reptiles", "taxon_ids": (372234, 492346), "quota": 20},
    {"label": "Echinoderms", "taxon_ids": (47549,), "quota": 30},
    {"label": "Sharks and rays", "taxon_ids": (196614,), "quota": 25},
    {"label": "Marine mammals", "taxon_ids": (152871, 41736, 41687, 46306), "quota": 20},
    {"label": "Cnidarians", "taxon_ids": (47534,), "quota": 20},
    {"label": "Crustaceans", "taxon_ids": (47186,), "quota": 20, "exclude": "51731,51074"},
    {"label": "Molluscs", "taxon_ids": (47115,), "quota": 25, "exclude": "47485,54927"},
    {"label": "Sponges", "taxon_ids": (48824,), "quota": 10},
    {"label": "Ray-finned fishes", "taxon_ids": (47178,), "quota": 80},
)
SPECIES_PAGE_SIZE = 500
LOCATION_RADIUS_KM = 100
# Leave room for the image and a 256k context window, and stay under the
# higher-priced band that starts at 128k tokens.
MAX_PROMPT_TEXT_TOKENS = 100000
XAI_TEMPERATURE = 0
XAI_SEED = 0
NOT_MARINE_MESSAGE = (
    "FinFindr focuses on marine animal identification only. "
    "Please upload a photo of a marine animal."
)
# FINFINDR_SCOPE=marine is the default. The names below are the one list a
# marine identification may name. FINFINDR_SCOPE=all turns the gate off.
# Any other value is a comma-separated ancestry list that replaces this one,
# so the scope can widen later without touching the identification pipeline.
MARINE_SCOPE_ANCESTORS = frozenset({
    "actinopterygii",
    "chondrichthyes",
    "elasmobranchii",
    "holocephali",
    "myxini",
    "petromyzontida",
    "mollusca",
    "echinodermata",
    "cnidaria",
    "porifera",
    "ctenophora",
    "crustacea",
    "cetacea",
    "odontoceti",
    "mysticeti",
    "sirenia",
    "pinnipedia",
    "otariidae",
    "phocidae",
    "odobenidae",
    "enhydra",
    "cheloniidae",
    "dermochelyidae",
    "hydrophiinae",
    "laticaudinae",
    "hydrophiidae",
    "hydrophis",
    "laticauda",
    "aipysurus",
    "emydocephalus",
    "pelamis",
    "spheniscidae",
    "diomedeidae",
    "procellariidae",
    "hydrobatidae",
    "pelecanidae",
    "sulidae",
    "fregatidae",
    "phaethontidae",
    "alcidae",
    "laridae",
    "stercorariidae",
    "phalacrocoracidae",
    # Shorebirds. A gull, pelican, or oystercatcher is in scope even on the beach.
    "haematopodidae",
    "scolopacidae",
    "charadriidae",
    "recurvirostridae",
    "ardeidae",
    "threskiornithidae",
    "burhinidae",
    # Marine iguana, polar bear, and sea otter are marine even though their
    # class is otherwise terrestrial.
    "amblyrhynchus",
    "ursus maritimus",
    "enhydra lutris",
    # Marine algae.
    "chlorophyta",
    "rhodophyta",
    "phaeophyceae",
    "ochrophyta",
    "ulvophyceae",
})
# Groups that sit inside an otherwise marine phylum but are not marine.
TERRESTRIAL_SCOPE_EXCEPTIONS = frozenset({
    "stylommatophora",
    "helicidae",
    "coenobitidae",
    "gecarcinidae",
})
LAND_ICONIC_TAXA = frozenset({
    "mammalia",
    "aves",
    "insecta",
    "arachnida",
    "amphibia",
    "reptilia",
    "plantae",
    "fungi",
})
# Traits the photo description is compared with. A color, shape, or pattern
# that cannot belong to the species blocks a confident identification.
SPECIES_TRAITS = {
    "mithrodia bradleyi": "tan or brown mottled cylindrical arms with a fine irregular network, not a red tile lattice",
    "phataria unifascialis": "small disc and long slender cylindrical arms colored tan, orange, or blue, not a red lattice and not a thick knobby cushion",
    "pharia pyramidata": "tan or orange star with a broad arm base, not a red tile lattice",
    "echinaster tenuispina": "slender orange arms with fine spines, not a cream lattice of raised plates",
    "fromia monilis": "red or orange arms covered by a cream lattice of raised plates",
    "pentaceraster cumingi": "thick inflated body with short broad arms and large conical knobs",
    "nidorellia armata": "pale thick body with very short arms and dark brown spines",
}
NL = chr(10)
_REQUEST_STATS = contextvars.ContextVar("finfindr_request_stats", default=None)
_SPECIES_LOCK = threading.Lock()
_SPECIES_CACHE = {}
_SPECIES_WAIT_RESULT = {}
_SPECIES_INFLIGHT = {}

# Feature pairs that were confused in Sea of Cortez tests. Each note names the
# features that select either animal, so mentioning one species does not pull
# the other identification toward it.
CORTEZ_LOOKALIKE_LINES = (
    "Regional look-alikes in the eastern Pacific, including the Sea of Cortez. Decide from the features below, not from which name is more familiar:",
    "- Giant hawkfish (Cirrhitus rivulatus) or a grouper: tufts of cirri on the dorsal-spine tips, thick unbranched lower pectoral rays, and olive bars made of maze-like golden-brown marks edged in black and a thin blue line mean the giant hawkfish. No dorsal-spine cirri, a larger mouth, three spines on the gill cover, and spots or blotches without those blue-edged maze bars mean a grouper. A stout body alone does not decide.",
    "- Blue sea star (Phataria unifascialis), Panamic cushion star (Pentaceraster cumingi), or chocolate-chip star (Nidorellia armata): a small disc with long slender cylindrical arms and no large conical spines means Phataria unifascialis, even when the color is tan, orange, or blue. A thick inflated body with short broad arms and large conical knobs means a cushion star, not Phataria. Among cushion stars, a pale body with very short, almost webbed arms and evenly sized dark-brown spines means Nidorellia armata. A larger cushion star whose knobs are red or orange and often linked in a network means Pentaceraster cumingi. Do not call a slender-armed star a cushion star, and do not call a knobby inflated star Phataria.",
    "- Cortez rainbow wrasse (Thalassoma lucasanum) or Mexican hogfish (Bodianus diplotaenia): a small cigar-shaped fish with horizontal yellow and red stripes, or a blue head with a broad yellow saddle just behind it, is the rainbow wrasse. A pointed hog-like snout with two dark side stripes on a yellow or reddish body, a yellow tail on the reddish fish, or a forehead hump and a yellow mid-body bar on a large fish, is the Mexican hogfish. Yellow with red stripes is not the hogfish. Two dark stripes and a hog snout are not the rainbow wrasse.",
    "- Bullseye puffer (Sphoeroides annulatus) or a porcupinefish (Diodon): long spines that can stand erect mean a porcupinefish, even when the body is spotted. Only short prickles, a more elongated body, and a double concentric oval on the back with narrow yellowish lines mean the bullseye puffer. Spots without long spines are not a porcupinefish. Long spines are not the bullseye puffer. A puffer that lacks the concentric oval is a different puffer, not Sphoeroides annulatus.",
    "- Bull shark (Carcharhinus leucas) or silky shark (Carcharhinus falciformis): a stocky body, broad blunt snout, small eyes, and no ridge between the dorsal fins mean the bull shark, Carcharhinus leucas. Rank Carcharhinus leucas first in that case. A slender body, longer rounded snout, and a visible low ridge between the dorsal fins mean the silky shark. Do not name falciformis, and do not rank it first, when the snout is blunt or the body is stocky. Put leucas in the candidate list whenever both are plausible.",
    "- Two-spot octopus (Octopus bimaculatus), Hubbs' octopus (Octopus hubbsorum), or red octopus (Octopus rubescens): a pair of false eye spots (ocelli) under the eyes means bimaculatus. A brown-gray octopus without those eye spots can be hubbsorum. A reddish octopus without eye spots, with a stout body and pale papillae, is Octopus rubescens even when it is not on the regional list. Do not leave rubescens off the off-list lines when the regional octopus species lack that reddish color and papillae.",
    "- California blue dorid (Felimare californiensis) or a rough nerite (Nerita scabricosta): a dark blue mantle with yellow spots or rings is Felimare californiensis. A thick dark shell with rough spiral ridges in the intertidal is Nerita scabricosta. Name the one whose spots or shell ridges you can see, and say that trait explicitly.",
)
# FF-41: optional morphology trait hints for the first Cortez identify prompt only.
# Default OFF. When the flag is off, cortez_identify_lookalike_lines() returns
# CORTEZ_LOOKALIKE_LINES unchanged, so the prompt is byte-identical to the v2 head
# (tree e4200d5a, parent of this patch).

CORTEZ_TRAIT_HINT_STAR_LINE = "- Blue sea star (Phataria unifascialis), pyramid sea star (Pharia pyramidata), keeled sea star (Asteropsis carinifera), Panamic cushion star (Pentaceraster cumingi), or chocolate-chip star (Nidorellia armata): a small disc with long slender cylindrical arms and no large conical spines means Phataria unifascialis, even when the color is tan, orange, or blue. A thick inflated body with short broad arms and large conical knobs means a cushion star, not Phataria. Among cushion stars, a pale body with very short, almost webbed arms and evenly sized dark-brown spines means Nidorellia armata. A larger cushion star whose knobs are red or orange and often linked in a network means Pentaceraster cumingi. Five flexible triangular arms, a small disc, conspicuous ossicles along the arm margins, no mid-arm spine ridge, and no large conical knobs means Pharia pyramidata, not Phataria and not a cushion star. A relatively broad disc with short tapering arms and a ridge of low conical spines along the mid-line of each arm means Asteropsis carinifera, not Phataria, not Pharia, and not a cushion star. Do not call a slender-armed star a cushion star, and do not call a knobby inflated star Phataria. Do not call a star with a mid-arm spine ridge Phataria or Pharia."

CORTEZ_TRAIT_HINT_EXTRA_LINES = (
    "- Squirrelfish (Neoniphon suborbitalis) or soldierfish (Myripristis leiognathus): a pointed snout and a long stout spine at the preopercle corner means Neoniphon suborbitalis. A blunt snout, a convex forehead, and a concave preopercle edge with no spine at the corner means Myripristis leiognathus. Do not decide this pair from body colour.",
    "- Mexican night sergeant (Abudefduf declivifrons) or Panamic sergeant major (Abudefduf troschelii): a convex, very steep forehead, steepest from the front of the eye to the upper jaw, means Abudefduf declivifrons. A forehead that is not convex and very steep in that way means Abudefduf troschelii. Do not decide this pair from bar count or body colour.",
    "- Exquisite spiny chiton (Acanthochitona exquisita) or virgulate chiton (Chiton virgulatus): tufts or clusters of spines on the girdle at the valve sutures means Acanthochitona exquisita. A girdle of overlapping (imbricating) scales and no sutural tufts means Chiton virgulatus.",
    "- Mexican leaflike slug (Elysia diomedea) or a chromodorid dorid such as Felimare californiensis: lateral ruffled parapodia along the sides and no circlet of branched gills on the back means Elysia diomedea. A posterior cluster or circlet of branched gills on the back, with rhinophores, means a dorid such as Felimare californiensis, not an Elysia. Do not decide this pair from body colour.",
    "- Rough nerite (Nerita scabricosta) or columbella nerite (Nerita funiculata): teeth or comb-like ridges next to the aperture (absent only in the smallest shells) means Nerita scabricosta. Rounded pimple-like protrusions next to the aperture, visible even on small individuals, means Nerita funiculata. Do not decide this pair from shell colour or pattern.",
    "- Stone triggerfish (Pseudobalistes naufragium) or finescale triggerfish (Balistes polylepis): cheeks naked at the front, with smaller scales in separate rows on the rear cheek, means Pseudobalistes naufragium. A snout completely covered in scales, with no naked front-cheek patch, means Balistes polylepis.",
    "- Slate-pencil urchin (Eucidaris thouarsii) or Gulf sun star (Heliaster kubiniji): a rounded test with thick blunt pencil-like primary spines and no arms means Eucidaris thouarsii. Many stout tapering arms around a central disc (adults often 20 to 25) means Heliaster kubiniji, not an urchin.",
)


# FF-41 widened (attempted change, default OFF): seven more look-alike groups that come from
# public confusion pairs, not from any test or holdout truth. Same wording rules as above:
# morphology only, each claim from a named public source (see ff41-widened-hints-wording-20261203.md).
CORTEZ_TRAIT_HINT_WIDE_LINES = (
    "- Scalloped hammerhead (Sphyrna lewini), smooth hammerhead (Sphyrna zygaena), or great hammerhead (Sphyrna mokarran): a broadly convex front margin of the head with a prominent central indentation and a notch near each end of the hammer means Sphyrna lewini. A broadly convex front margin with side indentations but no central indentation means Sphyrna zygaena. A nearly straight front margin in adults and a very tall, curved, pointed first dorsal fin means Sphyrna mokarran. Do not decide this group from body colour.",
    "- Green turtle (Chelonia mydas), hawksbill (Eretmochelys imbricata), or olive ridley (Lepidochelys olivacea): four pairs of lateral scutes on the carapace, one pair of large scales between the eyes, and a serrated beak edge mean the green turtle. Four pairs of lateral scutes, two pairs of scales between the eyes, overlapping scutes, and a hawk-like beak mean the hawksbill. Five to nine pairs of lateral scutes on a heart-shaped carapace means the olive ridley. Do not decide this group from shell colour.",
    "- Giant manta (Mobula birostris) or Munk's devil ray (Mobula munkiana): a mouth at the very front of a wide head, between paddle-like head extensions, means Mobula birostris. A mouth on the underside of the head, strongly pointed wing tips with a nearly straight front edge, and a small dorsal fin at the base of a short slender tail means Mobula munkiana. Do not decide this pair from colour.",
    "- Panamic green moray (Gymnothorax castaneus) or jewel moray (Muraena lentiginosa): a heavy blunt snout, a tubular front nostril, and a rear nostril that is only a raised rim means Gymnothorax castaneus. A moderate, more or less conical snout with both nostrils distinctly tubular means Muraena lentiginosa. Do not decide this pair from body colour or spotting.",
    "- Leopard grouper (Mycteroperca rosacea), Gulf grouper (Mycteroperca jordani), or broomtail grouper (Mycteroperca xenarcha): a straight rear margin on the tail fin of adults and a third dorsal spine that is the longest means Mycteroperca rosacea. A straight to slightly concave tail margin with the fourth and fifth dorsal spines the longest means Mycteroperca jordani. A jagged, saw-toothed tail margin, strongly pointed rear ends on the soft dorsal and anal fins, and dorsal spines 2 to 7 of about equal length means Mycteroperca xenarcha. Do not decide this group from body colour or spotting.",
    "- Long-spine porcupinefish (Diodon holocanthus) or spotfin burrfish (Chilomycterus reticulatus): many long (longer than the eye), slender, erectile spines and no spines on top of the tail base means Diodon holocanthus. Fewer, short (shorter than the eye), fixed, triangular spines, with one or two spines on top of the tail base, means Chilomycterus reticulatus. Do not decide this pair from spotting.",
    "- Reef cornetfish (Fistularia commersonii) or Chinese trumpetfish (Aulostomus chinensis): a very long, square, tubular body with no fin spines and a forked tail fin with a long central filament means Fistularia commersonii. A compressed body with a row of 8 to 13 small isolated spines before the dorsal fin, a barbel on the chin, and a rounded tail fin means Aulostomus chinensis. Do not decide this pair from body colour.",
)


def cortez_identify_lookalike_lines():
    """Look-alike lines for the first identify prompt. Flag off = today's lines, unchanged."""
    choice = _TRAIT_HINT_GROUP_CHOICE.get()
    if choice is not None and trait_hints_group_active():
        # FF-41 try 2: only the added block for the router's group id (unknown = base block only).
        replace_star, extra = TRAIT_HINT_GROUP_BLOCKS.get(choice, (False, ()))
        star = CORTEZ_TRAIT_HINT_STAR_LINE if replace_star else CORTEZ_LOOKALIKE_LINES[2]
        return (
            CORTEZ_LOOKALIKE_LINES[0],
            CORTEZ_LOOKALIKE_LINES[1],
            star,
            *extra,
            *CORTEZ_LOOKALIKE_LINES[3:],
        )
    if trait_hints_wide_enabled():
        return (
            CORTEZ_LOOKALIKE_LINES[0],
            CORTEZ_LOOKALIKE_LINES[1],
            CORTEZ_TRAIT_HINT_STAR_LINE,
            *CORTEZ_LOOKALIKE_LINES[3:],
            *CORTEZ_TRAIT_HINT_EXTRA_LINES,
            *CORTEZ_TRAIT_HINT_WIDE_LINES,
        )
    if not trait_hints_enabled():
        return CORTEZ_LOOKALIKE_LINES
    return (
        CORTEZ_LOOKALIKE_LINES[0],
        CORTEZ_LOOKALIKE_LINES[1],
        CORTEZ_TRAIT_HINT_STAR_LINE,
        *CORTEZ_LOOKALIKE_LINES[3:],
        *CORTEZ_TRAIT_HINT_EXTRA_LINES,
    )




# --- FF-41 try 2 (plan variant 3): per-group hints behind FINFINDR_TRAIT_HINTS_GROUP ----
# Attempted change, default OFF, not measured. Active only when TRAIT_HINTS_WIDE is also on.
# A short group-router call (one image, a closed list of body-plan ids, no species names)
# runs before the first identify prompt is built. Only the added hint block for the chosen
# id is put in that prompt. unknown / timeout / error / bad reply -> no added hint (today's
# base Cortez block). The router result feeds ONLY the hint choice: it never touches
# not_marine, names, certainty or any other decision. Design:
# /workspace/finfindr-plans/FF41-TRY2-PER-GROUP-HINTS-DESIGN-20261204.md (sha 20d5cd40).

TRAIT_HINTS_GROUP_FLAG = "FINFINDR_TRAIT_HINTS_GROUP"
GROUP_ROUTER_MARKER = "TRAIT_HINTS_GROUP_ROUTER"
GROUP_ROUTER_ROLE = "group_router"
GROUP_ROUTER_TIMEOUT_DEFAULT = 15.0
# Kept free on the job wall after the router, so the router can never use up the identify time.
GROUP_ROUTER_RESERVE_S = 30.0

# The combined Eucidaris/Heliaster bullet, split (same sentences, one species named per bullet).
CORTEZ_TRAIT_HINT_URCHIN_ONLY_LINE = (
    "- Slate-pencil urchin (Eucidaris thouarsii): a rounded test with thick blunt pencil-like primary "
    "spines and no arms means Eucidaris thouarsii."
)
CORTEZ_TRAIT_HINT_HELIASTER_ONLY_LINE = (
    "- Gulf sun star (Heliaster kubiniji): Many stout tapering arms around a central disc (adults often "
    "20 to 25) means Heliaster kubiniji, not an urchin."
)

TRAIT_HINT_GROUP_IDS = (
    "sea_star",
    "urchin",
    "squirrelfish",
    "sergeant",
    "chiton",
    "sea_slug",
    "nerite",
    "triggerfish",
    "hammerhead",
    "sea_turtle",
    "manta_devil_ray",
    "moray",
    "grouper",
    "porcupine_burrfish",
    "cornet_trumpet",
)
TRAIT_HINT_GROUP_UNKNOWN = "unknown"

# Router id -> (replace the base short sea-star line with the extended star line, extra added lines).
TRAIT_HINT_GROUP_BLOCKS = {
    "sea_star": (True, (CORTEZ_TRAIT_HINT_HELIASTER_ONLY_LINE,)),
    "urchin": (False, (CORTEZ_TRAIT_HINT_URCHIN_ONLY_LINE,)),
    "squirrelfish": (False, (CORTEZ_TRAIT_HINT_EXTRA_LINES[0],)),
    "sergeant": (False, (CORTEZ_TRAIT_HINT_EXTRA_LINES[1],)),
    "chiton": (False, (CORTEZ_TRAIT_HINT_EXTRA_LINES[2],)),
    "sea_slug": (False, (CORTEZ_TRAIT_HINT_EXTRA_LINES[3],)),
    "nerite": (False, (CORTEZ_TRAIT_HINT_EXTRA_LINES[4],)),
    "triggerfish": (False, (CORTEZ_TRAIT_HINT_EXTRA_LINES[5],)),
    "hammerhead": (False, (CORTEZ_TRAIT_HINT_WIDE_LINES[0],)),
    "sea_turtle": (False, (CORTEZ_TRAIT_HINT_WIDE_LINES[1],)),
    "manta_devil_ray": (False, (CORTEZ_TRAIT_HINT_WIDE_LINES[2],)),
    "moray": (False, (CORTEZ_TRAIT_HINT_WIDE_LINES[3],)),
    "grouper": (False, (CORTEZ_TRAIT_HINT_WIDE_LINES[4],)),
    "porcupine_burrfish": (False, (CORTEZ_TRAIT_HINT_WIDE_LINES[5],)),
    "cornet_trumpet": (False, (CORTEZ_TRAIT_HINT_WIDE_LINES[6],)),
}

# The router id chosen for this request. None = per-group mode not applied (today's behaviour).
_TRAIT_HINT_GROUP_CHOICE = contextvars.ContextVar("finfindr_trait_hint_group_choice", default=None)
# The router record written to meta (only when the router was attempted).
_TRAIT_HINT_GROUP_RECORD = contextvars.ContextVar("finfindr_trait_hint_group_record", default=None)


def trait_hints_group_enabled():
    """FINFINDR_TRAIT_HINTS_GROUP=1 turns on per-group hints (FF-41 try 2). Default OFF.

    It has an effect only when TRAIT_HINTS_WIDE is also on. When off, no router call is made
    and prompts and bodies are byte-identical to tree 297456d2. An authorised eval request may
    set TRAIT_HINTS_GROUP=1 for one request through the eval flag header (EVAL_OVERRIDE_FLAGS).
    """
    forced = _eval_forced(TRAIT_HINTS_GROUP_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(TRAIT_HINTS_GROUP_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def trait_hints_group_active():
    return trait_hints_group_enabled() and trait_hints_wide_enabled()


def group_router_timeout():
    """Hard wall-clock cap for the router call. FINFINDR_TRAIT_HINTS_GROUP_TIMEOUT, default 15 s (1-60)."""
    return _env_seconds("FINFINDR_TRAIT_HINTS_GROUP_TIMEOUT", GROUP_ROUTER_TIMEOUT_DEFAULT, 1, 60)


def group_router_model():
    """The router uses the identify model (grok-4.7 when configured), never a new provider."""
    name = (os.environ.get("FINFINDR_TRAIT_HINTS_GROUP_MODEL") or "").strip()
    if name and _safe_model_name(name):
        return name
    models = configured_models()
    if "grok-4.7" in models:
        return "grok-4.7"
    return models[0] if models else "grok-4.7"


def group_router_prompt():
    """Closed body-plan id list. No species or genus names (tested). Exactly one id or unknown."""
    return "\n".join([
        GROUP_ROUTER_MARKER,
        "Look at the animal in this photo. Choose exactly one group id from the closed list below, "
        "based only on the overall body plan you can see.",
        "Do not name a species. Do not add any other words.",
        "",
        "Closed list:",
        "- sea_star: arms or rays radiate from a central disc",
        "- urchin: a rounded or globular spiny body with no arms",
        "- squirrelfish: a large-eyed, deep-bodied reef fish with a spiny dorsal fin",
        "- sergeant: a deep, oval reef fish with bold vertical bars",
        "- chiton: a flattened oval with a row of overlapping shell plates and a surrounding girdle",
        "- sea_slug: a soft-bodied slug with no external shell",
        "- nerite: a thick, rounded intertidal snail shell",
        "- triggerfish: a deep, compressed fish with a small mouth and a stout, lockable first dorsal spine",
        "- hammerhead: a shark with a wide, flattened, hammer-shaped head",
        "- sea_turtle: a turtle with flippers",
        "- manta_devil_ray: a wide, flattened ray with a pair of fins on the head",
        "- moray: an elongate eel-like fish with no paired fins, often in a hole",
        "- grouper: a stout fish with a large mouth and thick lips",
        "- porcupine_burrfish: a rounded fish covered in spines",
        "- cornet_trumpet: an elongate tubular, or elongate and strongly compressed, body with a long "
        "snout. A trailing filament on a deep, disc-shaped fish is not this group.",
        "- unknown: none of the above, the body plan is unclear, or the photo is not a sea animal",
        "",
        "If you are not sure, answer unknown.",
        "Reply with exactly one line, in this format:",
        "Group id: <one id from the list>",
    ])


_GROUP_ROUTER_LINE = re.compile(r"^(?:group\s*id\s*:\s*)?([a-z_]+)$", re.IGNORECASE)


def parse_group_router_reply(text):
    """Strict: exactly one non-empty line, optionally 'Group id:' then one listed id or 'unknown'.

    Returns (id, ok). Anything else (two lines, extra words, an unlisted word such as 'land',
    two ids, empty) returns ('unknown', False).
    """
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if len(lines) != 1:
        return TRAIT_HINT_GROUP_UNKNOWN, False
    match = _GROUP_ROUTER_LINE.match(lines[0])
    if not match:
        return TRAIT_HINT_GROUP_UNKNOWN, False
    value = match.group(1).lower()
    if value == TRAIT_HINT_GROUP_UNKNOWN or value in TRAIT_HINT_GROUP_IDS:
        return value, True
    return TRAIT_HINT_GROUP_UNKNOWN, False


def group_router_added_lines(group_id):
    """Added hint lines for one router id (for tests and the pre-check)."""
    block = TRAIT_HINT_GROUP_BLOCKS.get(group_id)
    if not block:
        return ()
    replace_star, extra = block
    return ((CORTEZ_TRAIT_HINT_STAR_LINE,) if replace_star else ()) + tuple(extra)


def _group_router_record(status, group_id, latency_ms, model, timeout_s, reason=""):
    record = {
        "id": group_id,
        "status": status,
        "latency_ms": latency_ms,
        "model": model,
        "timeout_s": timeout_s,
        "hint_applied": bool(status == "ok" and group_id in TRAIT_HINT_GROUP_BLOCKS),
    }
    if reason:
        record["reason"] = reason
    return record


def _tag_router_timing(timing, status, group_id):
    if isinstance(timing, dict):
        timing["router_status"] = status
        timing["router_id"] = group_id


def start_group_router(jpeg_bytes, api_key, lookalikes, request_started):
    """Start the router in the background (overlaps the species-list load). None when not applicable.

    Never raises. The returned handle is collected by collect_group_router before the
    identify prompt is built, within the router's hard timeout measured from this start.
    """
    if not trait_hints_group_active() or not lookalikes:
        return None
    timeout = group_router_timeout()
    model = group_router_model()
    handle = {"started": time.perf_counter(), "timeout": timeout, "model": model, "holder": {}, "thread": None,
              "skip": ""}
    try:
        if _time_left(request_started) - GROUP_ROUTER_RESERVE_S < 1.0:
            handle["skip"] = "no_time"
            return handle

        def run():
            try:
                handle["holder"]["reply"] = _call_vision_model(
                    jpeg_bytes, group_router_prompt(), model, timeout, api_key, use_cache=False,
                    role=GROUP_ROUTER_ROLE,
                )
            except Exception as exc:  # never let the router break an answer
                handle["holder"]["reply"] = {"ok": False, "error": f"exception:{type(exc).__name__}"}

        handle["thread"] = _start_thread(run, "finfindr-group-router")
        handle["jpeg_bytes"] = jpeg_bytes
    except Exception as exc:
        handle["skip"] = f"exception:{type(exc).__name__}"
    return handle


def collect_group_router(handle):
    """Wait for the router up to its hard timeout (from its start). Never raises.

    Sets the per-request hint choice and the meta record. status: ok / timeout / error / bad.
    """
    if not handle:
        return None
    timeout = float(handle.get("timeout") or GROUP_ROUTER_TIMEOUT_DEFAULT)
    model = handle.get("model") or ""
    jpeg_bytes = handle.get("jpeg_bytes") or b""

    def elapsed_ms():
        return int(round((time.perf_counter() - handle["started"]) * 1000))

    def finish(record):
        _TRAIT_HINT_GROUP_CHOICE.set(record["id"] if record.get("status") == "ok" else TRAIT_HINT_GROUP_UNKNOWN)
        _TRAIT_HINT_GROUP_RECORD.set(record)
        return record

    try:
        if handle.get("skip") or handle.get("thread") is None:
            reason = handle.get("skip") or "not_started"
            status = "timeout" if reason == "no_time" else "error"
            return finish(_group_router_record(status, TRAIT_HINT_GROUP_UNKNOWN, 0, model, timeout, reason))
        thread = handle["thread"]
        remaining = timeout - (time.perf_counter() - handle["started"])
        thread.join(max(0.0, remaining))
        if thread.is_alive():
            elapsed = elapsed_ms()
            timing = _new_call_timing(jpeg_bytes, model, GROUP_ROUTER_ROLE)
            timing["ms"] = elapsed
            timing["error"] = "timeout"
            _tag_router_timing(timing, "timeout", TRAIT_HINT_GROUP_UNKNOWN)
            _append_call_timing(timing)
            return finish(_group_router_record("timeout", TRAIT_HINT_GROUP_UNKNOWN, elapsed, model, timeout, "hard_timeout"))
        reply = handle["holder"].get("reply") or {"ok": False, "error": "failed"}
        elapsed = int(reply.get("ms")) if reply.get("ms") is not None else elapsed_ms()
        if not reply.get("ok"):
            error = str(reply.get("error") or "failed")
            status = "timeout" if error == "timeout" else "error"
            _tag_router_timing(reply.get("timing"), status, TRAIT_HINT_GROUP_UNKNOWN)
            _retag_recorded_timing(reply.get("timing"))
            return finish(_group_router_record(status, TRAIT_HINT_GROUP_UNKNOWN, elapsed, model, timeout, error[:40]))
        group_id, ok = parse_group_router_reply(_extract_text(reply.get("data") or {}))
        status = "ok" if ok else "bad"
        _tag_router_timing(reply.get("timing"), status, group_id)
        _retag_recorded_timing(reply.get("timing"))
        return finish(_group_router_record(status, group_id, elapsed, model, timeout, "" if ok else "unparseable_reply"))
    except Exception as exc:
        return finish(_group_router_record(
            "error", TRAIT_HINT_GROUP_UNKNOWN, elapsed_ms(), model, timeout, f"exception:{type(exc).__name__}",
        ))


def run_group_router(jpeg_bytes, api_key):
    """Router only (no identify). Used by the offline-safe pre-check script. Never raises."""
    handle = {
        "started": time.perf_counter(), "timeout": group_router_timeout(), "model": group_router_model(),
        "holder": {}, "thread": None, "skip": "", "jpeg_bytes": jpeg_bytes,
    }
    try:
        def run():
            try:
                handle["holder"]["reply"] = _call_vision_model(
                    jpeg_bytes, group_router_prompt(), handle["model"], handle["timeout"], api_key,
                    use_cache=False, role=GROUP_ROUTER_ROLE,
                )
            except Exception as exc:
                handle["holder"]["reply"] = {"ok": False, "error": f"exception:{type(exc).__name__}"}

        handle["thread"] = _start_thread(run, "finfindr-group-router")
    except Exception as exc:
        handle["skip"] = f"exception:{type(exc).__name__}"
    return collect_group_router(handle)


def _retag_recorded_timing(timing):
    """Copy router_status / router_id onto the recorded call_timing entry for this router call."""
    if not isinstance(timing, dict):
        return
    bucket = _CALL_TIMING.get()
    if not bucket:
        return
    with bucket["lock"]:
        for item in reversed(bucket["calls"]):
            if item.get("role") == GROUP_ROUTER_ROLE:
                item["router_status"] = timing.get("router_status")
                item["router_id"] = timing.get("router_id")
                return


EASTERN_PACIFIC_BBOX = (-6.0, -118.0, 33.0, -77.0)


def resolve_region(raw):
    key = (raw or "").strip().lower()
    return _REGIONS_BY_ID.get(key) or _REGIONS_BY_ID["sea-of-cortez"]


def resolve_species_mode(raw=None):
    """short is the default. An explicit short|full value wins over the env var."""
    text = (raw or "").strip().lower()
    if text in ("short", "full"):
        return text
    env = (os.environ.get("SPECIES_LIST_MODE") or "short").strip().lower()
    if env in ("short", "full"):
        return env
    return "short"


def _point_in_bbox(lat, lng, swlat, swlng, nelat, nelng):
    if lat is None or lng is None:
        return False
    return swlat <= lat <= nelat and swlng <= lng <= nelng


def region_matching_point(lat, lng):
    matches = []
    for region in REGIONS:
        if "swlat" not in region:
            continue
        if _point_in_bbox(lat, lng, region["swlat"], region["swlng"], region["nelat"], region["nelng"]):
            area = (region["nelat"] - region["swlat"]) * (region["nelng"] - region["swlng"])
            matches.append((abs(area), region))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    return matches[0][1]


def cortez_lookalikes_apply(region, lat, lng):
    if region.get("lookalikes"):
        return True
    if region["id"] not in ("other", "my-location") or lat is None:
        return False
    swlat, swlng, nelat, nelng = EASTERN_PACIFIC_BBOX
    return _point_in_bbox(lat, lng, swlat, swlng, nelat, nelng)


def species_query_for(region, lat, lng, radius=None):
    """Coordinates drive the species list anywhere. Presets are the fallback."""
    if lat is not None and lng is not None:
        distance = int(radius or LOCATION_RADIUS_KM)
        lat_r = round(float(lat), 1)
        lng_r = round(float(lng), 1)
        match = region_matching_point(lat, lng)
        return {
            "key": f"pt:{lat_r:.1f}:{lng_r:.1f}:{distance}",
            "lat": lat_r,
            "lng": lng_r,
            "radius": distance,
            "curated_fallback": bool(match and match.get("curated_fallback")),
        }
    if region["id"] in ("other", "my-location"):
        return None
    if region.get("place_id"):
        return {
            "key": f"place:{region['place_id']}",
            "place_id": region["place_id"],
            "curated_fallback": bool(region.get("curated_fallback")),
        }
    if "swlat" in region:
        return {
            "key": "bbox:{swlat:.3f}:{swlng:.3f}:{nelat:.3f}:{nelng:.3f}".format(**region),
            "swlat": region["swlat"],
            "swlng": region["swlng"],
            "nelat": region["nelat"],
            "nelng": region["nelng"],
            "curated_fallback": False,
        }
    return None


def apply_location_fallback(region, lat, lng):
    """Use the default region when Use my location produced no coordinates."""
    if region["id"] == "my-location" and (lat is None or lng is None):
        return _REGIONS_BY_ID["sea-of-cortez"], True
    return region, False


def display_region_label(region, lat, lng, location_fallback=False):
    if location_fallback:
        return "Sea of Cortez / La Paz (location unavailable)"
    if region["id"] == "my-location":
        if lat is None:
            return "Use my location"
        match = region_matching_point(lat, lng)
        if match:
            return f"Near you · {match['label']}"
        return f"Near {lat:.2f}, {lng:.2f}"
    if region["id"] == "other":
        if lat is None:
            return "Other"
        match = region_matching_point(lat, lng)
        if match:
            return f"Other · near {match['label']}"
        return f"Other · {lat:.2f}, {lng:.2f}"
    return region["label"]


def effective_region_label(region, lat, lng, location_fallback=False):
    """Region name for the not-in-region flag.

    When the user picked a named region, this is that name, which is also the
    card's region_label, even if GPS built the species list from elsewhere.
    The GPS-built list's region is used only when no named region was picked
    (Other, or Use my location).
    """
    if location_fallback:
        return display_region_label(region, lat, lng, location_fallback)
    if region["id"] not in ("other", "my-location"):
        return region["label"]
    if lat is not None and lng is not None:
        match = region_matching_point(lat, lng)
        if match:
            return match["label"]
    return display_region_label(region, lat, lng, location_fallback)


def not_in_region_text(region_name):
    return f"no recorded sightings in {region_name}"


def not_in_region_display(common, scientific, region_name):
    """Exact wording shown on the card, e.g. 'Goldfish (Carassius auratus) — no recorded sightings in Sea of Cortez / La Paz.'"""
    name = (common or "").strip()
    sci = (scientific or "").strip()
    if name and sci:
        lead = f"{name} ({sci})"
    else:
        lead = name or sci or "This species"
    return f"{lead} — {not_in_region_text(region_name)}."


_COORDINATE_REGION_NAME = re.compile(r"^(?:Other|Near) · -?\d+\.\d+, -?\d+\.\d+$")


def real_note_region_name(region, lat, lng, location_fallback=False):
    """A named ocean region for the note, or None for coordinate-only / Other labels."""
    name = (effective_region_label(region, lat, lng, location_fallback) or "").strip()
    if not name or name in ("Other", "Use my location"):
        return None
    if _COORDINATE_REGION_NAME.match(name):
        return None
    return name


def gps_in_note_region(region, lat, lng):
    """Whether GPS sits in the box the note would use. None when there is no GPS.

    A named picker uses that region's box, even if the point is elsewhere.
    For Other or Use my location, the named ocean box the point falls in, if any.
    """
    if lat is None or lng is None or not region:
        return None
    if region.get("id") not in ("other", "my-location"):
        if "swlat" not in region:
            return False
        return _point_in_bbox(lat, lng, region["swlat"], region["swlng"], region["nelat"], region["nelng"])
    match = region_matching_point(lat, lng)
    return bool(match and "swlat" in match)


def records_block_not_in_region(region, lat, lng, record_count):
    """An existing GPS records_in_radius > 0 blocks only when that GPS is in the note region.

    A missing count never blocks. This does not fetch a place_id or bbox count.
    """
    if record_count is None or record_count <= 0:
        return False
    return gps_in_note_region(region, lat, lng) is True


def locality_text(region, lat, lng, coord_source):
    if region["id"] in ("my-location", "other"):
        if lat is None:
            if region["id"] == "my-location":
                return "an unknown spot (location was requested, but no coordinates were available)"
            return "an unspecified coast or ocean"
        match = region_matching_point(lat, lng)
        where = f"{lat:.4f}, {lng:.4f}"
        if coord_source == "exif":
            prefix = f"the photo's GPS position ({where})"
        elif coord_source == "browser":
            prefix = f"the photographer's current location ({where})"
        else:
            prefix = f"coordinates {where}"
        if match:
            return f"{match['locality']}, based on {prefix}"
        return prefix
    text = region["locality"]
    if lat is not None and "swlat" in region:
        inside = _point_in_bbox(lat, lng, region["swlat"], region["swlng"], region["nelat"], region["nelng"])
        source = "The photo's GPS" if coord_source == "exif" else "A reported position"
        if inside:
            text += f". {source} is {lat:.4f}, {lng:.4f}, inside this region"
        else:
            text += (
                f". {source} is {lat:.4f}, {lng:.4f}, which is outside the selected region. "
                "Use the coordinates as the place the animal was seen"
            )
    return text


def _exif_text(value):
    if isinstance(value, bytes):
        value = value.decode("ascii", "ignore")
    return str(value or "").strip().upper()


def _rational_to_float(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    numerator = getattr(value, "numerator", None)
    denominator = getattr(value, "denominator", None)
    if numerator is not None and denominator:
        return float(numerator) / float(denominator)
    if isinstance(value, tuple) and len(value) == 2 and not isinstance(value[0], (tuple, list)):
        try:
            return float(value[0]) / float(value[1] or 1)
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    return None


def _dms_to_degrees(values):
    if not values or not isinstance(values, (tuple, list)):
        return None
    parts = []
    for value in list(values)[:3]:
        number = _rational_to_float(value)
        if number is None:
            return None
        parts.append(number)
    while len(parts) < 3:
        parts.append(0.0)
    return parts[0] + parts[1] / 60.0 + parts[2] / 3600.0


def extract_gps(image_bytes):
    """Return (lat, lng) from photo EXIF, or (None, None)."""
    if not image_bytes:
        return None, None
    img = None
    try:
        img = Image.open(BytesIO(image_bytes))
        gps = img.getexif().get_ifd(0x8825)
        if not gps:
            return None, None
        lat = _dms_to_degrees(gps.get(2))
        lng = _dms_to_degrees(gps.get(4))
        if lat is None or lng is None:
            return None, None
        if _exif_text(gps.get(1)).startswith("S"):
            lat = -abs(lat)
        if _exif_text(gps.get(3)).startswith("W"):
            lng = -abs(lng)
        if abs(lat) > 90 or abs(lng) > 180:
            return None, None
        return lat, lng
    except Exception as exc:
        app.logger.info("No usable GPS in photo: %s", exc)
        return None, None
    finally:
        if img is not None:
            try:
                img.close()
            except Exception:
                pass


def _parse_coord(value, limit):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or abs(number) > limit:
        return None
    return number


def _form_coordinates(fields=None):
    source = request.form if fields is None else fields
    lat = _parse_coord(source.get("lat"), 90)
    lng = _parse_coord(source.get("lng"), 180)
    if lat is None or lng is None:
        return None, None
    return lat, lng


def _choose_coordinates(image_bytes, fields=None):
    exif_lat, exif_lng = extract_gps(image_bytes)
    if exif_lat is not None and exif_lng is not None:
        return exif_lat, exif_lng, "exif"
    form_lat, form_lng = _form_coordinates(fields)
    if form_lat is not None and form_lng is not None:
        return form_lat, form_lng, "browser"
    return None, None, None


def estimate_text_tokens(text):
    return max(1, (len(text) + 3) // 4)


def assemble_prompt(locality, species, lookalikes, lat, lng):
    lines = [f"You are a marine biologist identifying a marine animal in a photo taken in {locality}."]
    if lat is not None and lng is not None:
        lines.append(f"Approximate coordinates: {lat:.4f}, {lng:.4f}.")
    lines.extend([
        "",
        "Examine the animal carefully. First note the overall body plan "
        "(arms/rays, fins, rounded spiny body, elongated form, hard shell, soft body, etc.).",
        "",
        "Then consider the two most likely groups this could belong to. "
        "Do not lock in the first group — if features could fit either, weigh both.",
        "Example: an elongated animal could be an eel or a sea snake; "
        "a spiny animal could be a starfish or a sea urchin. "
        "Choose the species that best matches the visible features, even if it is not in the first group you thought of.",
        "",
        "Key rules:",
        "- Arms or rays from a central disc means a starfish, not a sea urchin.",
        "- A clearly rounded or globular body with long spines and no arms means a sea urchin.",
        "- Prefer a species known from this region when the visible features fit one.",
        "- The regional species list is a hint, not a menu. Name an unlisted species when the features call for it. Do not replace that animal with a listed species that lacks those features.",
        "- A species with no records in this area can still be the right identification. Never reject a species only because it is unrecorded here.",
        "- If the animal is not in the list, or a better match exists outside it, propose up to 2 off_list species on the Off-list lines. Do not invent a name.",
    ])
    if lookalikes:
        lines.append("")
        lines.extend(cortez_identify_lookalike_lines())
    if species:
        lines.append("")
        lines.append(
            "Species recorded in this area, as a hint. "
            "If none of them match the visible features, name the species that does, listed or not."
        )
        current_group = None
        for item in species:
            group = item.get("group")
            if group and group != current_group:
                lines.append(f"{group}:")
                current_group = group
            common = item.get("common")
            if common:
                lines.append(f"- {item['scientific']} ({common})")
            else:
                lines.append(f"- {item['scientific']}")
    else:
        lines.append("")
        lines.append("No regional species list was available. Identify the animal from the visible features.")
    lines.extend([
        "",
        "Reply in this exact format, with each field on its own line:",
        "Photo quality: <good / poor / invalid>",
        "Photo issue: <none, or a short reason if the photo is poor or not a real animal>",
        "Common name: <name>",
        "Scientific name: <name>",
        "Group: <group>",
        "Alternative group considered: <other possible group or none>",
        "Confidence: <high / medium / low>",
        "high: a diagnostic trait is clearly visible and look-alikes are excluded.",
        "medium: the photo is consistent with the species, but some look-alikes are not excluded.",
        "low: the evidence is weak or only partly visible.",
        "Notes: <one cool fact about the species>",
        "Candidate 1: <scientific name> | <common name> | <high/medium/low> | <one trait that separates it from the next candidate>",
        "Candidate 2: <scientific name> | <common name> | <high/medium/low> | <one trait>",
        "Candidate 3: <scientific name or none> | <common name> | <high/medium/low> | <one trait>",
        "Off-list 1: <scientific name or none> | <common name> | <high/medium/low> | <trait that the regional list does not cover>",
        "Off-list 2: <scientific name or none> | <common name> | <high/medium/low> | <trait>",
        "List the best supported species first. Include a look-alike when one is plausible. Use none only when you have no second species.",
        "When the visible animal matches a listed species, set both off-list lines to none.",
        "When it does not, name up to two real species that are not in the regional list. Do not invent a name.",
    ])
    return NL.join(lines)


def prompt_for_species(locality, species, lookalikes, lat, lng):
    prompt = assemble_prompt(locality, species, lookalikes, lat, lng)
    if estimate_text_tokens(prompt) <= MAX_PROMPT_TEXT_TOKENS:
        return prompt, len(species), False
    lo, hi = 0, len(species)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = assemble_prompt(locality, species[:mid], lookalikes, lat, lng)
        if estimate_text_tokens(candidate) <= MAX_PROMPT_TEXT_TOKENS:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    trimmed = species[:best]
    return assemble_prompt(locality, trimmed, lookalikes, lat, lng), len(trimmed), True


def cache_dir():
    return os.environ.get("FINFINDR_CACHE_DIR", "/tmp/finfindr-cache")


def _cache_key_text(key):
    if isinstance(key, str):
        return key
    try:
        return json.dumps(key, sort_keys=True, default=str)
    except TypeError:
        return str(key)


def _disk_cache_path(name):
    directory = cache_dir()
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, name + ".json")


def _disk_lock(path):
    lock_path = path + ".lock"
    handle = open(lock_path, "a")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def _disk_read(name):
    path = _disk_cache_path(name)
    if not os.path.isfile(path):
        return {}
    lock = _disk_lock(path)
    try:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            return {}
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    if not isinstance(data, dict):
        return {}
    now = time.time()
    fresh = {}
    for key, item in data.items():
        if isinstance(item, dict) and float(item.get("expires") or 0) > now and "value" in item:
            fresh[key] = item
    return fresh


def _disk_write(name, data):
    path = _disk_cache_path(name)
    lock = _disk_lock(path)
    try:
        temporary = path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        os.replace(temporary, path)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def _disk_cache_get(name, key):
    item = _disk_read(name).get(_cache_key_text(key))
    if not item:
        return None
    return item.get("value")


def _disk_cache_put(name, key, value, ttl):
    try:
        json.dumps(value)
    except TypeError:
        return
    path_name = name
    data = _disk_read(path_name)
    data[_cache_key_text(key)] = {"expires": time.time() + max(1.0, float(ttl)), "value": value}
    if len(data) > 512:
        ordered = sorted(data, key=lambda item: data[item].get("expires") or 0)
        for old in ordered[: len(data) - 512]:
            data.pop(old, None)
    try:
        _disk_write(path_name, data)
    except OSError:
        app.logger.warning("could not persist %s cache", name, exc_info=True)


def clear_persisted_caches():
    """Drop in-memory and on-disk species and taxon caches. Tests use this."""
    with _SPECIES_LOCK:
        _SPECIES_CACHE.clear()
    with _INAT_JSON_LOCK:
        _INAT_JSON_CACHE.clear()
    directory = cache_dir()
    try:
        for name in ("species", "taxa"):
            path = os.path.join(directory, name + ".json")
            if os.path.isfile(path):
                os.remove(path)
    except OSError:
        app.logger.warning("could not clear the disk cache", exc_info=True)


def _species_memory_put(key, payload, ttl):
    with _SPECIES_LOCK:
        if len(_SPECIES_CACHE) >= 64 and key not in _SPECIES_CACHE:
            oldest = min(_SPECIES_CACHE, key=lambda item: _SPECIES_CACHE[item][0])
            _SPECIES_CACHE.pop(oldest, None)
        _SPECIES_CACHE[key] = (time.monotonic() + ttl, payload)


def _species_cache_get(key):
    now = time.monotonic()
    with _SPECIES_LOCK:
        hit = _SPECIES_CACHE.get(key)
        if hit and hit[0] > now:
            return hit[1]
        _SPECIES_CACHE.pop(key, None)
    persisted = _disk_cache_get("species", key)
    if persisted is None:
        return None
    _species_memory_put(key, persisted, 60)
    return persisted


def _species_cache_put(key, payload, ttl):
    _species_memory_put(key, payload, ttl)
    _disk_cache_put("species", key, payload, ttl)


def _empty_species():
    return {"species": [], "available": 0, "complete": False, "source": "none"}


def _curated_species_payload():
    rows = []
    seen = set()
    for raw, common in CURATED_COMMON_NAMES.items():
        scientific = exact_scientific_name(raw)
        if not scientific:
            continue
        key = scientific.lower()
        if key in seen:
            continue
        seen.add(key)
        rows.append({"scientific": scientific, "common": common, "count": 0})
    rows.sort(key=lambda item: item["scientific"])
    return {"species": rows, "available": len(rows), "complete": False, "source": "curated"}


def _merge_species_rows(rows):
    best = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        taxon = row.get("taxon") if isinstance(row.get("taxon"), dict) else {}
        if taxon.get("rank") not in _SPECIES_RANKS:
            continue
        scientific = exact_scientific_name(taxon.get("name") or "")
        if not scientific:
            continue
        try:
            count = int(row.get("count") or 0)
        except (TypeError, ValueError):
            count = 0
        common = CURATED_COMMON_NAMES.get(scientific.lower()) or (taxon.get("preferred_common_name") or "").strip() or None
        current = best.get(scientific.lower())
        if current is None or count > current["count"]:
            best[scientific.lower()] = {"scientific": scientific, "common": common, "count": count}
    return sorted(best.values(), key=lambda item: (-item["count"], item["scientific"]))


def assemble_quota_list(group_results):
    """Keep each group's most-observed species, up to that group's quota.

    group_results is ordered dicts of label, quota, and raw iNaturalist rows.
    A rare sea snake stays even when fishes have far more observations.
    """
    chosen = []
    seen = set()
    for group in group_results:
        merged = _merge_species_rows(group.get("rows") or [])
        kept = 0
        for item in merged:
            key = item["scientific"].lower()
            if key in seen:
                continue
            if kept >= group["quota"]:
                break
            copied = dict(item)
            copied["group"] = group["label"]
            chosen.append(copied)
            seen.add(key)
            kept += 1
    return chosen


def inat_min_interval():
    """Seconds between iNaturalist requests. FINFINDR_INAT_MIN_INTERVAL=0 disables the pause."""
    raw = (os.environ.get("FINFINDR_INAT_MIN_INTERVAL") or "").strip()
    if not raw:
        return _INAT_MIN_INTERVAL_DEFAULT
    try:
        return max(0.0, float(raw))
    except ValueError:
        return _INAT_MIN_INTERVAL_DEFAULT


def _inat_wait():
    """Global pace so every iNaturalist call, including prefetch, stays at or under 1 per second."""
    global _INAT_NEXT_AT
    interval = inat_min_interval()
    if interval <= 0:
        return
    with _INAT_PACE_LOCK:
        now = time.monotonic()
        delay = _INAT_NEXT_AT - now
        if delay > 0:
            time.sleep(delay)
            now = time.monotonic()
        _INAT_NEXT_AT = now + interval


def _inat_cache_key(url, params):
    items = tuple(sorted((str(key), str(value)) for key, value in (params or {}).items()))
    return (url, items)


def _inat_memory_put(key, payload, ttl):
    with _INAT_JSON_LOCK:
        if len(_INAT_JSON_CACHE) > 512 and key not in _INAT_JSON_CACHE:
            _INAT_JSON_CACHE.clear()
        _INAT_JSON_CACHE[key] = (time.monotonic() + ttl, payload)


def _persist_taxon_response(url):
    return "/taxa" in (url or "")


def _inat_cache_get(url, params):
    key = _inat_cache_key(url, params)
    now = time.monotonic()
    with _INAT_JSON_LOCK:
        hit = _INAT_JSON_CACHE.get(key)
        if hit and hit[0] > now:
            return hit[1]
        _INAT_JSON_CACHE.pop(key, None)
    if not _persist_taxon_response(url):
        return None
    persisted = _disk_cache_get("taxa", key)
    if persisted is None:
        return None
    _inat_memory_put(key, persisted, 60)
    return persisted


def _taxon_payload_worth_keeping(payload):
    if isinstance(payload, dict):
        results = payload.get("results")
        if isinstance(results, list):
            return bool(results)
        return bool(payload.get("name") or payload.get("ancestors") or payload.get("iconic_taxon_name"))
    if isinstance(payload, list):
        return bool(payload)
    return False


def _inat_cache_put(url, params, payload):
    key = _inat_cache_key(url, params)
    _inat_memory_put(key, payload, INAT_CACHE_TTL)
    if _persist_taxon_response(url) and _taxon_payload_worth_keeping(payload):
        _disk_cache_put("taxa", key, payload, INAT_CACHE_TTL)


def _retry_after_seconds(response, attempt):
    raw = ""
    if response is not None:
        raw = (response.headers.get("Retry-After") or "").strip()
    try:
        delay = float(raw)
    except ValueError:
        delay = float(attempt)
    return min(8.0, max(0.0, delay))


_CALL_DEADLINE = threading.local()


def set_call_deadline(deadline):
    _CALL_DEADLINE.value = deadline


def clear_call_deadline():
    if hasattr(_CALL_DEADLINE, "value"):
        delattr(_CALL_DEADLINE, "value")


def call_time_left():
    deadline = getattr(_CALL_DEADLINE, "value", None)
    if deadline is None:
        return None
    return deadline - time.monotonic()


def begin_request_stats():
    stats = {"external_calls": 0, "inat_throttled": 0, "lock": threading.Lock()}
    _REQUEST_STATS.set(stats)
    _CALL_TIMING.set({"lock": stats["lock"], "calls": []})
    # FF-41 try 2: a reused thread must not carry a router choice from an earlier request.
    _TRAIT_HINT_GROUP_CHOICE.set(None)
    _TRAIT_HINT_GROUP_RECORD.set(None)
    return stats


def _bump_stat(name):
    stats = _REQUEST_STATS.get()
    if not stats:
        return
    with stats["lock"]:
        stats[name] = int(stats.get(name) or 0) + 1


def request_stat(name):
    stats = _REQUEST_STATS.get()
    if not stats:
        return 0
    with stats["lock"]:
        return int(stats.get(name) or 0)


def _run_in_worker(fn, *args):
    """Run fn in the current context so request counters survive a worker thread."""
    ctx = contextvars.copy_context()

    def run(fn=fn, args=args, ctx=ctx):
        return ctx.run(fn, *args)

    return run


def _start_thread(target, name):
    worker = threading.Thread(target=_run_in_worker(target), name=name, daemon=True)
    worker.start()
    return worker


def _submit(pool, fn, *args):
    return pool.submit(_run_in_worker(fn, *args))


def _cap_timeout(timeout):
    """Fit a requests timeout inside the request's hard budget."""
    left = call_time_left()
    if left is None:
        return timeout
    if left < 0.4:
        return None
    if isinstance(timeout, tuple):
        connect, read = timeout
        return (min(float(connect), left), min(float(read), left))
    return min(float(timeout), left)


def _http_get_bounded(url, params, headers, timeout):
    """GET that returns even if the socket keeps trickling past the budget."""
    capped = _cap_timeout(timeout)
    if capped is None:
        return None
    read_cap = capped[1] if isinstance(capped, tuple) else float(capped)
    holder = {}

    def run():
        try:
            holder["resp"] = http.get(url, params=params, headers=headers, timeout=capped)
        except Exception as exc:
            holder["error"] = exc

    worker = _start_thread(run, "finfindr-http")
    worker.join(read_cap + 0.5)
    if worker.is_alive():
        app.logger.warning("outbound wall-clock timeout %s", url)
        return None
    if holder.get("error"):
        raise holder["error"]
    return holder.get("resp")


_SOC_TARGET_AUDIT = contextvars.ContextVar("soc_target_audit", default=None)


def _soc_target_error(check, exc):
    kind = type(exc).__name__
    if isinstance(exc, (TimeoutError, requests.Timeout)):
        return check + "_timeout:" + kind
    return check + "_error:" + kind


def _inat_get(url, params, timeout, headers):
    audit = _SOC_TARGET_AUDIT.get()
    if audit is None:
        return _inat_get_impl(url, params, timeout, headers)
    if "marinespecies.org" in url or "/taxa" in url:
        check = "habitat"
    elif "api.inaturalist.org" in url and "/observations" in url:
        check = "range"
    else:
        check = "external_range"
    try:
        payload = _inat_get_impl(url, params, timeout, headers)
    except Exception as exc:
        reason = _soc_target_error(check, exc)
        if reason not in audit:
            audit.append(reason)
        raise
    if payload is None:
        reason = check + "_lookup_unavailable"
        if reason not in audit:
            audit.append(reason)
    return payload


def _inat_get_impl(url, params, timeout, headers):
    """One paced external GET. Successful JSON is cached for hours. 429s are retried."""
    if not nature_data_enabled():
        return None
    cached = _inat_cache_get(url, params)
    if cached is not None:
        return cached
    host = url.split("/")[2] if "://" in url else url
    for attempt in range(1, 4):
        if call_time_left() is not None and call_time_left() < 0.4:
            return None
        _inat_wait()
        _bump_stat("external_calls")
        try:
            resp = _http_get_bounded(url, params, headers, timeout)
        except requests.Timeout as exc:
            app.logger.warning("%s read timeout: %s", host, exc)
            return None
        except requests.RequestException as exc:
            app.logger.warning("%s request failed: %s", host, exc)
            return None
        if resp is None:
            return None
        if resp.status_code == 429 and "inaturalist.org" in host:
            _bump_stat("inat_throttled")
        if resp.status_code == 429 and attempt < 3:
            delay = _retry_after_seconds(resp, attempt)
            app.logger.warning("%s 429; retrying in %ss", host, delay)
            left = call_time_left()
            if left is not None:
                delay = min(delay, max(0.0, left - 0.5))
            if delay:
                time.sleep(delay)
            continue
        if resp.status_code == 429:
            app.logger.warning("%s failed: 429 normal_throttling", host)
            return None
        try:
            resp.raise_for_status()
            payload = resp.json()
        except (requests.RequestException, ValueError) as exc:
            app.logger.warning("%s request failed: %s", host, exc)
            return None
        if isinstance(payload, (dict, list)):
            _inat_cache_put(url, params, payload)
            return payload
        return None
    return None


def _inat_species_page(query, page, per_page, taxon_id, timeout, exclude=None):
    params = {
        "locale": "en",
        "rank": "species",
        "verifiable": "true",
        "quality_grade": "research",
        "page": page,
        "per_page": per_page,
    }
    if query.get("not_id"):
        params["not_id"] = query["not_id"]
    if taxon_id:
        params["taxon_id"] = taxon_id
        if exclude:
            params["without_taxon_id"] = exclude
    else:
        params["iconic_taxa"] = MARINE_ICONIC
        params["without_taxon_id"] = EXCLUDED_TAXA
    if query.get("place_id"):
        params["place_id"] = query["place_id"]
    elif query.get("radius"):
        params["lat"] = query["lat"]
        params["lng"] = query["lng"]
        params["radius"] = query["radius"]
    else:
        params["swlat"] = query["swlat"]
        params["swlng"] = query["swlng"]
        params["nelat"] = query["nelat"]
        params["nelng"] = query["nelng"]
    return _inat_get(SPECIES_COUNTS_URL, params, timeout, _SPECIES_HEADERS)


def _collect_species_rows(query, taxon_id, per_page, max_pages, deadline, exclude=None):
    rows = []
    total = 0
    got_page = False
    exhausted = False
    for page in range(1, max_pages + 1):
        if page > 1:
            # Full lists are many pages. Pause so a crawl does not burst the API.
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        if time.monotonic() >= deadline:
            break
        remaining = max(3.0, deadline - time.monotonic())
        data = _inat_species_page(
            query, page, per_page, taxon_id, (3.0, min(8.0, remaining)), exclude=exclude
        )
        if data is None:
            break
        got_page = True
        try:
            total = int(data.get("total_results") or 0)
        except (TypeError, ValueError):
            total = 0
        batch = data.get("results") if isinstance(data.get("results"), list) else []
        rows.extend(batch)
        if not batch:
            exhausted = total == 0
            break
        if page * per_page >= total or page * per_page >= 10000:
            exhausted = True
            break
        if page == max_pages:
            # The caller asked for this many pages (the short-list quota is one
            # page). A successful page is complete even when the taxon has more.
            exhausted = True
            break
    return rows, total, exhausted and got_page


def _fetch_short_species_list(query, deadline):
    """One page per quota group, in parallel, so a cold request stays short.

    A group that has more species than its quota is still complete: the page is
    the top of that quota. Only a failed or timed-out call is retried, and an
    incomplete result is not cached.
    """
    buckets = {group["label"]: [] for group in SHORT_GROUPS}
    totals = {group["label"]: 0 for group in SHORT_GROUPS}
    pending = [(group, taxon_id) for group in SHORT_GROUPS for taxon_id in group["taxon_ids"]]

    def fetch_taxon(group, taxon_id):
        if time.monotonic() >= deadline:
            return group["label"], [], 0, False
        rows, total, done = _collect_species_rows(
            query,
            taxon_id,
            max(group["quota"], 30),
            1,
            deadline,
            exclude=group.get("exclude"),
        )
        return group["label"], rows, total, done

    for _attempt in range(2):
        if not pending or time.monotonic() >= deadline:
            break
        still_pending = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            futures = [_submit(pool, fetch_taxon, group, taxon_id) for group, taxon_id in pending]
            for (group, taxon_id), future in zip(pending, futures):
                try:
                    label, rows, total, done = future.result()
                except Exception:
                    app.logger.warning("species group failed for %s", taxon_id, exc_info=True)
                    label, rows, total, done = group["label"], [], 0, False
                if done:
                    buckets[label].extend(rows)
                    totals[label] += total
                else:
                    still_pending.append((group, taxon_id))
        pending = still_pending

    if pending or not any(buckets.values()):
        # A partial quota list is not usable. Prefer the curated list when this region has one.
        if query.get("curated_fallback"):
            payload = _curated_species_payload()
            payload["complete"] = True
            return payload
        return _empty_species()
    species = assemble_quota_list(
        {"label": group["label"], "quota": group["quota"], "rows": buckets[group["label"]]}
        for group in SHORT_GROUPS
    )
    return {
        "species": species,
        "available": sum(totals.values()),
        "complete": True,
        "source": "inaturalist",
    }


def _fetch_species_list(query, mode, deadline, on_progress):
    if mode == "short":
        payload = _fetch_short_species_list(query, deadline)
        on_progress(payload)
        return payload
    main_rows, main_total, main_done = _collect_species_rows(
        query,
        None,
        SPECIES_PAGE_SIZE,
        20,
        deadline,
    )
    if not main_rows and not main_done:
        payload = _curated_species_payload() if query.get("curated_fallback") else _empty_species()
        on_progress(payload)
        return payload
    on_progress({
        "species": _merge_species_rows(main_rows),
        "available": main_total,
        "complete": False,
        "source": "inaturalist",
    })
    extra_rows = []
    extra_total = 0
    supplements_done = True
    for taxon_id in SUPPLEMENT_TAXA:
        if time.monotonic() >= deadline:
            supplements_done = False
            break
        supplement_rows, supplement_total, supplement_done = _collect_species_rows(
            query,
            taxon_id,
            200,
            5,
            deadline,
        )
        if not supplement_done:
            supplements_done = False
        extra_rows.extend(supplement_rows)
        extra_total += supplement_total
    species = _merge_species_rows(main_rows + extra_rows)
    payload = {
        "species": species,
        "available": main_total + extra_total,
        "complete": bool(main_done and supplements_done),
        "source": "inaturalist",
    }
    on_progress(payload)
    return payload


def _cache_usable(cached, refresh_incomplete):
    """Incomplete iNaturalist lists are never reused. They made species_sent drift."""
    if not cached:
        return False
    if cached.get("complete"):
        return True
    if refresh_incomplete:
        return False
    return cached.get("source") in ("curated", "none")


def _should_cache_species(payload):
    source = payload.get("source")
    if source == "inaturalist" and not payload.get("complete"):
        return False
    return True


def load_species_list(query, mode, budget, refresh_incomplete=False, _retry=True):
    if not query:
        return _empty_species()
    key = (mode, query["key"])
    cached = _species_cache_get(key)
    if _cache_usable(cached, refresh_incomplete):
        return cached

    with _SPECIES_LOCK:
        event = _SPECIES_INFLIGHT.get(key)
        if event is None:
            event = threading.Event()
            _SPECIES_INFLIGHT[key] = event
            owner = True
        else:
            owner = False
    if not owner:
        end = time.monotonic() + budget
        while time.monotonic() < end:
            cached = _species_cache_get(key)
            if _cache_usable(cached, refresh_incomplete):
                return cached
            if event.wait(0.25):
                break
        cached = _species_cache_get(key)
        if _cache_usable(cached, refresh_incomplete):
            return cached
        with _SPECIES_LOCK:
            shared = _SPECIES_WAIT_RESULT.get(key)
        if shared and (shared.get("complete") or shared.get("source") in ("curated", "none")):
            return shared
        if refresh_incomplete and _retry and not (cached and cached.get("complete")):
            return load_species_list(query, mode, budget, refresh_incomplete=True, _retry=False)
        return shared or cached or _empty_species()

    def on_progress(payload):
        with _SPECIES_LOCK:
            _SPECIES_WAIT_RESULT[key] = payload
        if not _should_cache_species(payload):
            return
        if payload.get("complete") and payload.get("source") == "inaturalist":
            ttl = INAT_CACHE_TTL
        elif payload.get("source") == "none":
            ttl = INAT_ERROR_TTL
        else:
            ttl = 120
        _species_cache_put(key, payload, ttl)

    try:
        return _fetch_species_list(query, mode, time.monotonic() + budget, on_progress)
    except Exception:
        app.logger.warning("species list failed for %s", key, exc_info=True)
        payload = _curated_species_payload() if query.get("curated_fallback") else _empty_species()
        on_progress(payload)
        return payload
    finally:
        with _SPECIES_LOCK:
            _SPECIES_INFLIGHT.pop(key, None)
        event.set()


def prefetch_reference_limit():
    """How many Sea of Cortez reference photos to warm. FINFINDR_PREFETCH_REFS=0 disables it."""
    raw = (os.environ.get("FINFINDR_PREFETCH_REFS") or "").strip()
    if not raw:
        return 30
    if raw.lower() in ("0", "false", "off", "no"):
        return 0
    try:
        return min(80, max(0, int(raw)))
    except ValueError:
        return 24


def _prefetch_reference_photos(species):
    """Cache taxon photos for the common local species so the reference check is not waiting on iNaturalist."""
    limit = prefetch_reference_limit()
    if limit <= 0:
        return
    names = []
    for item in species or []:
        name = (item.get("scientific") or "").strip()
        if name and name not in names:
            names.append(name)
        if len(names) >= limit:
            break
    for name in names:
        try:
            fetch_reference_photos(name, None, None)
        except Exception:
            app.logger.warning("reference prefetch failed for %s", name)


def _prefetch_species_lists():
    """Warm short lists only. Full mode stays on demand. Failures never propagate."""
    try:
        # Spread gunicorn workers so they do not stampede iNaturalist together.
        time.sleep(random.uniform(0.0, 0.5))
        lock_file = None
        try:
            lock_path = os.environ.get("FINFINDR_PREFETCH_LOCK", "/tmp/finfindr-species-prefetch.lock")
            lock_file = open(lock_path, "a")
            fcntl.flock(lock_file, fcntl.LOCK_EX)
        except OSError:
            app.logger.warning("species prefetch lock unavailable; warming without it")
        named = [region for region in REGIONS if region["id"] not in ("other", "my-location")]
        if (os.environ.get("FINFINDR_PREFETCH_ALL") or "").strip() != "1":
            named = [region for region in named if region["id"] == "sea-of-cortez"]
        named.sort(key=lambda region: 0 if region["id"] == "sea-of-cortez" else 1)
        for region in named:
            query = species_query_for(region, None, None)
            try:
                payload = load_species_list(query, "short", 40, refresh_incomplete=True)
                if region["id"] == "sea-of-cortez":
                    _prefetch_reference_photos(payload.get("species") or [])
            except Exception:
                app.logger.warning("species prefetch failed for %s", region["id"], exc_info=True)
            time.sleep(0.2)
    except Exception:
        app.logger.warning("species prefetch stopped", exc_info=True)
    finally:
        if lock_file is not None:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
                lock_file.close()
            except OSError:
                pass


_prefetch_guard = threading.Lock()
_prefetch_pid = None


def _start_species_prefetch():
    """Start one background warm-up per process. Safe after a gunicorn fork."""
    global _prefetch_pid
    if os.environ.get("FINFINDR_PREFETCH", "1") != "1":
        return False
    pid = os.getpid()
    with _prefetch_guard:
        if _prefetch_pid == pid:
            return False
        _prefetch_pid = pid
    threading.Thread(
        target=_prefetch_species_lists,
        name="finfindr-species-prefetch",
        daemon=True,
    ).start()
    return True


def _safe_model_name(name):
    return bool(name) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,64}", name))


def resolve_model(raw=None, debug=False):
    """Env XAI_MODEL overrides the flagship. A form value counts only while debug is on."""
    if debug:
        candidate = (raw or "").strip()
        if _safe_model_name(candidate):
            return candidate
    env = (os.environ.get("XAI_MODEL") or "").strip()
    if _safe_model_name(env):
        return env
    return DEFAULT_XAI_MODEL


def _vision_payload(jpeg_bytes, prompt, model, extra_images=None, extra_detail="low"):
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    data_url = f"data:image/jpeg;base64,{b64}"
    content = [{"type": "input_image", "image_url": data_url, "detail": "high"}]
    for image_url in extra_images or []:
        if image_url:
            content.append({"type": "input_image", "image_url": image_url, "detail": extra_detail})
    content.append({"type": "input_text", "text": prompt})
    return {
        "model": model,
        "temperature": XAI_TEMPERATURE,
        "seed": resolve_seed(),
        "input": [{"role": "user", "content": content}],
    }


def resolve_seed():
    """XAI_SEED overrides 0. The responses API accepts seed for best-effort determinism."""
    raw = (os.environ.get("XAI_SEED") or "").strip()
    if not raw:
        return XAI_SEED
    try:
        return int(raw)
    except ValueError:
        return XAI_SEED


def _extract_text(data):
    text = ""
    if isinstance(data, dict) and data.get("output"):
        for item in data["output"]:
            if item.get("type") == "message":
                for content in item.get("content", []):
                    if content.get("type") == "output_text":
                        text += content.get("text", "")
    if not text and isinstance(data, dict) and "choices" in data:
        text = data["choices"][0].get("message", {}).get("content", "")
    return text


def _prompt_tokens(data, prompt):
    usage = data.get("usage") if isinstance(data, dict) else None
    if isinstance(usage, dict):
        for key in ("input_tokens", "prompt_tokens"):
            value = usage.get(key)
            if isinstance(value, bool):
                continue
            if isinstance(value, int) and value >= 0:
                return value, "usage"
            if isinstance(value, float) and value >= 0:
                return int(value), "usage"
    return estimate_text_tokens(prompt), "estimate"


def _env_seconds(name, default, low, high):
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        return float(default)
    return min(float(high), max(float(low), value))


def _parse_model_list(raw):
    """Comma-separated model names. Empty when nothing in the string is usable."""
    chosen = []
    for part in (raw or "").split(","):
        name = part.strip()
        if _safe_model_name(name) and name not in chosen:
            chosen.append(name)
    return chosen[:2]


def configured_models(requested=None, debug=False, models_field=None):
    """The models that identify every photo.

    XAI_MODELS defaults to grok-4,grok-4.7. They run together. XAI_MODEL, or a
    debug form value, runs that one model instead. With debug=1, `models` is a
    comma-separated alias for that switch. XAI_FALLBACK_AFTER is unused.

    FF-47: with the Anthropic provider flag on, exactly one Claude model runs
    (FINFINDR_CLAUDE_MODEL); the grok-4 / grok-4.7 pair and any debug model are not used.
    """
    if anthropic_enabled():
        return [anthropic_model_for_call()]
    if debug:
        chosen = _parse_model_list(models_field)
        if chosen:
            return chosen
        candidate = (requested or "").strip()
        if _safe_model_name(candidate):
            return [candidate]
    # XAI_MODEL used to mean "the one model". On staging it is grok-4.7, which
    # is the slow model in the pair, not a reason to drop grok-4.
    if not (os.environ.get("XAI_MODELS") or "").strip():
        single = (os.environ.get("XAI_MODEL") or "").strip()
        if _safe_model_name(single) and single != "grok-4":
            return ["grok-4", single]
        if _safe_model_name(single):
            return ["grok-4", "grok-4.7"]
    raw = os.environ.get("XAI_MODELS", "grok-4,grok-4.7")
    models = []
    for part in raw.split(","):
        name = part.strip()
        if _safe_model_name(name) and name not in models:
            models.append(name)
    return models[:2] or ["grok-4", "grok-4.7"]


def _identification_meta(mode, sent, available, truncated, source, list_ms, model_ms, tokens, token_source, model, image_px, fallback_used=False, attempts=None, verify_used=False, verify_ms=0, reference_fetch_ms=0, total_ms=None, verify_skipped="", list_wait_s=0, waited_out=False):
    return {
        "species_list_mode": mode,
        "species_sent": sent,
        "species_available": available,
        "species_truncated": bool(truncated),
        "list_source": source,
        "prompt_tokens": tokens,
        "prompt_tokens_source": token_source,
        "list_fetch_ms": int(list_ms),
        "list_wait_s": list_wait_s,
        "waited_out": bool(waited_out),
        "model_call_ms": int(model_ms),
        "model": model,
        "image_px": image_px,
        "fallback_used": bool(fallback_used),
        "attempts": attempts or [],
        "verify_used": bool(verify_used),
        "verify_skipped": verify_skipped or "",
        "verify_ms": int(verify_ms),
        "reference_fetch_ms": int(reference_fetch_ms),
        "total_ms": int(total_ms) if total_ms is not None else None,
    }


def _log_identification(region_id, meta):
    line = (
        "identify region=%s list_mode=%s species_sent=%s species_available=%s "
        "prompt_tokens=%s prompt_tokens_source=%s list_fetch_ms=%s model_call_ms=%s "
        "list_source=%s truncated=%s model=%s image_px=%s fallback_used=%s attempts=%s "
        "verify_used=%s verify_skipped=%s verify_ms=%s verify_success_rate=%s"
    )
    args = [
        region_id,
        meta["species_list_mode"],
        meta["species_sent"],
        meta["species_available"],
        meta["prompt_tokens"],
        meta["prompt_tokens_source"],
        meta["list_fetch_ms"],
        meta["model_call_ms"],
        meta["list_source"],
        meta["species_truncated"],
        meta.get("model"),
        meta.get("image_px"),
        meta.get("fallback_used"),
        meta.get("attempts"),
        meta.get("verify_used"),
        meta.get("verify_skipped"),
        meta.get("verify_ms"),
        meta.get("verify_success_rate"),
    ]
    if meta.get("timeout_unsure"):
        line += " timeout_unsure=%s"
        args.append(True)
    app.logger.info(line, *args)



# Log-only model-call timing (always on). Does not change the request body, timeouts,
# retries, or prompts. headers_ms is requests.Response.elapsed: send → response
# headers received. The xAI call is not streamed; true body-TTFB is not measured,
# because enabling stream=True would change client timeout/read behaviour.
_CALL_TIMING = contextvars.ContextVar("finfindr_call_timing", default=None)
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._+:-]{1,200}$")
_REQUEST_ID_HEADERS = ("x-request-id", "request-id", "x-openai-request-id")


def _jpeg_pixel_size(jpeg_bytes):
    """WxH of the JPEG actually sent, or '' if it cannot be read."""
    if not jpeg_bytes:
        return ""
    try:
        with Image.open(BytesIO(jpeg_bytes)) as img:
            width, height = img.size
        return f"{width}x{height}"
    except Exception:
        return ""


def _image_b64_len(jpeg_bytes):
    return len(base64.b64encode(jpeg_bytes or b""))


def _new_call_timing(jpeg_bytes, model="", role=""):
    return {
        "role": role or "",
        "model": model or "",
        "ms": None,
        "headers_ms": None,
        "headers_arrived": False,
        "response_bytes_arrived": False,
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "request_id": None,
        "jpeg_bytes_sent": len(jpeg_bytes or b""),
        "image_b64_len": _image_b64_len(jpeg_bytes),
        "image_px": _jpeg_pixel_size(jpeg_bytes),
        "http_tries": 0,
    }


def _safe_request_id(value, api_key=""):
    """Provider request id only. Never an Authorization value, API key, or token."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 200:
        return None
    if text.lower().startswith("bearer "):
        return None
    if "authorization" in text.lower():
        return None
    key = api_key or ""
    if key and key in text:
        return None
    if not _REQUEST_ID_RE.match(text):
        return None
    return text


def _request_id_from_headers(resp, api_key=""):
    headers = getattr(resp, "headers", None)
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if getter is None:
        return None
    for name in _REQUEST_ID_HEADERS:
        try:
            raw = getter(name)
        except Exception:
            raw = None
        rid = _safe_request_id(raw, api_key)
        if rid:
            return rid
    return None


def _usage_int(usage, *keys):
    if not isinstance(usage, dict):
        return None
    for key in keys:
        value = usage.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value >= 0:
            return value
        if isinstance(value, float) and value >= 0:
            return int(value)
    return None


def _usage_tokens_from_data(data):
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None, None, None
    prompt = _usage_int(usage, "input_tokens", "prompt_tokens")
    completion = _usage_int(usage, "output_tokens", "completion_tokens")
    reasoning = _usage_int(usage, "reasoning_tokens")
    if reasoning is None:
        for details_key in ("output_tokens_details", "completion_tokens_details", "reasoning_tokens_details"):
            details = usage.get(details_key)
            reasoning = _usage_int(details, "reasoning_tokens") if isinstance(details, dict) else None
            if reasoning is not None:
                break
    return prompt, completion, reasoning


def _apply_headers_timing(progress, resp, api_key=""):
    progress["headers_arrived"] = True
    if progress.get("headers_ms") is None:
        elapsed = getattr(resp, "elapsed", None)
        if elapsed is not None:
            try:
                progress["headers_ms"] = int(round(elapsed.total_seconds() * 1000))
            except Exception:
                pass
    if not progress.get("request_id"):
        rid = _request_id_from_headers(resp, api_key)
        if rid:
            progress["request_id"] = rid


def _headers_timing_hook(progress, api_key=""):
    """requests response hook: runs after headers, before the body is consumed."""
    def hook(resp, *args, **kwargs):
        try:
            _apply_headers_timing(progress, resp, api_key)
        except Exception:
            pass
        return resp
    return hook


def _mark_response_bytes(progress, resp, data=None):
    if data is not None:
        progress["response_bytes_arrived"] = True
        return
    try:
        content = getattr(resp, "content", None)
        if content is not None:
            progress["response_bytes_arrived"] = len(content) > 0
            return
    except Exception:
        pass
    try:
        text = getattr(resp, "text", None)
        if text is not None:
            progress["response_bytes_arrived"] = len(text) > 0
            return
    except Exception:
        pass


def _apply_body_timing(progress, resp, data=None, api_key=""):
    _mark_response_bytes(progress, resp, data)
    prompt, completion, reasoning = _usage_tokens_from_data(data)
    if prompt is not None:
        progress["prompt_tokens"] = prompt
    if completion is not None:
        progress["completion_tokens"] = completion
    if reasoning is not None:
        progress["reasoning_tokens"] = reasoning
    if not progress.get("request_id") and isinstance(data, dict):
        rid = _safe_request_id(data.get("id"), api_key)
        if rid:
            progress["request_id"] = rid


def _public_call_timing(timing):
    """Safe subset only: no headers, no auth, no keys."""
    src = timing or {}
    out = {
        "role": src.get("role") or "",
        "model": src.get("model") or "",
        "ms": int(src["ms"]) if src.get("ms") is not None else None,
        "headers_ms": src.get("headers_ms") if isinstance(src.get("headers_ms"), int) else None,
        "headers_arrived": bool(src.get("headers_arrived")),
        "response_bytes_arrived": bool(src.get("response_bytes_arrived")),
        "prompt_tokens": src.get("prompt_tokens"),
        "completion_tokens": src.get("completion_tokens"),
        "reasoning_tokens": src.get("reasoning_tokens"),
        "request_id": src.get("request_id"),
        "jpeg_bytes_sent": src.get("jpeg_bytes_sent"),
        "image_b64_len": src.get("image_b64_len"),
        "image_px": src.get("image_px") or "",
        "http_tries": int(src.get("http_tries") or 0),
    }
    if src.get("error"):
        out["error"] = src["error"]
    if src.get("cached"):
        out["cached"] = True
    if src.get("role") == GROUP_ROUTER_ROLE and "router_status" in src:
        # FF-41 try 2: router status and id, only on the router entry.
        out["router_status"] = src.get("router_status")
        out["router_id"] = src.get("router_id")
    return out


def recorded_call_timing():
    bucket = _CALL_TIMING.get()
    if not bucket:
        return []
    with bucket["lock"]:
        return [dict(item) for item in bucket["calls"]]


def _append_call_timing(timing):
    bucket = _CALL_TIMING.get()
    if not bucket:
        return
    item = _public_call_timing(timing)
    with bucket["lock"]:
        if item.get("role") == GROUP_ROUTER_ROLE and any(
            call.get("role") == GROUP_ROUTER_ROLE for call in bucket["calls"]
        ):
            # FF-41 try 2: the router was already recorded (hard timeout); drop the late finish.
            return
        bucket["calls"].append(item)


def _attempt_record(model, elapsed_ms, ok, error=None, timing=None):
    record = {"model": model, "ms": int(elapsed_ms), "ok": bool(ok)}
    if error:
        record["error"] = error
    if timing:
        record["timing"] = _public_call_timing(timing)
    return record


def _call_vision_model_once(jpeg_bytes, prompt, model, timeout, api_key, extra_images=None, extra_detail="low", progress=None, role=""):
    """One HTTP attempt. A 429 is retried with backoff. It never becomes a 502."""
    if anthropic_enabled():
        return _call_anthropic_once(
            jpeg_bytes, prompt, model, timeout, extra_images=extra_images, progress=progress, role=role,
        )
    started = time.perf_counter()
    payload = _vision_payload(jpeg_bytes, prompt, model, extra_images, extra_detail=extra_detail)
    timing = progress if progress is not None else _new_call_timing(jpeg_bytes, model, role)
    timing["model"] = model or ""
    if role:
        timing["role"] = role
    resp = None

    def finish(result):
        timing["ms"] = result.get("ms")
        timing["model"] = result.get("model") or model or ""
        if not result.get("ok"):
            timing["error"] = result.get("error") or "failed"
        else:
            timing.pop("error", None)
        result["timing"] = _public_call_timing(timing)
        return result

    for attempt in range(1, 4):
        timing["http_tries"] = attempt
        timing["headers_arrived"] = False
        timing["response_bytes_arrived"] = False
        timing["headers_ms"] = None
        timing["request_id"] = None
        _bump_stat("external_calls")
        try:
            resp = http.post(
                "https://api.x.ai/v1/responses",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=max(1.0, timeout),
                hooks={"response": [_headers_timing_hook(timing, api_key)]},
            )
        except requests.Timeout:
            elapsed = int(round((time.perf_counter() - started) * 1000))
            app.logger.warning("xAI timeout model=%s after %sms", model, elapsed)
            return finish({"ok": False, "retryable": True, "model": model, "ms": elapsed, "error": "timeout", "status": 504})
        except requests.RequestException as exc:
            elapsed = int(round((time.perf_counter() - started) * 1000))
            app.logger.warning("xAI connection error model=%s: %s", model, exc)
            return finish({"ok": False, "retryable": True, "model": model, "ms": elapsed, "error": "connection", "status": 502})
        try:
            _apply_headers_timing(timing, resp, api_key)
        except Exception:
            pass
        if resp.status_code == 429 and attempt < 3:
            try:
                _apply_body_timing(timing, resp, api_key=api_key)
            except Exception:
                pass
            delay = _retry_after_seconds(resp, attempt) + random.uniform(0.0, 0.25)
            app.logger.warning("xAI 429 model=%s; retrying in %.2fs", model, delay)
            time.sleep(min(delay, 2.0))
            continue
        break
    elapsed = int(round((time.perf_counter() - started) * 1000))
    if resp is not None and resp.status_code == 429:
        try:
            _apply_body_timing(timing, resp, api_key=api_key)
        except Exception:
            pass
        app.logger.error("xAI 429 model=%s after retries", model)
        return finish({"ok": False, "retryable": True, "model": model, "ms": elapsed, "error": "rate_limited", "status": 200})
    if resp.status_code >= 500:
        try:
            _apply_body_timing(timing, resp, api_key=api_key)
        except Exception:
            pass
        app.logger.error("xAI HTTP %s model=%s: %s", resp.status_code, model, resp.text[:500])
        return finish({"ok": False, "retryable": True, "model": model, "ms": elapsed, "error": f"http_{resp.status_code}", "status": 502})
    if not resp.ok:
        try:
            _apply_body_timing(timing, resp, api_key=api_key)
        except Exception:
            pass
        app.logger.error("xAI HTTP %s model=%s: %s", resp.status_code, model, resp.text[:500])
        return finish({"ok": False, "retryable": False, "model": model, "ms": elapsed, "error": f"http_{resp.status_code}", "status": 502})
    try:
        data = resp.json()
    except ValueError:
        try:
            _apply_body_timing(timing, resp, api_key=api_key)
        except Exception:
            pass
        app.logger.warning("xAI invalid JSON model=%s", model)
        return finish({"ok": False, "retryable": True, "model": model, "ms": elapsed, "error": "invalid_json", "status": 502})
    try:
        _apply_body_timing(timing, resp, data, api_key)
    except Exception:
        pass
    return finish({"ok": True, "retryable": False, "model": model, "ms": elapsed, "data": data, "status": 200})


# --- FF-47 (attempted change, default OFF): Anthropic Claude as the identification provider ---
# FINFINDR_ANTHROPIC=1, or ANTHROPIC=1 in the X-FinFindr-Eval-Flags header of an authorised
# eval request, sends every model call of that request to one Claude model through the
# Anthropic Messages API instead of xAI. The prompt text is unchanged. Off means nothing here
# runs: no key is read, no ledger is touched, and the request is byte-identical to the base.
# The key is read from ANTHROPIC_API_KEY at call time only. It is never logged, never put in
# meta, and never sent anywhere but the x-api-key header of api.anthropic.com.
ANTHROPIC_FLAG = "FINFINDR_ANTHROPIC"
ANTHROPIC_MODEL_ENV = "FINFINDR_CLAUDE_MODEL"
ANTHROPIC_KEY_ENV = "ANTHROPIC_API_KEY"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
# The version string shown in Anthropic's vision guide (fetched 3 Dec 2026). Unverified against
# a real call; FINFINDR_ANTHROPIC_VERSION overrides it without a code change.
ANTHROPIC_VERSION_DEFAULT = "2026-10-21"
ANTHROPIC_DEFAULT_MODEL = "claude-sonnet-5-5"
# USD per million tokens (input, output), Anthropic pricing page fetched 3 Dec 2026.
ANTHROPIC_PRICES = {
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
}
ANTHROPIC_MAX_TOKENS_DEFAULT = 16384
ANTHROPIC_SPEND_CAP_DEFAULT = 19.0
ANTHROPIC_SPEND_CAP_CEILING = 20.0
ANTHROPIC_CACHE_PREFIX = "anthropic:"
# Claude 4.7+ tokenizers produce about 30% more text tokens than chars/4 suggests (pricing FAQ).
ANTHROPIC_TEXT_TOKEN_FACTOR = 1.3
ANTHROPIC_EXTRA_IMAGE_TOKENS = 1600
_ANTHROPIC_LEDGER_LOCK = threading.Lock()
_ANTHROPIC_RESERVED = {}
_ANTHROPIC_ERROR_TYPE = re.compile(r"^[a-z_]{1,40}$")


def anthropic_enabled():
    """FINFINDR_ANTHROPIC=1 routes identification to Claude. Default OFF.

    This is a design change (attempted change, not measured). An authorised eval request may
    set it for one request through the eval flag header (see EVAL_OVERRIDE_FLAGS).
    """
    forced = _eval_forced(ANTHROPIC_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(ANTHROPIC_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def anthropic_model_setting():
    """The configured Claude model name (may be outside the allowlist; the call then refuses)."""
    raw = (os.environ.get(ANTHROPIC_MODEL_ENV) or "").strip()
    if not raw:
        return ANTHROPIC_DEFAULT_MODEL
    return raw if _safe_model_name(raw) else "claude-model-invalid"


def anthropic_model_for_call():
    return anthropic_model_setting()


def anthropic_model_allowed(model):
    return model in ANTHROPIC_PRICES


def anthropic_version():
    raw = (os.environ.get("FINFINDR_ANTHROPIC_VERSION") or "").strip()
    return raw if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw) else ANTHROPIC_VERSION_DEFAULT


def anthropic_max_tokens():
    raw = (os.environ.get("FINFINDR_ANTHROPIC_MAX_TOKENS") or "").strip()
    try:
        value = int(raw) if raw else ANTHROPIC_MAX_TOKENS_DEFAULT
    except ValueError:
        value = ANTHROPIC_MAX_TOKENS_DEFAULT
    return min(32000, max(1024, value))


def anthropic_spend_cap_usd():
    """Per-run estimated spend cap. Default $19, never above $20."""
    raw = (os.environ.get("FINFINDR_ANTHROPIC_SPEND_CAP_USD") or "").strip()
    try:
        value = float(raw) if raw else ANTHROPIC_SPEND_CAP_DEFAULT
    except ValueError:
        value = ANTHROPIC_SPEND_CAP_DEFAULT
    if value != value:  # NaN
        value = ANTHROPIC_SPEND_CAP_DEFAULT
    return min(ANTHROPIC_SPEND_CAP_CEILING, max(0.0, value))


def anthropic_run_id():
    raw = (os.environ.get("FINFINDR_ANTHROPIC_RUN_ID") or "").strip()
    return raw if re.fullmatch(r"[A-Za-z0-9_-]{1,40}", raw) else "default"


def _anthropic_key():
    """Read at call time. The value never leaves this module except in the x-api-key header."""
    return (os.environ.get(ANTHROPIC_KEY_ENV) or "").strip()


def _anthropic_ledger_path():
    return os.path.join(cache_dir(), "anthropic-spend-" + anthropic_run_id() + ".json")


def _anthropic_ledger_read():
    try:
        with open(_anthropic_ledger_path(), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {"usd": 0.0, "calls": 0}
    if not isinstance(data, dict):
        return {"usd": 0.0, "calls": 0}
    try:
        usd = float(data.get("usd") or 0.0)
    except (TypeError, ValueError):
        usd = 0.0
    try:
        calls = int(data.get("calls") or 0)
    except (TypeError, ValueError):
        calls = 0
    return {"usd": max(0.0, usd), "calls": max(0, calls)}


def _anthropic_ledger_write(ledger):
    path = _anthropic_ledger_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump({"usd": round(ledger["usd"], 6), "calls": ledger["calls"]}, handle)
    os.replace(temporary, path)


def anthropic_spent_usd():
    with _ANTHROPIC_LEDGER_LOCK:
        return _anthropic_ledger_read()["usd"]


def _anthropic_visual_tokens(jpeg_bytes):
    """Anthropic's published rule: ceil(w/28) * ceil(h/28), high-resolution tier caps applied."""
    px = _jpeg_pixel_size(jpeg_bytes)
    try:
        width, height = (int(part) for part in px.split("x"))
    except (ValueError, AttributeError):
        return 4784
    longest = max(width, height, 1)
    if longest > 2576:
        scale = 2576.0 / longest
        width, height = max(1, int(width * scale)), max(1, int(height * scale))
    tokens = math.ceil(width / 28.0) * math.ceil(height / 28.0)
    return min(tokens, 4784)


def anthropic_call_reserve_usd(model, jpeg_bytes, prompt, extra_images=None):
    """Worst-case estimate for one call: estimated input plus max_tokens of output."""
    price_in, price_out = ANTHROPIC_PRICES.get(model, (0.0, 0.0))
    text_tokens = int(math.ceil(estimate_text_tokens(prompt or "") * ANTHROPIC_TEXT_TOKEN_FACTOR))
    image_tokens = _anthropic_visual_tokens(jpeg_bytes)
    image_tokens += ANTHROPIC_EXTRA_IMAGE_TOKENS * len([u for u in (extra_images or []) if u])
    return (text_tokens + image_tokens) * price_in / 1e6 + anthropic_max_tokens() * price_out / 1e6


def anthropic_usage_cost_usd(model, input_tokens, output_tokens):
    price_in, price_out = ANTHROPIC_PRICES.get(model, (0.0, 0.0))
    return (input_tokens or 0) * price_in / 1e6 + (output_tokens or 0) * price_out / 1e6


def _anthropic_reserve(model, reserve):
    """Hold the worst case before the call. False when the run cap would be passed."""
    token = uuid.uuid4().hex
    with _ANTHROPIC_LEDGER_LOCK:
        spent = _anthropic_ledger_read()["usd"]
        held = sum(_ANTHROPIC_RESERVED.values())
        if spent + held + reserve > anthropic_spend_cap_usd() + 1e-9:
            return None
        _ANTHROPIC_RESERVED[token] = reserve
    return token


def _anthropic_settle(token, charge):
    """Release the hold and add what the call is counted as costing."""
    with _ANTHROPIC_LEDGER_LOCK:
        _ANTHROPIC_RESERVED.pop(token, None)
        ledger = _anthropic_ledger_read()
        ledger["usd"] += max(0.0, float(charge or 0.0))
        ledger["calls"] += 1
        try:
            _anthropic_ledger_write(ledger)
        except OSError:
            app.logger.warning("anthropic spend ledger write failed")


def anthropic_meta():
    """Plain values only. Never the key."""
    model = anthropic_model_for_call()
    return {
        "provider": "anthropic",
        "model": model,
        "model_allowed": anthropic_model_allowed(model),
        "key_present": bool(_anthropic_key()),
        "anthropic_version": anthropic_version(),
        "max_tokens": anthropic_max_tokens(),
        "thinking": "model_default",
        "temperature_sent": False,
        "run_id": anthropic_run_id(),
        "spend_cap_usd": anthropic_spend_cap_usd(),
        "spend_usd_estimate": round(anthropic_spent_usd(), 4),
    }


def _anthropic_image_block(image_url):
    """Reference photo for the Messages API. https URLs and base64 data URLs only."""
    if not isinstance(image_url, str) or not image_url:
        return None
    if image_url.startswith("https://"):
        return {"type": "image", "source": {"type": "url", "url": image_url}}
    match = re.match(r"^data:(image/(?:jpeg|png|gif|webp));base64,(.+)$", image_url, re.S)
    if match:
        return {"type": "image", "source": {"type": "base64", "media_type": match.group(1), "data": match.group(2)}}
    return None


def _anthropic_payload(jpeg_bytes, prompt, model, extra_images=None):
    """Image first, then the unchanged FinFindr prompt. No temperature or seed is sent."""
    content = [{
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(jpeg_bytes or b"").decode("ascii")},
    }]
    for image_url in extra_images or []:
        block = _anthropic_image_block(image_url)
        if block:
            content.append(block)
    content.append({"type": "text", "text": prompt or ""})
    return {
        "model": model,
        "max_tokens": anthropic_max_tokens(),
        "messages": [{"role": "user", "content": content}],
    }


def _anthropic_error_type(resp):
    try:
        data = resp.json()
    except Exception:
        return ""
    err = data.get("error") if isinstance(data, dict) else None
    kind = err.get("type") if isinstance(err, dict) else ""
    return kind if isinstance(kind, str) and _ANTHROPIC_ERROR_TYPE.match(kind) else ""


def _anthropic_to_responses_shape(data):
    """Messages API reply -> the Responses-API shape the rest of the app already reads.

    Only 'text' blocks are kept; thinking blocks are dropped. Usage keeps Anthropic's
    input/output counts (thinking is billed inside output_tokens).
    """
    text = ""
    for block in data.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            text += block.get("text") or ""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    out = {
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
        "usage": {},
        "provider": "anthropic",
    }
    for key in ("input_tokens", "output_tokens"):
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            out["usage"][key] = value
    rid = data.get("id")
    if isinstance(rid, str):
        out["id"] = rid
    stop = data.get("stop_reason")
    if isinstance(stop, str) and _ANTHROPIC_ERROR_TYPE.match(stop):
        out["stop_reason"] = stop
    return out, text


def _call_anthropic_once(jpeg_bytes, prompt, model, timeout, extra_images=None, progress=None, role=""):
    """One Claude attempt. Every failure is retryable, so the app answers 'unsure', never a name."""
    started = time.perf_counter()
    timing = progress if progress is not None else _new_call_timing(jpeg_bytes, model, role)
    timing["model"] = model or ""
    if role:
        timing["role"] = role

    def finish(result):
        timing["ms"] = result.get("ms")
        timing["model"] = result.get("model") or model or ""
        if not result.get("ok"):
            timing["error"] = result.get("error") or "failed"
        else:
            timing.pop("error", None)
        result["timing"] = _public_call_timing(timing)
        return result

    def refuse(error):
        elapsed = int(round((time.perf_counter() - started) * 1000))
        return finish({"ok": False, "retryable": True, "model": model, "ms": elapsed, "error": error, "status": 200})

    if not anthropic_model_allowed(model):
        app.logger.error("anthropic refused reason=model_not_allowed model=%s", model)
        return refuse("model_not_allowed")
    api_key = _anthropic_key()
    if not api_key:
        app.logger.error("anthropic refused reason=no_api_key (%s is not set)", ANTHROPIC_KEY_ENV)
        return refuse("no_api_key")
    reserve = anthropic_call_reserve_usd(model, jpeg_bytes, prompt, extra_images)
    hold = _anthropic_reserve(model, reserve)
    if hold is None:
        app.logger.error(
            "anthropic refused reason=spend_cap run_id=%s cap_usd=%.2f", anthropic_run_id(), anthropic_spend_cap_usd(),
        )
        return refuse("spend_cap")

    payload = _anthropic_payload(jpeg_bytes, prompt, model, extra_images)
    headers = {"x-api-key": api_key, "anthropic-version": anthropic_version(), "content-type": "application/json"}
    charge = reserve  # a call that never answers is counted at its worst case
    resp = None
    try:
        for attempt in range(1, 4):
            timing["http_tries"] = attempt
            timing["headers_arrived"] = False
            timing["response_bytes_arrived"] = False
            timing["headers_ms"] = None
            timing["request_id"] = None
            _bump_stat("external_calls")
            try:
                resp = http.post(
                    ANTHROPIC_URL,
                    headers=headers,
                    json=payload,
                    timeout=max(1.0, timeout),
                    hooks={"response": [_headers_timing_hook(timing, api_key)]},
                )
            except requests.Timeout:
                elapsed = int(round((time.perf_counter() - started) * 1000))
                app.logger.warning("anthropic timeout model=%s after %sms", model, elapsed)
                return finish({"ok": False, "retryable": True, "model": model, "ms": elapsed, "error": "timeout", "status": 504})
            except requests.RequestException as exc:
                elapsed = int(round((time.perf_counter() - started) * 1000))
                app.logger.warning("anthropic connection error model=%s: %s", model, type(exc).__name__)
                return finish({"ok": False, "retryable": True, "model": model, "ms": elapsed, "error": "connection", "status": 502})
            try:
                _apply_headers_timing(timing, resp, api_key)
            except Exception:
                pass
            if resp.status_code in (429, 529) and attempt < 3:
                delay = _retry_after_seconds(resp, attempt) + random.uniform(0.0, 0.25)
                app.logger.warning("anthropic HTTP %s model=%s; retrying in %.2fs", resp.status_code, model, delay)
                time.sleep(min(delay, 2.0))
                continue
            break
        elapsed = int(round((time.perf_counter() - started) * 1000))
        if not resp.ok:
            charge = 0.0  # an error reply carries no generation
            kind = _anthropic_error_type(resp)
            app.logger.error("anthropic HTTP %s model=%s type=%s", resp.status_code, model, kind or "unknown")
            error = "rate_limited" if resp.status_code == 429 else f"http_{resp.status_code}"
            return finish({"ok": False, "retryable": True, "model": model, "ms": elapsed, "error": error, "status": 200})
        try:
            raw = resp.json()
        except ValueError:
            raw = None
        if not isinstance(raw, dict):
            app.logger.warning("anthropic invalid JSON model=%s", model)
            return finish({"ok": False, "retryable": True, "model": model, "ms": elapsed, "error": "invalid_json", "status": 502})
        data, text = _anthropic_to_responses_shape(raw)
        usage = data.get("usage") or {}
        if "input_tokens" in usage and "output_tokens" in usage:
            charge = anthropic_usage_cost_usd(model, usage["input_tokens"], usage["output_tokens"])
        try:
            _apply_body_timing(timing, resp, data, api_key)
        except Exception:
            pass
        if not text.strip():
            app.logger.warning("anthropic empty reply model=%s stop_reason=%s", model, data.get("stop_reason") or "")
            return finish({"ok": False, "retryable": True, "model": model, "ms": elapsed, "error": "empty_reply", "status": 200})
        return finish({"ok": True, "retryable": False, "model": model, "ms": elapsed, "data": data, "status": 200})
    finally:
        _anthropic_settle(hold, charge)


_MODEL_CACHE = {}
_MODEL_CACHE_LOCK = threading.Lock()
MODEL_CACHE_TTL = 6 * 60 * 60


def model_cache_enabled():
    """FINFINDR_MODEL_CACHE=0 turns off the image-hash cache. Default is on."""
    return (os.environ.get("FINFINDR_MODEL_CACHE", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _model_cache_key(jpeg_bytes, prompt, model, extra_images):
    digest = hashlib.sha256()
    digest.update(jpeg_bytes or b"")
    digest.update(b"|")
    digest.update((model or "").encode())
    digest.update(b"|")
    digest.update(str(XAI_TEMPERATURE).encode())
    digest.update(b"|")
    digest.update(str(resolve_seed()).encode())
    for image in extra_images or []:
        digest.update(b"|")
        digest.update((image or "").encode())
    digest.update(b"|")
    digest.update((prompt or "").encode())
    return digest.hexdigest()


def clear_model_cache():
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()
    try:
        path = os.path.join(cache_dir(), "model.json")
        if os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass


def _model_cache_get(key):
    now = time.monotonic()
    with _MODEL_CACHE_LOCK:
        hit = _MODEL_CACHE.get(key)
        if hit and hit[0] > now:
            return hit[1]
        _MODEL_CACHE.pop(key, None)
    persisted = _disk_cache_get("model", key)
    if not isinstance(persisted, dict) or not persisted.get("ok"):
        return None
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE[key] = (time.monotonic() + 60, persisted)
    return persisted


def _model_cache_put(key, result):
    if not isinstance(result, dict) or not result.get("ok"):
        return
    with _MODEL_CACHE_LOCK:
        if len(_MODEL_CACHE) > 128 and key not in _MODEL_CACHE:
            _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = (time.monotonic() + MODEL_CACHE_TTL, result)
    _disk_cache_put("model", key, result, MODEL_CACHE_TTL)


def _call_vision_model(jpeg_bytes, prompt, model, timeout, api_key, extra_images=None, extra_detail="low", use_cache=True, role=""):
    """One model attempt, stopped when the wall clock runs out even if the socket keeps trickling."""
    if anthropic_enabled():
        # FF-47: every model call in this request goes to the one configured Claude model.
        # The provider is part of the cache key, so a grok reply is never replayed as Claude.
        model = anthropic_model_for_call()
        cache_key = _model_cache_key(jpeg_bytes, prompt, ANTHROPIC_CACHE_PREFIX + model, extra_images)
    else:
        cache_key = _model_cache_key(jpeg_bytes, prompt, model, extra_images)
    if use_cache and model_cache_enabled():
        cached = _model_cache_get(cache_key)
        if cached is not None:
            replay = dict(cached)
            replay["cached"] = True
            timing = dict(replay.get("timing") or _new_call_timing(jpeg_bytes, model, role))
            timing["cached"] = True
            timing["model"] = model or timing.get("model") or ""
            if role:
                timing["role"] = role
            replay["timing"] = _public_call_timing(timing)
            _append_call_timing(replay["timing"])
            return replay
    started = time.perf_counter()
    progress = _new_call_timing(jpeg_bytes, model, role)
    holder = {"progress": progress}

    def run():
        holder["result"] = _call_vision_model_once(
            jpeg_bytes, prompt, model, timeout, api_key, extra_images, extra_detail,
            progress=progress, role=role,
        )

    worker = _start_thread(run, "finfindr-model")
    worker.join(max(0.2, timeout))
    if worker.is_alive():
        elapsed = int(round((time.perf_counter() - started) * 1000))
        progress["ms"] = elapsed
        progress["error"] = "timeout"
        app.logger.warning("xAI wall-clock timeout model=%s after %sms", model, elapsed)
        result = {
            "ok": False, "retryable": True, "model": model, "ms": elapsed,
            "error": "timeout", "status": 504, "timing": _public_call_timing(progress),
        }
        _append_call_timing(result["timing"])
        return result
    result = holder.get("result") or {
        "ok": False, "retryable": True, "model": model,
        "ms": int(round((time.perf_counter() - started) * 1000)),
        "error": "failed", "status": 502,
    }
    if "timing" not in result:
        progress["ms"] = result.get("ms")
        if not result.get("ok"):
            progress["error"] = result.get("error") or "failed"
        result["timing"] = _public_call_timing(progress)
    _append_call_timing(result["timing"])
    if use_cache and model_cache_enabled():
        _model_cache_put(cache_key, result)
    return result


def model_call_timeout():
    """Seconds each model is allowed. Both grok-4 and grok-4.7 get this. Default 180.

    FF-50: with LONG_WAIT on (eval header only on staging) the cap is LONG_WAIT_MODEL_SECONDS.
    """
    if long_wait_enabled():
        return LONG_WAIT_MODEL_SECONDS
    return _env_seconds("XAI_MODEL_TIMEOUT", 180, 30, 240)


def job_wall_seconds():
    """Hard cap for one identification. Default 240s, above the measured 109s max.

    FF-50: with LONG_WAIT on (eval header only on staging) the wall is LONG_WAIT_WALL_SECONDS.
    """
    if long_wait_enabled():
        return LONG_WAIT_WALL_SECONDS
    return _env_seconds("FINFINDR_JOB_WALL", 240, 60, 360)


# FF-50 (attempted change, default OFF): give full-size (1024 px) photo jobs more time.
# Only the main identify model cap and the job wall change, and only when
# FINFINDR_LONG_WAIT is on or an authorised eval request sends LONG_WAIT=1.
# 270 s model cap + about 13 s cold list fetch + about 2 s other work stays under
# the 300 s wall, which equals the existing gunicorn --timeout 300.
LONG_WAIT_FLAG = "FINFINDR_LONG_WAIT"
LONG_WAIT_MODEL_SECONDS = 270.0
LONG_WAIT_WALL_SECONDS = 300.0


def long_wait_enabled():
    """FINFINDR_LONG_WAIT=1 raises the model cap to 270 s and the job wall to 300 s. Default OFF.

    When unset or off, the caps are XAI_MODEL_TIMEOUT (180 s) and FINFINDR_JOB_WALL
    (240 s) exactly as on 2e2d4f2f. An authorised eval request may set it for one
    request through the eval flag header (see EVAL_OVERRIDE_FLAGS).
    """
    forced = _eval_forced(LONG_WAIT_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(LONG_WAIT_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def _job_wall_for(eval_override):
    """The job wall for a request carrying this eval override (None = no override)."""
    token = _EVAL_OVERRIDES.set(eval_override)
    try:
        return job_wall_seconds()
    finally:
        _EVAL_OVERRIDES.reset(token)


def _job_record_wall(job):
    """Wall for a stored job. A job started with LONG_WAIT on carries wall_s; others use the default."""
    raw = job.get("wall_s") if isinstance(job, dict) else None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return job_wall_seconds()
    if value < 60 or value > 360:
        return job_wall_seconds()
    return value


TIMEOUT_UNSURE_FLAG = "FINFINDR_TIMEOUT_UNSURE"
TIMEOUT_UNSURE_MESSAGE = "Not sure from this photo. Please try again."


def timeout_unsure_enabled():
    """FINFINDR_TIMEOUT_UNSURE=1 returns a completed UNSURE after a 180s main-call timeout. Default OFF.

    When unset or off, a 180s main-identify timeout stays job status=timeout, as on cbaeb24.
    When on, that timeout finishes as done with certainty=unsure and no species name.
    There is no retry. The 240s job wall is unchanged. An authorised eval request may
    set it for one request through the eval flag header (see EVAL_OVERRIDE_FLAGS).
    """
    forced = _eval_forced(TIMEOUT_UNSURE_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(TIMEOUT_UNSURE_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def main_identify_timed_out(result):
    """True only when every main identify call ended at the 180s model cap."""
    if not result or result.get("ok"):
        return False
    reports = result.get("reports") or []
    if reports:
        return all(
            (not report.get("ok") and (report.get("error") or "") == "timeout")
            for report in reports
        )
    return result.get("error") == "timeout"


_JOB_ID = contextvars.ContextVar("finfindr_job_id", default=None)
# Default True. debug=1 and species_list=none sets this False for that request only.
_NATURE_DATA = contextvars.ContextVar("finfindr_nature_data", default=True)


def nature_data_enabled():
    return _NATURE_DATA.get()


def job_directory():
    """Shared across gunicorn workers. In-memory storage is not, because workers do not share RAM."""
    path = (os.environ.get("FINFINDR_JOB_DIR") or "").strip() or os.path.join(cache_dir(), "jobs")
    os.makedirs(path, exist_ok=True)
    return path


def _job_path(job_id):
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", job_id or "")
    return os.path.join(job_directory(), safe + ".json")


def job_write(job_id, payload):
    path = _job_path(job_id)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    os.replace(temporary, path)


def job_read(job_id):
    path = _job_path(job_id)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def job_update(job_id, **changes):
    current = job_read(job_id) or {"id": job_id}
    current.update(changes)
    job_write(job_id, current)
    return current


def job_progress(text):
    job_id = _JOB_ID.get()
    if job_id and text:
        job_update(job_id, status="running", progress=text)


def _run_paired_models(jpeg_bytes, prompt, models, api_key, request_started, use_cache=True, on_fast=None):
    """Run every configured model to completion, then return.

    grok-4.7 is not abandoned because it is slower. The only time its answer
    is missing is when that call errors or reaches the 180s client timeout.
    Reference photos for grok-4 start when grok-4 returns, without stopping 4.7.
    """
    del request_started
    timeout = model_call_timeout()
    holder = {}
    threads = {}
    fast_name = "grok-4" if "grok-4" in models else ""
    job_progress("Asking both models")

    def launch(name):
        def run(name=name):
            holder[name] = _call_vision_model(
                jpeg_bytes, prompt, name, timeout, api_key, use_cache=use_cache, role="identify",
            )
            if name == fast_name and holder[name].get("ok") and on_fast:
                try:
                    on_fast(holder[name])
                except Exception:
                    app.logger.warning("early reference prefetch failed", exc_info=True)

        threads[name] = _start_thread(run, "finfindr-" + name)

    for name in models:
        launch(name)
    for name in models:
        threads[name].join(timeout + 1.0)
    reports = []
    attempts = []
    for name in models:
        result = holder.get(name) or {
            "ok": False, "retryable": True, "model": name, "ms": 0, "error": "timeout", "status": 504,
        }
        attempts.append(_attempt_record(
            name, result.get("ms") or 0, result.get("ok"), None if result.get("ok") else result.get("error"),
            timing=result.get("timing"),
        ))
        text = _extract_text(result["data"]) if result.get("ok") and result.get("data") else ""
        candidates = parse_model_candidates(text) if text else []
        reports.append({
            "model": name,
            "ok": bool(result.get("ok")),
            "error": result.get("error") or "",
            "retryable": result.get("retryable", True),
            "ms": result.get("ms") or 0,
            "text": text,
            "data": result.get("data") if result.get("ok") else None,
            "candidates": candidates,
        })
    return _bundle_model_reports(models, reports, attempts)


_CANDIDATE_LINE = re.compile(r"^candidate\s*\d+\s*:\s*(.+)$", re.IGNORECASE)
_OFFLIST_LINE = re.compile(r"^off-?list\s*\d+\s*:\s*(.+)$", re.IGNORECASE)
_PHOTO_CACHE = {}
_PHOTO_LOCK = threading.Lock()
_TAXA_URL = "https://api.inaturalist.org/v1/taxa"
_OBS_URL = "https://api.inaturalist.org/v1/observations"
SPARSE_SPECIES_MIN = 12
WIDE_RADIUS_KM = 400


def verification_enabled(debug, raw):
    """On by default. A debug verify=0/1 field overrides FINFINDR_VERIFY."""
    if debug and (raw or "").strip() in ("0", "1"):
        return raw.strip() == "1"
    flag = (os.environ.get("FINFINDR_VERIFY", "1") or "1").strip().lower()
    return flag not in ("0", "false", "off", "no")


def verify_timeout_cap():
    """Seconds for the reference check. FINFINDR_VERIFY_TIMEOUT is used as set. Default 60."""
    raw = (os.environ.get("FINFINDR_VERIFY_TIMEOUT") or "").strip()
    if not raw:
        return 60.0
    try:
        value = float(raw)
    except ValueError:
        return 60.0
    return min(120.0, max(5.0, value))


def verify_image_px():
    """Longest edge of the photo sent with the reference check. Default 512."""
    raw = (os.environ.get("FINFINDR_VERIFY_IMAGE_PX") or "").strip()
    if not raw:
        return 512
    try:
        value = int(raw)
    except ValueError:
        return 512
    return min(1536, max(256, value))


def verify_call_budget(request_started):
    """The full reference-check allowance. It is not trimmed because a model ran long.

    None only when the job wall is already exhausted.
    """
    left = _time_left(request_started) - 2.0
    if left < 15.0:
        return None
    return min(verify_timeout_cap(), left)


def _shrink_jpeg(jpeg_bytes, limit):
    """Smaller JPEG for the reference check so that call can finish inside the budget."""
    if not jpeg_bytes or limit <= 0:
        return jpeg_bytes
    img = None
    try:
        img = Image.open(BytesIO(jpeg_bytes))
        img.load()
        if max(img.size) <= limit:
            return jpeg_bytes
        scale = limit / float(max(img.size))
        resized = img.resize(
            (
                max(1, int(round(img.size[0] * scale))),
                max(1, int(round(img.size[1] * scale))),
            ),
            Image.Resampling.LANCZOS,
        )
        if resized is not img:
            img.close()
            img = resized
        out = BytesIO()
        img.save(out, format="JPEG", quality=75, optimize=True)
        return out.getvalue()
    except Exception:
        app.logger.warning("Could not shrink the verification image", exc_info=True)
        return jpeg_bytes
    finally:
        if img is not None:
            try:
                img.close()
            except Exception:
                pass


_VERIFY_STATS = {"attempts": 0, "ok": 0}
_VERIFY_STATS_LOCK = threading.Lock()


def _record_verification(ok):
    with _VERIFY_STATS_LOCK:
        _VERIFY_STATS["attempts"] += 1
        if ok:
            _VERIFY_STATS["ok"] += 1
        attempts = _VERIFY_STATS["attempts"]
        rate = _VERIFY_STATS["ok"] / attempts if attempts else None
    return attempts, (None if rate is None else round(rate, 4))


def verification_success_rate():
    with _VERIFY_STATS_LOCK:
        attempts = _VERIFY_STATS["attempts"]
        if not attempts:
            return None
        return round(_VERIFY_STATS["ok"] / attempts, 4)


def _verify_skip_reason(result):
    error = str((result or {}).get("error") or "failed")
    if error == "timeout":
        return "timeout"
    if error == "connection":
        return "connection"
    if error == "invalid_json":
        return "invalid_json"
    return error[:40]


def _time_left(request_started):
    return request_started + job_wall_seconds() - time.monotonic()


def load_species_for_request(region, lat, lng, mode, exclude_observation_id=None):
    """Use coordinates worldwide. Widen the radius once when the local list is sparse."""
    query = species_query_for(region, lat, lng)
    if query and exclude_observation_id:
        query = dict(query)
        query["not_id"] = str(exclude_observation_id)
        query["key"] = f"{query['key']}:not:{exclude_observation_id}"
    started = time.monotonic()
    left = call_time_left()
    budget = 20.0 if mode == "short" else 30.0
    wait = species_list_wait_seconds()
    if not legacy_list_wait(wait):
        # FF-16: the crawl gets the whole wait, so a cold list can finish.
        budget = wait
    reserve = _env_seconds("XAI_PRIMARY_TIMEOUT", 80, 5, 100) + 4.0
    if left is not None:
        budget = min(budget, max(2.0, left - reserve))
    payload = load_species_list(query, mode, budget)
    if not query or not query.get("radius"):
        return payload
    count = len(payload.get("species") or [])
    if count >= SPARSE_SPECIES_MIN or query["radius"] >= WIDE_RADIUS_KM:
        return payload
    if call_time_left() is not None and call_time_left() < reserve:
        return payload
    wider = species_query_for(region, lat, lng, radius=WIDE_RADIUS_KM)
    if exclude_observation_id:
        wider = dict(wider)
        wider["not_id"] = str(exclude_observation_id)
        wider["key"] = f"{wider['key']}:not:{exclude_observation_id}"
    wider_budget = 8.0 if mode == "short" else 12.0
    if not legacy_list_wait(wait):
        wider_budget = max(wider_budget, budget - (time.monotonic() - started))
    wider_payload = load_species_list(wider, mode, wider_budget)
    if len(wider_payload.get("species") or []) > count:
        return wider_payload
    return payload


LIST_WAIT_DEFAULT = 60.0
LIST_WAIT_LEGACY = 2.0
# A crawl stops itself at its budget; allow one in-flight request to finish.
LIST_WAIT_GRACE = 10.0


def species_list_wait_seconds():
    """FF-16: seconds a request waits for its regional list. Default 60.

    FINFINDR_LIST_WAIT=2 restores the d17345a behavior exactly (2s wait, then
    curated or none, with the old 20s/8s crawl budgets).
    """
    return _env_seconds("FINFINDR_LIST_WAIT", LIST_WAIT_DEFAULT, LIST_WAIT_LEGACY, 150)


def legacy_list_wait(wait=None):
    return (species_list_wait_seconds() if wait is None else wait) <= LIST_WAIT_LEGACY


def load_species_alongside_model(region, lat, lng, mode, exclude_observation_id=None):
    """Load the regional list before the model call.

    A cached or prefetched list returns immediately. On a cold cache the request
    waits for the iNaturalist crawl (bounded by FINFINDR_LIST_WAIT, default 60s)
    so the model gets the same list a warm request would. Only a crawl that is
    still running at the bound falls back to the curated names or none.
    """
    started = time.perf_counter()
    holder = {}
    wait = species_list_wait_seconds()
    legacy = legacy_list_wait(wait)

    def run():
        holder["payload"] = load_species_for_request(region, lat, lng, mode, exclude_observation_id)

    worker = _start_thread(run, "finfindr-list")
    worker.join(LIST_WAIT_LEGACY if legacy else wait + LIST_WAIT_GRACE)
    if "payload" in holder:
        payload = holder["payload"]
        return _finish_species_wait(region, payload, started, waited_out=False)
    query = species_query_for(region, lat, lng)
    cached = _species_cache_get((mode, query["key"])) if query else None
    if cached and cached.get("species"):
        return _finish_species_wait(region, cached, started, waited_out=True)
    payload = _curated_species_payload() if query and query.get("curated_fallback") else _empty_species()
    return _finish_species_wait(region, payload, started, waited_out=True)


def _measured_list_wait(started):
    """Actual seconds spent waiting for the list fetch, aligned with list_fetch_ms."""
    elapsed_ms = int(round((time.perf_counter() - started) * 1000))
    return elapsed_ms, round(elapsed_ms / 1000.0, 3)


def _finish_species_wait(region, payload, started, waited_out):
    elapsed_ms, list_wait_s = _measured_list_wait(started)
    _log_species_wait(region, payload, elapsed_ms, list_wait_s, waited_out)
    return payload, elapsed_ms, list_wait_s, waited_out


def _log_species_wait(region, payload, elapsed_ms, list_wait_s, waited_out):
    app.logger.info(
        "species_list job=%s region=%s list_source=%s list_fetch_ms=%s species=%s complete=%s "
        "list_wait_s=%s waited_out=%s",
        _JOB_ID.get(),
        (region or {}).get("id"),
        (payload or {}).get("source") or "none",
        int(elapsed_ms),
        len((payload or {}).get("species") or []),
        bool((payload or {}).get("complete")),
        list_wait_s,
        bool(waited_out),
    )


def _candidate_from_parts(parts, off_list=False):
    if not parts or parts[0].lower() in ("", "none"):
        return None
    scientific = exact_scientific_name(parts[0])
    if not scientific:
        return None
    confidence = parts[2].lower() if len(parts) > 2 else "medium"
    if confidence not in ("high", "medium", "low"):
        confidence = "medium"
    trait = parts[3] if len(parts) > 3 else (parts[2] if off_list and len(parts) > 2 and confidence == "medium" and parts[2].lower() not in ("high", "medium", "low") else "")
    if off_list and len(parts) == 3 and parts[2].lower() not in ("high", "medium", "low"):
        confidence = "medium"
        trait = parts[2]
    return {
        "scientific_name": scientific,
        "common_name": parts[1] if len(parts) > 1 and parts[1].lower() != "none" else "",
        "confidence": confidence,
        "trait": trait,
        "off_list": off_list,
        "reference_photo": None,
    }


def parse_model_candidates(text):
    """Top species from the first pass, plus up to two off-list proposals."""
    normalized = _result_lines(text or "")
    found = []
    off_list = []
    seen = set()
    for line in normalized.split("\n"):
        stripped = line.strip()
        off_match = _OFFLIST_LINE.match(stripped)
        match = _CANDIDATE_LINE.match(stripped)
        if off_match:
            item = _candidate_from_parts([part.strip() for part in off_match.group(1).split("|")], off_list=True)
            if item and item["scientific_name"].lower() not in seen and len(off_list) < 2:
                off_list.append(item)
                seen.add(item["scientific_name"].lower())
            continue
        if not match or len(found) >= 3:
            continue
        item = _candidate_from_parts([part.strip() for part in match.group(1).split("|")], off_list=False)
        if not item or item["scientific_name"].lower() in seen:
            continue
        if "off_list" in stripped.lower() or "off-list" in stripped.lower():
            item["off_list"] = True
            if len(off_list) < 2:
                off_list.append(item)
                seen.add(item["scientific_name"].lower())
            continue
        found.append(item)
        seen.add(item["scientific_name"].lower())
    if not found:
        scientific = exact_scientific_name(_field_value(normalized, "Scientific name"))
        if scientific and scientific.lower() not in seen:
            confidence = _field_value(normalized, "Confidence").lower()
            if confidence not in ("high", "medium", "low"):
                confidence = "medium"
            found.append({
                "scientific_name": scientific,
                "common_name": _field_value(normalized, "Common name"),
                "confidence": confidence,
                "trait": "",
                "off_list": False,
                "reference_photo": None,
            })
            seen.add(scientific.lower())
    top = exact_scientific_name(_field_value(normalized, "Scientific name"))
    if top and top.lower() not in seen and len(off_list) < 2:
        off_list.append({
            "scientific_name": top,
            "common_name": _field_value(normalized, "Common name"),
            "confidence": "medium",
            "trait": "",
            "off_list": True,
            "reference_photo": None,
        })
    return found + off_list


def merge_model_candidates(reports):
    """One list from every model, remembering who proposed each name and at what rank."""
    pool = {}
    tops = {}
    for report in reports:
        if not report.get("ok"):
            continue
        candidates = report.get("candidates") or []
        if candidates:
            tops[report["model"]] = candidates[0]["scientific_name"].lower()
        for rank, cand in enumerate(candidates, start=1):
            key = (cand.get("scientific_name") or "").lower()
            if not key:
                continue
            slot = pool.get(key)
            if slot is None:
                slot = {
                    "scientific_name": cand["scientific_name"],
                    "common_name": cand.get("common_name") or "",
                    "confidence": cand.get("confidence") or "medium",
                    "trait": cand.get("trait") or "",
                    "off_list": bool(cand.get("off_list")),
                    "reference_photo": None,
                    "proposed_by": [],
                }
                pool[key] = slot
            slot["proposed_by"].append({
                "model": report["model"],
                "rank": rank,
                "confidence": cand.get("confidence") or "medium",
            })
            if _CONFIDENCE_RANK.get(cand.get("confidence") or "medium", 1) < _CONFIDENCE_RANK.get(slot.get("confidence") or "medium", 1):
                slot["confidence"] = cand.get("confidence") or "medium"
            if cand.get("trait") and not slot.get("trait"):
                slot["trait"] = cand["trait"]
            if cand.get("common_name") and not slot.get("common_name"):
                slot["common_name"] = cand["common_name"]
            if cand.get("off_list"):
                slot["off_list"] = True
    fast_top = tops.get("grok-4")
    slow_top = tops.get("grok-4.7")
    agreement = bool(fast_top and slow_top and fast_top == slow_top)

    def sort_key(item):
        name = item["scientific_name"].lower()
        lead = 0 if name in (fast_top, slow_top) and name else 1
        best_rank = min(entry["rank"] for entry in item["proposed_by"])
        return (lead, best_rank, -len(item["proposed_by"]), _CONFIDENCE_RANK.get(item.get("confidence") or "medium", 1))

    merged = sorted(pool.values(), key=sort_key)
    return merged, agreement


def _report_is_usable(report):
    if not report.get("ok"):
        return False
    return photo_is_usable(parse_photo_quality(report.get("text")), _field_value(report.get("text"), "Photo issue"))


def _bundle_model_reports(models, reports, attempts):
    model_candidates = {}
    for report in reports:
        listed = []
        for rank, cand in enumerate(report.get("candidates") or [], start=1):
            listed.append({
                "scientific_name": cand.get("scientific_name") or "",
                "rank": rank,
                "confidence": cand.get("confidence") or "medium",
            })
        model_candidates[report["model"]] = {
            "ms": report.get("ms") or 0,
            "ok": bool(report.get("ok")),
            "error": report.get("error") or "",
            "top": listed[0]["scientific_name"] if listed else "",
            "candidates": listed,
            "reply": report.get("text") or "",
            "system_fingerprint": _fingerprint_of(report.get("data")),
        }
        app.logger.info(
            "model reply model=%s ok=%s ms=%s reply=%s",
            report.get("model"), report.get("ok"), report.get("ms") or 0, report.get("text") or "",
        )
    usable = [report for report in reports if _report_is_usable(report)]
    narrative = None
    for report in usable:
        if report["model"] != "grok-4":
            narrative = report
            break
    if narrative is None:
        for report in usable:
            if report["model"] == "grok-4":
                narrative = report
                break
    if narrative is None and usable:
        narrative = usable[0]
    any_ok = any(report.get("ok") for report in reports)
    if not any_ok:
        errors = [report.get("error") or "failed" for report in reports]
        if errors and all(error == "rate_limited" for error in errors):
            error, retryable = "rate_limited", True
        elif reports and all(report.get("retryable") is False for report in reports):
            error, retryable = "http_400", False
        else:
            error, retryable = "timeout", True
        return {
            "ok": False,
            "retryable": retryable,
            "error": error,
            "model": models[-1] if models else "",
            "reports": reports,
            "attempts": attempts,
            "models_run": list(models),
            "model_candidates": model_candidates,
            "agreement": False,
            "text": "",
            "candidates": [],
            "photo_usable": False,
        }
    if narrative is None:
        narrative = next(report for report in reports if report.get("ok"))
    merged, agreement = merge_model_candidates(reports)
    return {
        "ok": True,
        "retryable": False,
        "error": "",
        "model": narrative["model"],
        "reports": reports,
        "attempts": attempts,
        "models_run": list(models),
        "model_candidates": model_candidates,
        "agreement": agreement,
        "text": narrative.get("text") or "",
        "candidates": merged,
            "photo_usable": bool(usable),
        }


def final_source_for(candidate):
    """'both', 'grok-4', or 'grok-4.7', from who proposed the species we kept."""
    proposers = {entry.get("model") for entry in (candidate or {}).get("proposed_by") or []}
    if "grok-4" in proposers and "grok-4.7" in proposers:
        return "both"
    if "grok-4.7" in proposers:
        return "grok-4.7"
    if "grok-4" in proposers:
        return "grok-4"
    return ""


def _apply_model_bundle(meta, bundle, final_source=""):
    bundle = bundle or {}
    meta["models_run"] = bundle.get("models_run") or []
    meta["model_candidates"] = bundle.get("model_candidates") or {}
    meta["agreement"] = bool(bundle.get("agreement"))
    meta["final_source"] = final_source or ""
    meta["fallback_used"] = False
    if anthropic_enabled():
        meta["anthropic"] = anthropic_meta()
    apply_instrumentation_basics(meta, bundle)
    return meta


def _medium_photo_url(url):
    """iNaturalist medium size, about 500px. Not the 240px small derivative."""
    if not url or not isinstance(url, str):
        return ""
    for size in ("square", "small", "large", "original"):
        url = url.replace(f"/{size}.", "/medium.")
    return url


def _photo_record(photo, observation_id=None):
    if not isinstance(photo, dict):
        return None
    url = _medium_photo_url(photo.get("url") or photo.get("medium_url") or "")
    if not url.startswith("https://"):
        return None
    attribution = (photo.get("attribution") or "").strip()
    license_code = (photo.get("license_code") or "").strip()
    license_name = license_code.upper().replace("CC-", "CC ") if license_code else ""
    photo_id = photo.get("id")
    source = f"https://www.inaturalist.org/photos/{photo_id}" if photo_id else "https://www.inaturalist.org"
    return {
        "url": url,
        "attribution": attribution or "iNaturalist contributor",
        "license": license_name,
        "source_url": source,
        "observation_id": observation_id or photo.get("observation_id") or photo.get("native_photo_id"),
    }


def _cache_photos(key, photos, ttl):
    with _PHOTO_LOCK:
        if len(_PHOTO_CACHE) > 256:
            _PHOTO_CACHE.clear()
        _PHOTO_CACHE[key] = (time.monotonic() + ttl, photos)


def _cached_photos(key):
    now = time.monotonic()
    with _PHOTO_LOCK:
        hit = _PHOTO_CACHE.get(key)
        if not hit or hit[0] <= now:
            _PHOTO_CACHE.pop(key, None)
            return None
        return hit[1]


def _inat_json(url, params, timeout):
    return _inat_get(
        url,
        params,
        timeout,
        {
            "User-Agent": "FinFindr/1.0 (reference photo lookup; https://github.com/fred123-eng/Finfindr)",
            "Accept": "application/json",
        },
    )


def confirm_species_name(scientific):
    """True when iNaturalist has this exact species name.

    None means the lookup did not answer (timeout or no time left). Callers
    keep an off-list proposal in that case instead of dropping it.
    """
    if not scientific:
        return False
    if call_time_left() is not None and call_time_left() < 1.0:
        return None
    payload = _inat_json(
        _TAXA_URL,
        {"q": scientific, "rank": "species", "per_page": 5, "locale": "en"},
        INAT_TIMEOUT,
    )
    if payload is None:
        return None
    for item in (payload or {}).get("results") or []:
        if (
            isinstance(item, dict)
            and item.get("rank") in _SPECIES_RANKS
            and (item.get("name") or "").lower() == scientific.lower()
        ):
            return True
    return False


def _prepare_off_list_candidates(candidates, species):
    """Keep off-list names only when they are real taxa and not already in the regional list."""
    listed = {(item.get("scientific") or "").lower() for item in species or [] if isinstance(item, dict)}
    kept = []
    checked = 0
    for item in candidates:
        if not item.get("off_list"):
            kept.append(item)
            continue
        if item["scientific_name"].lower() in listed:
            item["off_list"] = False
            kept.append(item)
            continue
        if checked >= 2:
            continue
        checked += 1
        status = confirm_species_name(item["scientific_name"])
        if status is False:
            continue
        kept.append(item)
    return kept


def _reference_cache_key(scientific, lat, lng, exclude_observation_id):
    exclude = exclude_observation_id or ""
    if lat is not None and lng is not None:
        return f"ref:{scientific.lower()}:{round(float(lat), 1):.1f}:{round(float(lng), 1):.1f}:{exclude}"
    return f"ref:{scientific.lower()}::{exclude}"


def fetch_reference_photos(scientific, lat, lng, exclude_observation_id=None, deadline=None):
    """Research-grade reference photos for one species, preferring the user's area.

    Startup prefetch stores photos without coordinates. A later check reuses
    that cache instead of waiting on iNaturalist again.
    """
    if not nature_data_enabled():
        return []
    if deadline is not None and time.monotonic() >= deadline:
        return []
    specific = _reference_cache_key(scientific, lat, lng, exclude_observation_id)
    generic = _reference_cache_key(scientific, None, None, exclude_observation_id)
    cached = _cached_photos(specific)
    if cached is None and specific != generic:
        warmed = _cached_photos(generic)
        if warmed:
            return warmed
    elif cached is not None:
        return cached
    taxon_payload = _inat_json(
        _TAXA_URL,
        {"q": scientific, "rank": "species", "per_page": 5, "locale": "en"},
        INAT_TIMEOUT,
    )
    taxon = None
    for item in (taxon_payload or {}).get("results") or []:
        if (
            isinstance(item, dict)
            and item.get("rank") in _SPECIES_RANKS
            and (item.get("name") or "").lower() == scientific.lower()
        ):
            taxon = item
            break
    photos = []
    if taxon:
        for wrapper in taxon.get("taxon_photos") or []:
            photo = wrapper.get("photo") if isinstance(wrapper, dict) else None
            record = _photo_record(photo)
            if record and isinstance(wrapper, dict) and wrapper.get("observation_id"):
                record["observation_id"] = wrapper.get("observation_id")
            if record:
                photos.append(record)
        if not photos:
            record = _photo_record(taxon.get("default_photo"))
            if record:
                photos.append(record)
        if exclude_observation_id:
            photos = [photo for photo in photos if str(photo.get("observation_id") or "") != str(exclude_observation_id)]
        if not photos and lat is not None and lng is not None and (deadline is None or time.monotonic() < deadline):
            obs_payload = _inat_json(
                _OBS_URL,
                {
                    "taxon_id": taxon.get("id"),
                    "quality_grade": "research",
                    "photos": "true",
                    "lat": lat,
                    "lng": lng,
                    "radius": 100,
                    "per_page": 5,
                    "order_by": "votes",
                    "locale": "en",
                },
                (0.6, 1.5),
            )
            nearby = []
            for obs in (obs_payload or {}).get("results") or []:
                if not isinstance(obs, dict):
                    continue
                if exclude_observation_id and str(obs.get("id")) == str(exclude_observation_id):
                    continue
                for photo in obs.get("photos") or []:
                    record = _photo_record(photo, obs.get("id"))
                    if record and str(record.get("observation_id")) != str(exclude_observation_id or ""):
                        record["location"] = obs.get("place_guess") or ""
                        nearby.append(record)
                        break
            if nearby:
                photos = nearby + [photo for photo in photos if photo["url"] not in {item["url"] for item in nearby}]
    if exclude_observation_id:
        photos = [photo for photo in photos if str(photo.get("observation_id") or "") != str(exclude_observation_id)]
    photos.sort(key=lambda photo: (str(photo.get("url") or ""), str(photo.get("source_url") or "")))
    photos = photos[:2]
    ttl = INAT_CACHE_TTL if photos else INAT_ERROR_TTL
    _cache_photos(specific, photos, ttl)
    if photos and specific != generic:
        _cache_photos(generic, photos, ttl)
    return photos


def _attach_reference_photos(candidates, lat, lng, exclude_observation_id, deadline):
    def one(candidate):
        if deadline is not None and time.monotonic() >= deadline:
            return candidate
        photos = fetch_reference_photos(
            candidate["scientific_name"], lat, lng, exclude_observation_id, deadline
        )
        if photos:
            candidate["reference_photo"] = photos[0]
            candidate["_reference_urls"] = [photo["url"] for photo in photos[:1]]
        return candidate

    if not candidates:
        return candidates
    with ThreadPoolExecutor(max_workers=min(3, len(candidates))) as pool:
        futures = [_submit(pool, one, candidate) for candidate in candidates]
        attached = []
        for future, candidate in zip(futures, candidates):
            try:
                attached.append(future.result(timeout=12.0))
            except Exception:
                app.logger.warning("reference photo timed out for %s", candidate.get("scientific_name"))
                attached.append(candidate)
        return attached


def _verification_prompt(candidates, locality=""):
    lines = [
        "The first image is the animal to identify.",
    ]
    if locality:
        lines.append(f"The animal was photographed in {locality}.")
    lines.extend([
        "Each later image is one photo from that species' iNaturalist species page, in the same order as the candidates below.",
        "They are species-page photos, not a research-grade observation set.",
        "Compare diagnostic traits you can see. Do not pick a candidate just because it was listed first.",
        "If the photos do not separate the candidates, say you cannot decide.",
        "Compare the leading candidate with the runner-up. Choose the leading one only when a visible diagnostic trait supports it over the other.",
        "If the animal matches none of the reference photos, the decision is NONE_OF_THESE. Do not force the closest name.",
        "NONE_OF_THESE is a valid answer. It means none of these species.",
        "If a clear trait such as color, shape, or pattern disagrees with every reference photo, the decision is NONE_OF_THESE.",
        "",
    ])
    for index, candidate in enumerate(candidates, start=1):
        photo = candidate.get("reference_photo") or {}
        credit = photo.get("attribution") or "iNaturalist"
        place = photo.get("location") or "location not listed on the species page"
        lines.append(
            f"Reference {index}: {candidate['scientific_name']} ({candidate.get('common_name') or 'no common name'}). "
            f"Species-page photo from {place}. Credit: {credit}, {photo.get('license') or 'see iNaturalist'}."
        )
        if candidate.get("trait"):
            lines.append(f"Trait already suggested: {candidate['trait']}")
    lines.extend([
        "",
        "Reply in this exact format:",
        "Decision: <scientific name of the matching candidate, UNSURE, or NONE_OF_THESE>",
        "Certainty: <confident / likely / unsure>",
        "Use these certainty levels exactly:",
        "confident: a diagnostic trait is clearly visible and the runner-up is ruled out.",
        "likely: a consistent diagnostic trait is visible, but the runner-up is not fully excluded.",
        "unsure: no diagnostic trait is visible, or the photo is ambiguous.",
        "Trait: <the visible trait that separates the choice, or what is missing>",
        "Reason: <why this certainty, especially when it is not confident>",
    ])
    return "\n".join(lines)


def _parse_verification(text, candidates):
    normalized = _result_lines(text or "")
    decision = _field_value(normalized, "Decision")
    raw_certainty = _field_value(normalized, "Certainty")
    certainty = raw_certainty.lower()
    trait = _field_value(normalized, "Trait")
    why = _field_value(normalized, "Reason")
    if certainty not in ("confident", "likely", "unsure"):
        certainty = "unsure"
    normalized_decision = (decision or "").upper().replace(" ", "_").replace("-", "_")
    if normalized_decision in ("", "UNSURE", "NO_MATCH", "NONE", "NONE_OF_THESE", "NEITHER"):
        kind = "NO_MATCH" if normalized_decision in ("NO_MATCH", "NONE_OF_THESE", "NONE", "NEITHER") else "UNSURE"
        parsed = {"decision": kind, "certainty": "unsure", "trait": trait, "scientific_name": ""}
    else:
        scientific = exact_scientific_name(decision)
        known = {item["scientific_name"].lower() for item in candidates}
        if not scientific or scientific.lower() not in known:
            parsed = {"decision": "UNSURE", "certainty": "unsure", "trait": trait, "scientific_name": scientific or ""}
        else:
            parsed = {"decision": scientific, "certainty": certainty, "trait": trait, "scientific_name": scientific}
    parsed["raw_certainty"] = raw_certainty
    parsed["raw_reply"] = text or ""
    parsed["why"] = why
    return parsed


def _order_candidates(candidates, scientific):
    if not scientific:
        return candidates
    ordered = [item for item in candidates if item["scientific_name"].lower() == scientific.lower()]
    ordered.extend(item for item in candidates if item["scientific_name"].lower() != scientific.lower())
    return ordered


def candidates_far_apart(candidates):
    """A lone high-confidence pick, or a high pick with only a low alternative.

    This used to skip the reference check and mark the answer confident. It no
    longer changes certainty. A wide gap is not a substitute for reference photos.
    """
    if not candidates or candidates[0].get("confidence") != "high":
        return False
    if len(candidates) == 1:
        return True
    return candidates[1].get("confidence") == "low"


_DIAGNOSTIC_TRAIT = re.compile(
    r"\b(?:bars?|barred|stripes?|striped|spots?|spotted|bands?|banded|spines?|"
    r"arms?|fins?|rays?|tails?|snouts?|discs?|knobs?|lattices?|mesh|tiles?|"
    r"scales?|tentacles?|shells?|eyes?|dorsal|pectoral|saddle|hump|cirri|"
    r"prickles?|oval|reticulat\w*|cylindrical|inflated|slender|globular|"
    r"mantles?|rhinophores?|gills?|ocelli|ocellus|papillae|papilla|ridges?|"
    r"shells?|whorls?|apertures?|blunt|stocky)\b",
    re.IGNORECASE,
)


def explicit_diagnostic_trait(trait):
    """A visible feature that separates species. Vague similarity does not count.

    A short phrase such as "5 bars" is explicit. "similar" is not. The old
    8-character cutoff treated "5 bars" as a failed check and then lowered
    every candidate, so a correct rank-1 fish came back all-low.
    """
    text = (trait or "").strip()
    lowered = text.lower().strip(" .")
    if len(lowered) < 4:
        return False
    if re.fullmatch(r"(very |quite |just |looks )?(similar|the same|same|matches|match|alike)( looking| species)?", lowered):
        return False
    if "similar" in lowered and not any(word in lowered for word in ("unlike", "differs", "different", "not ", "instead", "distinct", "rather")):
        return False
    if len(text) >= 8:
        return True
    return bool(_DIAGNOSTIC_TRAIT.search(lowered))


def verify_accepts_likely():
    """FINFINDR_VERIFY_ACCEPT_LIKELY defaults on. Set it to 0 to require Certainty: confident."""
    raw = os.environ.get("FINFINDR_VERIFY_ACCEPT_LIKELY", "1")
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


def passing_verification(verification):
    """True only when the reference check names a candidate, is confident, and cites a real trait."""
    if not isinstance(verification, dict):
        return False
    decision = (verification.get("decision") or "").strip()
    scientific = (verification.get("scientific_name") or "").strip()
    if not decision or not scientific or decision.lower() != scientific.lower():
        return False
    if decision.upper().replace(" ", "_") in ("UNSURE", "NO_MATCH", "NO MATCH", "NONE_OF_THESE"):
        return False
    if text_has_contradiction(verification.get("trait")):
        return False
    if verification.get("certainty") != "confident":
        return False
    return explicit_diagnostic_trait(verification.get("trait"))


def likely_names_the_leader(verification, leading_name):
    """Likely passes only for the leading name, with a specific trait and no contradiction.

    unsure, NONE_OF_THESE, a different species, and a missing reply do not pass.
    FINFINDR_VERIFY_ACCEPT_LIKELY=0 turns this off. It does not undo an earlier gate.
    """
    if not verify_accepts_likely() or not isinstance(verification, dict) or not leading_name:
        return False
    if (verification.get("certainty") or "") != "likely":
        return False
    decision = (verification.get("scientific_name") or "").strip()
    if not decision or decision.lower() != leading_name.lower():
        return False
    if decision.upper().replace(" ", "_") in ("UNSURE", "NO_MATCH", "NONE_OF_THESE"):
        return False
    if text_has_contradiction(verification.get("trait")):
        return False
    return explicit_diagnostic_trait(verification.get("trait"))


def verification_chose_top(verification, candidates):
    """The reference check named the leading candidate rather than the runner-up or none."""
    if not passing_verification(verification) or not candidates:
        return False
    chosen = (verification.get("scientific_name") or "").lower()
    if chosen != (candidates[0].get("scientific_name") or "").lower():
        return False
    return True


def verification_mismatch(verification):
    """The reference check rejected the candidates, including a clear color mismatch."""
    if not isinstance(verification, dict) or passing_verification(verification):
        return False
    if (verification.get("decision") or "").upper().replace(" ", "_") == "NO_MATCH":
        return True
    return text_has_contradiction(verification.get("trait"))


CONTRADICTION_PHRASES = (
    "does not match", "doesn't match", "do not match", "don't match",
    "no match", "none of the reference", "wrong color", "wrong colour",
    "different color", "different colour", "color does not", "colour does not",
    "main color", "main colour", "contradict", "lattice", "not the", "wrong ",
)


def text_has_contradiction(text):
    lowered = (text or "").lower()
    return any(phrase in lowered for phrase in CONTRADICTION_PHRASES)


def cap_unconfirmed_confidence(candidates):
    """A failed reference check must not leave a candidate labeled high."""
    for item in candidates:
        if item.get("confidence") == "high":
            item["confidence"] = "low"
    return candidates


def certainty_for(candidates, verification):
    """Confident only after a passing reference-photo check. Otherwise at most likely."""
    if not candidates:
        return "unsure"
    if passing_verification(verification):
        return "confident"
    if verification is None:
        return "unsure" if candidates[0].get("confidence") == "low" else "likely"
    if verification.get("decision") in ("UNSURE", "NO_MATCH", "") or verification.get("certainty") == "unsure":
        return "unsure"
    return "likely"


# --- Look-alike comparison pass (LA-v1) -------------------------------------
# One extra model call over the first pass's own top 2-3 candidates. OFF by
# default. The rules below are enforced in code, not only in the prompt:
#   * the result can only be keep, a switch to a listed candidate, or UNCERTAIN;
#   * certainty is never raised (a switch is capped at "likely");
#   * a keep or switch without a visible diagnostic feature per candidate
#     becomes UNCERTAIN;
#   * a name that was not listed becomes UNCERTAIN;
#   * a failed, timed-out, or unparseable call keeps the original answer.

LOOKALIKE_MARKER = "LOOKALIKE_CHECK"
_CERTAINTY_ORDER = {"unsure": 0, "likely": 1, "confident": 2}
LOOKALIKE_MAX_CANDIDATES = 3
LOOKALIKE_MIN_SECONDS = 5.0


def lookalike_enabled(debug=False, raw=None):
    """FINFINDR_LOOKALIKE_PASS=1 turns the look-alike pass on. Default OFF.

    A debug lookalike=0/1 form field overrides the environment for one request.
    """
    forced = _eval_forced("FINFINDR_LOOKALIKE_PASS")
    if forced is not None:
        return forced
    if debug and (raw or "").strip() in ("0", "1"):
        return raw.strip() == "1"
    flag = (os.environ.get("FINFINDR_LOOKALIKE_PASS", "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def not_in_region_enabled(debug=False, raw=None):
    """FINFINDR_NOT_IN_REGION=1 turns the out-of-region flag on. Default OFF.

    This is a design change: freshwater and other inland taxa that pass the
    marine gate are named, then flagged as having no recorded sightings in the effective region.
    A debug not_in_region=0/1 form field overrides the environment for one request.
    """
    forced = _eval_forced("FINFINDR_NOT_IN_REGION")
    if forced is not None:
        return forced
    if debug and (raw or "").strip() in ("0", "1"):
        return raw.strip() == "1"
    flag = (os.environ.get("FINFINDR_NOT_IN_REGION", "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def lookalike_model():
    """The model used for the look-alike pass. FINFINDR_LOOKALIKE_MODEL, default grok-4.7."""
    name = (os.environ.get("FINFINDR_LOOKALIKE_MODEL") or "").strip()
    return name if _safe_model_name(name) else "grok-4.7"


def cap_certainty(current, cap):
    """The lower of two certainty levels. Unknown values count as unsure."""
    if cap is None:
        return current
    a = _CERTAINTY_ORDER.get(current or "unsure", 0)
    b = _CERTAINTY_ORDER.get(cap or "unsure", 0)
    return current if a <= b else cap


def lookalike_listed(candidates, limit=LOOKALIKE_MAX_CANDIDATES):
    """The first pass's own top candidates, in shown order, distinct names only."""
    listed = []
    seen = set()
    for item in candidates or []:
        name = (item.get("scientific_name") or "").strip()
        if not name or name.lower() in seen:
            continue
        listed.append(item)
        seen.add(name.lower())
        if len(listed) >= limit:
            break
    return listed


def lookalike_prompt(listed, locality=""):
    lines = [LOOKALIKE_MARKER, "The image is the animal to identify."]
    if locality:
        lines.append(f"It was photographed in {locality}.")
    lines.append("A first pass suggested these candidates, in this order:")
    for index, item in enumerate(listed, start=1):
        common = item.get("common_name") or "no common name"
        trait = item.get("trait") or ""
        lines.append(
            f"{index}. {item['scientific_name']} ({common})" + (f". First-pass note: {trait}" if trait else "")
        )
    lines.extend([
        "",
        "These may be look-alikes. Compare ONLY these candidates.",
        "For EACH candidate, name the one diagnostic feature that separates it from the others,",
        "and say whether that feature is clearly visible in this photo.",
        "Then decide:",
        '- "keep": candidate 1 is supported by a feature that is visible in this photo.',
        '- "switch": a different listed candidate is supported by a feature that is visible in this photo.',
        '- "uncertain": the separating features are not visible, or the photo cannot separate the candidates.',
        "Never name a species that is not in the list. Do not give a confidence level.",
        "Reply with JSON only, no other text, in exactly this shape:",
        '{"decision": "keep | switch | uncertain", '
        '"chosen": "<exact scientific name from the list, or empty for uncertain>", '
        '"candidates": [{"scientific_name": "<name>", "diagnostic_feature": "<feature>", "visible": true}], '
        '"reason": "<one sentence>"}',
    ])
    return "\n".join(lines)


def parse_lookalike_reply(text):
    """The JSON object from the reply, or None when it is missing or malformed."""
    raw = (text or "").strip()
    if not raw:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if fenced:
        raw = fenced.group(1).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(raw[start:end + 1])
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _truthy_visible(value):
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("true", "yes", "visible", "1")


def decide_lookalike(parsed, listed, original_certainty):
    """Apply the LA-v1 rules to a parsed reply. Pure function; no model calls.

    Returns a dict with outcome (keep / switch / uncertain / fallback),
    scientific_name (the answer to show first), certainty (never above
    original_certainty), and reason.
    """
    names = [(item.get("scientific_name") or "").strip() for item in listed]
    lower = [name.lower() for name in names]
    original = names[0] if names else ""

    def result(outcome, name, certainty, reason):
        return {
            "outcome": outcome,
            "scientific_name": name,
            "certainty": cap_certainty(certainty, original_certainty),
            "reason": reason,
        }

    if not isinstance(parsed, dict):
        return result("fallback", original, original_certainty, "malformed_reply")
    decision = str(parsed.get("decision") or "").strip().lower()
    if decision not in ("keep", "switch", "uncertain"):
        return result("fallback", original, original_certainty, "unknown_decision")
    if decision == "uncertain":
        return result("uncertain", original, "unsure", "model_uncertain")

    chosen_raw = str(parsed.get("chosen") or "").strip()
    chosen = exact_scientific_name(chosen_raw) if chosen_raw else ""
    if decision == "keep" and not chosen:
        chosen = original
    if not chosen or chosen.lower() not in lower:
        return result("uncertain", original, "unsure", "unlisted_choice")
    if decision == "keep" and chosen.lower() != original.lower():
        return result("uncertain", original, "unsure", "inconsistent_keep")
    if decision == "switch" and chosen.lower() == original.lower():
        decision = "keep"

    features = {}
    for entry in parsed.get("candidates") if isinstance(parsed.get("candidates"), list) else []:
        if not isinstance(entry, dict):
            continue
        name = exact_scientific_name(str(entry.get("scientific_name") or ""))
        if name:
            features[name.lower()] = entry
    for name in lower:
        entry = features.get(name)
        if not entry or not explicit_diagnostic_trait(str(entry.get("diagnostic_feature") or "")):
            return result("uncertain", original, "unsure", "uncited_feature")
    if not _truthy_visible(features[chosen.lower()].get("visible")):
        return result("uncertain", original, "unsure", "feature_not_visible")

    chosen_name = names[lower.index(chosen.lower())]
    if decision == "keep":
        return result("keep", chosen_name, original_certainty, "kept_with_visible_feature")
    return result("switch", chosen_name, cap_certainty(original_certainty, "likely"), "switched_with_visible_feature")


def run_lookalike_pass(jpeg_bytes, candidates, certainty, locality, api_key, request_started, use_cache=True):
    """Run LA-v1 once. Returns (meta, new_candidates, new_certainty).

    new_certainty is never above certainty. On any failure the inputs come back unchanged.
    """
    listed = lookalike_listed(candidates)
    meta = {
        "enabled": True,
        "model": lookalike_model(),
        "listed": [item["scientific_name"] for item in listed],
        "certainty_before": certainty,
        "outcome": "skipped",
        "reason": "",
        "ms": 0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "token_source": "",
        "error": "",
        "raw_reply": "",
    }
    if certainty not in ("likely", "confident"):
        meta["reason"] = "not_named"
        return meta, candidates, certainty
    if len(listed) < 2:
        meta["reason"] = "single_candidate"
        return meta, candidates, certainty
    timeout = min(model_call_timeout(), _time_left(request_started) - 2.0)
    if timeout < LOOKALIKE_MIN_SECONDS:
        meta["reason"] = "no_time"
        return meta, candidates, certainty
    prompt = lookalike_prompt(listed, locality)
    started = time.perf_counter()
    try:
        reply = _call_vision_model(jpeg_bytes, prompt, meta["model"], timeout, api_key, use_cache=use_cache, role="lookalike")
    except Exception as exc:  # never let the extra pass break an answer
        reply = {"ok": False, "error": f"exception:{type(exc).__name__}"}
    meta["ms"] = int(round((time.perf_counter() - started) * 1000))
    if reply.get("timing"):
        meta["timing"] = reply["timing"]
    if not reply.get("ok"):
        error = str(reply.get("error") or "failed")
        meta["outcome"] = "fallback"
        meta["reason"] = "timeout" if error == "timeout" else "call_failed"
        meta["error"] = error[:60]
        return meta, candidates, certainty
    data = reply.get("data") or {}
    usage = data.get("usage") if isinstance(data, dict) else None
    tokens, source = _prompt_tokens(data, prompt)
    meta["prompt_tokens"], meta["token_source"] = tokens, source
    if isinstance(usage, dict):
        out = usage.get("output_tokens", usage.get("completion_tokens"))
        meta["completion_tokens"] = out if isinstance(out, int) and not isinstance(out, bool) else None
    text = _extract_text(data)
    meta["raw_reply"] = (text or "")[:2000]
    decided = decide_lookalike(parse_lookalike_reply(text), listed, certainty)
    meta["outcome"] = decided["outcome"]
    meta["reason"] = decided["reason"]
    meta["chosen"] = decided["scientific_name"]
    new_certainty = cap_certainty(decided["certainty"], certainty)
    new_candidates = candidates
    if decided["outcome"] == "switch":
        new_candidates = _order_candidates(list(candidates), decided["scientific_name"])
    meta["certainty_after"] = new_certainty
    return meta, new_candidates, new_certainty


# --- Unconstrained first guess (FF-30) --------------------------------------
# Off by default (FINFINDR_FIRST_GUESS). A short features-only call runs in
# parallel with list load and the normal identify so agreement or on-list
# photos add little wall time. A mismatch second look runs only when the
# guess is off-list and differs from the normal result, and only if the
# job wall still has time. Code-enforced outcomes: hold, lookalike, unsure,
# or skip back to the normal result. Certainty is never raised, and a name
# change is capped at likely. Folding the first guess into the normal
# prompt is not used: that prompt still carries locality and the regional
# list, which is the inferred cause of the bass miss.

FIRST_GUESS_MARKER = "FIRST_GUESS"
FIRST_GUESS_COMPARE_MARKER = "FIRST_GUESS_COMPARE"
FIRST_GUESS_MIN_SECONDS = 8.0


def first_guess_enabled(debug=False, raw=None):
    """FINFINDR_FIRST_GUESS=1 turns the unconstrained first guess on. Default OFF.

    A debug first_guess=0/1 form field overrides the environment for one request.
    """
    forced = _eval_forced("FINFINDR_FIRST_GUESS")
    if forced is not None:
        return forced
    if debug and (raw or "").strip() in ("0", "1"):
        return raw.strip() == "1"
    flag = (os.environ.get("FINFINDR_FIRST_GUESS", "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def first_guess_timeout():
    """Seconds for each FF-30 model call. Default 60, still bounded by the job wall."""
    return _env_seconds("FINFINDR_FIRST_GUESS_TIMEOUT", 60, 8, 90)


def first_guess_model():
    name = (os.environ.get("FINFINDR_FIRST_GUESS_MODEL") or "").strip()
    return name if _safe_model_name(name) else "grok-4.7"


def first_guess_prompt():
    """Features-only prompt: no region, no coordinates, no marine/locality prior, no list."""
    return "\n".join([
        FIRST_GUESS_MARKER,
        "Identify the animal in this photo from visible features only.",
        "Do not use a region, location, map, habitat, or species list.",
        "Do not assume the animal is marine, freshwater, or terrestrial.",
        "Name the species that best matches what you can see.",
        "",
        "Reply in this exact format, with each field on its own line:",
        "Common name: <name>",
        "Scientific name: <name>",
        "Confidence: <high / medium / low>",
        "Trait: <one visible feature that supports this name>",
    ])


def first_guess_compare_prompt(guess, normal):
    """A small second-look prompt. It compares two names by visible features only."""
    guess_sci = guess.get("scientific_name") or ""
    guess_common = guess.get("common_name") or "no common name"
    guess_trait = guess.get("trait") or ""
    normal_sci = normal.get("scientific_name") or ""
    normal_common = normal.get("common_name") or "no common name"
    normal_trait = normal.get("trait") or ""
    lines = [
        FIRST_GUESS_COMPARE_MARKER,
        "The image is the animal to identify.",
        "Compare these two names using only visible features in the photo.",
        "Do not use a region, location, or species list as a reason to prefer one name.",
        "",
        f"Guess (from features only, not on the regional list): {guess_sci} ({guess_common})"
        + (f". Noted feature: {guess_trait}" if guess_trait else ""),
        f"List-matching result (on the regional list): {normal_sci} ({normal_common})"
        + (f". Noted feature: {normal_trait}" if normal_trait else ""),
        "",
        "Decide exactly one of:",
        '- "hold": the features support the guess, and the list-matching name lacks those features or fits less well.',
        '- "lookalike": the list-matching name is a better fit, and you can cite a clear distinguishing feature that is visible in this photo.',
        '- "unsure": you cannot tell, or the distinguishing features are not clearly visible.',
        "Do not give a confidence level. Do not name a third species.",
        "Reply with JSON only, no other text, in exactly this shape:",
        '{"decision": "hold | lookalike | unsure", '
        '"chosen": "<exact scientific name, or empty for unsure>", '
        '"cited_features": "<the visible distinguishing feature, or empty>", '
        '"reason": "<one sentence>"}',
    ]
    return "\n".join(lines)


def parse_first_guess_reply(text):
    scientific = exact_scientific_name(_field_value(text, "Scientific name") or "")
    if not scientific:
        return None
    confidence = (_field_value(text, "Confidence") or "medium").strip().lower()
    if confidence not in ("high", "medium", "low"):
        confidence = "medium"
    return {
        "scientific_name": scientific,
        "common_name": (_field_value(text, "Common name") or "").strip(),
        "confidence": confidence,
        "trait": (_field_value(text, "Trait") or "").strip(),
    }


def first_guess_certainty(confidence):
    """A first guess is never confident: there is no reference check on this path."""
    if (confidence or "").strip().lower() == "low":
        return "unsure"
    return "likely"


def scientific_names_agree(left, right):
    a = exact_scientific_name(left or "") or (left or "").strip()
    b = exact_scientific_name(right or "") or (right or "").strip()
    if not a or not b:
        return False
    return a.lower() == b.lower()


def _empty_first_guess_decision(reason, **extra):
    decision = {
        "enabled": True,
        "scientific_name": "",
        "common_name": "",
        "confidence": "",
        "on_list": False,
        "agrees": False,
        "outcome": "skip",
        "reason": reason,
        "cited_features": "",
        "guess_ms": 0,
        "compare_ms": 0,
        "model": first_guess_model(),
        "certainty_before": "",
        "certainty_after": "",
    }
    decision.update(extra)
    return decision


def decide_first_guess_compare(parsed, guess_name, normal_name, guess_trait, certainty_cap, normal_certainty=None):
    """Apply the FF-30 mismatch rules. Pure function; no model calls.

    Returns outcome (hold / lookalike / unsure / fallback), the name to show,
    a certainty that is never raised, a reason, and any cited features.

    A hold or a cited look-alike switch is capped at likely. If the second
    look is unsure or cannot tell, the normal name and its certainty are
    kept unchanged; UNSURE is only kept if the normal path already had it.
    """
    keep_certainty = normal_certainty if normal_certainty is not None else certainty_cap

    def result(outcome, name, certainty, reason, features=""):
        return {
            "outcome": outcome,
            "scientific_name": name,
            "certainty": cap_certainty(certainty, certainty_cap),
            "reason": reason,
            "cited_features": features,
        }

    def keep_normal(reason, features=""):
        return {
            "outcome": "unsure",
            "scientific_name": normal_name,
            "certainty": keep_certainty,
            "reason": reason,
            "cited_features": features,
        }

    if not isinstance(parsed, dict):
        return result("fallback", normal_name, certainty_cap, "malformed_reply")
    decision = str(parsed.get("decision") or "").strip().lower()
    if decision not in ("hold", "lookalike", "unsure"):
        return result("fallback", normal_name, certainty_cap, "unknown_decision")
    features = str(parsed.get("cited_features") or parsed.get("cited_feature") or "").strip()
    if decision == "unsure":
        return keep_normal("model_unsure", features)
    chosen_raw = str(parsed.get("chosen") or "").strip()
    chosen = exact_scientific_name(chosen_raw) if chosen_raw else ""
    if decision == "hold":
        if not chosen:
            chosen = guess_name
        if not scientific_names_agree(chosen, guess_name):
            return keep_normal("inconsistent_hold", features)
        supporting = features or (guess_trait or "")
        if not explicit_diagnostic_trait(supporting):
            return keep_normal("uncited_feature", features)
        return result(
            "hold",
            guess_name,
            cap_certainty(certainty_cap, "likely"),
            "guess_holds",
            supporting,
        )
    if not chosen:
        chosen = normal_name
    if scientific_names_agree(chosen, guess_name):
        return keep_normal("inconsistent_lookalike", features)
    if not scientific_names_agree(chosen, normal_name):
        return keep_normal("unlisted_choice", features)
    if not explicit_diagnostic_trait(features):
        return keep_normal("uncited_feature", features)
    return result("lookalike", normal_name, cap_certainty(keep_certainty, "likely"), "lookalike_with_visible_feature", features)


def log_first_guess_decision(decision):
    app.logger.info(
        "first_guess scientific=%s on_list=%s agrees=%s outcome=%s reason=%s "
        "cited_features=%s guess_ms=%s compare_ms=%s",
        decision.get("scientific_name") or "",
        decision.get("on_list"),
        decision.get("agrees"),
        decision.get("outcome") or "",
        decision.get("reason") or "",
        (decision.get("cited_features") or "")[:200],
        decision.get("guess_ms") or 0,
        decision.get("compare_ms") or 0,
    )


def start_first_guess(jpeg_bytes, api_key, request_started, use_cache=True):
    """Start the features-only call so it can overlap list load and identify."""
    decision = _empty_first_guess_decision("started", model=first_guess_model())
    timeout = min(first_guess_timeout(), _time_left(request_started) - 2.0)
    if timeout < FIRST_GUESS_MIN_SECONDS:
        decision["reason"] = "no_time"
        return None, decision
    prompt = first_guess_prompt()
    holder = {}
    started = time.perf_counter()

    def run():
        try:
            holder["reply"] = _call_vision_model(
                jpeg_bytes, prompt, first_guess_model(), timeout, api_key, use_cache=use_cache,
                role="first_guess",
            )
        except Exception as exc:  # never let the extra pass break an answer
            holder["reply"] = {"ok": False, "error": f"exception:{type(exc).__name__}", "ms": 0}

    thread = _start_thread(run, "finfindr-first-guess")
    return {
        "thread": thread,
        "holder": holder,
        "started": started,
        "timeout": timeout,
        "prompt": prompt,
    }, decision


def abandon_first_guess(handle):
    """Join a started first-guess thread on an early return so it is not left running."""
    if handle and handle.get("thread"):
        handle["thread"].join(max(0.2, float(handle.get("timeout") or 0.2) + 1.0))


def collect_first_guess(handle, decision):
    if not handle:
        return None, decision
    thread = handle["thread"]
    remaining = handle["timeout"] - (time.perf_counter() - handle["started"])
    thread.join(max(0.2, remaining + 1.0))
    decision["guess_ms"] = int(round((time.perf_counter() - handle["started"]) * 1000))
    if thread.is_alive():
        decision["outcome"] = "skip"
        decision["reason"] = "timeout"
        return None, decision
    reply = handle["holder"].get("reply") or {}
    if reply.get("ms") is not None:
        decision["guess_ms"] = reply.get("ms") or decision["guess_ms"]
    if reply.get("timing"):
        decision["guess_timing"] = reply["timing"]
    if not reply.get("ok"):
        error = str(reply.get("error") or "failed")
        decision["outcome"] = "skip"
        decision["reason"] = "timeout" if error == "timeout" else "call_failed"
        return None, decision
    parsed = parse_first_guess_reply(_extract_text(reply.get("data") or {}))
    if not parsed:
        decision["outcome"] = "skip"
        decision["reason"] = "malformed_reply"
        return None, decision
    decision["scientific_name"] = parsed["scientific_name"]
    decision["common_name"] = parsed["common_name"]
    decision["confidence"] = parsed["confidence"]
    decision["trait"] = parsed["trait"]
    decision["guess_certainty"] = first_guess_certainty(parsed["confidence"])
    return parsed, decision


def run_first_guess_compare(jpeg_bytes, guess, normal, api_key, request_started, use_cache=True):
    timeout = min(first_guess_timeout(), _time_left(request_started) - 2.0)
    if timeout < FIRST_GUESS_MIN_SECONDS:
        return None, 0, "no_time", None
    prompt = first_guess_compare_prompt(guess, normal)
    started = time.perf_counter()
    try:
        reply = _call_vision_model(
            jpeg_bytes, prompt, first_guess_model(), timeout, api_key, use_cache=use_cache,
            role="first_guess_compare",
        )
    except Exception as exc:
        reply = {"ok": False, "error": f"exception:{type(exc).__name__}"}
    ms = int(round((time.perf_counter() - started) * 1000))
    if reply.get("ms") is not None:
        ms = reply.get("ms") or ms
    timing = reply.get("timing")
    if not reply.get("ok"):
        error = str(reply.get("error") or "failed")
        return None, ms, "timeout" if error == "timeout" else "call_failed", timing
    return parse_lookalike_reply(_extract_text(reply.get("data") or {})), ms, "", timing


def apply_first_guess_to_result(
    *,
    decision,
    guess,
    shown,
    candidates,
    species,
    certainty,
    no_match,
    jpeg_bytes,
    api_key,
    request_started,
    use_cache,
):
    """Decide hold / lookalike / unsure / skip. Never raises certainty.

    An unsure or cannot-tell second look keeps the normal result and its
    certainty. A cited look-alike switch is capped at likely.
    """
    decision["certainty_before"] = certainty
    normal = (shown[0] if shown else {}) or {}
    normal_name = normal.get("scientific_name") or ""
    if not guess or no_match or not normal_name:
        decision["outcome"] = "skip"
        if no_match:
            decision["reason"] = "no_match"
        elif not guess:
            decision["reason"] = decision.get("reason") or "no_guess"
        else:
            decision["reason"] = "no_normal_result"
        decision["certainty_after"] = certainty
        return shown, candidates, certainty, None

    guess_name = guess["scientific_name"]
    decision["on_list"] = species_on_list(guess_name, species)
    decision["agrees"] = scientific_names_agree(guess_name, normal_name)
    certainty_cap = cap_certainty(certainty, first_guess_certainty(guess.get("confidence")))

    if decision["on_list"] or decision["agrees"]:
        decision["outcome"] = "on_list" if decision["on_list"] and not decision["agrees"] else "agree"
        decision["reason"] = "on_list" if decision["outcome"] == "on_list" else "agrees"
        decision["certainty_after"] = certainty
        return shown, candidates, certainty, None

    parsed, compare_ms, compare_error, compare_timing = run_first_guess_compare(
        jpeg_bytes,
        {
            "scientific_name": guess_name,
            "common_name": guess.get("common_name") or "",
            "trait": guess.get("trait") or "",
        },
        {
            "scientific_name": normal_name,
            "common_name": normal.get("common_name") or "",
            "trait": normal.get("trait") or "",
        },
        api_key,
        request_started,
        use_cache,
    )
    decision["compare_ms"] = compare_ms
    if compare_timing:
        decision["compare_timing"] = compare_timing
    if compare_error:
        decision["outcome"] = "skip"
        decision["reason"] = compare_error
        decision["certainty_after"] = certainty
        return shown, candidates, certainty, None

    decided = decide_first_guess_compare(
        parsed, guess_name, normal_name, guess.get("trait") or "", certainty_cap,
        normal_certainty=certainty,
    )
    decision["outcome"] = decided["outcome"]
    decision["reason"] = decided["reason"]
    decision["cited_features"] = decided.get("cited_features") or ""

    if decided["outcome"] == "fallback":
        decision["outcome"] = "skip"
        decision["certainty_after"] = certainty
        return shown, candidates, certainty, None

    if decided["outcome"] == "hold":
        if taxon_in_scope(guess_name) is False:
            decision["outcome"] = "skip"
            decision["reason"] = "not_marine"
            decision["certainty_after"] = certainty
            return shown, candidates, certainty, None
        confidence = guess.get("confidence") or "medium"
        if confidence == "high":
            confidence = "medium"
        held = {
            "scientific_name": guess_name,
            "common_name": guess.get("common_name") or "",
            "confidence": confidence,
            "trait": guess.get("trait") or decision.get("cited_features") or "",
            "off_list": not species_on_list(guess_name, species),
            "proposed_by": [{"model": first_guess_model(), "rank": 1, "confidence": confidence}],
        }
        rest = [
            item for item in (candidates or [])
            if (item.get("scientific_name") or "").lower() != guess_name.lower()
        ]
        candidates = [held] + rest
        shown = public_candidates(candidates, species, preserve_order=True)
        shown = _order_candidates(shown, guess_name)
        new_certainty = cap_certainty(decided["certainty"], "likely")
        decision["certainty_after"] = new_certainty
        return shown, candidates, new_certainty, new_certainty

    if decided["outcome"] == "unsure":
        # Never downgrade: keep the normal name and certainty. UNSURE only
        # if the normal path already had it.
        decision["certainty_after"] = certainty
        return shown, candidates, certainty, None

    decision["certainty_after"] = certainty
    return shown, candidates, certainty, None



# --- FF-28 v2: promote a strong UNCERTAIN answer (FINFINDR_UNSURE_PROMOTE) -----
# Off by default. No model calls. Both paths run only when the answer is
# already unsure, can only raise it to likely, and never to confident.
#   P1: certainty is read from the model's own on-list rank-1 candidate when
#       that is the shown top, not from an off-list follow-up item that was
#       placed in front of it. New certainty = max(current, rank-1's).
#   P2: a no-match caused only by a color word in the resolved common name is
#       cleared, under a narrow gate: good photo, on-list model rank-1 at
#       medium or high, #2 low or absent, no SPECIES_TRAITS card for the top.

def unsure_promote_enabled(debug=False, raw=None):
    """FINFINDR_UNSURE_PROMOTE=1 turns FF-28 v2 on. Default OFF.

    A debug unsure_promote=0/1 form field overrides the environment for one request.
    """
    forced = _eval_forced("FINFINDR_UNSURE_PROMOTE")
    if forced is not None:
        return forced
    if debug and (raw or "").strip() in ("0", "1"):
        return raw.strip() == "1"
    flag = (os.environ.get("FINFINDR_UNSURE_PROMOTE", "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def _max_certainty(a, b):
    return a if _CERTAINTY_ORDER.get(a or "unsure", 0) >= _CERTAINTY_ORDER.get(b or "unsure", 0) else b


def model_rank1_candidate(candidates):
    """The main pass's own first choice: the candidate with the lowest proposed rank."""
    best = None
    best_rank = None
    for item in candidates or []:
        ranks = [
            entry.get("rank") for entry in (item.get("proposed_by") or [])
            if isinstance(entry, dict) and isinstance(entry.get("rank"), int)
        ]
        if not ranks:
            continue
        rank = min(ranks)
        if best_rank is None or rank < best_rank:
            best, best_rank = item, rank
    return best


def _ff28_decision(path, reason, certainty_before, certainty_after, **extra):
    decision = {
        "path": path,
        "reason": reason,
        "certainty_before": certainty_before,
        "certainty_after": certainty_after,
    }
    decision.update(extra)
    return decision


def ff28_p1_certainty(candidates, shown, certainty, verification, species, no_match=False):
    """P1. Returns (certainty, decision). Never lowers; never above likely."""
    base = dict(top=(shown[0].get("scientific_name") if shown else ""))
    if certainty != "unsure":
        return certainty, _ff28_decision("none", "not_unsure", certainty, certainty, **base)
    if no_match:
        return certainty, _ff28_decision("none", "no_match", certainty, certainty, **base)
    if not shown:
        return certainty, _ff28_decision("none", "no_candidates", certainty, certainty, **base)
    if verification is not None and not passing_verification(verification):
        return certainty, _ff28_decision("none", "verification_disagreed", certainty, certainty, **base)
    top = shown[0]
    rank1 = model_rank1_candidate(candidates)
    top_name = (top.get("scientific_name") or "").lower()
    if not rank1 or (rank1.get("scientific_name") or "").lower() != top_name:
        return certainty, _ff28_decision("none", "top_not_model_rank1", certainty, certainty, **base)
    if top.get("off_list") or rank1.get("off_list") or not species_on_list(top.get("scientific_name"), species):
        return certainty, _ff28_decision("none", "top_off_list", certainty, certainty, **base)
    from_rank1 = cap_certainty(certainty_for([rank1], verification), "likely")
    new_certainty = cap_certainty(_max_certainty(certainty, from_rank1), "likely")
    new_certainty = _max_certainty(certainty, new_certainty)
    if new_certainty == certainty:
        return certainty, _ff28_decision(
            "none", "rank1_not_stronger", certainty, certainty,
            top_conf=rank1.get("confidence") or "", **base,
        )
    return new_certainty, _ff28_decision(
        "P1", "certainty_from_model_rank1", certainty, new_certainty,
        top_conf=rank1.get("confidence") or "", **base,
    )


def ff28_p2_clears_clash(shown, candidates, species, photo_quality, photo_text):
    """P2. True when a trait clash comes only from a common-name color word and the full gate holds."""
    decision = {"path": "none", "top": (shown[0].get("scientific_name") if shown else "")}
    if not shown:
        decision["reason"] = "no_candidates"
        return False, decision
    top = shown[0]
    name = top.get("scientific_name") or ""
    card = SPECIES_TRAITS.get(name.lower(), "")
    common = top.get("common_name") or ""
    second = shown[1].get("confidence") if len(shown) > 1 else None
    rank1 = model_rank1_candidate(candidates)
    clash_common = traits_contradict(photo_text, f"{common} {card}")
    clash_card = traits_contradict(photo_text, card) if card else False
    # FF-28 v3: the clash must be one observed color against the name's color word
    # (a "green" moray that looks brown). Two or more observed colors that all miss
    # the name describe a pattern, which points at a different species.
    visible_colors = sorted(_color_set(photo_text))
    decision.update({
        "visible_colors": visible_colors,
        "top_conf": top.get("confidence") or "",
        "second_conf": second or "",
        "photo_quality": photo_quality or "",
        "card_present": bool(card),
        "clash_common_name": bool(clash_common),
        "clash_card": bool(clash_card),
    })
    checks = (
        (photo_quality == "good", "photo_not_good"),
        (bool(rank1) and (rank1.get("scientific_name") or "").lower() == name.lower(), "top_not_model_rank1"),
        (not top.get("off_list") and species_on_list(name, species), "top_off_list"),
        ((top.get("confidence") or "") in ("medium", "high"), "top_not_medium_plus"),
        (second in (None, "", "low"), "second_not_low"),
        (not card, "trait_card_present"),
        (clash_common and not clash_card, "clash_not_common_name_only"),
        (len(visible_colors) == 1, "clash_not_single_color"),
    )
    for ok, reason in checks:
        if not ok:
            decision["reason"] = reason
            return False, decision
    decision["path"] = "P2"
    decision["reason"] = "common_name_color_clash_cleared"
    return True, decision


def log_ff28_decision(decision):
    app.logger.info(
        "ff28 path=%s reason=%s top=%s before=%s after=%s detail=%s",
        decision.get("path"), decision.get("reason"), decision.get("top"),
        decision.get("certainty_before"), decision.get("certainty_after"),
        json.dumps({k: v for k, v in decision.items() if k not in ("path", "reason", "top", "certainty_before", "certainty_after")}, sort_keys=True),
    )


_CONFIDENCE_RANK = {"high": 0, "medium": 1, "low": 2}


def sort_candidates(candidates):
    """High before medium before low, keeping the model's order inside one level."""
    ranked = list(enumerate(candidates or []))
    ranked.sort(key=lambda pair: (_CONFIDENCE_RANK.get((pair[1].get("confidence") or "medium"), 1), pair[0]))
    return [item for _, item in ranked]


def public_candidates(candidates, species, preserve_order=False):
    if not preserve_order:
        candidates = sort_candidates(candidates)
    chosen = []
    seen = set()
    in_list = 0
    off_list = 0
    for item in candidates:
        key = (item.get("scientific_name") or "").lower()
        if not key or key in seen:
            continue
        if item.get("off_list"):
            if off_list >= 2:
                continue
            off_list += 1
        else:
            if in_list >= 3:
                continue
            in_list += 1
        chosen.append(item)
        seen.add(key)
    resolved = resolve_common_names([item["scientific_name"] for item in chosen], species)
    cleaned = []
    for item in chosen:
        common = resolved.get(item["scientific_name"]) or item.get("common_name") or ""
        if common.lower() == (item.get("scientific_name") or "").lower():
            common = ""
        photo = item.get("reference_photo") or None
        if photo:
            photo = {
                "url": photo.get("url") or "",
                "attribution": photo.get("attribution") or "",
                "license": photo.get("license") or "",
                "source_url": photo.get("source_url") or "",
            }
        cleaned.append({
            "scientific_name": item["scientific_name"],
            "common_name": common,
            "confidence": item.get("confidence") or "medium",
            "trait": item.get("trait") or "",
            "off_list": bool(item.get("off_list")),
            "reference_photo": photo,
            "proposed_by": item.get("proposed_by") or [],
        })
    return cleaned


def discovery_enabled(debug, raw):
    """On by default. A debug discovery=0/1 field overrides FINFINDR_DISCOVERY."""
    if debug and (raw or "").strip() in ("0", "1"):
        return raw.strip() == "1"
    flag = (os.environ.get("FINFINDR_DISCOVERY", "1") or "1").strip().lower()
    return flag not in ("0", "false", "off", "no")


def range_km():
    """Radius for the range-extension rule. FINFINDR_RANGE_KM overrides 100."""
    raw = (os.environ.get("FINFINDR_RANGE_KM") or "").strip()
    if not raw:
        return 100
    try:
        value = float(raw)
    except ValueError:
        return 100
    return min(500, max(1, int(round(value))))


def range_record_limit():
    """Maximum research-grade records inside the radius that still count as unrecorded.

    The default is 0: no research-grade iNaturalist records within FINFINDR_RANGE_KM.
    Set FINFINDR_RANGE_MAX to allow a very small count.
    """
    raw = (os.environ.get("FINFINDR_RANGE_MAX") or "").strip()
    if not raw:
        return 0
    try:
        value = int(raw)
    except ValueError:
        return 0
    return min(10, max(0, value))


def range_rule_text():
    limit = range_record_limit()
    distance = range_km()
    if limit <= 0:
        return f"no research-grade iNaturalist records of the species within {distance} km"
    return f"at most {limit} research-grade iNaturalist records of the species within {distance} km"


def range_rule():
    return {
        "max_records": range_record_limit(),
        "radius_km": range_km(),
        "text": range_rule_text(),
    }


def parse_photo_quality(text):
    value = _field_value(_result_lines(text or ""), "Photo quality").lower()
    if value in ("good", "poor", "invalid"):
        return value
    return "good"


_UNUSABLE_PHOTO = re.compile(
    r"\b(?:blank|empty frame|tiny|too small|no animal|not an animal|not a living|"
    r"not a real animal|no visible animal|drawing|illustration|cartoon|painting|"
    r"nothing visible|no subject)\b",
    re.IGNORECASE,
)


_TOO_BLURRY = re.compile(
    r"\b(?:too blurry|completely blurry|hopelessly blurry|nothing in focus|too out of focus)\b",
    re.IGNORECASE,
)


def photo_is_usable(quality, issue):
    """Yes or no. No means no animal, or a blank, tiny, or too-blurry frame.

    Murky water and soft focus are still usable. This answer is not a score
    and must not change a later identification.
    """
    blob = issue or ""
    if _UNUSABLE_PHOTO.search(blob) or _TOO_BLURRY.search(blob):
        return False
    if (quality or "").lower() == "invalid" and _UNUSABLE_PHOTO.search(blob):
        return False
    return True


def photo_truly_unusable(quality, issue):
    """Backward-compatible name. True when the photo gate says no."""
    return not photo_is_usable(quality, issue)


_CLEAR_LAND_ANIMAL = re.compile(
    r"\b(?:domestic cat|house cat|felis catus|domestic dog|canis familiaris|"
    r"puppy|kitten|horse|cow|cattle|sheep|goat|chicken|livestock|pet dog|pet cat)\b",
    re.IGNORECASE,
)


def text_says_not_marine(text):
    """True only for a clear land pet or livestock when no taxon was resolved.

    Phrases such as "on grass" or "not a marine animal" are not enough: a sea
    lion on rocks and a gull on the beach are in scope.
    """
    return bool(_CLEAR_LAND_ANIMAL.search(text or ""))


# FF-36 no-name land phrases (attempted change, flag-gated, default OFF).
# Used only when FINFINDR_LAND_NOT_MARINE is on and there is no scientific name.
# The Photo issue line must contain one of these phrases. "Not a marine animal"
# alone is not enough. Bare livestock words (cattle, horse, sheep, goat, cow,
# dog, cat) are not in this list: they collide with named marine replies
# (Cattle Egret, horse conch) and must not be applied when a marine name is
# present. Bare "terrestrial" is also omitted: stored marine-iguana and ghost-crab
# replies use "terrestrial iguana/lizard" and "semi-terrestrial".
CLEARLY_TERRESTRIAL_PHRASES = (
    "terrestrial mammal",
    "land mammal",
    "land animal",
    "terrestrial animal",
    "terrestrial pet",
    "terrestrial canine",
    "terrestrial feline",
    "terrestrial carnivore",
    "terrestrial bird",
    "land bird",
)

# If any of these appear in the Photo issue line or the rest of the model reply,
# the no-name terrestrial-phrase rule must not fire. These are marine or coastal
# animals that sit on land, rocks, or beaches.
MARINE_ON_LAND_EXCEPTION_PHRASES = (
    "sea lion", "sealion", "seal", "walrus", "pinniped",
    "sea otter", "otter", "polar bear", "penguin",
    "marine iguana", "amblyrhynchus",
    "sea turtle", "marine turtle",
    "sea snake",
    "gull", "tern", "pelican", "heron", "egret", "cormorant",
    "frigatebird", "frigate bird", "booby", "tropicbird",
    "oystercatcher", "plover", "curlew", "sandpiper", "yellowlegs",
    "gannet", "albatross", "petrel", "shearwater", "skua", "jaeger",
    "auk", "murre", "guillemot", "puffin",
    "shorebird", "seabird", "sea bird", "wader", "wading bird", "osprey",
    "kingfisher", "turnstone",
    "dolphin", "whale", "porpoise", "orca", "manatee", "dugong", "cetacean",
    "marine mammal", "marine reptile", "marine bird",
    # PO 29 Nov 2026, 9:05 PM ET: contiguous crab phrases only.
    # "hermit crab" also matches "land hermit crab". "ghost crab" is not
    # added; it is not one of the three phrases the PO named.
    "land crab", "shore crab", "hermit crab",
)


def _phrase_regex(phrases):
    escaped = [re.escape(item) for item in sorted(phrases, key=len, reverse=True)]
    return re.compile(r"\b(?:%s)\b" % "|".join(escaped), re.IGNORECASE)


_CLEARLY_TERRESTRIAL = _phrase_regex(CLEARLY_TERRESTRIAL_PHRASES)
_MARINE_ON_LAND_EXCEPTION = _phrase_regex(MARINE_ON_LAND_EXCEPTION_PHRASES)


def clearly_terrestrial_phrase(issue):
    """The first clearly terrestrial phrase in the Photo issue line, else ''."""
    match = _CLEARLY_TERRESTRIAL.search(issue or "")
    return match.group(0).lower() if match else ""


def marine_on_land_exception(text):
    """The first marine-on-land exception phrase in the text, else ''."""
    match = _MARINE_ON_LAND_EXCEPTION.search(text or "")
    return match.group(0).lower() if match else ""


def no_name_land_phrase(issue, full_text=""):
    """The terrestrial phrase that should make a no-name reply NOT_MARINE, else ''.

    The Photo issue line must contain a clearly terrestrial phrase. "Not a
    marine animal" alone is not enough. If the issue line or the rest of the
    model reply names a marine-on-land animal (seal, sea lion, penguin,
    marine iguana, seabird, sea turtle, and the rest of
    MARINE_ON_LAND_EXCEPTION_PHRASES), this returns '' so the rule does not fire.
    Used only when FINFINDR_LAND_NOT_MARINE is on and there is no scientific name.
    """
    phrase = clearly_terrestrial_phrase(issue)
    if not phrase:
        return ""
    if marine_on_land_exception(issue) or marine_on_land_exception(full_text):
        return ""
    return phrase


# --- Land text guard (attempted change, flag-gated, default OFF) -----------------------------------
# Dog 416601824 in QA's FF-41w run (Dec 4 2026): the model rated the photo "invalid" and gave no
# scientific name, but its Photo issue / Notes lines said "terrestrial roadside scene", "terrestrial
# gas-station ... scene" or "land animal". The FF-36 no-name phrase rule reads only the Photo issue
# line and only its ten contiguous phrases, so those replies fell through to "can't identify".
# With FINFINDR_LAND_TEXT_GUARD=1 (only when no model named a scientific name) an explicit,
# unnegated land statement in the Photo issue, Notes or Group lines returns not_marine:
#   1. "terrestrial" followed, within three words, by a land noun ("terrestrial roadside",
#      "terrestrial gas-station ... scene", "terrestrial black-and-white mammal").
#   2. "land animal" / "land mammal" / "land bird" / "land pet".
#   3. "inland" together with a roadside / gas-station / railroad / pavement / lot word in one clause.
# It never fires when:
#   - any model named a scientific name (named rows keep the existing named-genus land table);
#   - the reply names a marine or coastal animal that sits on land (MARINE_ON_LAND_EXCEPTION_PHRASES,
#     plus ghost crab, nudibranch, shore fishes, ...);
#   - a focus line names a marine / coastal habitat (tidal, estuary, mangrove, reef, underwater, ...);
#   - a focus line denies a land animal ("no land animal", "not terrestrial");
#   - the cue is negated ("not terrestrial", "non-terrestrial") or qualified ("semi-terrestrial");
#   - "terrestrial" modifies a lizard, iguana, reptile, crab, turtle, snail or snake;
#   - the reply calls the subject a fish figurine / toy / carving or not a real animal.
# "Not a marine animal" alone is still not enough (PO rule, Plan G). No new model call, no prompt
# change. An authorised eval request may set LAND_TEXT_GUARD=1 for one request (EVAL_OVERRIDE_FLAGS).
LAND_TEXT_GUARD_FLAG = "FINFINDR_LAND_TEXT_GUARD"

_LTG_LAND_NOUNS = (
    r"scenes?|roadsides?|road\s+sides?|lots?|settings?|gas[- ]stations?|yards?|gardens?|lawns?|parks?|"
    r"fields?|mammals?|animals?|pets?|quadrupeds?|canines?|felines?|carnivor(?:e|es|ans?)|dogs?|cats?|birds?"
)
_LTG_TERRESTRIAL = re.compile(
    r"\bterrestrial\b((?:\s+[\w'-]+){0,3}?)\s+(?P<noun>" + _LTG_LAND_NOUNS + r")\b", re.IGNORECASE,
)
_LTG_LAND_ANIMAL = re.compile(r"\bland[- ](?:animals?|mammals?|birds?|pets?)\b", re.IGNORECASE)
_LTG_INLAND_SCENE_WORDS = r"roadsides?|road\s+sides?|gas[- ]stations?|railroads?|railways?|rail\s+crossings?|pavements?|lots?"
_LTG_INLAND_SCENE = re.compile(
    r"\binland\b[^.;|]{0,60}\b(?:" + _LTG_INLAND_SCENE_WORDS + r")\b"
    r"|\b(?:" + _LTG_INLAND_SCENE_WORDS + r")\b[^.;|]{0,60}\binland\b",
    re.IGNORECASE,
)
# A negation word shortly before the cue ("not a terrestrial roadside", "no land animal").
_LTG_NEGATION = re.compile(
    r"(?:\bnot\b|\bno\b|\bnever\b|\bisn'?t\b|\baren'?t\b|\bwithout\b|\bnor\b|\bneither\b|\bunlike\b|"
    r"\brather\s+than\b|\bhardly\b)(?:\s+\w+){0,2}\s*$",
    re.IGNORECASE,
)
# A habitat qualifier glued before "terrestrial"/"inland" ("semi-terrestrial", "coastal inland").
_LTG_QUALIFIER_BEFORE = re.compile(
    r"\b(?:semi|non|marine|sea|shore|coastal|aquatic|ocean|intertidal|tidal|beach)[-\s]*$", re.IGNORECASE,
)
# A focus line that says there is no land / terrestrial animal. "not inland" alone is not a denial
# ("inland gas station, not a marine animal" is a land statement).
_LTG_DENIAL = re.compile(
    r"\b(?:not|no|never|isn'?t|aren'?t)\b(?:\s+(?!inland\b)\w+){0,3}\s+(?:terrestrial|land)\b",
    re.IGNORECASE,
)
# Marine / coastal habitats in a focus line: the guard does not trust a land cue there.
_LTG_MARINE_HABITAT = re.compile(
    r"\b(?:tidal|subtidal|estuar(?:y|ies|ine)|mangroves?|salt\s+marsh(?:es)?|lagoons?|coral\s+reefs?|reefs?|"
    r"rock\s*pools?|splash\s+zone|surf\s+zone|breakwaters?|jett(?:y|ies)|piers?|docks?|mudflats?|mud\s+flats?|"
    r"harbou?rs?|marinas?|underwater|salt\s*water|sea\s*water|brackish)\b",
    re.IGNORECASE,
)
# Marine / coastal animals that sit on land, beyond MARINE_ON_LAND_EXCEPTION_PHRASES.
LAND_TEXT_GUARD_EXTRA_MARINE_PHRASES = (
    "ghost crab", "crab", "crabs", "nudibranch", "sea slug", "periwinkle", "nerite", "limpet",
    "shore fish", "tidepool", "tide pool", "intertidal", "haul out", "hauled out", "hauled-out",
    "basking", "sea bird", "pelagic", "elephant seal", "monk seal",
)
# The subject is an object, not an animal: never a land-animal decision.
LAND_TEXT_GUARD_NOT_REAL_ANIMAL_PHRASES = (
    "figurine", "toy", "carving", "carved", "sculpture", "statue", "ornament", "decorative model", "decoy",
    "lure", "not a real animal", "not a living", "painting", "drawing", "illustration", "cartoon",
    "stuffed", "plush",
)
_LTG_EXTRA_MARINE = _phrase_regex(LAND_TEXT_GUARD_EXTRA_MARINE_PHRASES)
_LTG_NOT_REAL = _phrase_regex(LAND_TEXT_GUARD_NOT_REAL_ANIMAL_PHRASES)
_LTG_LINE = re.compile(r"^([A-Za-z][A-Za-z 0-9-]{0,30}?)\s*:\s*(.*)$")
_LTG_CANDIDATE_LABEL = re.compile(r"^(?:candidate|off-?list)\s*\d+$")
_LTG_FOCUS_LABELS = ("photo issue", "notes", "group")


def land_text_guard_enabled():
    """FINFINDR_LAND_TEXT_GUARD=1 turns the land text guard on. Default OFF."""
    forced = _eval_forced(LAND_TEXT_GUARD_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(LAND_TEXT_GUARD_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def _ltg_focus_lines(reply):
    """The Photo issue, Notes and Group lines (wrapped continuation lines joined)."""
    segments = []
    for line in _result_lines(reply or "").split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        match = _LTG_LINE.match(stripped)
        if match:
            segments.append([match.group(1).strip().lower(), match.group(2).strip()])
        elif segments:
            segments[-1][1] += " " + stripped
    return [text for label, text in segments if label in _LTG_FOCUS_LABELS and not _LTG_CANDIDATE_LABEL.match(label)]


def _ltg_negated_or_qualified(text, start):
    before = text[max(0, start - 30):start]
    before = re.split(r"[.;,|]", before)[-1]
    return bool(_LTG_NEGATION.search(before) or _LTG_QUALIFIER_BEFORE.search(before))


def land_text_guard_block(reply):
    """Why the guard must not fire on this reply ('' when nothing blocks it)."""
    blob = reply or ""
    exception = marine_on_land_exception(blob)
    if exception:
        return "marine_on_land:" + exception
    match = _LTG_EXTRA_MARINE.search(blob)
    if match:
        return "marine_word:" + match.group(0).lower()
    match = _LTG_NOT_REAL.search(blob)
    if match:
        return "not_real_animal:" + match.group(0).lower()
    for text in _ltg_focus_lines(blob):
        match = _LTG_MARINE_HABITAT.search(text)
        if match:
            return "marine_habitat:" + match.group(0).lower()
        match = _LTG_DENIAL.search(text)
        if match:
            return "land_denied:" + match.group(0).lower()
    return ""


def land_text_guard_cue(reply):
    """The first explicit land statement in the Photo issue / Notes / Group lines, else ''.

    Returns '' when the reply carries a marine-on-land exception, a marine word or habitat, denies a
    land animal, or says the subject is not a real animal. Pure string logic; no network.
    """
    if land_text_guard_block(reply):
        return ""
    for text in _ltg_focus_lines(reply):
        for pattern in (_LTG_TERRESTRIAL, _LTG_LAND_ANIMAL, _LTG_INLAND_SCENE):
            for match in pattern.finditer(text):
                if _ltg_negated_or_qualified(text, match.start()):
                    continue
                return match.group(0).strip()
    return ""


def mark_unlisted_candidates(candidates, species):
    """A medium or low name that is not in the regional list is an off-list proposal."""
    listed = {(item.get("scientific") or "").lower() for item in species or [] if isinstance(item, dict)}
    promoted = 0
    for item in candidates:
        if item.get("off_list"):
            continue
        if item.get("scientific_name", "").lower() in listed:
            continue
        if (item.get("confidence") or "medium") in ("low", "medium"):
            item["off_list"] = True
            promoted += 1
    return promoted


def app_commit():
    return (os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_COMMIT") or "").strip()


def apply_verify_rates(meta, attempted, ok, checked, passed, skipped):
    """Per-request rates. A skipped check is 0 with a reason, never null."""
    reason = skipped or ""
    meta["verify_skipped"] = reason
    meta["verify_attempted"] = bool(attempted)
    if attempted and checked:
        meta["verify_pass_rate"] = round(passed / checked, 4)
        meta["verify_pass_reason"] = reason
    else:
        meta["verify_pass_rate"] = 0
        meta["verify_pass_reason"] = reason or "not_run"
    meta["verify_success_rate"] = (1.0 if ok else 0.0) if attempted else 0.0
    meta["commit"] = app_commit()
    return meta


def haversine_km(lat1, lng1, lat2, lng2):
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.asin(min(1.0, math.sqrt(a)))


def _obs_coordinates(obs):
    geo = (obs.get("geojson") or {}).get("coordinates") or []
    if len(geo) == 2 and geo[0] is not None and geo[1] is not None:
        return float(geo[1]), float(geo[0])
    location = obs.get("location") or ""
    if isinstance(location, str) and "," in location:
        lat_text, lng_text = location.split(",", 1)
        try:
            return float(lat_text), float(lng_text)
        except ValueError:
            return None, None
    return None, None


def count_research_records(scientific, lat, lng, radius, place_id=None, bbox=None, not_id=None):
    """How many research-grade records iNaturalist has in this radius or place. None if the lookup fails."""
    params = {
        "taxon_name": scientific,
        "quality_grade": "research",
        "verifiable": "true",
        "per_page": 1,
        "locale": "en",
    }
    if not_id:
        params["not_id"] = not_id
    if lat is not None and lng is not None:
        params.update({"lat": lat, "lng": lng, "radius": radius})
    elif place_id:
        params["place_id"] = place_id
    elif bbox:
        params.update(bbox)
    else:
        return None
    payload = _inat_json(_OBS_URL, params, INAT_TIMEOUT)
    if not payload or "total_results" not in payload:
        return None
    try:
        return int(payload.get("total_results") or 0)
    except (TypeError, ValueError):
        return None


def nearest_research_records(scientific, lat, lng, limit=3):
    """Nearest research-grade observations, sorted by distance so the order is stable."""
    if lat is None or lng is None:
        return []
    payload = _inat_json(_OBS_URL, {
        "taxon_name": scientific,
        "quality_grade": "research",
        "geo": "true",
        "lat": lat,
        "lng": lng,
        "radius": 500,
        "per_page": 20,
        "order_by": "observed_on",
        "order": "desc",
        "locale": "en",
    }, INAT_TIMEOUT)
    rows = list((payload or {}).get("results") or [])
    if not rows:
        payload = _inat_json(_OBS_URL, {
            "taxon_name": scientific,
            "quality_grade": "research",
            "geo": "true",
            "per_page": 20,
            "order_by": "observed_on",
            "order": "desc",
            "locale": "en",
        }, INAT_TIMEOUT)
        rows = list((payload or {}).get("results") or [])
    found = []
    for obs in rows:
        if not isinstance(obs, dict) or not obs.get("id"):
            continue
        olat, olng = _obs_coordinates(obs)
        if olat is None:
            continue
        found.append({
            "distance_km": round(haversine_km(lat, lng, olat, olng), 1),
            "place": obs.get("place_guess") or "",
            "date": obs.get("observed_on") or "",
            "url": f"https://www.inaturalist.org/observations/{obs['id']}",
        })
    found.sort(key=lambda item: (item["distance_km"], item["url"]))
    return found[:limit]


_COLOR_WORDS = {
    "red": "red", "orange": "orange", "yellow": "yellow", "green": "green",
    "blue": "blue", "purple": "purple", "pink": "pink", "black": "black",
    "white": "white", "brown": "brown", "grey": "gray", "gray": "gray",
    "scarlet": "red", "crimson": "red", "azure": "blue",
}


def _color_set(text):
    words = re.findall(r"[a-z]+", (text or "").lower())
    return {_COLOR_WORDS[word] for word in words if word in _COLOR_WORDS}


def colors_contradict(visible_text, species_text):
    """True when the photo notes name a color the species name does not share."""
    visible = _color_set(visible_text)
    named = _color_set(species_text)
    if not visible or not named:
        return False
    return visible.isdisjoint(named)


def _without_negations(text):
    return re.sub(r"\bnot\b[^,.;]*", " ", text or "", flags=re.IGNORECASE)


def traits_contradict(photo_text, species_text):
    """Color, shape, or pattern in the photo description that the species does not have."""
    if colors_contradict(photo_text, _without_negations(species_text)):
        return True
    photo = (photo_text or "").lower()
    species = (species_text or "").lower()
    positive = _without_negations(species_text).lower()
    lattice = ("lattice", "tile", "red mesh", "mesh pattern")
    denies_lattice = any(phrase in species for phrase in (
        "not a red tile lattice", "not a red lattice", "no red lattice", "not a cream lattice",
    ))
    if any(word in photo for word in lattice) and denies_lattice:
        return True
    photo_slender = any(word in photo for word in ("slender", "cylindrical arm"))
    species_inflated = any(word in positive for word in ("inflated", "short broad", "cushion"))
    species_slender = any(word in positive for word in ("slender", "cylindrical"))
    if photo_slender and species_inflated and not species_slender:
        return True
    photo_inflated = any(word in photo for word in ("inflated", "knobby", "conical knob"))
    if photo_inflated and species_slender and not species_inflated:
        return True
    return False


def scope_setting():
    """FINFINDR_SCOPE selects which ancestry list is in scope. Default is marine."""
    raw = (os.environ.get("FINFINDR_SCOPE") or "marine").strip().lower()
    return raw or "marine"


def allowed_scope_names():
    """None means every animal is in scope. Otherwise a set of ancestry names."""
    mode = scope_setting()
    if mode in ("all", "any", "off"):
        return None
    if mode == "marine":
        # Flag off returns the same object as before this change (byte-for-byte current allow-list).
        if land_not_marine_enabled():
            return MARINE_SCOPE_ANCESTORS | WATER_BIRD_SCOPE_ANCESTORS | WATER_BIRD_GENERA
        return MARINE_SCOPE_ANCESTORS
    names = {part.strip().lower() for part in mode.split(",") if part.strip()}
    return names or MARINE_SCOPE_ANCESTORS


def _ancestor_names(taxon):
    names = set()
    if not isinstance(taxon, dict):
        return names
    for key in ("name", "iconic_taxon_name"):
        if taxon.get(key):
            names.add(str(taxon[key]).strip().lower())
    for ancestor in taxon.get("ancestors") or []:
        if isinstance(ancestor, dict) and ancestor.get("name"):
            names.add(str(ancestor["name"]).strip().lower())
        elif isinstance(ancestor, str) and ancestor.strip():
            names.add(ancestor.strip().lower())
    return names


def ancestry_in_scope(taxon, allowed=None):
    """True, False, or None when the ancestry does not decide.

    A land group inside a marine phylum, such as a land snail, is out of scope
    unless the active scope list names that land group itself.
    """
    if allowed is None:
        allowed = allowed_scope_names()
    if allowed is None:
        return True
    names = _ancestor_names(taxon)
    if not names:
        return None
    land_hits = names & TERRESTRIAL_SCOPE_EXCEPTIONS
    if land_hits and not (land_hits & allowed):
        return False
    if names & allowed:
        return True
    iconic = str((taxon or {}).get("iconic_taxon_name") or "").strip().lower()
    # Mammalia and Aves contain both marine and land species. An iNaturalist
    # search often returns the class and an empty ancestor list. That is not
    # enough to call the animal terrestrial.
    if iconic in ("mammalia", "aves") or names & {"mammalia", "aves"}:
        if not _ancestors_resolved(taxon):
            return None
        return False
    if names & LAND_ICONIC_TAXA:
        return False
    return None


def _ancestors_resolved(taxon):
    """True when the taxon record includes named ancestors, not only a class."""
    if not isinstance(taxon, dict):
        return False
    for ancestor in taxon.get("ancestors") or []:
        if isinstance(ancestor, dict) and ancestor.get("name"):
            return True
        if isinstance(ancestor, str) and ancestor.strip():
            return True
    return False


def _taxon_from_payload(payload, scientific):
    if not isinstance(payload, dict):
        return None
    wanted = (scientific or "").strip().lower()
    results = payload.get("results")
    if isinstance(results, list):
        for item in results:
            if isinstance(item, dict) and (item.get("name") or "").strip().lower() == wanted:
                return item
        if len(results) == 1 and isinstance(results[0], dict):
            return results[0]
        return None
    if (payload.get("name") or "").strip().lower() == wanted or payload.get("ancestors") or payload.get("ancestor_ids"):
        return payload
    return None


# Clearly freshwater groups used only as a positive inland check when WoRMS
# does not already say the taxon is marine. This is not a complete taxonomy.
FRESHWATER_INLAND_ANCESTORS = frozenset({
    "cyprinidae",
    "carassius",
    "centrarchidae",
    "micropterus",
    "lepomis",
    "ictaluridae",
    "catostomidae",
    "poeciliidae",
    "esocidae",
    "percidae",
})


def _worms_bool(row, *keys):
    if not isinstance(row, dict):
        return None
    for key in keys:
        if key not in row or row.get(key) is None:
            continue
        if row.get(key) is True or str(row.get(key)).lower() in ("true", "1"):
            return True
        if row.get(key) is False or str(row.get(key)).lower() in ("false", "0"):
            return False
    return None


def _worms_habitat(scientific):
    """WoRMS habitat flags. None when the lookup does not answer."""
    if not scientific or (call_time_left() is not None and call_time_left() < 1.5):
        return None
    quoted = requests.utils.quote(scientific)
    payload = _external_json(
        f"https://www.marinespecies.org/rest/AphiaRecordsByName/{quoted}",
        {"like": "false", "marine_only": "false"},
    )
    rows = payload if isinstance(payload, list) else None
    if rows is None and isinstance(payload, dict):
        rows = payload.get("results") or payload.get("data")
    if not isinstance(rows, list):
        return None
    wanted = scientific.lower()
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = (row.get("scientificname") or row.get("scientificName") or row.get("name") or "")
        if name and name.lower() != wanted:
            continue
        habitat = {
            "marine": _worms_bool(row, "isMarine", "is_marine", "marine"),
            "freshwater": _worms_bool(row, "isFreshwater", "is_freshwater", "freshwater"),
            "brackish": _worms_bool(row, "isBrackish", "is_brackish", "brackish"),
            "terrestrial": _worms_bool(row, "isTerrestrial", "is_terrestrial", "terrestrial"),
        }
        if any(value is not None for value in habitat.values()):
            return habitat
    return None


def _worms_is_marine(scientific):
    """WoRMS/OBIS isMarine. True, False, or None when the lookup does not answer."""
    habitat = _worms_habitat(scientific)
    if not habitat:
        return None
    if habitat["marine"] is True:
        return True
    if habitat["marine"] is False:
        if habitat["brackish"] is True:
            return True
        return False
    return None


def apply_discovery_range_checks(
    *,
    discover,
    focus,
    photo_quality,
    lat,
    lng,
    request_started,
    ff28_p2_fired,
    exclude_observation,
    species,
    shown,
    strong_id,
    verification,
    certainty,
    discovery,
    notable_note,
    evidence,
    record_count,
    discovery_checked,
    off_list_proposed,
    rule,
    check_target_anyway=False,
):
    """Apply the discovery / off-list range checks to the current top answer.

    This is the existing discovery branch, moved here so the BioCLIP switch
    can run the same checks against a switch target. Mutates shown off-list
    flags the same way the inline branch did.
    """
    attempted = bool(
    discover and focus and (photo_quality == "good" or check_target_anyway) and lat is not None and lng is not None
    and _time_left(request_started) >= 3 and (not ff28_p2_fired or check_target_anyway)
    )
    if attempted:
        record_count = count_research_records(
            focus, lat, lng, rule["radius_km"], not_id=exclude_observation or None
        )
        discovery_checked = record_count is not None
        evidence.append(f"range_rule={rule['text']}")
        if record_count is not None:
            evidence.append(f"records_in_radius={record_count}")
        unrecorded = record_count is not None and record_count <= rule["max_records"]
        off_list_focus = False
        if focus and record_count is not None:
            listed_names = {(item.get("scientific") or "").lower() for item in species}
            listed_here = focus.lower() in listed_names
            for item in shown:
                name = (item.get("scientific_name") or "").lower()
                if name in listed_names and name != focus.lower():
                    item["off_list"] = False
                if name != focus.lower():
                    continue
                if record_count > rule["max_records"] or (listed_here and record_count > 0):
                    item["off_list"] = False
                elif (
                    record_count <= rule["max_records"]
                    and not listed_here
                    and ((item.get("confidence") or "medium") in ("low", "medium") or item.get("off_list"))
                ):
                    if not item.get("off_list"):
                        off_list_proposed += 1
                    item["off_list"] = True
        off_list_focus = bool(shown and shown[0].get("off_list"))
        range_ready = strong_id or off_list_focus
        range_evidence = external_range_evidence(focus, lat, lng, rule["radius_km"]) if unrecorded and range_ready else {"state": "", "source": ""}
        range_status = range_evidence.get("state") or ""
        if range_status:
            evidence.append(f"external_range={range_status}")
            if range_evidence.get("source"):
                evidence.append(f"external_range_source={range_evidence['source']}")
        if unrecorded and range_ready and range_status == "absent":
            if _time_left(request_started) >= 2:
                nearest = nearest_research_records(focus, lat, lng)
            else:
                nearest = []
            traits = [item.get("trait") for item in shown if item.get("trait")]
            if verification and verification.get("trait"):
                traits = [verification["trait"]] + [trait for trait in traits if trait != verification["trait"]]
            discovery = {
                "type": "possible_range_extension",
                "scientific_name": focus,
                "common_name": shown[0].get("common_name") or "",
                "records_in_region": record_count,
                "radius_km": rule["radius_km"],
                "nearest_records": nearest,
                "nearest_known_record_km": nearest[0]["distance_km"] if nearest else None,
                "nearest_known_record_source": "iNaturalist" if nearest else "",
                "traits": [trait for trait in traits if trait][:3],
                "rule": rule,
                "external_range": range_status or "unknown",
                "external_range_source": range_evidence.get("source") or "",
            }
            evidence.append("verification_agreed" if strong_id else "off_list_range_unverified")
            if not strong_id and certainty == "confident":
                certainty = "likely"
        elif off_list_focus:
            discovery = {
                "type": "off_list",
                "scientific_name": focus,
                "common_name": shown[0].get("common_name") or "",
                "records_in_region": record_count,
                "radius_km": rule["radius_km"],
                "nearest_records": [],
                "traits": [item.get("trait") for item in shown if item.get("trait")][:3],
                "rule": rule,
                "external_range": range_status or "unknown",
                "external_range_source": range_evidence.get("source") or "",
                "note": "This species is not on the regional list.",
            }
            evidence.append("off_list_kept")
        elif unrecorded and strong_id and range_status == "unknown":
            certainty = "unsure"
            notable_note = (
                f"{shown[0].get('common_name') or focus} has {record_count} research-grade "
                f"iNaturalist records within {rule['radius_km']} km, but outside range evidence "
                "could not be checked. This is not flagged as a range extension."
            )
            evidence.append("range_evidence_unavailable")
        elif unrecorded and not strong_id and not off_list_focus:
            notable_note = (
                f"{shown[0].get('common_name') or focus} has {record_count} research-grade "
                f"iNaturalist records within {rule['radius_km']} km. That would be notable if the identification is confirmed, "
                "but this photo is not strong enough to flag a range extension."
            )
            evidence.append("notable_if_confirmed")
    return {
        "attempted": attempted,
        "shown": shown,
        "certainty": certainty,
        "discovery": discovery,
        "notable_note": notable_note,
        "evidence": evidence,
        "record_count": record_count,
        "discovery_checked": discovery_checked,
        "off_list_proposed": off_list_proposed,
    }


def species_on_list(scientific, species):
    wanted = (scientific or "").strip().lower()
    if not wanted:
        return False
    for item in species or []:
        if isinstance(item, dict) and (item.get("scientific") or "").strip().lower() == wanted:
            return True
    return False


def _not_in_region_habitat_fields(habitat):
    if not habitat:
        return {
            "worms_marine": None,
            "worms_brackish": None,
            "worms_freshwater": None,
            "worms_terrestrial": None,
        }
    return {
        "worms_marine": habitat.get("marine"),
        "worms_brackish": habitat.get("brackish"),
        "worms_freshwater": habitat.get("freshwater"),
        "worms_terrestrial": habitat.get("terrestrial"),
    }


def taxon_is_freshwater_or_inland(scientific, habitat=None):
    """True only for a freshwater or aquatic fish with positive evidence.

    Birds and other land animals never qualify. WoRMS terrestrial is never
    a reason to attach the not-in-region note. A fish WoRMS flags marine
    never qualifies, whether or not it is also flagged freshwater. Unknown habitat is False unless the taxon is in the known
    freshwater fish families.
    """
    if not scientific:
        return False
    if habitat is None:
        habitat = _worms_habitat(scientific)
    if habitat and habitat.get("terrestrial") is True:
        return False
    # FF-27 v3 (attempted change): the v1 marine veto, restored. A species WoRMS flags
    # marine never gets the note, even when it is also flagged freshwater or brackish
    # (euryhaline: Dicentrarchus labrax, Morone saxatilis).
    if habitat and habitat.get("marine") is True:
        return False
    taxon = fetch_inat_taxon(scientific)
    names = _ancestor_names(taxon) if taxon else set()
    iconic = str((taxon or {}).get("iconic_taxon_name") or "").strip().lower()
    if iconic in LAND_ICONIC_TAXA or (names & LAND_ICONIC_TAXA):
        return False
    is_freshwater_family = bool(names & FRESHWATER_INLAND_ANCESTORS)
    is_ray_finned = "actinopterygii" in names or iconic == "actinopterygii"
    if is_freshwater_family:
        return True
    if is_ray_finned and habitat and habitat.get("freshwater") is True:
        return True
    return False


def _not_in_region_decision_base(record_count, region, lat, lng, reason, habitat=None):
    decision = {
        "fired": False,
        "reason": reason,
        "records_in_radius": record_count,
        "gps_in_region": gps_in_note_region(region, lat, lng),
        "region": None,
    }
    decision.update(_not_in_region_habitat_fields(habitat))
    return decision


def evaluate_not_in_region(
    *,
    focus,
    common,
    species,
    no_match,
    region,
    lat,
    lng,
    location_fallback,
    certainty,
    record_count,
):
    """Decide whether to attach the note. Never fetches a new record count."""
    decision = _not_in_region_decision_base(record_count, region, lat, lng, "no_focus")
    if no_match:
        decision["reason"] = "no_match"
        return decision, None
    if not focus:
        return decision, None
    if species_on_list(focus, species):
        decision["reason"] = "on_list"
        return decision, None
    habitat = _worms_habitat(focus)
    decision.update(_not_in_region_habitat_fields(habitat))
    if habitat and habitat.get("terrestrial") is True:
        decision["reason"] = "worms_terrestrial"
        return decision, None
    if not taxon_is_freshwater_or_inland(focus, habitat=habitat):
        decision["reason"] = "not_freshwater_fish"
        return decision, None
    region_name = real_note_region_name(region, lat, lng, location_fallback)
    if not region_name:
        decision["reason"] = "no_real_region_name"
        return decision, None
    decision["region"] = region_name
    if records_block_not_in_region(region, lat, lng, record_count):
        decision["reason"] = "records_in_region"
        return decision, None
    if certainty == "unsure":
        decision["reason"] = "unsure"
        return decision, None
    if certainty not in ("likely", "confident"):
        decision["reason"] = "unsure"
        return decision, None
    decision["fired"] = True
    decision["reason"] = "attached"
    return decision, build_not_in_region_flag(common, focus, region, lat, lng, location_fallback)


def log_not_in_region_decision(decision, scientific=""):
    """One log line for every fire or no-fire decision."""
    app.logger.info(
        "not_in_region fired=%s reason=%s records_in_radius=%s gps_in_region=%s "
        "worms_marine=%s worms_brackish=%s worms_freshwater=%s worms_terrestrial=%s "
        "region=%s scientific=%s",
        (decision or {}).get("fired"),
        (decision or {}).get("reason"),
        (decision or {}).get("records_in_radius"),
        (decision or {}).get("gps_in_region"),
        (decision or {}).get("worms_marine"),
        (decision or {}).get("worms_brackish"),
        (decision or {}).get("worms_freshwater"),
        (decision or {}).get("worms_terrestrial"),
        (decision or {}).get("region") or "",
        scientific or "",
    )


def build_not_in_region_flag(common, scientific, region, lat, lng, location_fallback=False):
    region_name = effective_region_label(region, lat, lng, location_fallback)
    return {
        "region": region_name,
        "text": not_in_region_text(region_name),
        "display": not_in_region_display(common, scientific, region_name),
    }


def fetch_inat_taxon(scientific):
    """Species record, including ancestors from /v1/taxa/{id}.

    The search endpoint often returns iconic_taxon_name and an empty ancestors
    list. The id endpoint has the ancestor names the scope check needs. Both
    responses are cached by _inat_json.
    """
    if not scientific:
        return None
    payload = _inat_json(
        _TAXA_URL,
        {"q": scientific, "rank": "species", "per_page": 5, "locale": "en"},
        INAT_TIMEOUT,
    )
    match = None
    for item in (payload or {}).get("results") or []:
        if (
            isinstance(item, dict)
            and item.get("rank") in _SPECIES_RANKS
            and (item.get("name") or "").lower() == scientific.lower()
        ):
            match = item
            break
    if not match:
        return None
    if _ancestors_resolved(match):
        return match
    taxon_id = match.get("id")
    if not taxon_id or (call_time_left() is not None and call_time_left() < 1.5):
        return match
    full = _inat_json(f"{_TAXA_URL}/{taxon_id}", {}, INAT_TIMEOUT)
    resolved = _taxon_from_payload(full, scientific)
    if resolved and (_ancestors_resolved(resolved) or resolved.get("ancestor_ids")):
        if not resolved.get("iconic_taxon_name"):
            resolved["iconic_taxon_name"] = match.get("iconic_taxon_name")
        return resolved
    return match


# --- FF-36: land animals are NOT_MARINE (attempted change, flag-gated, default OFF) ---------------
# Fred: dogs, cats and other land animals always get NOT_MARINE. Today the gate depends on a live
# iNaturalist taxon lookup that must resolve the named species' ancestors. When that lookup does not
# answer, or the model names a subspecies ("Canis lupus familiaris") or an unlisted name, the status
# is None and the named land animal is shown as UNSURE. With FINFINDR_LAND_NOT_MARINE=1 a fixed,
# in-code table of clearly terrestrial genera decides before any lookup. It makes no network call, and
# it turns a lookup result of None or True into False for land genera. With the flag on it also
# widens scope for the water-bird groups below (PO 2026-11-28 8:39 PM ET). Flag off leaves the
# existing allow-list and lookup path unchanged.
# Birds are split: wading, sea, shore and the water-bird groups below stay in scope (they are not
# in the land table). Marine mammals, marine reptiles and the sea otter / polar bear are never here.
# Myotis is intentionally omitted from the land table: Myotis vivesi is the Sea of Cortez
# fish-eating bat, so the table must never auto-reject a Myotis name.
# Buteogallus stays out of the land table and is not rejected by it. It is not added to the
# water-bird in-scope set (it is a hawk, not an osprey).
LAND_NOT_MARINE_FLAG = "FINFINDR_LAND_NOT_MARINE"

LAND_MAMMAL_GENERA = frozenset("""
canis vulpes urocyon lycalopex cuon lycaon felis lynx puma panthera leopardus herpailurus acinonyx
neofelis prionailurus caracal procyon nasua bassariscus mephitis spilogale conepatus taxidea mustela
neogale martes meles ursus equus bos bison ovis capra sus cervus odocoileus alces rangifer antilocapra
camelus lama vicugna homo rattus mus peromyscus reithrodontomys neotoma sigmodon perognathus
chaetodipus dipodomys thomomys microtus onychomys sciurus otospermophilus spermophilus ammospermophilus
neotamias tamias marmota cynomys lepus sylvilagus oryctolagus didelphis dasypus erethizon castor ondatra
myodes mesocricetus cavia eptesicus antrozous tadarida pipistrellus lasiurus macrotus
leptonycteris pteropus sorex notiosorex scalopus erinaceus pan gorilla pongo macaca papio alouatta ateles
cebus loxodonta elephas giraffa ceratotherium diceros tapirus pecari tayassu ovibos oreamnos
""".split())

LAND_BIRD_GENERA = frozenset("""
cardinalis pyrrhuloxia passerina pheucticus caracara polyborus falco buteo parabuteo accipiter aquila
circus elanus geranoaetus cathartes coragyps gymnogyps athene bubo tyto megascops glaucidium
strix asio corvus pica aphelocoma cyanocitta nucifraga gymnorhinus cyanocorax mimus toxostoma mimodes
dumetella tyrannus pyrocephalus myiarchus sayornis contopus empidonax streptopelia zenaida columba
columbina patagioenas leptotila phalaenoptilus chordeiles nyctidromus caprimulgus passer sturnus turdus
sialia hirundo petrochelidon progne tachycineta stelgidopteryx riparia polioptila auriparus psaltriparus
baeolophus poecile thryomanes campylorhynchus troglodytes catherpes vireo icterus molothrus agelaius
sturnella quiscalus euphagus haemorhous spinus carduelis carpodacus melozone pipilo aimophila peucaea
spizella zonotrichia junco melospiza passerculus ammodramus amphispiza chondestes calamospiza setophaga
cardellina geothlypis oreothlypis leiothlypis mniotilta seiurus parkesia icteria piranga phainopepla
bombycilla lanius regulus sitta certhia dryobates melanerpes colaptes sphyrapicus dryocopus gallus
meleagris callipepla colinus phasianus numida pavo struthio dromaius amazilia calypte archilochus
selasphorus cynanthus basilinna eugenes psittacara amazona eupsittula cacatua melopsittacus geococcyx
coccyzus crotophaga cyanocompsa volatinia sporophila saltator eremophila alauda anthus ptiliogonys
cyrtonyx dendragapus centrocercus tympanuchus bonasa
""".split())

LAND_REPTILE_AMPHIBIAN_GENERA = frozenset("""
sceloporus uta urosaurus phrynosoma aspidoscelis cnemidophorus callisaurus dipsosaurus ctenosaura
sauromalus coleonyx gambelia crotaphytus anolis iguana heloderma crotalus pituophis masticophis coluber
lampropeltis thamnophis hypsiglena arizona salvadora rhinocheilus phyllorhynchus trimorphodon bogertophis
elgaria xantusia hemidactylus gopherus terrapene anaxyrus bufo incilius hyla pseudacris lithobates rana
ambystoma batrachoseps scaphiopus spea eleutherodactylus rhinella
""".split())

LAND_GENERA = LAND_MAMMAL_GENERA | LAND_BIRD_GENERA | LAND_REPTILE_AMPHIBIAN_GENERA

# Water-bird groups that stay in scope when FINFINDR_LAND_NOT_MARINE=1 (PO 2026-11-28 8:39 PM ET).
# They are not in MARINE_SCOPE_ANCESTORS today, so a resolved iNat lookup currently returns
# NOT_MARINE. The flag unions this set into the allow-list; flag off does not touch that list.
# Phalacrocoracidae and Threskiornithidae are already in MARINE_SCOPE_ANCESTORS; they are listed
# here so the in-scope set is complete if those entries were ever removed.
WATER_BIRD_SCOPE_ANCESTORS = frozenset({
    "anatidae", "dendrocygnidae", "anseranatidae",
    "podicipedidae",
    "pandionidae", "pandion",
    "alcedinidae", "cerylidae", "halcyonidae",
    "rallidae",
    "phoenicopteridae",
    "ciconiidae",
    "gaviidae",
    "anhingidae",
    "phalacrocoracidae",
    "threskiornithidae",
})
WATER_BIRD_GENERA = frozenset("""
anas mareca spatula aix aythya netta branta anser cygnus dendrocygna oxyura lophodytes mergus
mergellus bucephala clangula somateria melanitta histionicus cairina tadorna alopochen chloephaga
sarkidiornis callonetta amazonetta biziura malacorhynchus stictonetta cereopsis merganetta
hymenolaimus neochen oressochen chen anseranas heteronetta nomonyx thalassornis plectropterus
pteronetta nettapus lophonetta speculanas polysticta camptorhynchus
podiceps aechmophorus tachybaptus podilymbus rollandia poliocephalus
pandion
megaceryle ceryle chloroceryle alcedo halcyon todiramphus ceyx dacelo pelargopsis syma tanysiptera
ispida corythornis actenoides lacedo
rallus fulica gallinula porphyrio laterallus porzana zapornia coturnicops rallina aramides
pardirallus amaurornis gallicrex crex porphyrula mustelirallus amaurolimnas
phoenicopterus phoeniconaias phoenicoparrus
ciconia mycteria jabiru anastomus ephippiorhynchus leptoptilos
gavia
anhinga
phalacrocorax urile nannopterum microcarbo gulosus leucocarbo
eudocimus platalea plegadis threskiornis mesembrinibis theristicus ajaja nipponia bostrychia
""".split())

# Never decided by the land table, even if a genus above were ever mis-entered: marine mammals and
# reptiles, sea otter and polar bear, marine iguana, the wading, sea and shore birds, and the
# water-bird genera that the flag keeps in scope.
LAND_RULE_KEEP_IN_SCOPE_GENERA = frozenset("""
enhydra lontra amblyrhynchus zalophus callorhinus eumetopias arctocephalus otaria neophoca phocarctos
mirounga phoca halichoerus pusa monachus leptonychotes odobenus trichechus dugong tursiops delphinus
orcinus megaptera balaenoptera eschrichtius physeter chelonia caretta eretmochelys lepidochelys
natator dermochelys hydrophis laticauda pelamis ardea egretta butorides nycticorax nyctanassa
bubulcus pelecanus fregata sula phalacrocorax larus thalasseus sterna onychoprion phaethon
haematopus charadrius numenius calidris arenaria actitis tringa limosa eudocimus platalea
spheniscus diomedea procellaria puffinus oceanodroma hydrobates stercorarius uria cepphus
""".split()) | WATER_BIRD_GENERA
LAND_RULE_KEEP_IN_SCOPE_SPECIES = frozenset({"ursus maritimus"})

_NAME_NOISE = re.compile(r"\b(?:cf|aff|sp|spp|nr)\b\.?|[()\[\]?]|\bx\b")


def land_not_marine_enabled():
    """FINFINDR_LAND_NOT_MARINE=1 turns the FF-36 land table on. Default OFF.

    This is a design change. An authorised eval request may set it for one request
    through the eval flag header (see EVAL_OVERRIDE_FLAGS).
    """
    forced = _eval_forced(LAND_NOT_MARINE_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(LAND_NOT_MARINE_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


SKIP_OFFLIST_FOLLOWUP_FLAG = "FINFINDR_SKIP_OFFLIST_FOLLOWUP"


def skip_offlist_followup_enabled():
    """FINFINDR_SKIP_OFFLIST_FOLLOWUP=1 skips the extra off-list follow-up call. Default OFF.

    When unset or off, the follow-up runs exactly as on b17365c. When on, the
    first-pass Off-list lines and the rest of off-list handling stay as they
    are; only the extra follow-up model call is skipped. An authorised eval
    request may set it for one request through the eval flag header
    (see EVAL_OVERRIDE_FLAGS).
    """
    forced = _eval_forced(SKIP_OFFLIST_FOLLOWUP_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(SKIP_OFFLIST_FOLLOWUP_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


TRAIT_HINTS_FLAG = "FINFINDR_TRAIT_HINTS"


def trait_hints_enabled():
    """FINFINDR_TRAIT_HINTS=1 adds morphology hints to the first Cortez identify prompt. Default OFF.

    When off, that prompt is byte-identical to the v2 head (tree e4200d5a). An authorised
    eval request may set TRAIT_HINTS=1 for one request through the eval flag header
    (see EVAL_OVERRIDE_FLAGS).
    """
    forced = _eval_forced(TRAIT_HINTS_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(TRAIT_HINTS_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


TRAIT_HINTS_WIDE_FLAG = "FINFINDR_TRAIT_HINTS_WIDE"


def trait_hints_wide_enabled():
    """FINFINDR_TRAIT_HINTS_WIDE=1 adds the FF-41 widened morphology hints (attempted change, not measured). Default OFF.

    A superset of TRAIT_HINTS: the same sea-star line and seven extra lines, plus seven more
    look-alike groups (hammerheads, sea turtles, manta/devil ray, morays, Mycteroperca groupers,
    porcupinefish/burrfish, cornetfish/trumpetfish). Only the first Cortez identify prompt changes;
    no other prompt, parser, certainty rule or response field changes. When both flags are on
    the widened list is used. When off, the prompt is byte-identical to tree 68daf66d. An
    authorised eval request may set TRAIT_HINTS_WIDE=1 for one request through the eval
    flag header (see EVAL_OVERRIDE_FLAGS).
    """
    forced = _eval_forced(TRAIT_HINTS_WIDE_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(TRAIT_HINTS_WIDE_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


AGREEMENT_CHECK_FLAG = "FINFINDR_AGREEMENT_CHECK"
# Seconds kept free on the job wall after the second call, for the rest of the pipeline.
AGREEMENT_RESERVE_S = 20.0
# True inside the second (agreement) call's threads only. Read by tests; no behavior depends on it.
_AGREEMENT_ECHO = contextvars.ContextVar("finfindr_agreement_echo", default=False)


def agreement_check_enabled():
    """FINFINDR_AGREEMENT_CHECK=1 turns on the FF-52 agreement check. Default OFF.

    This is a design change (attempted change, not measured). When on:
      * a second identify call (same prompt, same image, same model as the shown answer's
        reply, model cache bypassed) runs IN PARALLEL with the normal call;
      * a 'confident' or 'likely' answer is kept only when the second call's top scientific
        name matches the shown top name; otherwise certainty becomes 'unsure' and both names
        are listed. A second call that fails or does not finish in time also gives 'unsure';
      * same-family trim: 'confident' is lowered to 'likely' when a listed alternative shares
        the top name's genus or regional-list group, or its group cannot be resolved offline.
    It never raises certainty and never changes which name is shown first. When off, nothing
    runs and the response is byte-identical. An authorised eval request may set it for one
    request through the eval flag header (see EVAL_OVERRIDE_FLAGS).
    """
    forced = _eval_forced(AGREEMENT_CHECK_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(AGREEMENT_CHECK_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def agreement_echo_model(models):
    """The model whose reply is normally the narrative (the first non grok-4 model), else the first."""
    for name in models or []:
        if name != "grok-4":
            return name
    return (models or [""])[0]


def start_agreement_echo(jpeg_bytes, prompt, models, api_key, request_started):
    """Start the second identify call now, in parallel with the normal call(s)."""
    model = agreement_echo_model(models)
    timeout = model_call_timeout()
    started = time.monotonic()
    deadline = min(started + timeout + 1.0, request_started + job_wall_seconds() - AGREEMENT_RESERVE_S)
    call_timeout = max(1.0, min(timeout, deadline - started))
    handle = {"model": model, "started": started, "deadline": deadline, "result": None, "thread": None}

    def run():
        _AGREEMENT_ECHO.set(True)
        # Never cached: a cached reply would agree with itself by construction.
        handle["result"] = _call_vision_model(jpeg_bytes, prompt, model, call_timeout, api_key, use_cache=False)

    handle["thread"] = _start_thread(run, "finfindr-agreement")
    return handle


def collect_agreement_echo(handle):
    """Wait for the second call, no later than its deadline. Never raises."""
    thread = handle.get("thread")
    wait = handle["deadline"] - time.monotonic()
    if thread is not None and wait > 0:
        thread.join(wait)
    elapsed = int(round((time.monotonic() - handle["started"]) * 1000))
    echo = {"model": handle.get("model") or "", "ok": False, "error": "", "ms": elapsed,
            "top": "", "common": "", "confidence": ""}
    if thread is None or thread.is_alive():
        echo["error"] = "timeout"
        return echo
    result = handle.get("result") or {"ok": False, "error": "failed", "ms": elapsed}
    echo["ms"] = int(result.get("ms") or elapsed)
    if not result.get("ok"):
        echo["error"] = result.get("error") or "failed"
        return echo
    text = _result_lines(_extract_text(result.get("data") or {}) or "")
    # Same scientific-name normalization apply_standard_names applies (exact_scientific_name);
    # its common-name lookup is skipped so the second call adds no iNaturalist request.
    candidates = parse_model_candidates(text)
    echo["ok"] = True
    if candidates:
        echo["top"] = exact_scientific_name(candidates[0].get("scientific_name") or "") or ""
        echo["common"] = candidates[0].get("common_name") or ""
        echo["confidence"] = candidates[0].get("confidence") or "medium"
    return echo


def _agreement_family_key(scientific, species):
    """(genus, regional-list group label). The app has no family data offline; this is the proxy."""
    name = exact_scientific_name(scientific or "") or (scientific or "").strip()
    genus = name.split()[0].lower() if name else ""
    group = ""
    for item in species or []:
        if isinstance(item, dict) and (item.get("scientific") or "").strip().lower() == name.lower():
            group = (item.get("group") or "").strip().lower()
            break
    return genus, group


def same_family_alternative(shown, species):
    """First listed alternative treated as same-family with the top name, and why. Offline only.

    Same genus, or the same regional-list group label (for example 'Crustaceans'), or either
    group unknown (not on the list, or a full list with no group labels) counts as same-family.
    """
    if not shown or len(shown) < 2:
        return None, ""
    top_genus, top_group = _agreement_family_key(shown[0].get("scientific_name"), species)
    for alt in shown[1:]:
        genus, group = _agreement_family_key(alt.get("scientific_name"), species)
        if genus and genus == top_genus:
            return alt.get("scientific_name") or "", "same_genus"
        if not top_group or not group:
            return alt.get("scientific_name") or "", "group_unresolved"
        if group == top_group:
            return alt.get("scientific_name") or "", "same_list_group"
    return None, ""


def _demote_high(shown):
    for item in shown or []:
        if item.get("confidence") == "high":
            item["confidence"] = "medium"


def agreement_skip_meta(handle, reason):
    """Meta for a gate that returns before certainty (the second call's answer is not used)."""
    return {"enabled": True, "model": (handle or {}).get("model") or "", "outcome": "not_applied_" + reason}


def apply_agreement_check(echo, shown, certainty, species, no_match):
    """Returns (shown, certainty, decision). Never raises certainty or reorders the shown names."""
    top = (shown[0].get("scientific_name") or "") if shown else ""
    decision = {
        "enabled": True,
        "model": echo.get("model") or "",
        "echo_ok": bool(echo.get("ok")),
        "echo_error": echo.get("error") or "",
        "echo_ms": int(echo.get("ms") or 0),
        "echo_top": echo.get("top") or "",
        "shown_top": top,
        "agree": bool(echo.get("ok") and scientific_names_agree(echo.get("top"), top)) if top else False,
        "outcome": "",
        "certainty_before": certainty,
        "certainty_after": certainty,
        "trim": {"fired": False, "alternative": "", "via": ""},
    }
    if no_match or not shown:
        decision["outcome"] = "not_applied_no_answer"
        return shown, certainty, decision
    if certainty not in ("confident", "likely"):
        decision["outcome"] = "not_applied_unsure"
        return shown, certainty, decision
    if not echo.get("ok"):
        decision["outcome"] = "echo_timeout" if echo.get("error") == "timeout" else "echo_failed"
        certainty = "unsure"
        _demote_high(shown)
    elif decision["agree"]:
        decision["outcome"] = "agree"
    else:
        decision["outcome"] = "disagree"
        certainty = "unsure"
        _demote_high(shown)
        other = echo.get("top") or ""
        listed = {(item.get("scientific_name") or "").lower() for item in shown}
        if other and other.lower() not in listed:
            confidence = echo.get("confidence") or "medium"
            if confidence == "high":
                confidence = "medium"
            shown = list(shown)
            shown.insert(1, {
                "scientific_name": other,
                "common_name": _listed_common_name(other, species) or echo.get("common") or "",
                "confidence": confidence,
                "trait": "",
                "off_list": not species_on_list(other, species),
                "reference_photo": None,
                "proposed_by": [{"model": decision["model"], "rank": 1, "confidence": confidence, "agreement_call": True}],
            })
            shown = shown[:5]
    if certainty == "confident":
        alt, via = same_family_alternative(shown, species)
        if alt:
            certainty = "likely"
            _demote_high(shown)
            decision["trim"] = {"fired": True, "alternative": alt, "via": via}
    decision["certainty_after"] = certainty
    app.logger.info(
        "agreement_check outcome=%s model=%s shown_top=%s echo_top=%s echo_ms=%s before=%s after=%s trim=%s",
        decision["outcome"], decision["model"], top, decision["echo_top"], decision["echo_ms"],
        decision["certainty_before"], certainty, decision["trim"]["via"] or "none",
    )
    return shown, certainty, decision


def _should_run_offlist_followup(candidates, verification, verify_skipped, request_started):
    """True when the extra off-list follow-up call should be made.

    With FINFINDR_SKIP_OFFLIST_FOLLOWUP unset or off, this is the b17365c
    predicate: _needs_offlist_followup(...) and at least 12 s left.
    """
    if skip_offlist_followup_enabled():
        return False
    return _needs_offlist_followup(candidates, verification, verify_skipped) and _time_left(request_started) >= 12


def _scientific_genus(scientific):
    cleaned = _NAME_NOISE.sub(" ", (scientific or "").lower())
    parts = re.findall(r"[a-z]+", cleaned)
    return (parts[0], parts) if parts else ("", [])


def static_land_genus(scientific):
    """The genus when the name is a clearly terrestrial taxon in the FF-36 table, else ''.

    Pure string logic: handles a subspecies ("Canis lupus familiaris"), a leading cf., and
    capital letters. Never matches a keep-in-scope genus or Ursus maritimus.
    """
    genus, parts = _scientific_genus(scientific)
    if not genus:
        return ""
    if genus in LAND_RULE_KEEP_IN_SCOPE_GENERA:
        return ""
    if len(parts) > 1 and f"{genus} {parts[1]}" in LAND_RULE_KEEP_IN_SCOPE_SPECIES:
        return ""
    return genus if genus in LAND_GENERA else ""


def static_water_bird(scientific):
    """The genus when the name is in the FF-36 water-bird in-scope set, else ''.

    Used only when FINFINDR_LAND_NOT_MARINE is on. Pure string logic; no network.
    """
    genus, _parts = _scientific_genus(scientific)
    if not genus:
        return ""
    if genus in WATER_BIRD_GENERA or genus in WATER_BIRD_SCOPE_ANCESTORS:
        return genus
    return ""


def taxon_in_scope(scientific):
    """True in scope, False for a clearly non-marine animal, None if unknown."""
    allowed = allowed_scope_names()
    if allowed is None:
        return True
    if scope_setting() == "marine" and land_not_marine_enabled() and static_land_genus(scientific):
        return False
    if scope_setting() == "marine" and land_not_marine_enabled() and static_water_bird(scientific):
        return True
    taxon = fetch_inat_taxon(scientific)
    if taxon:
        status = ancestry_in_scope(taxon, allowed)
        iconic = str(taxon.get("iconic_taxon_name") or "").strip().lower()
        if iconic in ("mammalia", "aves"):
            if status is True:
                return True
            if status is False and _ancestors_resolved(taxon):
                return False
            return None
        if status is not None:
            return status
    marine = _worms_is_marine(scientific)
    if marine is not None:
        return marine
    return None


def _radius_wkt(lat, lng, radius_km):
    delta_lat = radius_km / 111.0
    cosine = max(0.2, abs(math.cos(math.radians(lat))))
    delta_lng = radius_km / (111.0 * cosine)
    south, north = lat - delta_lat, lat + delta_lat
    west, east = lng - delta_lng, lng + delta_lng
    return f"POLYGON(({west} {south},{east} {south},{east} {north},{west} {north},{west} {south}))"


def _external_json(url, params):
    return _inat_get(
        url,
        params,
        INAT_TIMEOUT,
        {"User-Agent": "FinFindr/1.0 (range evidence; https://github.com/fred123-eng/Finfindr)", "Accept": "application/json"},
    )


def obis_records_nearby(scientific, lat, lng, radius_km):
    """How many OBIS occurrences fall near the point. None when the lookup fails."""
    if lat is None or lng is None or not scientific:
        return None
    payload = _external_json("https://api.obis.org/v3/occurrence", {
        "scientificname": scientific,
        "geometry": _radius_wkt(lat, lng, radius_km),
        "size": 0,
    })
    if not payload or "total" not in payload:
        return None
    try:
        return int(payload.get("total") or 0)
    except (TypeError, ValueError):
        return None


def _lifebase_range_contains(base, scientific, lat, lng):
    """True when a FishBase or SeaLifeBase box contains the point."""
    parts = (scientific or "").split()
    if len(parts) < 2 or lat is None or lng is None:
        return None
    species = _external_json(base + "/species", {
        "genus": parts[0],
        "species": parts[1],
    })
    rows = species.get("data") if isinstance(species, dict) else None
    if rows is None and isinstance(species, dict):
        rows = species.get("results")
    if isinstance(species, list):
        rows = species
    if not rows:
        return None
    spec_code = None
    for row in rows:
        if isinstance(row, dict) and row.get("SpecCode"):
            spec_code = row["SpecCode"]
            break
    if not spec_code:
        return None
    distributions = _external_json(base + "/distributions", {"SpecCode": spec_code})
    boxes = distributions.get("data") if isinstance(distributions, dict) else None
    if isinstance(distributions, list):
        boxes = distributions
    if not boxes:
        return None
    for box in boxes:
        if not isinstance(box, dict):
            continue
        try:
            north = float(box.get("NorthernLat") if box.get("NorthernLat") is not None else box.get("NorthLat"))
            south = float(box.get("SouthernLat") if box.get("SouthernLat") is not None else box.get("SouthLat"))
            west = float(box.get("WesternLong") if box.get("WesternLong") is not None else box.get("WestLong"))
            east = float(box.get("EasternLong") if box.get("EasternLong") is not None else box.get("EastLong"))
        except (TypeError, ValueError):
            continue
        if south <= lat <= north and west <= lng <= east:
            return True
    return False


def fishbase_range_contains(scientific, lat, lng):
    """True when a FishBase distribution box contains the point, False when none do, None if unknown."""
    return _lifebase_range_contains("https://fishbase.ropensci.org", scientific, lat, lng)


def sealifebase_range_contains(scientific, lat, lng):
    """SeaLifeBase distribution for invertebrates. None when the lookup does not answer."""
    return _lifebase_range_contains("https://sealifebase.ropensci.org", scientific, lat, lng)


def external_range_evidence(scientific, lat, lng, radius_km):
    """State and source. Source is OBIS, FishBase, or SeaLifeBase."""
    if call_time_left() is not None and call_time_left() < 3:
        return {"state": "unknown", "source": ""}
    obis = obis_records_nearby(scientific, lat, lng, radius_km)
    fish = fishbase_range_contains(scientific, lat, lng)
    life = None if fish is not None else sealifebase_range_contains(scientific, lat, lng)
    if obis is not None and obis > 0:
        return {"state": "known", "source": "OBIS"}
    if fish is True:
        return {"state": "known", "source": "FishBase"}
    if life is True:
        return {"state": "known", "source": "SeaLifeBase"}
    if obis == 0:
        return {"state": "absent", "source": "OBIS"}
    if fish is False:
        return {"state": "absent", "source": "FishBase"}
    if life is False:
        return {"state": "absent", "source": "SeaLifeBase"}
    return {"state": "unknown", "source": ""}


def external_range_status(scientific, lat, lng, radius_km):
    """'known', 'absent', or 'unknown' from OBIS, FishBase, and SeaLifeBase."""
    return external_range_evidence(scientific, lat, lng, radius_km)["state"]


def _result_text_for(candidate, group, alt, notes, confidence):
    return "\n".join([
        f"Common name: {candidate.get('common_name') or ''}",
        f"Scientific name: {candidate['scientific_name']}",
        f"Group: {group}",
        f"Alternative group considered: {alt or 'none'}",
        f"Confidence: {confidence}",
        f"Notes: {notes}",
    ])


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.after_request
def _permissions_policy(response):
    response.headers.setdefault("Permissions-Policy", "geolocation=(self)")
    return response


@app.route("/identify", methods=["GET", "HEAD"])
def identify_get():
    return jsonify({"error": "Use POST to identify a photo."}), 405


def _coerce_field(value):
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if value is None:
        return ""
    return str(value)


# --- Idea 7 (attempted change, default OFF): reference-image verify --------------------
# Independent final check. It never changes the proposed species and can only lower
# confident/likely to unsure. Off means no lookup, no model call and no new metadata.
REF_VERIFY_FLAG = "FINFINDR_REF_VERIFY"
REF_VERIFY_MARKER = "REF_VERIFY_CHECK"
REF_VERIFY_MODEL = "grok-4.7"
REF_VERIFY_ALLOWED_LICENSES = frozenset({"cc0", "cc-by"})
REF_VERIFY_RESERVE_S = 5.0
REF_VERIFY_FETCH_S = 20.0
REF_VERIFY_MIN_S = 5.0
REF_VERIFY_TRAIT_TYPES = frozenset({"morphology", "pattern", "color"})


def ref_verify_enabled():
    forced = _eval_forced(REF_VERIFY_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(REF_VERIFY_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def ref_verify_config():
    """Variant 1 is the default. Variants 2 and 3 are opt-in server configuration."""
    variant = (os.environ.get("FINFINDR_REF_VERIFY_VARIANT") or "1").strip()
    if variant == "1":
        return {"variant": 1, "max_photos": 1, "lookalikes_only": False}
    if variant in ("2", "3"):
        default = "4" if variant == "2" else "1"
        count = (os.environ.get("FINFINDR_REF_VERIFY_MAX_PHOTOS") or default).strip()
        allowed = ("3", "4") if variant == "2" else ("1", "3", "4")
        if count in allowed:
            return {"variant": int(variant), "max_photos": int(count), "lookalikes_only": variant == "3"}
    return None


def ref_verify_license(photo):
    """Only the photo object's own license_code counts. No parent or attribution fallback."""
    if not isinstance(photo, dict):
        return None
    value = photo.get("license_code")
    if not isinstance(value, str) or not value.isascii():
        return None
    normalized = value.lower()
    return normalized if normalized in REF_VERIFY_ALLOWED_LICENSES else None


def _ref_verify_url(photo):
    raw = photo.get("url") or photo.get("medium_url") or ""
    if not isinstance(raw, str):
        return ""
    url = _medium_photo_url(raw)
    try:
        from urllib.parse import urlsplit
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            return ""
    except ValueError:
        return ""
    return url


def _ref_verify_select(entries, scientific, exclude_observation_id, stats):
    """entries: (raw photo object, observation id). Filter every photo before limiting."""
    selected = []
    seen = set()
    for photo, observation_id in entries:
        if exclude_observation_id and str(observation_id or "") == str(exclude_observation_id):
            stats["excluded"] += 1
            continue
        license_code = ref_verify_license(photo)
        if license_code is None:
            stats["license_rejected"] += 1
            continue
        url = _ref_verify_url(photo)
        if not url:
            stats["invalid_photo"] += 1
            continue
        photo_id = photo.get("id")
        keys = {url}
        if photo_id is not None:
            keys.add("id:" + str(photo_id))
        if keys & seen:
            continue
        seen.update(keys)
        attribution = photo.get("attribution")
        selected.append({
            "scientific_name": scientific,
            "photo_id": photo_id,
            "observation_id": observation_id,
            "url": url,
            "license_code": license_code,
            "attribution": attribution if isinstance(attribution, str) else "",
            "source_url": f"https://www.inaturalist.org/photos/{photo_id}" if photo_id else "https://www.inaturalist.org",
        })
    return selected


def _ref_verify_taxon_matches(name, scientific):
    if not isinstance(name, str):
        return False
    name, scientific = name.strip().lower(), scientific.strip().lower()
    return bool(scientific) and (name == scientific or name.startswith(scientific + " "))


def _ref_verify_dedupe(photos):
    out, urls, ids = [], set(), set()
    for photo in photos:
        pid = photo.get("photo_id")
        if photo["url"] in urls or (pid is not None and str(pid) in ids):
            continue
        urls.add(photo["url"])
        if pid is not None:
            ids.add(str(pid))
        out.append(photo)
    return out


def fetch_ref_verify_photos(scientific, limit, exclude_observation_id, stats):
    """Licensed references through the app's cached, paced iNaturalist JSON fetch.

    Separate from fetch_reference_photos: that function keeps unfiltered photos and
    truncates to two, and its normalized records do not retain the raw license_code.
    """
    errors = []
    params = {
        "taxon_name": scientific,
        "quality_grade": "research",
        "photos": "true",
        "photo_license": "cc0,cc-by",
        "per_page": 20,
        "order_by": "votes",
        "locale": "en",
    }
    if exclude_observation_id:
        params["not_id"] = exclude_observation_id
    payload = _inat_json(_OBS_URL, params, INAT_TIMEOUT)
    first, extra = [], []
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        for obs in payload["results"]:
            if not isinstance(obs, dict):
                continue
            taxon = obs.get("taxon")
            if not isinstance(taxon, dict) or not _ref_verify_taxon_matches(taxon.get("name"), scientific):
                continue
            if obs.get("quality_grade") not in (None, "research"):
                continue
            photos = obs.get("photos")
            if not isinstance(photos, list):
                continue
            chosen = _ref_verify_select(
                [(photo, obs.get("id")) for photo in photos], scientific, exclude_observation_id, stats
            )
            first.extend(chosen[:1])
            extra.extend(chosen[1:])
    else:
        errors.append("observations_failed")
    photos = _ref_verify_dedupe(first + extra)
    if len(photos) >= limit:
        return photos[:limit], errors

    # Same query as fetch_reference_photos, so an existing cached taxa response is reused.
    if call_time_left() is None or call_time_left() >= 1.0:
        taxa = _inat_json(
            _TAXA_URL,
            {"q": scientific, "rank": "species", "per_page": 5, "locale": "en"},
            INAT_TIMEOUT,
        )
        if isinstance(taxa, dict) and isinstance(taxa.get("results"), list):
            for taxon in taxa["results"]:
                if (
                    isinstance(taxon, dict)
                    and taxon.get("rank") in _SPECIES_RANKS
                    and isinstance(taxon.get("name"), str)
                    and taxon["name"].lower() == scientific.lower()
                ):
                    entries = []
                    wrappers = taxon.get("taxon_photos") or []
                    for wrapper in wrappers if isinstance(wrappers, list) else []:
                        if isinstance(wrapper, dict):
                            photo = wrapper.get("photo")
                            obs_id = wrapper.get("observation_id")
                            if not obs_id and isinstance(photo, dict):
                                obs_id = photo.get("observation_id")
                            entries.append((photo, obs_id))
                    default = taxon.get("default_photo")
                    if isinstance(default, dict):
                        entries.append((default, default.get("observation_id")))
                    photos = _ref_verify_dedupe(
                        photos + _ref_verify_select(entries, scientific, exclude_observation_id, stats)
                    )
                    break
        else:
            errors.append("taxa_failed")
    return photos[:limit], errors


def ref_verify_in_lookalike_group(scientific):
    """Known look-alike groups from the app's existing text, independent of hint flags."""
    name = (scientific or "").strip().lower()
    if not name:
        return False
    lines = CORTEZ_LOOKALIKE_LINES + CORTEZ_TRAIT_HINT_EXTRA_LINES + CORTEZ_TRAIT_HINT_WIDE_LINES
    for line in lines:
        for match in re.findall(r"\b[A-Z][a-z]+ [a-z]+(?:-[a-z]+)?\b", line):
            if match.lower() == name:
                return True
    return False


def ref_verify_prompt(scientific, references):
    lines = [
        REF_VERIFY_MARKER,
        "Image 1 is the user's photo of an animal.",
        f"The app proposed {scientific}. Check only whether the visible evidence clearly rules out that species.",
    ]
    for index, ref in enumerate(references, start=1):
        role = "proposed species" if ref["scientific_name"].lower() == scientific.lower() else "alternative candidate, context only"
        lines.append(f"Image {index + 1} = reference {index}: {ref['scientific_name']} ({role}).")
    lines.extend([
        "Compare diagnostic traits that are clearly visible in both the user's photo and the references.",
        "A single reference photo does not show every form of a species. Ignore differences caused by lighting,",
        "water color, angle, distance, blur, background, age, sex, or normal variation within the species.",
        "If a trait is hidden, or you are unsure, answer unclear. Do not treat uncertainty as a mismatch.",
        "Answer clear_mismatch only when a decisive diagnostic difference rules out the proposed species",
        "against every reference of that proposed species. Do not propose a different species.",
        "If any image cannot be viewed, answer unclear.",
        "Reply with one JSON object only:",
        '{"decision": "match" | "clear_mismatch" | "unclear",',
        ' "basis": "diagnostic_trait" | "image_conditions" | "uncertain",',
        ' "decisive": true | false, "visible_in_both": true | false,',
        ' "trait_type": "morphology" | "pattern" | "color" | "none",',
        ' "diagnostic_trait": "name of the trait",',
        ' "user_observation": "what is visible in the user photo",',
        ' "reference_observation": "what is visible in the proposed species references",',
        ' "compared_references": [reference numbers of the proposed species that you could compare]}',
    ])
    return "\n".join(lines)


def ref_verify_decide(text, scientific, references):
    """Return (downgrade, reason, parsed). Only a fully specified decisive mismatch downgrades."""
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("duplicate key")
            out[key] = value
        return out

    try:
        raw = (text or "").strip()
        fenced = re.fullmatch(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60", raw, flags=re.S)
        if fenced:
            raw = fenced.group(1)
        parsed = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, TypeError, AttributeError):
        return False, "malformed_reply", None
    if not isinstance(parsed, dict):
        return False, "malformed_reply", None
    decision = parsed.get("decision")
    if decision == "match":
        return False, "match", parsed
    if decision == "unclear":
        return False, "unclear", parsed
    if decision != "clear_mismatch":
        return False, "malformed_reply", parsed
    if (
        parsed.get("basis") != "diagnostic_trait"
        or parsed.get("decisive") is not True
        or parsed.get("visible_in_both") is not True
        or not isinstance(parsed.get("trait_type"), str)
        or parsed.get("trait_type") not in REF_VERIFY_TRAIT_TYPES
    ):
        return False, "not_decisive_diagnostic_mismatch", parsed
    fields = []
    for key in ("diagnostic_trait", "user_observation", "reference_observation"):
        value = parsed.get(key)
        if not isinstance(value, str) or not value.strip():
            return False, "missing_trait_evidence", parsed
        fields.append(value.strip())
    trait, user_obs, ref_obs = fields
    if user_obs.lower() == ref_obs.lower():
        return False, "missing_trait_evidence", parsed
    if re.search(
        r"\b(lighting|light conditions|angle|blur|blurry|blurred|shadow|shadows|water colou?r|"
        r"uncertain|uncertainty|unclear|unknown|possibly|maybe|perhaps|not visible|cannot see|can't see)\b",
        " ".join(fields), flags=re.I,
    ):
        return False, "non_diagnostic_or_uncertain_evidence", parsed
    required = {
        index for index, ref in enumerate(references, start=1)
        if ref["scientific_name"].lower() == scientific.lower()
    }
    compared = parsed.get("compared_references")
    if (
        not required
        or not isinstance(compared, list)
        or any(type(index) is not int for index in compared)
        or not required.issubset(set(compared))
        or any(index < 1 or index > len(references) for index in compared)
    ):
        return False, "incomplete_comparison", parsed
    return True, "clear_diagnostic_mismatch", parsed


def _ref_verify_bounded(fn, timeout):
    """Run fn with a hard wall-clock limit and a thread-local deadline."""
    holder = {}
    deadline = time.monotonic() + timeout

    def run():
        set_call_deadline(deadline)
        try:
            holder["value"] = fn()
        except Exception as exc:
            holder["error"] = exc
        finally:
            clear_call_deadline()

    worker = _start_thread(run, "finfindr-refverify")
    worker.join(max(0.0, timeout))
    if worker.is_alive():
        return None, "timeout"
    if "error" in holder:
        error = holder["error"]
        if isinstance(error, (TimeoutError, requests.Timeout)):
            return None, "timeout"
        return None, "exception:" + type(error).__name__
    return holder.get("value"), ""


def _ref_verify_grok(jpeg_bytes, prompt, references, timeout, api_key):
    """Exactly one grok-4.7 request, no retries, independent of the FF-47 provider."""
    started = time.perf_counter()
    timing = _new_call_timing(jpeg_bytes, REF_VERIFY_MODEL, "ref_verify")

    def run():
        # Recheck immediately before any reference leaves the server.
        if not references or any(ref_verify_license(ref) is None for ref in references):
            return {"ok": False, "error": "license_rejected"}
        payload = _vision_payload(
            jpeg_bytes, prompt, REF_VERIFY_MODEL,
            [ref["url"] for ref in references], extra_detail="high",
        )
        _bump_stat("external_calls")
        resp = http.post(
            "https://api.x.ai/v1/responses",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=timeout,
            hooks={"response": [_headers_timing_hook(timing, api_key)]},
        )
        _apply_headers_timing(timing, resp, api_key)
        if not resp.ok:
            return {"ok": False, "error": f"http_{resp.status_code}"}
        try:
            data = resp.json()
        except ValueError:
            return {"ok": False, "error": "invalid_json"}
        _apply_body_timing(timing, resp, data, api_key)
        return {"ok": True, "data": data}

    value, error = _ref_verify_bounded(run, timeout)
    if error:
        value = {"ok": False, "error": error}
    if not isinstance(value, dict):
        value = {"ok": False, "error": "failed"}
    # Copy so a late worker cannot change the returned record.
    record = dict(timing)
    record["http_tries"] = 1
    record["ms"] = int(round((time.perf_counter() - started) * 1000))
    if not value.get("ok"):
        record["error"] = value.get("error") or "failed"
    _append_call_timing(_public_call_timing(record))
    return value


def ref_verify_skip_meta(reason):
    # Early gates return no named answer and certainty "unsure".
    return {
        "enabled": True, "outcome": "skipped", "reason": reason, "model_calls": 0,
        "before_species": "", "before_certainty": "unsure",
    }


def ref_verify_before_species(shown, no_match=False):
    if no_match or not shown or not isinstance(shown[0], dict):
        return ""
    return str(shown[0].get("scientific_name") or "")


def run_ref_verify(jpeg_bytes, shown, certainty, api_key, request_started, exclude_observation_id="", no_match=False):
    """Return (certainty after, metadata). Never mutates shown and never raises certainty."""
    started = time.perf_counter()
    meta = {
        "enabled": True,
        "outcome": "skipped",
        "reason": "",
        "model": REF_VERIFY_MODEL,
        "model_calls": 0,
        "before_species": ref_verify_before_species(shown, no_match),
        "before_certainty": certainty,
        "certainty_before": certainty,
        "certainty_after": certainty,
        "references": [],
    }

    def done(reason, outcome="unchanged", after=None):
        meta["reason"] = reason
        meta["outcome"] = outcome
        if outcome == "downgraded" and certainty in ("confident", "likely") and after == "unsure":
            meta["certainty_after"] = "unsure"
        else:
            meta["certainty_after"] = certainty
            if outcome == "downgraded":
                meta["outcome"] = "unchanged"
        meta["ms"] = int(round((time.perf_counter() - started) * 1000))
        return meta["certainty_after"], meta

    try:
        config = ref_verify_config()
        if config is None:
            return done("invalid_config", "skipped")
        meta["variant"] = config["variant"]
        if no_match or not shown:
            return done("no_answer", "skipped")
        scientific = (shown[0].get("scientific_name") or "").strip()
        if not scientific:
            return done("no_answer", "skipped")
        if certainty not in ("confident", "likely"):
            return done("already_unsure", "skipped")
        if not nature_data_enabled():
            return done("nature_data_off", "skipped")
        if config["lookalikes_only"] and not ref_verify_in_lookalike_group(scientific):
            return done("not_lookalike_group", "skipped")
        left = _time_left(request_started) - REF_VERIFY_RESERVE_S
        if left < REF_VERIFY_MIN_S:
            return done("no_time", "skipped")

        limit = config["max_photos"]
        names = [scientific]
        if limit > 1:
            for candidate in shown[1:]:
                name = (candidate.get("scientific_name") or "").strip()
                if name and name.lower() not in {n.lower() for n in names}:
                    names.append(name)
                if len(names) >= min(3, limit):
                    break

        def collect():
            stats = {"license_rejected": 0, "excluded": 0, "invalid_photo": 0}
            groups, errors = [], []
            for index, name in enumerate(names):
                if index and call_time_left() is not None and call_time_left() < 1.0:
                    errors.append("fetch_time_exhausted")
                    break
                try:
                    wanted = limit if index == 0 else 1
                    photos, errs = fetch_ref_verify_photos(name, wanted, exclude_observation_id, stats)
                except Exception as exc:
                    photos, errs = [], ["timeout" if isinstance(exc, (TimeoutError, requests.Timeout)) else "fetch_exception"]
                errors.extend(errs)
                groups.append(photos)
                if index == 0 and not photos:
                    break
            selected = []
            if groups and groups[0]:
                selected.append(groups[0][0])
                for group in groups[1:]:
                    if group and len(selected) < limit:
                        selected.append(group[0])
                for group in groups:
                    for photo in group[1:]:
                        if len(selected) < limit:
                            selected.append(photo)
            selected = _ref_verify_dedupe(selected)[:limit]
            return {"references": selected, "stats": stats, "errors": errors}

        fetch_budget = min(REF_VERIFY_FETCH_S, left - REF_VERIFY_MIN_S)
        if fetch_budget < 0.4:
            return done("no_time", "skipped")
        collected, error = _ref_verify_bounded(collect, fetch_budget)
        if error:
            return done("reference_fetch_timeout" if error == "timeout" else "reference_fetch_error")
        meta["filter"] = collected["stats"]
        if collected["errors"]:
            meta["fetch_errors"] = collected["errors"]
        references = collected["references"]
        if not references:
            if "timeout" in collected["errors"]:
                return done("reference_fetch_timeout")
            if collected["errors"]:
                return done("reference_fetch_error")
            return done("no_licensed_reference")
        if any(ref_verify_license(ref) is None for ref in references):
            return done("license_rejected")
        meta["references"] = [dict(ref) for ref in references]

        timeout = min(180.0, model_call_timeout(), _time_left(request_started) - REF_VERIFY_RESERVE_S)
        if timeout < REF_VERIFY_MIN_S:
            return done("no_time", "skipped")
        prompt = ref_verify_prompt(scientific, references)
        meta["model_calls"] = 1
        reply = _ref_verify_grok(jpeg_bytes, prompt, references, timeout, api_key)
        if not reply.get("ok"):
            error = str(reply.get("error") or "failed")
            meta["error"] = error[:60]
            return done("model_timeout" if error == "timeout" else "model_error")
        data = reply.get("data")
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            meta["usage"] = {
                key: usage[key] for key in ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens", "total_tokens")
                if isinstance(usage.get(key), int) and not isinstance(usage.get(key), bool)
            }
        downgrade, reason, parsed = ref_verify_decide(_extract_text(data), scientific, references)
        if isinstance(parsed, dict):
            meta["comparison"] = {
                key: parsed[key][:300] for key in ("decision", "basis", "trait_type", "diagnostic_trait", "user_observation", "reference_observation")
                if isinstance(parsed.get(key), str)
            }
        if downgrade:
            return done(reason, "downgraded", "unsure")
        return done(reason)
    except Exception as exc:
        meta["error"] = type(exc).__name__
        return done("error")


def apply_ref_verify_downgrade(shown, text):
    """Lower displayed confidence of the leading candidate; keep every name and the order."""
    updated = [dict(item) for item in shown]
    if updated:
        updated[0]["confidence"] = "low"
    if text:
        lines = text.split("\n")
        for index, line in enumerate(lines):
            if line.strip().lower().startswith("confidence:"):
                lines[index] = "Confidence: low"
        text = "\n".join(lines)
    return updated, text


def clear_ref_verify_discovery(meta, shown):
    """Suppress discovery and regional claims after REF_VERIFY downgrades an answer."""
    for item in shown:
        if "off_list" in item:
            item["off_list"] = False
    if isinstance(meta.get("evidence"), list):
        meta["evidence"] = [
            item for item in meta["evidence"]
            if item not in (
                "not_in_region", "notable_if_confirmed", "off_list_range_unverified",
                "off_list_kept", "range_evidence_unavailable",
            )
        ]
    decision = meta.get("not_in_region_decision")
    if isinstance(decision, dict) and decision.get("fired"):
        meta["not_in_region_decision"] = dict(decision, fired=False, reason="unsure")
    if "inland_off_list" in meta:
        meta["inland_off_list"] = False
    features = meta.get("features")
    if isinstance(features, dict):
        features = dict(features)
        nir = features.get("not_in_region")
        if isinstance(nir, dict):
            nir = dict(nir)
            nir["fired"] = False
            nir["changed"] = False
            nir["reason"] = "unsure" if nir.get("enabled") else nir.get("reason", "")
            if isinstance(nir.get("after"), dict):
                nir["after"] = dict(nir["after"], certainty="unsure", note=False)
            features["not_in_region"] = nir
        inland = features.get("inland_off_list")
        if isinstance(inland, dict):
            inland = dict(inland)
            inland["fired"] = False
            inland["changed"] = False
            inland["range_extension"] = False
            inland["focus_off_list"] = False
            if isinstance(inland.get("after"), dict):
                inland["after"] = dict(inland["after"], certainty="unsure")
            features["inland_off_list"] = inland
        meta["features"] = features


# --- FF-34: eval instrumentation (logging only) and the eval-only flag override ----
# Part A adds meta.features.*, meta.flags, meta.inland_off_list, meta.answer_final and
# meta.system_fingerprint. It reads values the pipeline already computed. It makes no
# model call and no network call, and it never changes an answer: every builder below
# is wrapped so an error is logged and dropped. FINFINDR_INSTRUMENT=0 turns it off.
# Part B lets a staging eval run flip the four new-feature flags for one request. It is
# refused unless FINFINDR_EVAL_OVERRIDE is exactly "1" and the request header token
# matches FINFINDR_EVAL_TOKEN. Neither env var is ever read into meta or a log line.

# --- Idea 7 Variant 2 (attempted change, default OFF): labeled candidate comparison -----
# Selected by REF_VERIFY_V2=1 in the authenticated eval header, or FINFINDR_REF_VERIFY_V2=1.
# One grok-4.7 call compares the user's photo with up to 4 licensed references of the
# leading species and up to two other candidates. Downgrade-only; never renames.
REF_VERIFY_V2_FLAG = "FINFINDR_REF_VERIFY_V2"
REF_VERIFY_V2_MARKER = "REF_VERIFY_V2_CHECK"
REF_VERIFY_V2_MAX_PHOTOS = 4
REF_VERIFY_V2_MAX_SPECIES = 3
REF_VERIFY_V2_LABELS = ("A", "B", "C")
REF_VERIFY_V2_CLEAR_MIN_SIDE = 400


def _ref_verify_flag_on(name):
    forced = _eval_forced(name)
    if forced is not None:
        return forced
    flag = (os.environ.get(name, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def ref_verify_v2_enabled():
    """New Variant 2 (labeled candidates). Default OFF."""
    return _ref_verify_flag_on(REF_VERIFY_V2_FLAG)


def ref_verify_any_enabled():
    """True when either the V1 check or the new Variant 2 check is on for this request."""
    return ref_verify_enabled() or ref_verify_v2_enabled()


def _ref_verify_v2_dimensions(photo):
    dims = photo.get("original_dimensions") if isinstance(photo, dict) else None
    if not isinstance(dims, dict):
        return None
    width, height = dims.get("width"), dims.get("height")
    if isinstance(width, bool) or isinstance(height, bool):
        return None
    if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
        return None
    if width <= 0 or height <= 0:
        return None
    return int(width), int(height)


def _ref_verify_v2_entries(scientific, exclude_observation_id, stats):
    """V2 lookup: same endpoints, params and license filter as V1, keeping photo dimensions."""
    errors, entries = [], []
    params = {
        "taxon_name": scientific,
        "quality_grade": "research",
        "photos": "true",
        "photo_license": "cc0,cc-by",
        "per_page": 20,
        "order_by": "votes",
        "locale": "en",
    }
    if exclude_observation_id:
        params["not_id"] = exclude_observation_id
    payload = _inat_json(_OBS_URL, params, INAT_TIMEOUT)
    first, extra = [], []
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        for obs in payload["results"]:
            if not isinstance(obs, dict):
                continue
            taxon = obs.get("taxon")
            if not isinstance(taxon, dict) or not _ref_verify_taxon_matches(taxon.get("name"), scientific):
                continue
            if obs.get("quality_grade") not in (None, "research"):
                continue
            photos = obs.get("photos")
            if not isinstance(photos, list):
                continue
            chosen = _ref_verify_select(
                [(photo, obs.get("id")) for photo in photos], scientific, exclude_observation_id, stats
            )
            raw_by_id = {photo.get("id"): photo for photo in photos if isinstance(photo, dict)}
            for record in chosen:
                record["_dims"] = _ref_verify_v2_dimensions(raw_by_id.get(record.get("photo_id")))
            first.extend(chosen[:1])
            extra.extend(chosen[1:])
    else:
        errors.append("observations_failed")
    entries = _ref_verify_dedupe(first + extra)
    if len(entries) >= 4:
        return entries, errors
    if call_time_left() is None or call_time_left() >= 1.0:
        taxa = _inat_json(
            _TAXA_URL,
            {"q": scientific, "rank": "species", "per_page": 5, "locale": "en"},
            INAT_TIMEOUT,
        )
        if isinstance(taxa, dict) and isinstance(taxa.get("results"), list):
            for taxon in taxa["results"]:
                if (
                    isinstance(taxon, dict)
                    and taxon.get("rank") in _SPECIES_RANKS
                    and isinstance(taxon.get("name"), str)
                    and taxon["name"].lower() == scientific.lower()
                ):
                    raw = []
                    wrappers = taxon.get("taxon_photos") or []
                    for wrapper in wrappers if isinstance(wrappers, list) else []:
                        if isinstance(wrapper, dict):
                            photo = wrapper.get("photo")
                            obs_id = wrapper.get("observation_id")
                            if not obs_id and isinstance(photo, dict):
                                obs_id = photo.get("observation_id")
                            raw.append((photo, obs_id))
                    default = taxon.get("default_photo")
                    if isinstance(default, dict):
                        raw.append((default, default.get("observation_id")))
                    chosen = _ref_verify_select(raw, scientific, exclude_observation_id, stats)
                    raw_by_id = {photo.get("id"): photo for photo, _ in raw if isinstance(photo, dict)}
                    for record in chosen:
                        record["_dims"] = _ref_verify_v2_dimensions(raw_by_id.get(record.get("photo_id")))
                    entries = _ref_verify_dedupe(entries + chosen)
                    break
        else:
            errors.append("taxa_failed")
    return entries, errors


def ref_verify_v2_rank(photos):
    """Stable preference for references whose original short side is at least 400 px.
    Photos without dimension metadata are not penalized ahead of known-small photos."""
    def key(item):
        index, photo = item
        dims = photo.get("_dims")
        if dims and min(dims) >= REF_VERIFY_V2_CLEAR_MIN_SIDE:
            group = 0
        elif not dims:
            group = 1
        else:
            group = 2
        return (group, index)
    return [photo for _, photo in sorted(enumerate(photos), key=key)]


def ref_verify_v2_candidates(shown, scientific):
    names = [scientific]
    for candidate in shown[1:]:
        name = (candidate.get("scientific_name") or "").strip() if isinstance(candidate, dict) else ""
        if name and name.lower() not in {n.lower() for n in names}:
            names.append(name)
        if len(names) >= REF_VERIFY_V2_MAX_SPECIES:
            break
    return [
        {"label": REF_VERIFY_V2_LABELS[i], "scientific_name": name, "role": "leader" if i == 0 else "alternative"}
        for i, name in enumerate(names)
    ]


def ref_verify_v2_prompt(candidates, references):
    lines = [
        REF_VERIFY_V2_MARKER,
        "Image 1 is the user's photo of an animal. The app's leading identification is candidate A.",
        "Candidates:",
    ]
    for cand in candidates:
        role = "leading identification" if cand["role"] == "leader" else "other candidate"
        refs = [str(i) for i, ref in enumerate(references, start=1) if ref["label"] == cand["label"]]
        where = ("reference image(s) " + ", ".join(refs)) if refs else "no reference image available"
        lines.append(f"- Candidate {cand['label']} ({role}): {cand['scientific_name']} — {where}.")
    lines.append("Reference images, in order after the user's photo:")
    for index, ref in enumerate(references, start=1):
        lines.append(f"- Image {index + 1} = reference {index}: candidate {ref['label']}, {ref['scientific_name']}.")
    lines.extend([
        "Question: which labeled candidate best fits the animal in the user's photo?",
        "Use traits that survive lighting, water color, camera angle, blur, and dead-versus-live differences:",
        "body and fin shape, counts of spines, rays, arms, plates or bars, and stable pattern layout.",
        "Do not rely on color alone, and do not treat a dead, faded, or out-of-water animal as a different species",
        "unless a structural trait clearly differs.",
        "Answer best = A when candidate A fits at least as well as the others, or when the references do not separate them.",
        "Answer best = B or C only when that other candidate clearly fits better on a visible structural or pattern trait.",
        "Answer best = none when no listed candidate fits the animal.",
        "Set leader_contradicted = true only when a visible diagnostic trait of the animal clearly contradicts candidate A.",
        "Do not answer best = A together with leader_contradicted = true.",
        "Set trait_visible_in_both = true only when the trait is clearly visible on the user's animal and on the reference photos being compared.",
        "Otherwise set trait_visible_in_both = false.",
        "If the animal or the references are too unclear to compare, answer best = unclear. Uncertainty is not a mismatch.",
        "Do not name any species that is not listed. Keep the evidence under 25 words.",
        "Reply with one JSON object only:",
        '{"best": "A" | "B" | "C" | "none" | "unclear", "leader_contradicted": true | false,',
        ' "decisive": true | false, "basis": "diagnostic_trait" | "image_conditions" | "uncertain",',
        ' "trait_type": "morphology" | "pattern" | "color" | "none", "trait": "trait used",',
        ' "trait_visible_in_both": true | false, "evidence": "short visible evidence"}',
    ])
    return "\n".join(lines)


def ref_verify_v2_decide(text, candidates, references):
    """Return (downgrade, reason, parsed). Only a decisive, trait-based case downgrades."""
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("duplicate key")
            out[key] = value
        return out

    try:
        raw = (text or "").strip()
        fenced = re.fullmatch(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60", raw, flags=re.S)
        if fenced:
            raw = fenced.group(1)
        parsed = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, TypeError, AttributeError):
        return False, "malformed_reply", None
    if not isinstance(parsed, dict):
        return False, "malformed_reply", None
    best = parsed.get("best")
    if not isinstance(best, str):
        return False, "malformed_reply", parsed
    best = best.strip().upper()
    if best == "UNCLEAR":
        return False, "unclear", parsed
    if best not in ("A", "B", "C", "NONE"):
        return False, "malformed_reply", parsed
    contradicted = parsed.get("leader_contradicted") is True
    labels_with_refs = {ref["label"] for ref in references}
    other_better = best in ("B", "C")
    if best == "A" and contradicted:
        return False, "inconsistent_reply", parsed
    if other_better and best not in labels_with_refs:
        return False, "best_candidate_without_reference", parsed
    if not other_better and not contradicted:
        return False, "leader_fits" if best == "A" else "no_clear_alternative", parsed
    if (
        parsed.get("decisive") is not True
        or parsed.get("basis") != "diagnostic_trait"
        or not isinstance(parsed.get("trait_type"), str)
        or parsed.get("trait_type") not in ("morphology", "pattern")
    ):
        return False, "not_decisive_trait_evidence", parsed
    if parsed.get("trait_visible_in_both") is not True:
        return False, "trait_not_visible_in_both", parsed
    trait, evidence = parsed.get("trait"), parsed.get("evidence")
    if not isinstance(trait, str) or not trait.strip() or not isinstance(evidence, str) or not evidence.strip():
        return False, "missing_trait_evidence", parsed
    if "A" not in labels_with_refs:
        return False, "no_leader_reference", parsed
    if other_better:
        return True, "other_candidate_fits_better", parsed
    if best == "NONE" and contradicted:
        return True, "leader_contradicted", parsed
    return False, "no_clear_alternative", parsed



_V2_STAGE = contextvars.ContextVar("finfindr_v2_stage", default=None)



def ref_verify_v2_selected_for(eval_override):
    """Whether this request selects Variant 2, from the eval override or the environment."""
    flags = (eval_override or {}).get("flags") or {}
    if "FINFINDR_REF_VERIFY_V2" in flags:
        return bool(flags["FINFINDR_REF_VERIFY_V2"])
    flag = (os.environ.get(REF_VERIFY_V2_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")


def ref_verify_v2_stage_begin():
    """Start V2 stage telemetry only when Variant 2 is selected for this request."""
    if not ref_verify_v2_enabled():
        return
    state = _V2_STAGE.get()
    if not isinstance(state, dict):
        state = {}
        _V2_STAGE.set(state)
    state["enabled"] = True
    state["stage"] = "base_identify"
    state.setdefault("before_species", "")
    state.setdefault("before_certainty", "")
    job_id = _JOB_ID.get()
    if job_id:
        try:
            job_update(job_id, v2_stage_enabled=True, stage="base_identify")
        except OSError:
            app.logger.warning("v2 stage persist failed", exc_info=True)


def ref_verify_v2_set_stage(stage, before_species=None, before_certainty=None):
    if not ref_verify_v2_enabled():
        return
    state = _V2_STAGE.get()
    if not isinstance(state, dict):
        state = {}
        _V2_STAGE.set(state)
    state["enabled"] = True
    state["stage"] = stage
    if before_species is not None:
        state["before_species"] = before_species
    if before_certainty is not None:
        state["before_certainty"] = before_certainty
    job_id = _JOB_ID.get()
    if job_id:
        changes = {"v2_stage_enabled": True, "stage": stage}
        if before_species is not None:
            changes["stage_before_species"] = before_species
        if before_certainty is not None:
            changes["stage_before_certainty"] = before_certainty
        try:
            job_update(job_id, **changes)
        except OSError:
            app.logger.warning("v2 stage persist failed", exc_info=True)


def ref_verify_v2_stage_snapshot():
    state = _V2_STAGE.get()
    if not isinstance(state, dict) or not state.get("enabled"):
        return None
    return {
        "stage": state.get("stage") or "base_identify",
        "before_species": state.get("before_species") or "",
        "before_certainty": state.get("before_certainty") or "",
    }


def ref_verify_v2_attach_stage(data, stage_info=None):
    """Add stage telemetry only when V2 telemetry is active for this request or job."""
    if not isinstance(data, dict):
        return data
    info = stage_info if stage_info is not None else ref_verify_v2_stage_snapshot()
    if not info:
        return data
    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    meta["job_stage"] = info["stage"]
    meta["job_stage_before"] = {
        "before_species": info.get("before_species") or "",
        "before_certainty": info.get("before_certainty") or "",
    }
    data["meta"] = meta
    data["stage"] = info["stage"]
    return data


def run_ref_verify_v2(jpeg_bytes, shown, certainty, api_key, request_started, exclude_observation_id="", no_match=False):
    """New Variant 2. Returns (certainty after, metadata). Never mutates shown."""
    started = time.perf_counter()
    meta = {
        "enabled": True,
        "variant": "v2_candidates",
        "outcome": "skipped",
        "reason": "",
        "model": REF_VERIFY_MODEL,
        "model_calls": 0,
        "before_species": ref_verify_before_species(shown, no_match),
        "before_certainty": certainty,
        "certainty_before": certainty,
        "certainty_after": certainty,
        "references": [],
        "references_fetched": [],
        "references_sent": [],
        "candidates": [],
        "candidates_considered": [],
        "candidates_searched": [],
        "missing_reference_labels": [],
        "best_candidate": None,
        "evidence": "",
        "downgrade_reason": None,
        "fetch_ms": 0,
        "model_ms": 0,
    }

    def done(reason, outcome="unchanged", after=None):
        meta["reason"] = reason
        meta["outcome"] = outcome
        if outcome == "downgraded" and certainty in ("confident", "likely") and after == "unsure":
            meta["certainty_after"] = "unsure"
        else:
            meta["certainty_after"] = certainty
            if outcome == "downgraded":
                meta["outcome"] = "unchanged"
        meta["ms"] = int(round((time.perf_counter() - started) * 1000))
        return meta["certainty_after"], meta

    try:
        if no_match or not shown:
            return done("no_answer", "skipped")
        scientific = (shown[0].get("scientific_name") or "").strip()
        if not scientific:
            return done("no_answer", "skipped")
        if certainty not in ("confident", "likely"):
            return done("already_unsure", "skipped")
        if not nature_data_enabled():
            return done("nature_data_off", "skipped")
        left = _time_left(request_started) - REF_VERIFY_RESERVE_S
        if left < REF_VERIFY_MIN_S:
            return done("no_time", "skipped")
        candidates = ref_verify_v2_candidates(shown, scientific)
        meta["candidates"] = [dict(c) for c in candidates]
        meta["candidates_considered"] = [dict(c) for c in candidates]
        ref_verify_v2_set_stage("reference_fetch", meta["before_species"], certainty)

        def collect():
            stats = {"license_rejected": 0, "excluded": 0, "invalid_photo": 0}
            results = [None] * len(candidates)

            def one(index):
                local = {"license_rejected": 0, "excluded": 0, "invalid_photo": 0}
                try:
                    photos, errs = _ref_verify_v2_entries(
                        candidates[index]["scientific_name"], exclude_observation_id, local
                    )
                    photos = ref_verify_v2_rank(photos)
                except Exception as exc:
                    photos, errs = [], ["timeout" if isinstance(exc, (TimeoutError, requests.Timeout)) else "fetch_exception"]
                results[index] = (photos, errs, local)

            pool = ThreadPoolExecutor(max_workers=len(candidates))
            try:
                futures = [_submit(pool, one, i) for i in range(len(candidates))]
                for future in futures:
                    future.result()
            finally:
                pool.shutdown(wait=False)
            groups, errors, missing = [], [], []
            for index, item in enumerate(results):
                photos, errs, local = item if item else ([], ["fetch_exception"], {})
                for key in stats:
                    stats[key] += int(local.get(key) or 0)
                errors.extend(errs)
                groups.append(photos)
                if not photos:
                    missing.append(candidates[index]["label"])
            return {"groups": groups, "stats": stats, "errors": errors, "missing": missing}

        fetch_budget = min(REF_VERIFY_FETCH_S, left - REF_VERIFY_MIN_S)
        if fetch_budget < 0.4:
            return done("no_time", "skipped")
        fetch_started = time.perf_counter()
        collected, error = _ref_verify_bounded(collect, fetch_budget)
        meta["fetch_ms"] = int(round((time.perf_counter() - fetch_started) * 1000))
        if error:
            return done("reference_fetch_timeout" if error == "timeout" else "reference_fetch_error")
        meta["filter"] = collected["stats"]
        meta["candidates_searched"] = [c["scientific_name"] for c in candidates]
        if collected["errors"]:
            meta["fetch_errors"] = collected["errors"]
        groups = collected["groups"]
        leader_photos = groups[0] if groups else []
        if not leader_photos:
            # Without a licensed reference of the leader there is nothing to contradict it against.
            if "timeout" in collected["errors"]:
                return done("reference_fetch_timeout")
            if collected["errors"] and not any(groups[1:]):
                return done("reference_fetch_error")
            return done("no_licensed_reference")
        references = []
        for photo in leader_photos[:1]:
            references.append(dict(photo, label="A"))
        for index, group in enumerate(groups[1:], start=1):
            if group and len(references) < REF_VERIFY_V2_MAX_PHOTOS:
                references.append(dict(group[0], label=candidates[index]["label"]))
        for photo in leader_photos[1:]:
            if len(references) < REF_VERIFY_V2_MAX_PHOTOS:
                references.append(dict(photo, label="A"))
        references = references[:REF_VERIFY_V2_MAX_PHOTOS]
        if any(ref_verify_license(ref) is None for ref in references):
            return done("license_rejected")
        meta["references"] = [{k: v for k, v in ref.items() if k != "_dims"} for ref in references]
        for ref, stored in zip(references, meta["references"]):
            if ref.get("_dims"):
                stored["original_dimensions"] = {"width": ref["_dims"][0], "height": ref["_dims"][1]}
        meta["missing_reference_labels"] = [
            c["label"] for c in candidates if c["label"] not in {r["label"] for r in references}
        ]
        sent_keys = {(ref.get("photo_id"), ref.get("url")) for ref in references}
        fetched = []
        for index, group in enumerate(groups):
            label = candidates[index]["label"]
            for photo in group:
                item = {k: v for k, v in photo.items() if k != "_dims"}
                item["label"] = label
                if item.get("observation_id") in ("", None):
                    item["observation_id"] = None
                if (photo.get("photo_id"), photo.get("url")) in sent_keys:
                    item["sent"] = True
                    item["exclusion_reason"] = None
                else:
                    item["sent"] = False
                    item["exclusion_reason"] = "not_selected_extra_photo"
                fetched.append(item)
        meta["references_fetched"] = fetched
        sent = []
        for ref in references:
            item = {k: v for k, v in ref.items() if k != "_dims"}
            if item.get("observation_id") in ("", None):
                item["observation_id"] = None
            sent.append(item)
        meta["references_sent"] = sent

        timeout = min(180.0, model_call_timeout(), _time_left(request_started) - REF_VERIFY_RESERVE_S)
        if timeout < REF_VERIFY_MIN_S:
            return done("no_time", "skipped")
        prompt = ref_verify_v2_prompt(candidates, references)
        meta["model_calls"] = 1
        ref_verify_v2_set_stage("reference_model", meta["before_species"], certainty)
        model_started = time.perf_counter()
        reply = _ref_verify_grok(
            jpeg_bytes, prompt, references, timeout, api_key
        )
        meta["model_ms"] = int(round((time.perf_counter() - model_started) * 1000))
        if not reply.get("ok"):
            error = str(reply.get("error") or "failed")
            meta["error"] = error[:60]
            return done("model_timeout" if error == "timeout" else "model_error")
        data = reply.get("data")
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            meta["usage"] = {
                key: usage[key] for key in ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens", "total_tokens")
                if isinstance(usage.get(key), int) and not isinstance(usage.get(key), bool)
            }
        downgrade, reason, parsed = ref_verify_v2_decide(_extract_text(data), candidates, references)
        if downgrade:
            meta["downgrade_reason"] = reason
        if isinstance(parsed, dict):
            best = parsed.get("best")
            best = best.strip().upper() if isinstance(best, str) else ""
            chosen = next((c for c in candidates if c["label"] == best), None)
            if best in ("UNCLEAR", "NONE"):
                meta["best_candidate"] = {"label": best.lower(), "scientific_name": ""}
            elif chosen:
                meta["best_candidate"] = {"label": best, "scientific_name": chosen["scientific_name"]}
            else:
                meta["best_candidate"] = {"label": "none", "scientific_name": ""}
            if isinstance(parsed.get("evidence"), str):
                meta["evidence"] = parsed["evidence"][:300]
            meta["comparison"] = {
                key: parsed[key][:300] for key in ("best", "basis", "trait_type", "trait", "evidence")
                if isinstance(parsed.get(key), str)
            }
            for key in ("leader_contradicted", "decisive"):
                if isinstance(parsed.get(key), bool):
                    meta["comparison"][key] = parsed[key]
            visible = parsed.get("trait_visible_in_both")
            meta["comparison"]["trait_visible_in_both"] = visible if isinstance(visible, bool) else None
        if downgrade:
            return done(reason, "downgraded", "unsure")
        return done(reason)
    except Exception as exc:
        meta["error"] = type(exc).__name__
        return done("error")



# --- Sea of Cortez BioCLIP 2 name-fixing step (attempted change, default OFF) ----------
# When FINFINDR_SOC_BIOCLIP=1 (or SOC_BIOCLIP=1 via X-FinFindr-Eval-Flags), compares
# Sea of Cortez medium/low named answers against precomputed species-average BioCLIP 2
# centroids restricted to Grok's own candidates, switching only if margin >= 0.04.
# Never touches high/confident answers and never fills "not sure"/unsure answers.
# When OFF: zero ML imports, zero extra metadata, responses are byte-identical to base.
SOC_BIOCLIP_FLAG = soc_bioclip.SOC_BIOCLIP_FLAG


def soc_bioclip_enabled():
    """FINFINDR_SOC_BIOCLIP=1 enables Sea of Cortez BioCLIP 2 name-fixing. Default OFF."""
    forced = _eval_forced(SOC_BIOCLIP_FLAG)
    if forced is not None:
        return forced
    flag = (os.environ.get(SOC_BIOCLIP_FLAG, "0") or "0").strip().lower()
    return flag in ("1", "true", "on", "yes")




def _soc_bioclip_certainty_rank(value):
    return {"unsure": 0, "no_match": 0, "likely": 1, "confident": 2}.get((value or "").strip().lower(), 0)


def soc_bioclip_target_range_check(*args, **kwargs):
    """Fail closed: any error, timeout or missing data blocks the switch."""
    audit = []
    token = _SOC_TARGET_AUDIT.set(audit)
    try:
        blocked, snapshot = _soc_bioclip_target_range_check_impl(*args, **kwargs)
        if not isinstance(blocked, list) or not isinstance(snapshot, dict):
            return ["range_check_no_data"], {}
        blocked = list(blocked)
        for reason in audit:
            if reason not in blocked:
                blocked.append(reason)
        if not snapshot and not blocked:
            blocked.append("range_check_no_data")
        return blocked, snapshot
    except Exception as exc:
        return [_soc_target_error("range_check", exc)], {}
    finally:
        _SOC_TARGET_AUDIT.reset(token)


def _soc_bioclip_target_range_check_impl(
    winner,
    shown,
    certainty,
    *,
    discover,
    photo_quality,
    lat,
    lng,
    request_started,
    ff28_p2_fired,
    exclude_observation,
    species,
    strong_id,
    verification,
    verify_used,
    no_match,
    debug,
    fields,
    nature_off,
    region,
    location_fallback,
):
    """Run the existing top-answer range checks against a BioCLIP switch target.

    Returns (blocked_checks, snapshot). blocked_checks is empty only when the
    target would be a clean named answer: not off-list, not inland/freshwater,
    not not-in-region, no discovery or notable note, and no lower certainty.
    """
    import copy

    if not isinstance(winner, dict) or not (winner.get("scientific_name") or "").strip():
        return ["range_check_no_data:target"], {}
    trial = _promote_soc_bioclip_candidate(copy.deepcopy(list(shown or [])), copy.deepcopy(winner))
    focus = (trial[0].get("scientific_name") or "") if trial else ""
    missing = []
    if not focus.strip():
        missing.append("range_check_no_data:target")
    if not isinstance(species, (list, tuple)) or not species or not all(
        isinstance(item, dict) and isinstance(item.get("scientific"), str) and item.get("scientific").strip()
        for item in species
    ):
        missing.append("off_list_no_data:species_list")
    if not trial or not isinstance(trial[0].get("off_list"), bool):
        missing.append("off_list_no_data:target_flag")
    if missing:
        return missing, {}
    # Same scope and land-table checks as the NOT_MARINE gate for a top answer.
    # A switch requires a definite in-scope result.
    try:
        land_target = bool(
            land_not_marine_enabled()
            and scope_setting() == "marine"
            and static_land_genus(focus)
        )
        if land_target:
            return ["not_marine"], {}
        target_scope = taxon_in_scope(focus)
    except Exception as exc:
        return [_soc_target_error("marine_scope", exc)], {}
    if target_scope is False:
        return ["not_marine"], {}
    if target_scope is not True:
        return ["marine_scope_no_data"], {}

    rule = range_rule()
    evidence = []
    discovery = None
    notable_note = ""
    record_count = None
    discovery_checked = False
    off_list_proposed = 0
    target_strong = bool(
        strong_id
        and verification
        and (verification.get("scientific_name") or "").lower() == focus.lower()
    )
    try:
        disc = apply_discovery_range_checks(
            discover=discover,
            focus=focus,
            photo_quality=photo_quality,
            lat=lat,
            lng=lng,
            request_started=request_started,
            ff28_p2_fired=ff28_p2_fired,
            exclude_observation=exclude_observation,
            species=species,
            shown=trial,
            strong_id=target_strong,
            verification=verification,
            certainty=certainty,
            discovery=discovery,
            notable_note=notable_note,
            evidence=evidence,
            record_count=record_count,
            discovery_checked=discovery_checked,
            off_list_proposed=off_list_proposed,
            rule=rule,
            # A switch target needs radius data even when a normal answer skips
            # discovery because of photo quality or an earlier processing step.
            check_target_anyway=True,
        )
    except Exception as exc:
        return [_soc_target_error("discovery", exc)], {}
    if not isinstance(disc, dict) or not isinstance(disc.get("shown"), list) or not disc.get("shown"):
        return ["discovery_no_data"], {}
    trial = disc["shown"]
    cert = disc["certainty"]
    discovery = disc["discovery"]
    notable_note = disc["notable_note"] or ""
    evidence = disc["evidence"]
    record_count = disc["record_count"]

    habitat_failures = []

    def require_habitat(check):
        habitat = _worms_habitat(focus)
        if not isinstance(habitat, dict) or not any(
            habitat.get(k) is not None for k in ("marine", "freshwater", "brackish", "terrestrial")
        ):
            habitat_failures.append(check + "_no_data:habitat")
            return
        if habitat.get("terrestrial") is True or habitat.get("marine") is True:
            return
        taxon = fetch_inat_taxon(focus)
        if not isinstance(taxon, dict) or not taxon:
            habitat_failures.append(check + "_no_data:taxon")
            return
        names = _ancestor_names(taxon)
        iconic = str(taxon.get("iconic_taxon_name") or "").strip().lower()
        if iconic in LAND_ICONIC_TAXA or (names & LAND_ICONIC_TAXA):
            return
        if not _ancestors_resolved(taxon):
            habitat_failures.append(check + "_no_data:taxon_ancestors")
        if habitat.get("marine") is None:
            habitat_failures.append(check + "_no_data:habitat")

    try:
        nir_on = not_in_region_enabled(debug, fields.get("not_in_region")) and not nature_off
        if nir_on and not no_match and focus and not species_on_list(focus, species):
            require_habitat("inland_off_list")
        inland = False
        if nir_on and not no_match and focus:
            listed = species_on_list(focus, species)
            if not isinstance(listed, bool):
                return ["off_list_no_data"], {}
            if not listed:
                inland = taxon_is_freshwater_or_inland(focus)
                if not isinstance(inland, bool):
                    return ["inland_off_list_no_data"], {}
        elif focus:
            listed = species_on_list(focus, species)
            if not isinstance(listed, bool):
                return ["off_list_no_data"], {}
    except Exception as exc:
        return [_soc_target_error("inland_off_list", exc)], {}
    focus_off_list = bool(trial and trial[0].get("off_list"))
    if focus_off_list and not (discovery and discovery.get("type") == "possible_range_extension"):
        if not inland:
            cert = "unsure"
    if not (verify_used and passing_verification(verification)):
        if (
            discovery
            and discovery.get("type") == "possible_range_extension"
            and "off_list_range_unverified" not in evidence
        ):
            discovery = None
    not_in_region = None
    decision = None
    if not_in_region_enabled(debug, fields.get("not_in_region")) and not nature_off:
        try:
            if not no_match and focus and not species_on_list(focus, species):
                require_habitat("not_in_region")
            decision, not_in_region = evaluate_not_in_region(
                focus=focus,
                common=(trial[0].get("common_name") or "") if trial else "",
                species=species,
                no_match=no_match,
                region=region,
                lat=lat,
                lng=lng,
                location_fallback=location_fallback,
                certainty=cert,
                record_count=record_count,
            )
            if not isinstance(decision, dict) or decision.get("reason") in (
                None, "", "no_focus", "no_real_region_name"
            ):
                habitat_failures.append("not_in_region_no_data:decision")
        except Exception as exc:
            return [_soc_target_error("not_in_region", exc)], {}
        if not_in_region and discovery and discovery.get("type") in ("possible_range_extension", "off_list"):
            discovery = None

    blocked = []
    if not disc.get("attempted") or record_count is None:
        blocked.append("discovery_not_checked")
    elif isinstance(record_count, bool) or not isinstance(record_count, int) or record_count < 0:
        blocked.append("range_check_no_data:records_in_radius")
    if not disc.get("attempted"):
        if lat is None or lng is None:
            blocked.append("range_check_no_data:location")
        elif not discover:
            blocked.append("discovery_no_data:disabled")
        elif _time_left(request_started) < 3:
            blocked.append("discovery_timeout")
    if not isinstance(trial[0].get("off_list"), bool):
        blocked.append("off_list_no_data:target_flag")
    if "external_range=unknown" in evidence:
        blocked.append("discovery_no_data:external_range")
    for reason in habitat_failures:
        if reason not in blocked:
            blocked.append(reason)
    left = call_time_left()
    if (request_started is not None and _time_left(request_started) <= 0) or (left is not None and left <= 0):
        blocked.append("range_check_timeout")
    if focus_off_list:
        blocked.append("off_list")
    if inland:
        blocked.append("inland_off_list")
    if not_in_region:
        blocked.append("not_in_region")
    if discovery:
        blocked.append("discovery:" + str(discovery.get("type") or "unknown"))
    if notable_note:
        blocked.append("notable_note")
    if _soc_bioclip_certainty_rank(cert) < _soc_bioclip_certainty_rank(certainty):
        blocked.append("certainty_lowered")
    snapshot = {
        "shown": trial,
        "certainty": cert,
        "discovery": discovery,
        "notable_note": notable_note,
        "not_in_region": not_in_region,
        "not_in_region_decision": decision,
        "inland_off_list": inland,
        "evidence": evidence,
        "record_count": record_count,
        "discovery_checked": disc["discovery_checked"],
        "focus_off_list": focus_off_list,
    }
    if (photo_quality != "good" or ff28_p2_fired) and not blocked:
        # The extra lookup only established that switching is safe. Keep the
        # output fields of a direct answer that skips discovery.
        snapshot["evidence"] = []
        snapshot["record_count"] = None
        snapshot["discovery_checked"] = False
        if decision is not None:
            snapshot["not_in_region_decision"] = dict(decision, records_in_radius=None)
    return blocked, snapshot


def _promote_soc_bioclip_candidate(shown, winner):
    """Move or insert the winning candidate to index 0 of shown without raising certainty."""
    winner_norm = soc_bioclip.normalize_species_name(winner.get("scientific_name") or "")
    rest = []
    chosen = None
    for item in shown or []:
        if isinstance(item, dict) and soc_bioclip.normalize_species_name(item.get("scientific_name") or "") == winner_norm and chosen is None:
            chosen = dict(item)
        else:
            rest.append(item)
    if chosen is None:
        chosen = dict(winner)
    return [chosen] + rest


EVAL_OVERRIDE_FLAGS = ("UNSURE_PROMOTE", "NOT_IN_REGION", "LOOKALIKE_PASS", "FIRST_GUESS", "LAND_NOT_MARINE", "SKIP_OFFLIST_FOLLOWUP", "TIMEOUT_UNSURE", "TRAIT_HINTS", "LONG_WAIT", "AGREEMENT_CHECK", "TRAIT_HINTS_WIDE", "LAND_TEXT_GUARD", "TRAIT_HINTS_GROUP", "ANTHROPIC", "REF_VERIFY", "REF_VERIFY_V2", "SOC_BIOCLIP")
EVAL_TOKEN_HEADER = "X-FinFindr-Eval-Token"
EVAL_FLAGS_HEADER = "X-FinFindr-Eval-Flags"
_EVAL_FLAGS_HEADER_MAX = 200
_EVAL_OVERRIDES = contextvars.ContextVar("finfindr_eval_overrides", default=None)
_SAFE_VALUE = re.compile(r"^[A-Za-z0-9._:,/+=-]{0,80}$")


def instrumentation_enabled():
    """FINFINDR_INSTRUMENT=0 turns the FF-34 meta off. Default on."""
    return (os.environ.get("FINFINDR_INSTRUMENT", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _eval_forced(env_name):
    """True or False when an authorised eval request set this flag; None otherwise."""
    state = _EVAL_OVERRIDES.get()
    if not state:
        return None
    return (state.get("flags") or {}).get(env_name)


def eval_override_enabled():
    return os.environ.get("FINFINDR_EVAL_OVERRIDE") == "1"


def _eval_refusal(token_in):
    """Reason code when the request must be refused, else ''. Never touches the token value in a log."""
    if not eval_override_enabled():
        return "override_disabled"
    expected = os.environ.get("FINFINDR_EVAL_TOKEN") or ""
    if not expected.strip():
        return "no_server_token"
    if not token_in:
        return "no_token"
    if not hmac.compare_digest(token_in.encode("utf-8"), expected.encode("utf-8")):
        return "bad_token"
    return ""


def parse_eval_flags(raw):
    """'UNSURE_PROMOTE=1,NOT_IN_REGION=0' -> ({'FINFINDR_UNSURE_PROMOTE': True, ...}, error)."""
    flags = {}
    raw = (raw or "").strip()
    if len(raw) > _EVAL_FLAGS_HEADER_MAX:
        return None, "flags header too long"
    for part in [p.strip() for p in raw.split(",") if p.strip()]:
        name, sep, value = part.partition("=")
        name = name.strip().upper()
        if name.startswith("FINFINDR_"):
            name = name[len("FINFINDR_"):]
        value = value.strip()
        if not sep or name not in EVAL_OVERRIDE_FLAGS:
            return None, "flag not allowed: " + re.sub(r"[^A-Za-z0-9_]", "", name)[:40]
        if value not in ("0", "1"):
            return None, "flag value must be 0 or 1: " + name
        key = "FINFINDR_" + name
        if key in flags:
            return None, "duplicate flag: " + name
        flags[key] = value == "1"
    return flags, ""


def eval_override_from_headers(headers, job_id=""):
    """Returns (override, refusal_response). (None, None) when the request carries no eval headers.

    Any eval header on a request that is not authorised is refused with a 403 and one log line
    (reason code only). A non-allowlisted or malformed flag from an authorised caller is a 400.
    """
    token_in = headers.get(EVAL_TOKEN_HEADER)
    flags_in = headers.get(EVAL_FLAGS_HEADER)
    if token_in is None and flags_in is None:
        return None, None
    reason = _eval_refusal(token_in)
    if reason:
        app.logger.warning("eval_override refused reason=%s", reason)
        return None, (jsonify(_error_body("Eval override refused")), 403)
    flags, error = parse_eval_flags(flags_in)
    if flags is None:
        app.logger.warning("eval_override rejected reason=%s", error)
        return None, (jsonify(_error_body("Eval override rejected: " + error)), 400)
    shown = ",".join(f"{key[len('FINFINDR_'):]}={'1' if value else '0'}" for key, value in sorted(flags.items()))
    app.logger.info("eval_override used job_id=%s flags=%s", job_id or "sync", shown or "none")
    return {"flags": flags, "job_id": job_id or ""}, None


def _eval_override_meta():
    state = _EVAL_OVERRIDES.get()
    if not state:
        return None
    return {
        "used": True,
        "flags": {key[len("FINFINDR_"):]: bool(value) for key, value in sorted((state.get("flags") or {}).items())},
        "job_id": state.get("job_id") or "",
    }


def _safe_value(value):
    text = str(value) if value is not None else ""
    return text if _SAFE_VALUE.match(text) else "<redacted>"


def flags_snapshot():
    """The effective environment value of each feature flag. Fixed list: booleans and plain values only."""
    token = _EVAL_OVERRIDES.set(None)  # the snapshot is the environment, not a per-request override
    try:
        snapshot = {
            "UNSURE_PROMOTE": unsure_promote_enabled(),
            "NOT_IN_REGION": not_in_region_enabled(),
            "LOOKALIKE_PASS": lookalike_enabled(),
            "FIRST_GUESS": first_guess_enabled(),
            "LAND_NOT_MARINE": land_not_marine_enabled(),
            "SKIP_OFFLIST_FOLLOWUP": skip_offlist_followup_enabled(),
            "VERIFY": verification_enabled(False, None),
            "DISCOVERY": discovery_enabled(False, None),
            "VERIFY_ACCEPT_LIKELY": verify_accepts_likely(),
            "MODEL_CACHE": model_cache_enabled(),
            "EVAL_OVERRIDE": eval_override_enabled(),
            "INSTRUMENT": instrumentation_enabled(),
            "SCOPE": _safe_value(scope_setting()),
            "RANGE_KM": range_km(),
            "RANGE_MAX": range_record_limit(),
            "LOOKALIKE_MODEL": _safe_value(lookalike_model()),
            "FIRST_GUESS_MODEL": _safe_value(first_guess_model()),
            "XAI_SEED": resolve_seed(),
            "XAI_TEMPERATURE": XAI_TEMPERATURE,
            "XAI_MODELS": _safe_value(",".join(configured_models())),
            "TIMEOUT_UNSURE": timeout_unsure_enabled(),
            "TRAIT_HINTS": trait_hints_enabled(),
            "LONG_WAIT": long_wait_enabled(),
        }
        if agreement_check_enabled():
            # FF-52: listed only when on, so a flag-off body is byte-identical to the base.
            snapshot["AGREEMENT_CHECK"] = True
        if trait_hints_wide_enabled():
            # FF-41 widened: listed only when on, so a flag-off body is byte-identical to the base.
            snapshot["TRAIT_HINTS_WIDE"] = True
        if land_text_guard_enabled():
            # Land text guard: listed only when on, so a flag-off body is byte-identical to the base.
            snapshot["LAND_TEXT_GUARD"] = True
        if trait_hints_group_enabled():
            # FF-41 try 2: listed only when on, so a flag-off body is byte-identical to the base.
            snapshot["TRAIT_HINTS_GROUP"] = True
        if anthropic_enabled():
            # FF-47: listed only when on, so a flag-off body is byte-identical to the base.
            snapshot["ANTHROPIC"] = True
            snapshot["CLAUDE_MODEL"] = _safe_value(anthropic_model_for_call())
        if ref_verify_enabled():
            # Idea 7: listed only when on, so a flag-off body is byte-identical to the base.
            snapshot["REF_VERIFY"] = True
        if ref_verify_v2_enabled():
            # Idea 7 V2: listed only when on, so a flag-off body is byte-identical to the base.
            snapshot["REF_VERIFY_V2"] = True
        if soc_bioclip_enabled():
            # Sea of Cortez BioCLIP 2 name-fix: listed only when on, so flag-off is byte-identical.
            snapshot["SOC_BIOCLIP"] = True
    finally:
        _EVAL_OVERRIDES.reset(token)
    return snapshot


def _fingerprint_of(data):
    if not isinstance(data, dict):
        return ""
    value = data.get("system_fingerprint")
    if not isinstance(value, str):
        return ""
    return value if _SAFE_VALUE.match(value) else ""


def _answer_snapshot(shown, certainty):
    """Name and certainty only. Copies two strings; never keeps a reference to a candidate."""
    try:
        top = (shown[0].get("scientific_name") or "") if shown else ""
    except Exception:
        top = ""
    return {"name": str(top), "certainty": str(certainty or "")}


def _feature(enabled, fired, changed, before, after, reason, **extra):
    record = {
        "enabled": bool(enabled),
        "fired": bool(fired),
        "changed": bool(changed),
        "before": before,
        "after": after,
        "reason": reason or "",
    }
    record.update(extra)
    return record


def build_feature_meta(c):
    """meta.features from values the pipeline already computed. Pure: no model call, no network."""
    features = {}
    final = c["final"]

    nir = c.get("nir_decision")
    nir_note = bool(c.get("nir_note"))
    features["not_in_region"] = _feature(
        c["nir_on"], bool(nir and nir.get("fired")), nir_note,
        dict(c["nir_answer"], note=False), dict(c["nir_answer"], note=nir_note),
        (nir or {}).get("reason") or ("disabled" if not c["nir_on"] else "not_evaluated"),
        worms_marine=(nir or {}).get("worms_marine"), worms_freshwater=(nir or {}).get("worms_freshwater"),
        worms_brackish=(nir or {}).get("worms_brackish"), worms_terrestrial=(nir or {}).get("worms_terrestrial"),
        records_in_radius=(nir or {}).get("records_in_radius"), gps_in_region=(nir or {}).get("gps_in_region"),
    )

    inland = bool(c.get("inland_off_list"))
    site = c.get("inland_site") or {}
    would_force = bool(site.get("focus_off_list") and not site.get("range_extension"))
    skipped = bool(inland and would_force)
    features["inland_off_list"] = _feature(
        c["nir_on"], inland, bool(skipped and site.get("certainty") != "unsure"),
        {"name": site.get("name", ""), "certainty": "unsure" if would_force else site.get("certainty", "")},
        {"name": site.get("name", ""), "certainty": site.get("certainty_after", "")},
        ("inland_skips_forced_unsure" if skipped else ("inland_no_effect" if inland else
         ("not_inland_or_not_evaluated" if c["nir_on"] else "disabled"))),
        eligible=bool(site.get("eligible")), focus_off_list=bool(site.get("focus_off_list")),
        range_extension=bool(site.get("range_extension")),
    )

    ff28 = c.get("ff28_decision")
    ff28_changed = c.get("ff28_cap") is not None
    p2 = bool(c.get("ff28_p2_fired"))
    ff28_before = {"name": "", "certainty": "unsure"} if p2 else c["ff28_before"]
    stage_after = c["ff28_p2_after"] if p2 else c["ff28_p1_after"]
    ff28_after = dict(stage_after, certainty=cap_certainty(stage_after["certainty"], "likely")) if ff28_changed else c["ff28_before"]
    features["unsure_promote"] = _feature(
        c["ff28_on"], ff28_changed, ff28_changed, ff28_before, ff28_after,
        (ff28 or {}).get("reason") or ("disabled" if not c["ff28_on"] else "not_evaluated"),
        path=(ff28 or {}).get("path") or "", decision_ref="meta.ff28_decision",
    )

    common_only = bool(c.get("clash_common") and not c.get("clash_card"))
    features["ff28a_color_check"] = _feature(
        c["ff28_on"], common_only, p2,
        {"name": "", "certainty": "unsure"} if common_only else c["ff28_before"],
        ff28_after if p2 else ({"name": "", "certainty": "unsure"} if common_only else c["ff28_before"]),
        ("common_name_clash_cleared" if p2 else ("common_name_only_clash" if common_only else
         ("card_or_photo_clash" if c.get("clash_common") else "no_clash"))),
        clash_with_common_name=bool(c.get("clash_common")), clash_card_only=bool(c.get("clash_card")),
    )

    la = c.get("la_meta")
    la_changed = bool(la) and (c["la_before"] != c["la_after"])
    features["lookalike"] = _feature(
        c["la_on"], bool(la) and la.get("outcome") in ("switch", "uncertain"), la_changed,
        c["la_before"], c["la_after"],
        (la or {}).get("reason") or (la or {}).get("outcome") or ("disabled" if not c["la_on"] else "not_evaluated"),
        outcome=(la or {}).get("outcome") or "", chosen=(la or {}).get("chosen") or "",
    )

    fg = c.get("fg_decision")
    fg_changed = bool(fg) and (c["fg_before"] != c["fg_after"])
    features["first_guess"] = _feature(
        c["fg_on"], bool(fg) and fg.get("outcome") in ("hold", "lookalike", "unsure"), fg_changed,
        c["fg_before"], c["fg_after"],
        (fg or {}).get("reason") or (fg or {}).get("outcome") or ("disabled" if not c["fg_on"] else "not_evaluated"),
        outcome=(fg or {}).get("outcome") or "",
    )

    likely_pass = bool(c.get("likely_pass"))
    accept_changed = bool(likely_pass and not c.get("strict_pass") and c["accept_before"]["certainty"] != "confident")
    features["verify_accept_likely"] = _feature(
        c["accept_on"], likely_pass, accept_changed, c["accept_before"],
        c["final"] if c.get("promotion_blocked") else (
            dict(c["accept_before"], certainty="confident") if (accept_changed or c.get("verified_id")) else c["accept_before"]
        ),
        "confident_promotion_blocked_uncertain_identify" if c.get("promotion_blocked") else (
            "likely_reply_names_leader" if likely_pass else ("strict_pass" if c.get("strict_pass") else "not_verified")
        ),
    )
    return features


def apply_instrumentation_basics(meta, bundle):
    """meta.flags, meta.system_fingerprint, meta.eval_override. Called wherever the model bundle is applied."""
    if not instrumentation_enabled():
        return meta
    try:
        meta["flags"] = flags_snapshot()
        mc = (bundle or {}).get("model_candidates") or {}
        narrative = (bundle or {}).get("model") or ""
        prints = {name: (entry or {}).get("system_fingerprint") or "" for name, entry in mc.items()}
        meta["system_fingerprint"] = prints.get(narrative) or next((v for v in prints.values() if v), "")
        override = _eval_override_meta()
        if override:
            meta["eval_override"] = override
    except Exception:
        app.logger.warning("ff34 instrumentation basics failed", exc_info=True)
    return meta


def read_identify_request():
    """Form uploads and JSON uploads share one field map and one image path."""
    fields = {}
    payload = request.get_json(silent=True) if request.is_json else None
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in ("image", "image_base64"):
                continue
            fields[key] = _coerce_field(value)
    for key in request.form.keys():
        fields[key] = request.form.get(key) or ""
    saw_image = False
    image_bytes = None
    if "image" in request.files:
        saw_image = True
        try:
            image_bytes = request.files["image"].read()
        except Exception as exc:
            app.logger.warning("Could not read upload: %s", exc)
            image_bytes = b""
    elif isinstance(payload, dict):
        raw = payload.get("image_base64")
        if not isinstance(raw, str):
            raw = payload.get("image") if isinstance(payload.get("image"), str) else ""
        if isinstance(raw, str) and raw.strip():
            saw_image = True
            try:
                image_bytes = base64.b64decode(raw)
            except Exception:
                app.logger.warning("Could not decode JSON image")
                image_bytes = b""
    return saw_image, image_bytes, ff35_guard_fields(fields)


def stamp_meta(meta, request_started):
    stamped = dict(meta or {})
    stamped["budget_s"] = job_wall_seconds()
    if request_started is None:
        stamped["total_ms"] = 0
    else:
        stamped["total_ms"] = int(round((time.monotonic() - request_started) * 1000))
    stamped["external_calls"] = request_stat("external_calls")
    stamped["inat_throttled"] = request_stat("inat_throttled")
    stamped["commit"] = app_commit()
    stamped.setdefault("verify_decision", "")
    stamped.setdefault("verify_certainty", "")
    stamped.setdefault("verify_trait", "")
    stamped.setdefault("verify_reply", "")
    stamped.setdefault("verify_why", "")
    stamped.setdefault("verify_pass_via", "")
    if not nature_data_enabled():
        stamped["nature_data"] = "off"
    stamped.setdefault("call_timing", recorded_call_timing())
    router_record = _TRAIT_HINT_GROUP_RECORD.get()
    if router_record is not None and "trait_hints_group" not in stamped:
        # FF-41 try 2: router id / status / latency. Present only when the router was attempted.
        stamped["trait_hints_group"] = dict(router_record)
    return stamped


def _result_payload(
    *,
    region_label,
    certainty,
    photo_quality,
    meta,
    result_text="",
    candidates=None,
    discovery=None,
    message="",
    reason="",
    notable_note=None,
    photo_issue="",
    not_in_region=None,
):
    """The only identification body. Gates and the final decision both use it."""
    if not isinstance(meta, dict):
        meta = stamp_meta({"verify_skipped": reason or "missing_meta"}, None)
    body = {
        "result_text": result_text or "",
        "region_label": region_label,
        "certainty": certainty,
        "photo_quality": photo_quality,
        "candidates": [] if candidates is None else candidates,
        "discovery": discovery,
        "meta": meta,
    }
    if message:
        body["message"] = message
    if reason:
        body["reason"] = reason
    if notable_note is not None:
        body["notable_note"] = notable_note
    if photo_issue:
        body["photo_issue"] = photo_issue
    if not_in_region:
        body["not_in_region"] = not_in_region
    return body


def _no_match_result_text(discovery):
    """One wording for a rejected identification. No species is named as the match."""
    names = []
    for item in (discovery or {}).get("closest_relatives") or []:
        scientific = item.get("scientific_name")
        if scientific and scientific not in names:
            names.append(scientific)
    considered = ", ".join(names) if names else "none"
    return "\n".join([
        "Common name:",
        "Scientific name:",
        "Confidence: none",
        "Notes: No matching species. Closest names considered and rejected: " + considered + ".",
    ])


def _offlist_followup_prompt(locality, candidates):
    names = ", ".join(
        item["scientific_name"] for item in candidates if not item.get("off_list")
    ) or "none"
    return "\n".join([
        f"The animal was photographed in {locality}.",
        "The regional candidates were not confirmed. They are low or medium confidence, or the reference check did not accept them.",
        f"Regional candidates already considered: {names}.",
        "Propose up to 2 species that are not on the regional list and that match the visible animal better.",
        "Do not repeat a regional candidate. Do not invent a name.",
        "If the animal is a reddish octopus without eye spots, propose Octopus rubescens when it fits better than the regional octopus species.",
        "If the shark is stocky with a blunt snout, propose Carcharhinus leucas when falciformis was the only shark named.",
        "OFFLIST_FOLLOWUP",
        "Reply with only these lines:",
        "Off-list 1: <scientific name or none> | <common name> | <high/medium/low> | <trait>",
        "Off-list 2: <scientific name or none> | <common name> | <high/medium/low> | <trait>",
    ])


def _needs_offlist_followup(candidates, verification, verify_skipped):
    """Ask again when the regional list did not produce a confirmed identification."""
    if not candidates:
        return False
    if verify_skipped in ("timeout", "no_time"):
        return True
    if any(item.get("off_list") for item in candidates):
        return False
    if verification is not None and not passing_verification(verification):
        return True
    on_list = [item for item in candidates if not item.get("off_list")]
    if not on_list:
        return True
    return all((item.get("confidence") or "medium") in ("low", "medium") for item in on_list)


def _unsure_crash_body():
    return jsonify({
        "result_text": "",
        "certainty": "unsure",
        "photo_quality": "good",
        "candidates": [],
        "discovery": None,
        "message": "Could not identify this photo. Please try again.",
        "meta": apply_verify_rates(
            stamp_meta({"verify_skipped": "error"}, getattr(g, "identify_started", None)),
            False, False, 0, 0, "error",
        ),
    }), 200


def response_wall_seconds():
    """Hard cap for a synchronous response. The async job uses the same wall."""
    return job_wall_seconds()


def _wall_timeout_response(started):
    meta = apply_verify_rates(
        stamp_meta({
            "verify_skipped": "wall",
            "model": resolve_model(),
            "fallback_used": False,
            "attempts": [],
        }, started),
        False, False, 0, 0, "wall",
    )
    return jsonify({
        "result_text": "",
        "certainty": "unsure",
        "photo_quality": "good",
        "candidates": [],
        "discovery": None,
        "message": "Identification is taking too long. Please try again.",
        "reason": "timeout",
        "meta": meta,
    })


def _ref_verify_v2_stamp_response(response, stage_holder, finalized=False):
    if not isinstance(stage_holder, dict) or not stage_holder.get("enabled"):
        return response
    status = None
    resp = response
    if isinstance(response, tuple):
        resp = response[0]
        status = response[1] if len(response) > 1 else 200
    try:
        data = resp.get_json(silent=True)
    except Exception:
        data = None
    if not isinstance(data, dict):
        return response
    info = {
        "stage": "finalized" if finalized and data.get("reason") != "timeout" else (stage_holder.get("stage") or "base_identify"),
        "before_species": stage_holder.get("before_species") or "",
        "before_certainty": stage_holder.get("before_certainty") or "",
    }
    ref_verify_v2_attach_stage(data, info)
    stamped = jsonify(data)
    if status is None:
        return stamped
    return stamped, status


def _identify_chunks(worker, started, final, wall=None, stage_holder=None):
    """Whitespace heartbeats, then one JSON body. Stops at the response wall."""
    if wall is None:
        wall = response_wall_seconds()
    while worker.is_alive():
        if time.monotonic() - started >= wall:
            payload = _ensure_meta(_wall_timeout_response(started), started)
            payload = _ref_verify_v2_stamp_response(payload, stage_holder, finalized=False)
            yield payload.get_data()
            return
        yield b" \n"
        worker.join(min(5.0, max(0.05, wall - (time.monotonic() - started))))
    if time.monotonic() - started >= wall:
        payload = _ensure_meta(_wall_timeout_response(started), started)
        payload = _ref_verify_v2_stamp_response(payload, stage_holder, finalized=False)
        yield payload.get_data()
        return
    response = _ensure_meta(final(), started)
    response = _ref_verify_v2_stamp_response(response, stage_holder, finalized=True)
    payload = response[0] if isinstance(response, tuple) else response
    yield payload.get_data()


def _ensure_meta(response, started):
    """Every identify body carries a meta object. A missing one is filled in."""
    status = None
    resp = response
    if isinstance(response, tuple):
        resp = response[0]
        status = response[1] if len(response) > 1 else 200
    data = None
    try:
        data = resp.get_json(silent=True) if resp is not None else None
    except Exception:
        data = None
    if isinstance(data, dict) and not isinstance(data.get("meta"), dict):
        reason = data.get("reason") or "missing_meta"
        data["meta"] = apply_verify_rates(
            stamp_meta({"verify_skipped": reason}, started),
            False, False, 0, 0, reason,
        )
        resp = jsonify(data)
    if status is None:
        return resp
    return resp, status


@app.route("/health", methods=["GET", "HEAD"])
def health():
    models = configured_models()
    return jsonify({
        "ok": True,
        "commit": app_commit(),
        "model": models[-1] if models else "",
        "models": models,
        "fallback_model": "",
    })


# --- FF-35: per-request debug and eval fields need the eval guard ------------------
# Before FF-35, debug=1 plus a form field changed behavior for one request with no
# credential, on every build: model, models, verify, discovery, species_list, nocache,
# exclude_observation_id and the feature flags (unsure_promote, not_in_region, lookalike,
# first_guess). lookalike and first_guess add paid model calls. Now those fields are read
# only when the same eval guard passes: FINFINDR_EVAL_OVERRIDE is exactly "1", a non-empty
# FINFINDR_EVAL_TOKEN is set, and the X-FinFindr-Eval-Token header matches it under
# hmac.compare_digest. Otherwise they are dropped before the pipeline sees them, so the
# request runs as if debug were absent. Only the fields in the two allowlists survive.
# debug=1 alone has no server-side effect and returns nothing extra.
import hmac as _hmac_compare

FF35_PUBLIC_FIELDS = ("region", "lat", "lng", "sync")
FF35_EVAL_FIELDS = (
    "debug", "model", "models", "verify", "discovery", "unsure_promote", "not_in_region",
    "lookalike", "first_guess", "species_list", "nocache", "exclude_observation_id",
)
FF35_TOKEN_HEADER = "X-FinFindr-Eval-Token"


def ff35_guard(headers):
    """(passes, reason). reason is a code, never a token value."""
    if os.environ.get("FINFINDR_EVAL_OVERRIDE") != "1":
        return False, "override_disabled"
    expected = os.environ.get("FINFINDR_EVAL_TOKEN") or ""
    if not expected.strip():
        return False, "no_server_token"
    sent = headers.get(FF35_TOKEN_HEADER) or ""
    if not sent:
        return False, "no_token"
    if not _hmac_compare.compare_digest(sent.encode("utf-8"), expected.encode("utf-8")):
        return False, "bad_token"
    return True, ""


def ff35_fields_allowed(headers):
    """True when this request may use the debug and eval fields. Tests patch this name."""
    return ff35_guard(headers)[0]


def ff35_guard_fields(fields):
    """Drop every field the request is not allowed to use. Logs names only, never values or a token."""
    fields = fields if isinstance(fields, dict) else {}
    headers = request.headers
    if ff35_fields_allowed(headers):
        allowed = set(FF35_PUBLIC_FIELDS) | set(FF35_EVAL_FIELDS)
        return {key: value for key, value in fields.items() if key in allowed}
    kept = {key: value for key, value in fields.items() if key in FF35_PUBLIC_FIELDS}
    # species_list=short is what the public page sends and is never more expensive than the default.
    if (fields.get("species_list") or "").strip().lower() == "short":
        kept["species_list"] = "short"
    ignored = sorted(key for key in fields if key in FF35_EVAL_FIELDS and key not in kept)
    sent_token = headers.get(FF35_TOKEN_HEADER) is not None
    if ignored or sent_token:
        app.logger.warning(
            "field_guard ignored fields=%s reason=%s token_header=%s",
            ",".join(ignored)[:200] or "none", ff35_guard(headers)[1], "yes" if sent_token else "no",
        )
    return kept


def _request_wants_sync():
    flag = (request.args.get("sync") or "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    payload = request.get_json(silent=True) if request.is_json else None
    if isinstance(payload, dict) and str(payload.get("sync") or "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    if str(request.form.get("sync") or "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    return False


def _timeout_result():
    """An over-wall job is unsure. It is never a confident identification."""
    meta = apply_verify_rates(
        stamp_meta({"verify_skipped": "wall", "fallback_used": False, "attempts": []}, None),
        False, False, 0, 0, "wall",
    )
    return {
        "result_text": "",
        "certainty": "unsure",
        "photo_quality": "good",
        "candidates": [],
        "discovery": None,
        "message": "Identification is taking too long. Please try again.",
        "reason": "timeout",
        "meta": meta,
    }


def _response_json(response):
    if isinstance(response, tuple):
        response = response[0]
    try:
        data = response.get_json(silent=True)
    except Exception:
        data = None
    return data if isinstance(data, dict) else None


def _force_unsure(data):
    data = dict(data or {})
    data["certainty"] = "unsure"
    data["reason"] = "timeout"
    data["message"] = "Identification is taking too long. Please try again."
    data["candidates"] = []
    data["discovery"] = None
    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    meta["verify_skipped"] = meta.get("verify_skipped") or "wall"
    data["meta"] = meta
    return data


def _execute_job(job_id, image_bytes, fields, eval_override=None):
    _JOB_ID.set(job_id)
    if eval_override:
        _EVAL_OVERRIDES.set(eval_override)
    stage_holder = {}
    _V2_STAGE.set(stage_holder)
    started = time.monotonic()
    job_update(job_id, status="running", progress="Identifying")
    with app.app_context():
        try:
            response = _identify_http(image_bytes, fields)
            data = _response_json(response) or _timeout_result()
        except Exception:
            app.logger.exception("identification job failed")
            data = _timeout_result()
    if time.monotonic() - started > job_wall_seconds() or data.get("certainty") == "confident" and time.monotonic() - started > job_wall_seconds():
        data = _force_unsure(data)
    elif time.monotonic() - started > job_wall_seconds():
        data = _force_unsure(data)
    if ref_verify_v2_selected_for(eval_override) or stage_holder.get("enabled"):
        if data.get("reason") != "timeout":
            stage_holder["enabled"] = True
            stage_holder["stage"] = "finalized"
            try:
                job_update(job_id, v2_stage_enabled=True, stage="finalized")
            except OSError:
                pass
        stored = job_read(job_id) or {}
        info = {
            "stage": stored.get("stage") or stage_holder.get("stage") or "base_identify",
            "before_species": stored.get("stage_before_species") or stage_holder.get("before_species") or "",
            "before_certainty": stored.get("stage_before_certainty") or stage_holder.get("before_certainty") or "",
        }
        if data.get("reason") != "timeout":
            info["stage"] = "finalized"
        ref_verify_v2_attach_stage(data, info)
    job_update(job_id, status="done" if data.get("reason") != "timeout" else "timeout", progress="Done", result=data)


@app.route("/identify", methods=["POST"])
def identify():
    """POST returns a job id. ?sync=1 waits and returns the identification itself.

    The browser polls GET /identify/status/<job_id>. The work runs on a thread,
    and the job file is on disk so any gunicorn worker can read it.
    """
    sync = _request_wants_sync()
    job_id = uuid.uuid4().hex
    eval_override, refusal = eval_override_from_headers(request.headers, "" if sync else job_id)
    if refusal is not None:
        return refusal
    if not sync:
        saw_image, image_bytes, fields = read_identify_request()
        if not saw_image:
            return jsonify({
                "error": "No image uploaded",
                "meta": stamp_meta({}, time.monotonic()),
            }), 400
        if not prepare_image(image_bytes):
            return jsonify({
                "error": "Please upload a valid photo",
                "meta": stamp_meta({}, time.monotonic()),
            }), 400
        record = {
            "id": job_id,
            "status": "pending",
            "progress": "Queued",
            "created_at": time.time(),
            "result": None,
        }
        if ref_verify_v2_selected_for(eval_override):
            record["v2_stage_enabled"] = True
            record["stage"] = "queued"
        job_wall = _job_wall_for(eval_override)
        if job_wall != job_wall_seconds():
            # FF-50: the status poll has no eval context, so a LONG_WAIT job keeps its own wall.
            record["wall_s"] = job_wall
        job_write(job_id, record)
        worker = threading.Thread(
            target=_execute_job, args=(job_id, image_bytes, fields, eval_override), name="finfindr-job", daemon=True,
        )
        worker.start()
        return jsonify({
            "job_id": job_id,
            "status": "pending",
            "progress": "Queued",
            "status_url": "/identify/status/" + job_id,
        }), 202

    started = time.monotonic()
    holder = {}
    stage_holder = {}
    _V2_STAGE.set(stage_holder)

    @copy_current_request_context
    def run():
        if eval_override:
            _EVAL_OVERRIDES.set(eval_override)
        _V2_STAGE.set(stage_holder)
        try:
            holder["out"] = _identify_http()
        except Exception as exc:
            holder["error"] = exc

    worker = threading.Thread(target=run, name="finfindr-identify", daemon=True)
    worker.start()
    sync_wall = _job_wall_for(eval_override)
    worker.join(min(15.0, sync_wall))
    if not worker.is_alive():
        if holder.get("error"):
            raise holder["error"]
        response = _ensure_meta(holder.get("out") or _unsure_crash_body(), started)
        return _ref_verify_v2_stamp_response(response, stage_holder, finalized=True)

    def generate():
        yield from _identify_chunks(
            worker, started, lambda: holder.get("out") or _unsure_crash_body(), sync_wall, stage_holder
        )

    return Response(
        generate(),
        status=200,
        mimetype="application/json",
        headers={
            "X-Accel-Buffering": "no",
            "Cache-Control": "no-cache, no-transform",
        },
    )


@app.route("/identify/status/<job_id>", methods=["GET"])
def identify_status(job_id):
    job = job_read(job_id)
    if not job:
        return jsonify({"error": "Unknown identification job.", "meta": stamp_meta({}, None)}), 404
    age = time.time() - float(job.get("created_at") or time.time())
    status = job.get("status") or "pending"
    result = job.get("result")
    if status in ("pending", "running") and age > _job_record_wall(job):
        status = "timeout"
        result = _force_unsure(result if isinstance(result, dict) else _timeout_result())
    body = {
        "job_id": job_id,
        "status": status,
        "progress": job.get("progress") or "",
    }
    if job.get("v2_stage_enabled"):
        stage = job.get("stage") or "queued"
        if status == "done" and stage != "finalized":
            stage = "finalized"
        body["stage"] = stage
        info = {
            "stage": stage,
            "before_species": job.get("stage_before_species") or "",
            "before_certainty": job.get("stage_before_certainty") or "",
        }
        if isinstance(result, dict):
            result = dict(result)
            ref_verify_v2_attach_stage(result, info)
    if result is not None:
        body["result"] = result
    return jsonify(body)


def _identify_http(image_bytes=None, fields=None):
    g.identify_started = time.monotonic()
    begin_request_stats()
    if image_bytes is None:
        saw_image, image_bytes, fields = read_identify_request()
        if not saw_image:
            return jsonify({
                "error": "No image uploaded",
                "meta": stamp_meta({}, g.identify_started),
            }), 400

    prepared = prepare_image(image_bytes)
    if not prepared:
        return jsonify({
            "error": "Please upload a valid photo",
            "meta": stamp_meta({}, g.identify_started),
        }), 400
    jpeg_bytes, image_w, image_h = prepared
    image_px = f"{image_w}x{image_h}"

    region = resolve_region(fields.get("region"))
    lat, lng, coord_source = _choose_coordinates(image_bytes, fields)
    region, location_fallback = apply_location_fallback(region, lat, lng)
    region_label = display_region_label(region, lat, lng, location_fallback)
    mode = resolve_species_mode(fields.get("species_list"))
    debug = (fields.get("debug") or "").strip() == "1"
    model = resolve_model(fields.get("model"), debug=debug)
    verify = verification_enabled(debug, fields.get("verify"))
    discover = discovery_enabled(debug, fields.get("discovery"))
    exclude_observation = (fields.get("exclude_observation_id") or "").strip()
    use_cache = (fields.get("nocache") or "").strip().lower() not in ("1", "true", "yes", "on")
    nature_off = bool(debug and (fields.get("species_list") or "").strip().lower() == "none")
    nature_token = _NATURE_DATA.set(False) if nature_off else None
    if nature_off:
        mode = "none"
        verify = False
        discover = False
        app.logger.info(
            "nature_data=off species_list=none; no iNaturalist species list, reference photos, OBIS, or FishBase"
        )

    try:
        return _identify_with_nature(
            image_bytes, fields, jpeg_bytes, image_px, region, lat, lng, coord_source,
            location_fallback, region_label, mode, debug, model, verify, discover,
            exclude_observation, use_cache, nature_off,
        )
    finally:
        if nature_token is not None:
            _NATURE_DATA.reset(nature_token)


def _identify_with_nature(
    image_bytes, fields, jpeg_bytes, image_px, region, lat, lng, coord_source,
    location_fallback, region_label, mode, debug, model, verify, discover,
    exclude_observation, use_cache, nature_off,
):
    xai_key = os.environ.get("XAI_API_KEY")
    if not xai_key:
        app.logger.error("XAI_API_KEY is not set")
        return jsonify({
            "error": "Identification is temporarily unavailable. Please try again later.",
            "region_label": region_label,
            "meta": stamp_meta({}, g.identify_started),
        }), 500

    request_started = g.identify_started
    set_call_deadline(request_started + job_wall_seconds())
    ref_verify_v2_stage_begin()
    fg_handle = None
    fg_decision = None
    if first_guess_enabled(debug, fields.get("first_guess")) and not nature_off:
        fg_handle, fg_decision = start_first_guess(
            jpeg_bytes, xai_key, request_started, use_cache=use_cache,
        )
    # FF-41 try 2: the group router starts now and overlaps the species-list load. None when off.
    group_router_handle = start_group_router(
        jpeg_bytes, xai_key, cortez_lookalikes_apply(region, lat, lng), request_started,
    )
    if nature_off:
        species_payload, list_fetch_ms, list_wait_s, waited_out = _empty_species(), 0, 0, False
    else:
        species_payload, list_fetch_ms, list_wait_s, waited_out = load_species_alongside_model(
            region, lat, lng, mode, exclude_observation
        )
    if group_router_handle is not None:
        collect_group_router(group_router_handle)
    species = species_payload.get("species") or []
    locality = locality_text(region, lat, lng, coord_source)
    if location_fallback:
        locality += (
            ". The photographer asked to use their location, but no coordinates were available, "
            "so this default region is used"
        )
    prompt, sent, prompt_trimmed = prompt_for_species(
        locality,
        species,
        cortez_lookalikes_apply(region, lat, lng),
        lat,
        lng,
    )
    available = int(species_payload.get("available") or 0)
    truncated = prompt_trimmed or (mode == "full" and not species_payload.get("complete"))
    source = species_payload.get("source") or "none"

    models = configured_models(fields.get("model"), debug, fields.get("models"))

    def _warm_fast_references(fast_result):
        early = parse_model_candidates(_extract_text(fast_result.get("data") or {}))

        def warm():
            for item in early[:3]:
                fetch_reference_photos(
                    item["scientific_name"], lat, lng, exclude_observation or None
                )

        _start_thread(warm, "finfindr-early-refs")

    ag_handle = None
    if agreement_check_enabled() and not nature_off:
        # FF-52: the second call starts first and runs alongside the normal call(s).
        ag_handle = start_agreement_echo(jpeg_bytes, prompt, models, xai_key, request_started)
    result = _run_paired_models(
        jpeg_bytes, prompt, models, xai_key, request_started,
        use_cache=use_cache,
        on_fast=_warm_fast_references if verify else None,
    )
    attempts = result.get("attempts") or []
    model_ms = sum(item["ms"] for item in attempts)
    answered = result.get("model") or (models[-1] if models else model)
    fallback_used = False
    if not result.get("ok"):
        if not result.get("retryable"):
            status = 502
            message = "Could not identify this photo. Please try another one."
            body = {"error": message, "region_label": region_label}
        else:
            status = 200
            if result.get("error") == "rate_limited":
                message = "Could not identify this photo. Please try again."
                reason = "rate_limited"
            elif result.get("error") == "timeout":
                message = "Identification is taking too long. Please try again."
                reason = "timeout"
            else:
                message = "Could not identify this photo. Please try again."
                reason = ""
            body = {
                "result_text": "",
                "region_label": region_label,
                "certainty": "unsure",
                "photo_quality": "good",
                "candidates": [],
                "discovery": None,
                "message": message,
            }
            if reason:
                body["reason"] = reason
            if timeout_unsure_enabled() and main_identify_timed_out(result):
                # Completed UNSURE, not job status=timeout. No species name, no retry.
                body.pop("reason", None)
                body["message"] = TIMEOUT_UNSURE_MESSAGE
        total_ms = int(round((time.monotonic() - request_started) * 1000))
        skipped = "model_failed"
        if result.get("error") == "timeout":
            if body.get("reason") != "timeout":
                skipped = "timeout_unsure"
            else:
                skipped = "model_timeout"
        meta = _identification_meta(
            mode, sent, available, truncated, source, list_fetch_ms, model_ms,
            None, "unavailable", answered, image_px, fallback_used, attempts,
            False, 0, 0, total_ms, skipped,
            list_wait_s=list_wait_s, waited_out=waited_out,
        )
        if skipped == "timeout_unsure":
            meta["timeout_unsure"] = True
        if ag_handle is not None:
            meta["agreement_check"] = agreement_skip_meta(ag_handle, "model_failed")
        apply_verify_rates(meta, False, False, 0, 0, meta["verify_skipped"])
        _apply_model_bundle(meta, result)
        meta = stamp_meta(meta, request_started)
        if fg_decision is not None:
            abandon_first_guess(fg_handle)
            fg_decision["reason"] = fg_decision.get("reason") or "model_failed"
            meta["first_guess"] = fg_decision
            log_first_guess_decision(fg_decision)
        _log_identification(region["id"], meta)
        body["meta"] = meta
        if ref_verify_any_enabled() and isinstance(body.get("meta"), dict):
            body["meta"]["ref_verify"] = ref_verify_skip_meta("model_failed")
        if soc_bioclip_enabled() and isinstance(body.get("meta"), dict):
            body["meta"]["soc_bioclip"] = soc_bioclip.skip_meta("model_failed", region_id=region["id"])
        return jsonify(body), status

    narrative_data = {}
    for report in result.get("reports") or []:
        if report.get("model") == answered and report.get("data"):
            narrative_data = report["data"]
    tokens, token_source = _prompt_tokens(narrative_data, prompt)
    text = apply_standard_names(result.get("text") or "", species)
    photo_quality = parse_photo_quality(text)
    photo_issue = _field_value(text, "Photo issue")
    parsed_candidates = result.get("candidates") or parse_model_candidates(text)
    # Gate 1. A no stops here. A yes does not mark the identification down.
    # FF-36 (flag, default OFF): a poor photo whose top named taxon is in the land table is still
    # NOT_MARINE. The name comes from the reply the model already gave; no lookup is made.
    photo_ok = result.get("photo_usable", photo_is_usable(photo_quality, photo_issue))
    land_named_unusable = bool(
        not photo_ok and land_not_marine_enabled() and scope_setting() == "marine" and parsed_candidates
        and static_land_genus(parsed_candidates[0].get("scientific_name"))
    )
    # Land text guard (flag, default OFF): a no-name reply (no scientific name from any model) whose
    # Photo issue / Notes / Group lines carry an explicit land statement is NOT_MARINE, even when the
    # photo gate says no (for example "tiny"). No lookup is made.
    land_text_cue = ""
    if (not parsed_candidates) and land_text_guard_enabled() and scope_setting() == "marine":
        land_text_cue = land_text_guard_cue(text)
    land_text_unusable = bool(not photo_ok and land_text_cue)
    if not photo_ok and not land_named_unusable and not land_text_unusable:
        meta = _identification_meta(
            mode, sent, available, truncated, source, list_fetch_ms, model_ms,
            tokens, token_source, answered, image_px, fallback_used, attempts,
            False, 0, 0, None, "photo_unusable",
            list_wait_s=list_wait_s, waited_out=waited_out,
        )
        meta["photo_quality"] = photo_quality
        meta["evidence"] = [f"photo_{photo_quality or 'unusable'}"]
        meta["range_km"] = range_km()
        meta["range_max"] = range_record_limit()
        meta["range_rule"] = range_rule_text()
        apply_verify_rates(meta, False, False, 0, 0, "photo_unusable")
        if ag_handle is not None:
            meta["agreement_check"] = agreement_skip_meta(ag_handle, "photo_unusable")
        _apply_model_bundle(meta, result, final_source_for(parsed_candidates[0] if parsed_candidates else None))
        meta = stamp_meta(meta, request_started)
        if fg_decision is not None:
            abandon_first_guess(fg_handle)
            fg_decision["reason"] = "photo_unusable"
            meta["first_guess"] = fg_decision
            log_first_guess_decision(fg_decision)
        if ref_verify_any_enabled():
            meta["ref_verify"] = ref_verify_skip_meta("photo_unusable")
        if soc_bioclip_enabled():
            meta["soc_bioclip"] = soc_bioclip.skip_meta("photo_unusable", region_id=region["id"])
        _log_identification(region["id"], meta)
        return jsonify(_result_payload(
            region_label=region_label,
            certainty="unsure",
            photo_quality=photo_quality,
            message="Can't identify from this photo.",
            photo_issue=photo_issue or "The animal is not clear enough to identify.",
            meta=meta,
        ))
    off_list_proposed = sum(1 for item in parsed_candidates if item.get("off_list"))
    # A land-table name on a poor photo skips the off-list name lookup (no new external call).
    candidates = list(parsed_candidates) if (land_named_unusable or land_text_unusable) else _prepare_off_list_candidates(parsed_candidates, species)
    off_list_kept = sum(1 for item in candidates if item.get("off_list"))
    app.logger.info("off_list_proposed=%s off_list_kept=%s", off_list_proposed, off_list_kept)
    # Gate 2. Resolved non-marine ancestry stops. Unresolved ancestry does not.
    named = candidates[0]["scientific_name"] if candidates else ""
    taxon_status = taxon_in_scope(named) if named else None
    # FF-36 no-name phrase rule: flag on, no scientific name, a clearly
    # terrestrial phrase in the Photo issue line. "Not a marine animal" alone
    # is not enough. Marine-on-land animals are excluded.
    no_name_phrase = ""
    if (not named) and land_not_marine_enabled() and scope_setting() == "marine":
        no_name_phrase = no_name_land_phrase(photo_issue, text)
    if (
        taxon_status is False
        or (taxon_status is None and text_says_not_marine("\n".join([text, photo_issue])))
        or no_name_phrase
        or ((not named) and land_text_cue)
    ):
        meta = _identification_meta(
            mode, sent, available, truncated, source, list_fetch_ms, model_ms,
            tokens, token_source, answered, image_px, fallback_used, attempts,
            False, 0, 0, None, "not_marine",
            list_wait_s=list_wait_s, waited_out=waited_out,
        )
        meta["photo_quality"] = photo_quality
        meta["off_list_proposed"] = off_list_proposed
        meta["off_list_kept"] = off_list_kept
        meta["evidence"] = ["not_marine"]
        apply_verify_rates(meta, False, False, 0, 0, "not_marine")
        if named and land_not_marine_enabled() and scope_setting() == "marine" and static_land_genus(named):
            meta["land_rule"] = {"fired": True, "genus": static_land_genus(named)}
        elif no_name_phrase:
            meta["land_rule"] = {
                "fired": True,
                "no_name": True,
                "via": "terrestrial_phrase",
                "phrase": no_name_phrase,
            }
        elif (not named) and land_text_cue:
            meta["land_rule"] = {
                "fired": True,
                "no_name": True,
                "via": "land_text_guard",
                "phrase": land_text_cue,
            }
        if ag_handle is not None:
            meta["agreement_check"] = agreement_skip_meta(ag_handle, "not_marine")
        _apply_model_bundle(meta, result, final_source_for(candidates[0] if candidates else None))
        meta = stamp_meta(meta, request_started)
        if fg_decision is not None:
            abandon_first_guess(fg_handle)
            fg_decision["reason"] = "not_marine"
            meta["first_guess"] = fg_decision
            log_first_guess_decision(fg_decision)
        if ref_verify_any_enabled():
            meta["ref_verify"] = ref_verify_skip_meta("not_marine")
        if soc_bioclip_enabled():
            meta["soc_bioclip"] = soc_bioclip.skip_meta("not_marine", region_id=region["id"])
        _log_identification(region["id"], meta)
        return jsonify(_result_payload(
            region_label=region_label,
            certainty="unsure",
            photo_quality=photo_quality,
            reason="not_marine",
            message=NOT_MARINE_MESSAGE,
            meta=meta,
        ))
    # Gate 3. Confidence is decided only from here on.
    leading_before_verify = candidates[0]["scientific_name"] if candidates else ""
    # Save the identify pass: verification can reorder candidates and lower their confidence.
    identify_uncertain_values = ("low", "unsure", "uncertain")
    identify_confidence_before_verify = {
        (item.get("scientific_name") or "").lower(): str(item.get("confidence") or "").strip().lower()
        for item in candidates
    }
    identify_uncertain = certainty_for(candidates, None) == "unsure" or (
        bool(candidates)
        and identify_confidence_before_verify.get(leading_before_verify.lower()) in identify_uncertain_values
    )
    # The parser stores unknown confidence words as "medium"; keep an explicit unsure.
    raw_identify = _result_lines(text or "")
    raw_overall = (_field_value(raw_identify, "Confidence") or "").strip().lower()
    if raw_overall in identify_uncertain_values:
        identify_uncertain = True
    for line in raw_identify.split("\n"):
        stripped = line.strip()
        match = _OFFLIST_LINE.match(stripped) or _CANDIDATE_LINE.match(stripped)
        if not match:
            continue
        parts = [part.strip() for part in match.group(1).split("|")]
        if len(parts) > 2 and parts[2].lower() in ("unsure", "uncertain"):
            raw_name = (exact_scientific_name(parts[0]) or "").lower()
            if raw_name in identify_confidence_before_verify:
                identify_confidence_before_verify[raw_name] = "unsure"
                if raw_name == leading_before_verify.lower():
                    identify_uncertain = True
    verify_used = False
    verify_attempted = False
    verify_ms = 0
    reference_fetch_ms = 0
    verify_skipped = ""
    verification = None
    if not verify:
        verify_skipped = "disabled"
    elif not candidates:
        verify_skipped = "no_candidates"
    elif verify_call_budget(request_started) is None:
        verify_skipped = "no_time"
    else:
        job_progress("Checking reference photos")
        fetch_started = time.perf_counter()
        fetch_cap = min(20.0, max(0.0, _time_left(request_started) - 8.0))
        reference_urls = []
        if fetch_cap < 0.4:
            verify_skipped = "no_time"
        else:
            fetch_deadline = time.monotonic() + fetch_cap
            candidates = _attach_reference_photos(
                candidates, lat, lng, exclude_observation, fetch_deadline
            )
            pictured = []
            for candidate in candidates:
                urls = (candidate.get("_reference_urls") or [])[:1]
                if urls:
                    pictured.append(candidate)
                    reference_urls.append(urls[0])
        reference_fetch_ms = int(round((time.perf_counter() - fetch_started) * 1000))
        call_timeout = verify_call_budget(request_started)
        if verify_skipped == "no_time":
            pass
        elif not reference_urls:
            verify_skipped = "no_photos"
        elif call_timeout is None:
            verify_skipped = "no_time"
        else:
            verify_attempted = True
            verify_started = time.perf_counter()
            verify_result = _call_vision_model(
                _shrink_jpeg(jpeg_bytes, verify_image_px()),
                _verification_prompt(pictured, locality),
                answered,
                call_timeout,
                xai_key,
                reference_urls,
                extra_detail="high",
                use_cache=use_cache,
                role="verify",
            )
            verify_ms = int(round((time.perf_counter() - verify_started) * 1000))
            _record_verification(bool(verify_result.get("ok")))
            if verify_result.get("ok"):
                verify_used = True
                verification = _parse_verification(_extract_text(verify_result["data"]), candidates)
                if verification_mismatch(verification):
                    verification = {
                        "decision": "NO_MATCH",
                        "certainty": "unsure",
                        "trait": verification.get("trait") or "",
                        "scientific_name": "",
                        "raw_certainty": verification.get("raw_certainty") or "",
                        "raw_reply": verification.get("raw_reply") or "",
                        "why": verification.get("why") or "",
                    }
                app.logger.info(
                    "verify decision=%s certainty=%s trait=%s why=%s reply=%s",
                    verification.get("decision"),
                    verification.get("raw_certainty"),
                    verification.get("trait"),
                    verification.get("why"),
                    verification.get("raw_reply"),
                )
                if verification.get("trait"):
                    for candidate in candidates:
                        if candidate["scientific_name"].lower() == (verification.get("scientific_name") or "").lower():
                            candidate["trait"] = verification["trait"]
                if verification.get("decision") not in ("", "UNSURE", "NO_MATCH"):
                    candidates = _order_candidates(candidates, verification["scientific_name"])
                    group = _field_value(text, "Group")
                    alt = _field_value(text, "Alternative group considered")
                    notes = _field_value(text, "Notes")
                    text = apply_standard_names(
                        _result_text_for(candidates[0], group, alt, notes, candidates[0].get("confidence") or "medium"),
                        species,
                    )
            else:
                verify_skipped = _verify_skip_reason(verify_result)
    for candidate in candidates:
        candidate.pop("_reference_urls", None)
    if _should_run_offlist_followup(candidates, verification, verify_skipped, request_started):
        ref_verify_v2_set_stage("base_followup")
        follow_timeout = min(16.0, max(5.0, _time_left(request_started) - 4.0))
        follow = _call_vision_model(
            jpeg_bytes,
            _offlist_followup_prompt(locality, candidates),
            "grok-4" if "grok-4" in (result.get("models_run") or []) else answered,
            follow_timeout,
            xai_key,
            use_cache=use_cache,
            role="offlist_followup",
        )
        attempts.append(_attempt_record(
            "grok-4" if "grok-4" in (result.get("models_run") or []) else answered,
            follow.get("ms") or 0,
            follow.get("ok"),
            None if follow.get("ok") else follow.get("error"),
            timing=follow.get("timing"),
        ))
        if follow.get("ok"):
            proposed = [
                item for item in parse_model_candidates(_extract_text(follow["data"]))
                if item.get("off_list")
            ]
            off_list_proposed += len(proposed)
            prepared = _prepare_off_list_candidates(proposed, species)
            prepared = [
                item for item in prepared
                if item.get("off_list") and taxon_in_scope(item["scientific_name"]) is not False
            ]
            seen_names = {(item.get("scientific_name") or "").lower() for item in candidates}
            fresh = []
            for item in prepared:
                if item["scientific_name"].lower() in seen_names:
                    continue
                fresh.append(item)
                seen_names.add(item["scientific_name"].lower())
            if fresh and not passing_verification(verification):
                candidates = fresh + candidates
            else:
                candidates.extend(fresh)
            off_list_kept = sum(1 for item in candidates if item.get("off_list"))
    verification_disagreed = bool(
        verify_used and verification is not None and not passing_verification(verification)
    )
    certainty = certainty_for(candidates, verification)
    if verification_disagreed:
        cap_unconfirmed_confidence(candidates)
        certainty = "unsure"
    verifier_ordered = bool(
        verification and verification.get("decision") not in ("", "UNSURE", "NO_MATCH")
    )
    shown = public_candidates(candidates, species, preserve_order=verifier_ordered)
    # FF-34: read-only snapshots for meta.features. They copy name and certainty strings only.
    instr = {"ff28_before": _answer_snapshot(shown, certainty)}
    ff28_on = unsure_promote_enabled(debug, fields.get("unsure_promote")) and not nature_off
    ff28_decision = None
    ff28_cap = None
    if ff28_on and certainty == "unsure" and not verification_disagreed:
        promoted, ff28_decision = ff28_p1_certainty(candidates, shown, certainty, verification, species)
        if promoted != certainty:
            certainty = promoted
            ff28_cap = "likely"
    instr["ff28_p1_after"] = _answer_snapshot(shown, certainty)
    la_meta = None
    la_cap = None
    instr["la_before"] = instr["la_after"] = _answer_snapshot(shown, certainty)
    if lookalike_enabled(debug, fields.get("lookalike")) and not nature_off:
        job_progress("Comparing look-alikes")
        instr["la_before"] = _answer_snapshot(shown, certainty)
        la_meta, _, la_certainty = run_lookalike_pass(
            jpeg_bytes, shown, certainty, locality, xai_key, request_started, use_cache=use_cache,
        )
        if la_meta.get("ms"):
            attempts.append(_attempt_record(
                la_meta["model"], la_meta["ms"], not la_meta.get("error"), la_meta.get("error") or None,
                timing=la_meta.get("timing"),
            ))
        if la_meta["outcome"] in ("switch", "uncertain"):
            la_cap = la_certainty
            certainty = cap_certainty(certainty, la_cap)
        if la_meta["outcome"] == "switch":
            chosen = la_meta.get("chosen") or ""
            candidates = _order_candidates(sort_candidates(candidates), chosen)
            shown = _order_candidates(shown, chosen)
            verifier_ordered = True
        instr["la_after"] = _answer_snapshot(shown, certainty)
    notes_text = _field_value(text, "Notes")
    known_traits = SPECIES_TRAITS.get((shown[0].get("scientific_name") if shown else "").lower(), "") if shown else ""
    trait_conflict = bool(shown) and traits_contradict(
        f"{shown[0].get('trait') or ''} {notes_text}",
        f"{shown[0].get('common_name') or ''} {known_traits}",
    )
    ff28_p2_fired = False
    instr["clash_common"] = bool(trait_conflict)
    try:
        instr["clash_card"] = bool(shown) and traits_contradict(f"{shown[0].get('trait') or ''} {notes_text}", known_traits)
    except Exception:
        instr["clash_card"] = False
    if ff28_on and trait_conflict:
        cleared, p2_decision = ff28_p2_clears_clash(
            shown, candidates, species, photo_quality, f"{shown[0].get('trait') or ''} {notes_text}",
        )
        p2_decision["certainty_before"] = "unsure"
        if cleared:
            trait_conflict = False
            ff28_p2_fired = True
            ff28_cap = "likely"
        ff28_decision = p2_decision
    instr["ff28_p2_after"] = _answer_snapshot(shown, certainty)
    discovery = None
    notable_note = ""
    evidence = [f"photo_{photo_quality}"]
    if ff28_p2_fired:
        evidence.append("unsure_promoted_common_name_clash")
    elif ff28_decision and ff28_decision.get("path") == "P1":
        evidence.append("unsure_promoted_model_rank1")
    if verify_used:
        evidence.append("verification_used")
    if verification and verification.get("decision") == "NO_MATCH":
        evidence.append("verification_no_match")
    discovery_checked = False
    record_count = None
    focus = shown[0]["scientific_name"] if shown else ""
    rejected_all = bool(
        verify_used and verification and (
            verification.get("decision") == "NO_MATCH" or verification_mismatch(verification)
        )
    )
    no_match = trait_conflict or rejected_all
    color_reject = False
    if isinstance(verification, dict):
        trait_line = (verification.get("trait") or "").lower()
        color_reject = text_has_contradiction(trait_line)
    contradicts = trait_conflict or color_reject
    if isinstance(verification, dict) and (verification.get("decision") or "").upper() == "NO_MATCH":
        trait_line = (verification.get("trait") or "").lower()
        if text_has_contradiction(trait_line):
            contradicts = True
    if no_match and shown and not contradicts:
        # The top candidate is the closest name we have. Saying "no match"
        # while still ranking that species first is a false reject.
        no_match = False
        rejected_all = False
    if no_match:
        certainty = "unsure"
        cap_unconfirmed_confidence(candidates)
        shown = public_candidates(candidates, species, preserve_order=verifier_ordered)
    strong_id = (
        not no_match
        and certainty == "confident"
        and verify_used
        and passing_verification(verification)
        and verification_chose_top(verification, candidates)
        and verification.get("scientific_name")
        and focus
        and verification["scientific_name"].lower() == focus.lower()
    )
    fg_cap = None
    instr["fg_before"] = instr["fg_after"] = _answer_snapshot(shown, certainty)
    if fg_decision is not None:
        guess, fg_decision = collect_first_guess(fg_handle, fg_decision)
        shown, candidates, certainty, fg_cap = apply_first_guess_to_result(
            decision=fg_decision,
            guess=guess,
            shown=shown,
            candidates=candidates,
            species=species,
            certainty=certainty,
            no_match=no_match,
            jpeg_bytes=jpeg_bytes,
            api_key=xai_key,
            request_started=request_started,
            use_cache=use_cache,
        )
        instr["fg_after"] = _answer_snapshot(shown, cap_certainty(certainty, fg_cap))
        if shown:
            focus = shown[0]["scientific_name"]
        if fg_decision.get("guess_ms"):
            attempts.append(_attempt_record(
                fg_decision.get("model") or first_guess_model(),
                fg_decision["guess_ms"],
                fg_decision.get("reason") not in ("timeout", "call_failed"),
                None if fg_decision.get("reason") not in ("timeout", "call_failed") else fg_decision.get("reason"),
                timing=fg_decision.get("guess_timing"),
            ))
        if fg_decision.get("compare_ms"):
            attempts.append(_attempt_record(
                fg_decision.get("model") or first_guess_model(),
                fg_decision["compare_ms"],
                fg_decision.get("reason") not in ("timeout", "call_failed", "no_time"),
                None if fg_decision.get("outcome") != "skip" else fg_decision.get("reason"),
                timing=fg_decision.get("compare_timing"),
            ))
        if fg_cap is not None and certainty == "confident":
            strong_id = False
    rule = range_rule()
    if discover and no_match and photo_quality == "good":
        relatives = []
        for item in shown:
            genus = item["scientific_name"].split()[0]
            relatives.append({
                "scientific_name": item["scientific_name"],
                "common_name": item.get("common_name") or "",
                "genus": genus,
                "trait": item.get("trait") or (verification or {}).get("trait") or "",
            })
        genus = relatives[0]["genus"] if relatives else ""
        discovery = {
            "type": "no_match",
            "closest_relatives": relatives,
            "genus": genus,
            "family": "",
            "note": "The photo does not match the reference photos of the closest named species. A genus-level guess is not a species identification.",
            "rule": rule,
        }
        certainty = "unsure"
        evidence.append("no_species_match")
    elif True:
        _disc = apply_discovery_range_checks(
            discover=discover,
            focus=focus,
            photo_quality=photo_quality,
            lat=lat,
            lng=lng,
            request_started=request_started,
            ff28_p2_fired=ff28_p2_fired,
            exclude_observation=exclude_observation,
            species=species,
            shown=shown,
            strong_id=strong_id,
            verification=verification,
            certainty=certainty,
            discovery=discovery,
            notable_note=notable_note,
            evidence=evidence,
            record_count=record_count,
            discovery_checked=discovery_checked,
            off_list_proposed=off_list_proposed,
            rule=rule,
        )
        shown = _disc["shown"]
        certainty = _disc["certainty"]
        discovery = _disc["discovery"]
        notable_note = _disc["notable_note"]
        evidence = _disc["evidence"]
        record_count = _disc["record_count"]
        discovery_checked = _disc["discovery_checked"]
        off_list_proposed = _disc["off_list_proposed"]
    # Any photo that already passed the usable gate can get the note,
    # including a poor-quality but identifiable frame. Unusable photos
    # return before this point.
    inland_off_list = bool(
        not_in_region_enabled(debug, fields.get("not_in_region"))
        and not nature_off
        and not no_match
        and focus
        and not species_on_list(focus, species)
        and taxon_is_freshwater_or_inland(focus)
    )
    focus_off_list = bool(shown and shown[0].get("off_list"))
    instr["inland_site"] = {
        "name": _answer_snapshot(shown, certainty)["name"], "certainty": certainty,
        "focus_off_list": focus_off_list,
        "range_extension": bool(discovery and discovery.get("type") == "possible_range_extension"),
        "eligible": bool(not_in_region_enabled(debug, fields.get("not_in_region")) and not nature_off and not no_match and focus),
    }
    if focus_off_list and not (discovery and discovery.get("type") == "possible_range_extension"):
        if not inland_off_list:
            certainty = "unsure"
    instr["inland_site"]["certainty_after"] = certainty
    total_ms = int(round((time.monotonic() - request_started) * 1000))
    meta = _identification_meta(
        mode, sent, available, truncated, source, list_fetch_ms, model_ms,
        tokens, token_source, answered, image_px, fallback_used, attempts,
        verify_used, verify_ms, reference_fetch_ms, total_ms, verify_skipped,
        list_wait_s=list_wait_s, waited_out=waited_out,
    )
    meta["photo_quality"] = photo_quality
    meta["discovery_checked"] = discovery_checked
    if not (verify_used and passing_verification(verification)):
        if certainty == "confident":
            certainty = "likely" if shown else "unsure"
        if (
            discovery
            and discovery.get("type") == "possible_range_extension"
            and "off_list_range_unverified" not in evidence
        ):
            discovery = None
            evidence.append("discovery_blocked_without_verification")
    if discovery and discovery.get("type") == "no_match" and not (rejected_all or trait_conflict):
        discovery = None
    checked = len(candidates) if verify_attempted else 0
    likely_pass = bool(
        verify_used and not no_match and likely_names_the_leader(verification, leading_before_verify)
    )
    strict_pass = bool(
        verify_used and passing_verification(verification) and verification_chose_top(verification, candidates)
        and (verification or {}).get("certainty") == "confident"
    )
    passed = 1 if strict_pass or likely_pass else 0
    verified_id = bool((strict_pass or likely_pass) and not no_match)
    meta_pass_via = "confident" if strict_pass else ("likely" if likely_pass else "")
    instr["accept_before"] = _answer_snapshot(shown, certainty)
    promotion_blocked = bool(
        verified_id and not no_match and (
            identify_uncertain
            or (shown and identify_confidence_before_verify.get(
                (shown[0].get("scientific_name") or "").lower()
            ) in identify_uncertain_values)
        )
    )
    instr["promotion_blocked"] = promotion_blocked
    if promotion_blocked:
        # A passing verification does not make a low or unsure identify pass confident.
        certainty = "unsure" if identify_uncertain else cap_certainty(certainty, "likely")
        for item in shown[:1]:
            if item.get("confidence") == "high":
                item["confidence"] = "medium"
        evidence.append("confident_promotion_blocked_uncertain_identify")
    elif verified_id and not no_match:
        certainty = "confident"
        for item in shown[:1]:
            item["confidence"] = "high"
    elif certainty != "confident":
        # Unconfirmed identifications are not labeled high. Photo quality is not an input.
        for item in shown:
            if item.get("confidence") == "high":
                item["confidence"] = "medium"
    if la_cap is not None:
        # LA-v1: nothing after the look-alike pass may raise certainty above its cap.
        certainty = cap_certainty(certainty, la_cap)
        if certainty != "confident":
            for item in shown:
                if item.get("confidence") == "high":
                    item["confidence"] = "medium"
    if fg_cap is not None:
        # FF-30: never raise certainty, and never keep confident after a name change.
        certainty = cap_certainty(certainty, fg_cap)
        if certainty != "confident":
            for item in shown:
                if item.get("confidence") == "high":
                    item["confidence"] = "medium"
    if ff28_cap is not None:
        # FF-28 v2: a promoted answer is never confident.
        certainty = cap_certainty(certainty, ff28_cap)
        for item in shown:
            if item.get("confidence") == "high":
                item["confidence"] = "medium"
    if ag_handle is not None:
        # FF-52: after every existing cap; never raises certainty or reorders the shown names.
        ag_echo = collect_agreement_echo(ag_handle)
        attempts.append(_attempt_record(
            ag_echo["model"], ag_echo["ms"], ag_echo["ok"], None if ag_echo["ok"] else ag_echo["error"],
        ))
        meta["attempts"] = attempts
        shown, certainty, ag_decision = apply_agreement_check(
            ag_echo, shown, certainty, species,
            bool(no_match or (discovery and discovery.get("type") == "no_match")),
        )
        meta["agreement_check"] = ag_decision
    if no_match or (discovery and discovery.get("type") == "no_match"):
        text = _no_match_result_text(discovery)
        certainty = "unsure"
    elif shown and text:
        text = _set_field(text, "Scientific name", shown[0].get("scientific_name") or "")
        text = _set_field(text, "Common name", shown[0].get("common_name") or "")
        text = _set_field(text, "Confidence", shown[0].get("confidence") or "medium")
    off_list_kept = sum(1 for item in shown if item.get("off_list"))
    if isinstance(verification, dict):
        meta["verify_decision"] = verification.get("decision") or ""
        meta["verify_certainty"] = verification.get("raw_certainty") or verification.get("certainty") or ""
        meta["verify_trait"] = verification.get("trait") or ""
        meta["verify_reply"] = verification.get("raw_reply") or ""
        meta["verify_why"] = verification.get("why") or ""
    if not meta.get("verify_why"):
        meta["verify_why"] = verify_skipped or "not_run"
    meta["evidence"] = evidence
    meta["range_km"] = rule["radius_km"]
    meta["range_max"] = rule["max_records"]
    meta["range_rule"] = rule["text"]
    meta["verify_succeeded"] = verified_id
    meta["verify_pass_via"] = meta_pass_via
    apply_verify_rates(meta, verify_attempted, verify_used, checked, passed, verify_skipped)
    meta["verify_timeout_s"] = verify_timeout_cap()
    meta["off_list_proposed"] = off_list_proposed
    meta["off_list_kept"] = off_list_kept
    if la_meta is not None:
        la_meta["certainty_final"] = certainty
        meta["lookalike"] = la_meta
    if fg_decision is not None:
        fg_decision["certainty_final"] = certainty
        meta["first_guess"] = fg_decision
        log_first_guess_decision(fg_decision)
    if ff28_on and (certainty == "unsure" or ff28_decision is not None):
        if ff28_decision is None:
            ff28_decision = _ff28_decision("none", "not_reached", certainty, certainty,
                                           top=(shown[0].get("scientific_name") if shown else ""))
        ff28_decision["certainty_final"] = certainty
        ff28_decision["photo_quality"] = photo_quality or ""
        meta["ff28_decision"] = ff28_decision
        log_ff28_decision(ff28_decision)
    not_in_region = None
    instr["nir_answer"] = _answer_snapshot(shown, certainty)
    if not_in_region_enabled(debug, fields.get("not_in_region")) and not nature_off:
        # Never raise certainty. Never cap it because the note attaches.
        # Never attach a discovery / KNOWN_OUT_OF_RANGE badge.
        decision, not_in_region = evaluate_not_in_region(
            focus=focus,
            common=(shown[0].get("common_name") or "") if shown else "",
            species=species,
            no_match=no_match,
            region=region,
            lat=lat,
            lng=lng,
            location_fallback=location_fallback,
            certainty=certainty,
            record_count=record_count,
        )
        meta["not_in_region_decision"] = decision
        log_not_in_region_decision(decision, (shown[0].get("scientific_name") if shown else focus) or focus or "")
        if not_in_region:
            if discovery and discovery.get("type") in ("possible_range_extension", "off_list"):
                discovery = None
            evidence.append("not_in_region")
            meta["evidence"] = evidence
    if instrumentation_enabled():
        try:
            final_answer = _answer_snapshot(shown, certainty)
            if no_match:
                final_answer["name"] = ""
            meta["inland_off_list"] = bool(inland_off_list)
            meta["answer_final"] = final_answer
            meta["features"] = build_feature_meta(dict(
                instr,
                final=final_answer,
                nir_on=bool(not_in_region_enabled(debug, fields.get("not_in_region")) and not nature_off),
                nir_decision=meta.get("not_in_region_decision"), nir_note=bool(not_in_region),
                ff28_on=ff28_on, ff28_decision=ff28_decision, ff28_cap=ff28_cap, ff28_p2_fired=ff28_p2_fired,
                la_on=bool(lookalike_enabled(debug, fields.get("lookalike")) and not nature_off), la_meta=la_meta,
                fg_on=bool(first_guess_enabled(debug, fields.get("first_guess")) and not nature_off), fg_decision=fg_decision,
                accept_on=verify_accepts_likely(), likely_pass=likely_pass, strict_pass=strict_pass, verified_id=verified_id,
                inland_off_list=inland_off_list,
            ))
        except Exception:
            app.logger.warning("ff34 feature meta failed", exc_info=True)
    if soc_bioclip_enabled():
        sb_deadline_token = soc_bioclip._REQUEST_DEADLINE.set(request_started + job_wall_seconds())
        try:
            sb_winner, sb_meta = soc_bioclip.run_name_fix(
                jpeg_bytes=jpeg_bytes,
                region_id=region["id"],
                shown=shown,
                certainty=certainty,
                no_match=bool(no_match),
                model_candidates=(result or {}).get("model_candidates"),
                identify_confidence_before_verify=identify_confidence_before_verify,
                leading_before_verify=leading_before_verify,
            )
        finally:
            soc_bioclip._REQUEST_DEADLINE.reset(sb_deadline_token)
        if sb_winner is not None and sb_meta.get("changed") and certainty != "unsure":
            blocked, target_range = soc_bioclip_target_range_check(
                sb_winner,
                shown,
                certainty,
                discover=discover,
                photo_quality=photo_quality,
                lat=lat,
                lng=lng,
                request_started=request_started,
                ff28_p2_fired=ff28_p2_fired,
                exclude_observation=exclude_observation,
                species=species,
                strong_id=strong_id,
                verification=verification,
                verify_used=verify_used,
                no_match=bool(no_match),
                debug=debug,
                fields=fields,
                nature_off=nature_off,
                region=region,
                location_fallback=location_fallback,
            )
            if not isinstance(blocked, list) or (not blocked and not target_range):
                blocked = ["range_check_no_data"]
            if blocked:
                sb_meta["outcome"] = "kept"
                sb_meta["reason"] = "not_marine" if "not_marine" in blocked else "blocked_range_check"
                sb_meta["changed"] = False
                sb_meta["after_species"] = sb_meta.get("before_species") or ""
                sb_meta["after_certainty"] = sb_meta.get("before_certainty") or certainty
                sb_meta["blocked_checks"] = list(blocked)
                sb_meta["blocked_target"] = (sb_winner.get("scientific_name") or "")
                sb_winner = None
        if sb_winner is not None and sb_meta.get("changed") and certainty != "unsure":
            shown = _promote_soc_bioclip_candidate(shown, sb_winner)
            if shown and text:
                text = _set_field(text, "Scientific name", shown[0].get("scientific_name") or "")
                text = _set_field(text, "Common name", shown[0].get("common_name") or "")
                text = _set_field(text, "Confidence", shown[0].get("confidence") or "medium")
            if isinstance(meta.get("answer_final"), dict):
                meta["answer_final"] = dict(
                    meta["answer_final"],
                    name=shown[0].get("scientific_name") or "",
                )
            # The target passed the same range checks cleanly. Keep those clean
            # annotations, and record the target's own range metadata.
            discovery = target_range.get("discovery")
            notable_note = target_range.get("notable_note") or ""
            not_in_region = target_range.get("not_in_region")
            if shown:
                shown[0]["off_list"] = bool(target_range.get("focus_off_list"))
            if "not_in_region_decision" in meta or target_range.get("not_in_region_decision") is not None:
                meta["not_in_region_decision"] = target_range.get("not_in_region_decision")
            if "inland_off_list" in meta:
                meta["inland_off_list"] = bool(target_range.get("inland_off_list"))
            meta["off_list_kept"] = sum(1 for item in shown if item.get("off_list"))
            if "discovery_checked" in meta:
                meta["discovery_checked"] = bool(target_range.get("discovery_checked"))
            range_prefixes = (
                "range_rule=", "records_in_radius=", "external_range=", "external_range_source=",
            )
            range_tokens = {
                "verification_agreed", "off_list_range_unverified", "off_list_kept",
                "range_evidence_unavailable", "notable_if_confirmed",
                "discovery_blocked_without_verification", "not_in_region",
            }
            kept_evidence = []
            for item in evidence:
                text_item = str(item)
                if text_item in range_tokens or text_item.startswith(range_prefixes):
                    continue
                kept_evidence.append(item)
            evidence = kept_evidence + list(target_range.get("evidence") or [])
            if not_in_region:
                evidence.append("not_in_region")
            meta["evidence"] = evidence
            if isinstance(meta.get("answer_final"), dict):
                meta["answer_final"] = dict(
                    meta["answer_final"],
                    name=shown[0].get("scientific_name") or "",
                    certainty=certainty,
                )
        meta["soc_bioclip"] = sb_meta
    ref_verify_v2_set_stage("base_processing")
    if ref_verify_any_enabled():
        # Idea 7: last decision step, independent of the existing verify=0/1 setting.
        rv_before_species = ref_verify_before_species(shown, bool(no_match))
        rv_before_certainty = certainty
        rv_runner = run_ref_verify_v2 if ref_verify_v2_enabled() else run_ref_verify
        rv_certainty, rv_meta = rv_runner(
            jpeg_bytes, shown, certainty, xai_key, request_started,
            exclude_observation_id=exclude_observation, no_match=bool(no_match),
        )
        if rv_meta.get("outcome") == "downgraded" and certainty in ("confident", "likely") and rv_certainty == "unsure":
            certainty = "unsure"
            shown, text = apply_ref_verify_downgrade(shown, text)
            if isinstance(meta.get("answer_final"), dict):
                meta["answer_final"] = dict(meta["answer_final"], certainty="unsure")
            discovery = None
            notable_note = ""
            not_in_region = None
            clear_ref_verify_discovery(meta, shown)
        rv_meta["before_species"] = rv_before_species
        rv_meta["before_certainty"] = rv_before_certainty
        meta["ref_verify"] = rv_meta
    source_candidate = (shown[0] if shown else None) or (candidates[0] if candidates else None)
    _apply_model_bundle(meta, result, final_source_for(source_candidate))
    meta = stamp_meta(meta, request_started)
    _log_identification(region["id"], meta)
    return jsonify(_result_payload(
        result_text=text or "No response",
        region_label=region_label,
        certainty=certainty,
        photo_quality=photo_quality,
        candidates=[] if no_match else shown,
        discovery=discovery,
        notable_note=notable_note,
        meta=meta,
        not_in_region=not_in_region,
    ))


def _error_body(message):
    body = {"error": message}
    if request.path == "/identify":
        started = getattr(g, "identify_started", None)
        body["meta"] = stamp_meta({}, started)
    return body


@app.errorhandler(RequestEntityTooLarge)
def too_large(_exc):
    return jsonify(_error_body("That photo is too large. Please choose a smaller one.")), 413


@app.errorhandler(HTTPException)
def http_exception(exc):
    return jsonify(_error_body(exc.description or "Request failed")), exc.code


@app.errorhandler(Exception)
def unhandled(exc):
    app.logger.exception("Unhandled error on %s", request.path)
    if isinstance(exc, HTTPException):
        return jsonify(_error_body(exc.description or "Request failed")), exc.code
    return jsonify(_error_body("Something went wrong. Please try again.")), 500


@app.teardown_request
def _clear_request_deadline(_exc):
    clear_call_deadline()


@app.before_request
def _warm_species_cache():
    # After a gunicorn fork the import-time thread is gone. Starting again is cheap
    # and does not wait, so a health check is not held up.
    _start_species_prefetch()


_start_species_prefetch()
soc_bioclip.preload_if_enabled(app.logger)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
