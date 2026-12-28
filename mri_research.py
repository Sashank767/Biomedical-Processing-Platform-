import os
import io
import uuid
import zipfile
import tempfile
import time
from datetime import datetime

import cv2
import numpy as np
import SimpleITK as sitk
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter
from PIL import Image
from flask import Blueprint, request, jsonify, render_template_string, Response, send_file, current_app
from werkzeug.utils import secure_filename
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image as PDFImage, KeepTogether
)

mri_research_bp = Blueprint("mri_research", __name__, url_prefix="/mri-research")

# Keep MRI research uploads separate from the platform's existing uploads.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "mri_prototype_uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
volumes = {}

@mri_research_bp.before_request
def set_mri_research_upload_limit():
    # DICOM ZIP / NIfTI research uploads may be larger than ordinary module uploads.
    request.max_content_length = 200 * 1024 * 1024

HTML = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Intelligent MRI Viewer</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0e1726;color:#e9eef7;font-family:Arial}
header{background:#172b45;padding:24px 5%;border-bottom:1px solid #344b67}
header h1{margin:0}header p,.note,.info{color:#a9bad0}
main{max-width:1450px;margin:28px auto;padding:0 20px}
.panel,.view{background:#1a293e;border:1px solid #344963;border-radius:12px;padding:20px;margin-bottom:20px}
input,select,button{font:inherit}input[type=file],select{background:#263950;color:white;padding:11px;border:1px solid #526780;border-radius:8px}
button{border:0;background:#2587e5;color:white;padding:12px 17px;border-radius:8px;cursor:pointer;font-weight:bold}
button:hover{background:#176dbf}button:disabled{opacity:.55;cursor:wait}.secondary{background:#53677e}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.status{color:#b8cce2;margin-top:14px;min-height:20px}
.views{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:20px}
.view{background:#101a2a;min-width:0;margin:0}.view h3{text-align:center;margin:4px 0 14px}
.view img{width:100%;height:310px;object-fit:contain;background:#000;border-radius:7px;display:block}
.slider{width:100%;accent-color:#3197f3}.slice-label{text-align:center;color:#a9bad0;font-size:13px}
.controls{margin-top:12px}.display-controls{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.control-group input{width:100%;accent-color:#3197f3}.control-group label{display:block;margin-bottom:8px}
#comparison{display:block}.comparison{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:18px}.comparison .view img{height:260px}.comparison a{display:inline-block;margin-top:12px}
.hidden{display:none!important}.note{font-size:13px;line-height:1.6}
.chart-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.chart-card{background:#101a2a;border:1px solid #344963;border-radius:9px;padding:14px;min-width:0}
.chart-card h3{font-size:16px;margin:4px 0 12px}.chart-card canvas{width:100%;height:260px;display:block}
@media(max-width:850px){.chart-grid{grid-template-columns:1fr}}
@media(max-width:950px){.views{grid-template-columns:1fr}.view img{height:350px}}
@media(max-width:650px){.comparison,.display-controls{grid-template-columns:1fr}main{padding:0 12px}.panel{padding:15px}.view img{height:280px}}
</style></head>
<body>
<header><h1>🧠 Intelligent MRI Viewer</h1><p>Biomedical Image Analysis Platform · Version 3</p></header>
<main>
<section class="panel">
<h2>Upload Medical Image</h2>
<p class="note">Supported: JPG, PNG, DICOM, DICOM ZIP, NIfTI (.nii, .nii.gz)</p>
<form id="uploadForm"><div class="row">
<input type="file" name="file" accept=".jpg,.jpeg,.png,.dcm,.nii,.nii.gz,.zip" required>
<button>Upload &amp; Analyze</button></div></form>
<div id="status" class="status">Waiting for image...</div></section>

<section id="result" class="panel hidden"><h2>Image Information</h2>
<p id="info" class="info"></p><p id="message" class="note"></p></section>

<section id="viewer" class="views hidden">
<div class="view" id="axialBox"><h3>Axial</h3><img id="axialImg" alt="Axial MRI">
<div class="controls" id="axialControl"><p id="axialLabel" class="slice-label"></p>
<input id="axialSlider" class="slider" type="range" min="0" value="0">
<p class="note">Click image to move to next slice</p></div></div>
<div class="view" id="coronalBox"><h3>Coronal</h3><img id="coronalImg" alt="Coronal MRI">
<div class="controls" id="coronalControl"><p id="coronalLabel" class="slice-label"></p>
<input id="coronalSlider" class="slider" type="range" min="0" value="0">
<p class="note">Click image to move to next slice</p></div></div>
<div class="view" id="sagittalBox"><h3>Sagittal</h3><img id="sagittalImg" alt="Sagittal MRI">
<div class="controls" id="sagittalControl"><p id="sagittalLabel" class="slice-label"></p>
<input id="sagittalSlider" class="slider" type="range" min="0" value="0">
<p class="note">Click image to move to next slice</p></div></div>
</section>

<section id="displayPanel" class="panel hidden"><h2>Image Display Controls</h2>
<div class="display-controls">
<div class="control-group"><label>Brightness</label><input id="brightness" type="range" min="50" max="200" value="100"></div>
<div class="control-group"><label>Contrast</label><input id="contrast" type="range" min="50" max="200" value="100"></div>
</div><p class="note">Display-only controls; original image pixels are unchanged.</p></section>

<section id="enhancementPanel" class="panel hidden"><h2>Three-Plane MRI Enhancement</h2>
<p class="note">Apply the selected OpenCV filter to the currently selected Axial, Coronal and Sagittal slices together. Original MRI volume data remains unchanged. Downloads are 8-bit PNG previews, not modified DICOM files.</p>
<div class="row">
<select id="filterMethod">
<option value="median">Median Filter – Noise Reduction</option>
<option value="gaussian">Gaussian Filter – Smoothing</option>
<option value="histogram">Histogram Equalization</option>
<option value="clahe">CLAHE – Local Contrast Enhancement</option>
<option value="nlm">Non-Local Means – Advanced Noise Reduction</option>
</select>
<div id="nlmControls" class="row hidden">
<label for="nlmStrength">NLM strength: <strong id="nlmStrengthValue">10</strong></label>
<input id="nlmStrength" type="range" min="1" max="30" step="1" value="10">
</div>
<button id="applyButton" type="button" onclick="applyEnhancement()">Apply to All 3 Planes</button>
<button type="button" onclick="autoEnhance()">✨ Auto Best Enhancement</button>
<button type="button" class="secondary" onclick="resetEnhancement()">Undo / Reset All</button>
</div>
<div id="enhancementStatus" class="status">Choose a filter and click Apply to All 3 Planes.</div>
<div id="comparison" class="hidden">
  <div class="comparison">
    <div class="view"><h3>Axial – Original</h3><img id="axialOriginal" alt="Axial original"></div>
    <div class="view"><h3>Axial – Processed</h3><img id="axialProcessed" alt="Axial processed"><a id="axialDownload" class="hidden" href="#"><button type="button">Download Axial PNG</button></a></div>
  </div>
  <div class="comparison">
    <div class="view"><h3>Coronal – Original</h3><img id="coronalOriginal" alt="Coronal original"></div>
    <div class="view"><h3>Coronal – Processed</h3><img id="coronalProcessed" alt="Coronal processed"><a id="coronalDownload" class="hidden" href="#"><button type="button">Download Coronal PNG</button></a></div>
  </div>
  <div class="comparison">
    <div class="view"><h3>Sagittal – Original</h3><img id="sagittalOriginal" alt="Sagittal original"></div>
    <div class="view"><h3>Sagittal – Processed</h3><img id="sagittalProcessed" alt="Sagittal processed"><a id="sagittalDownload" class="hidden" href="#"><button type="button">Download Sagittal PNG</button></a></div>
  </div>
</div></section>

<section id="qualityPanel" class="panel hidden">
<h2>MRI Image Quality Analysis</h2>
<p class="note">Compare each processed slice with its corresponding original slice. MSE and PSNR measure pixel-level change; SSIM estimates structural similarity; sharpness is estimated using Laplacian variance. These are image-quality indicators, not clinical diagnostic scores.</p>
<div class="row">
<button type="button" id="qualityButton" onclick="analyzeQuality()">Analyze Current Three Slices</button>
</div>
<div id="qualityStatus" class="status">Apply an enhancement first, then analyze the current slices.</div>
<div id="qualityResults" class="hidden">
<table style="width:100%;border-collapse:collapse;margin-top:16px;text-align:left">
<thead><tr>
<th style="padding:10px;border-bottom:1px solid #526780">Plane</th>
<th style="padding:10px;border-bottom:1px solid #526780">MSE ↓</th>
<th style="padding:10px;border-bottom:1px solid #526780">PSNR (dB) ↑</th>
<th style="padding:10px;border-bottom:1px solid #526780">SSIM ↑</th>
<th style="padding:10px;border-bottom:1px solid #526780">Sharpness ↑</th>
</tr></thead>
<tbody id="qualityTableBody"></tbody>
</table>
<p class="note">Arrows indicate the usual direction when comparing similarity/sharpness metrics. Higher sharpness is not always better: noise can also increase sharpness scores.</p>
</div>
</section>

<section id="comparisonDashboard" class="panel hidden">
<h2>Automatic Filter Performance Comparison</h2>
<p class="note">Runs Median, Gaussian, Histogram Equalization, CLAHE and Non-Local Means on the same currently selected slice(s). Each filter is evaluated against the same normalized original slice. Results are research indicators, not clinical performance scores.</p>
<div class="row">
<button type="button" id="compareButton" onclick="runAutomaticComparison()">Compare All Filters Automatically</button>
</div>
<div id="comparisonDashboardStatus" class="status">Upload an MRI image, select the slices, then run the comparison.</div>
<div id="comparisonDashboardResults" class="hidden" style="overflow-x:auto">
<table style="width:100%;border-collapse:collapse;margin-top:16px;text-align:left;min-width:760px">
<thead><tr>
<th style="padding:10px;border-bottom:1px solid #526780">Plane</th>
<th style="padding:10px;border-bottom:1px solid #526780">Filter</th>
<th style="padding:10px;border-bottom:1px solid #526780">Time (ms)</th>
<th style="padding:10px;border-bottom:1px solid #526780">MSE ↓</th>
<th style="padding:10px;border-bottom:1px solid #526780">PSNR (dB) ↑</th>
<th style="padding:10px;border-bottom:1px solid #526780">SSIM ↑</th>
<th style="padding:10px;border-bottom:1px solid #526780">Sharpness</th>
</tr></thead>
<tbody id="comparisonDashboardBody"></tbody>
</table>
<p class="note">Interpretation: lower MSE and higher PSNR/SSIM indicate greater similarity to the original, not necessarily better denoising. Sharpness may rise because of noise. Use the same dataset, slice and parameters for fair comparisons.</p>
</div>
</section>


<section id="researchDashboard" class="panel hidden">
 <h2>Research Visualization Dashboard</h2>
 <p class="note">Charts show the average metric for each filter across the selected plane(s). CSV contains every individual plane/filter result. These comparisons measure similarity to the original image and do not independently establish clinical denoising quality.</p>
 <div class="row" style="margin-bottom:16px">
  <button type="button" id="downloadCsvButton" onclick="downloadComparisonCsv()">Download Results as CSV</button>\n  <button type="button" id="downloadPdfButton" onclick="downloadResearchPdf()">Generate Research PDF</button>
 </div>
 <div class="chart-grid">
  <div class="chart-card"><h3>PSNR Comparison (dB) ↑</h3><canvas id="psnrChart" height="260"></canvas></div>
  <div class="chart-card"><h3>SSIM Comparison ↑</h3><canvas id="ssimChart" height="260"></canvas></div>
  <div class="chart-card"><h3>MSE Comparison ↓</h3><canvas id="mseChart" height="260"></canvas></div>
  <div class="chart-card"><h3>Average Processing Time (ms) ↓</h3><canvas id="timeChart" height="260"></canvas></div>
 </div>
 <p class="note">Note: lower MSE and higher PSNR/SSIM mean the processed image is closer to the original. That is not automatically equivalent to better noise removal. Processing time depends on hardware and image size.</p>
</section>

</main>
<script>
const form=document.getElementById("uploadForm");
let imageId=null,dimensions=null,imageType=null,comparisonResults=[];
form.addEventListener("submit",async e=>{
 e.preventDefault();const status=document.getElementById("status");status.textContent="Uploading and analyzing...";comparisonResults=[];document.getElementById("researchDashboard").classList.add("hidden");
 ["viewer","result","displayPanel","enhancementPanel"].forEach(id=>document.getElementById(id).classList.add("hidden"));
 try{
  const r=await fetch("/mri-research/upload",{method:"POST",body:new FormData(form)}),d=await r.json();
  if(!r.ok)throw Error(d.error||"Upload failed");
  imageId=d.id;dimensions=d.size;imageType=d.type;
  document.getElementById("result").classList.remove("hidden");
  document.getElementById("info").textContent=`Format: ${d.format} | Dimensions: ${d.size.join(" × ")} | Type: ${d.type}`;
  document.getElementById("message").textContent=d.message;
  ["axialBox","coronalBox","sagittalBox","axialControl","coronalControl","sagittalControl"].forEach(id=>document.getElementById(id).classList.remove("hidden"));
  if(imageType==="3D"){setupSlider("axial",dimensions[0]);setupSlider("coronal",dimensions[1]);setupSlider("sagittal",dimensions[2]);refreshAll();}
  else{
   document.getElementById("coronalBox").classList.add("hidden");document.getElementById("sagittalBox").classList.add("hidden");
   document.getElementById("axialControl").classList.add("hidden");
   document.getElementById("axialImg").src=`/mri-research/image/${imageId}/2d?t=${Date.now()}`;
  }
  ["viewer","displayPanel","enhancementPanel","qualityPanel","comparisonDashboard"].forEach(id=>document.getElementById(id).classList.remove("hidden"));
  resetComparisonDisplay();applyDisplaySettings();status.textContent="Image successfully loaded!";
 }catch(err){status.textContent="Error: "+err.message;}
});
function setupSlider(name,length){
 const s=document.getElementById(name+"Slider");s.max=length-1;s.value=Math.floor((length-1)/2);
 s.oninput=()=>{refreshView(name);resetComparisonDisplay();};
}
function refreshView(name){
 const s=document.getElementById(name+"Slider"),i=Number(s.value);
 document.getElementById(name+"Img").src=`/mri-research/image/${imageId}/${name}/${i}?t=${Date.now()}`;
 document.getElementById(name+"Label").textContent=`Slice: ${i+1} / ${Number(s.max)+1}`;
}
function refreshAll(){["axial","coronal","sagittal"].forEach(refreshView);}
["axial","coronal","sagittal"].forEach(name=>{
 document.getElementById(name+"Img").addEventListener("click",()=>{
  if(imageType!=="3D")return;const s=document.getElementById(name+"Slider");
  s.value=(Number(s.value)+1)%(Number(s.max)+1);refreshView(name);resetComparisonDisplay();
 });
});
function applyDisplaySettings(){
 const f=`brightness(${document.getElementById("brightness").value}%) contrast(${document.getElementById("contrast").value}%)`;
 ["axialImg","coronalImg","sagittalImg","axialOriginal","axialProcessed","coronalOriginal","coronalProcessed","sagittalOriginal","sagittalProcessed"].forEach(id=>{const el=document.getElementById(id);if(el)el.style.filter=f;});
}
document.getElementById("brightness").oninput=applyDisplaySettings;
document.getElementById("contrast").oninput=applyDisplaySettings;

const filterMethodSelect=document.getElementById("filterMethod");
const nlmStrengthSlider=document.getElementById("nlmStrength");
function updateNlmControls(){
 const enabled=filterMethodSelect.value==="nlm";
 document.getElementById("nlmControls").classList.toggle("hidden",!enabled);
 document.getElementById("nlmStrengthValue").textContent=nlmStrengthSlider.value;
}
filterMethodSelect.addEventListener("change",updateNlmControls);
nlmStrengthSlider.addEventListener("input",()=> {
 document.getElementById("nlmStrengthValue").textContent=nlmStrengthSlider.value;
});
updateNlmControls();

function getSelectedSlices(){
 if(imageType==="2D")return [{plane:"2d",index:0}];
 return [
  {plane:"axial",index:Number(document.getElementById("axialSlider").value)},
  {plane:"coronal",index:Number(document.getElementById("coronalSlider").value)},
  {plane:"sagittal",index:Number(document.getElementById("sagittalSlider").value)}
 ];
}
async function applyEnhancement(){
 if(!imageId)return;
 const slices=getSelectedSlices(),status=document.getElementById("enhancementStatus"),button=document.getElementById("applyButton");
 button.disabled=true;status.textContent="Processing selected slices in all available planes with OpenCV...";
 try{
  const r=await fetch("/mri-research/process-all",{method:"POST",headers:{"Content-Type":"application/json"},
   body:JSON.stringify({
     id:imageId,
     slices:slices,
     method:document.getElementById("filterMethod").value,
     strength:Number(document.getElementById("nlmStrength").value)
    })});
  const d=await r.json();if(!r.ok)throw Error(d.error||"Processing failed");
  const planes=imageType==="2D"?["2d"]:["axial","coronal","sagittal"];
  planes.forEach(plane=>{
   const s=slices.find(item=>item.plane===plane),slot=plane==="2d"?"axial":plane;
   document.getElementById(slot+"Original").src=`/mri-research/slice/${imageId}/${s.plane}/${s.index}?t=${Date.now()}`;
   document.getElementById(slot+"Processed").src=`/mri-research/processed/${imageId}/${s.plane}/${s.index}?t=${Date.now()}`;
   const link=document.getElementById(slot+"Download");
   link.href=`/mri-research/download/${imageId}/${s.plane}/${s.index}`;link.classList.remove("hidden");
  });
  document.querySelectorAll("#comparison > .comparison").forEach((row,i)=>row.classList.toggle("hidden",imageType==="2D"&&i!==0));
  document.getElementById("comparison").classList.remove("hidden");
  status.textContent=d.message+(d.processing_time_ms!==undefined?` Total processing time: ${d.processing_time_ms.toFixed(2)} ms.`:"");applyDisplaySettings();
 }catch(err){status.textContent="Error: "+err.message;}
 finally{button.disabled=false;}
}
async function autoEnhance() {
    if (!imageId) return;

    const slices = getSelectedSlices();
    const status = document.getElementById("enhancementStatus");
    const button = document.getElementById("autoEnhanceButton");
    status.textContent = "Applying automatic MRI enhancement...";

    try {
        const r = await fetch("/mri-research/auto-enhance", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                id: imageId,
                slices: slices,
                strength: Number(document.getElementById("nlmStrength").value)
            })
        });
        const d = await r.json();
        if (!r.ok) throw Error(d.error || "Enhancement failed");

        const planes = imageType === "2D" ? ["2d"] : ["axial", "coronal", "sagittal"];
        planes.forEach(plane => {
            const s = slices.find(item => item.plane === plane);
            const slot = plane === "2d" ? "axial" : plane;
            document.getElementById(slot + "Original").src =
                `/mri-research/slice/${imageId}/${s.plane}/${s.index}?t=${Date.now()}`;
            document.getElementById(slot + "Processed").src =
                `/mri-research/processed/${imageId}/${s.plane}/${s.index}?t=${Date.now()}`;
            const link = document.getElementById(slot + "Download");
            link.href = `/mri-research/download/${imageId}/${s.plane}/${s.index}`;
            link.classList.remove("hidden");
        });

        document.querySelectorAll("#comparison > .comparison").forEach((row, i) => {
            row.classList.toggle("hidden", imageType === "2D" && i !== 0);
        });
        document.getElementById("comparison").classList.remove("hidden");
        status.textContent = d.message;
        applyDisplaySettings();
    } catch (err) {
        status.textContent = "Error: " + err.message;
    }
}

async function resetEnhancement(){
 if(!imageId)return;
 const slices=getSelectedSlices();
 try{
  const r=await fetch("/mri-research/reset-all",{method:"POST",headers:{"Content-Type":"application/json"},
   body:JSON.stringify({id:imageId,slices:slices})});
  const d=await r.json();if(!r.ok)throw Error(d.error||"Reset failed");
  resetComparisonDisplay();document.getElementById("enhancementStatus").textContent="Processed previews cleared. "+d.message;
 }catch(err){document.getElementById("enhancementStatus").textContent="Error: "+err.message;}
}
function resetComparisonDisplay(){
 comparisonResults=[];
 document.getElementById("researchDashboard").classList.add("hidden");
 document.getElementById("comparisonDashboardResults").classList.add("hidden");
 document.getElementById("comparison").classList.add("hidden");
 ["axialDownload","coronalDownload","sagittalDownload"].forEach(id=>document.getElementById(id).classList.add("hidden"));
 document.querySelectorAll("#comparison > .comparison").forEach(row=>row.classList.remove("hidden"));
 document.getElementById("enhancementStatus").textContent="Choose a filter and click Apply to All 3 Planes.";
 document.getElementById("qualityResults").classList.add("hidden");
 document.getElementById("qualityStatus").textContent="Apply an enhancement first, then analyze the current slices.";
}

async function analyzeQuality(){
 if(!imageId){return;}
 const slices=getSelectedSlices();
 const status=document.getElementById("qualityStatus");
 const button=document.getElementById("qualityButton");
 button.disabled=true;status.textContent="Calculating image quality metrics...";
 try{
  const r=await fetch("/mri-research/quality-analysis",{method:"POST",headers:{"Content-Type":"application/json"},
   body:JSON.stringify({id:imageId,slices:slices})});
  const d=await r.json();if(!r.ok)throw Error(d.error||"Quality analysis failed");
  const body=document.getElementById("qualityTableBody");body.innerHTML="";
  d.results.forEach(item=>{
   const row=document.createElement("tr");
   [item.plane,item.mse.toFixed(3),item.psnr.toFixed(2),item.ssim.toFixed(4),item.sharpness.toFixed(2)].forEach(value=>{
    const cell=document.createElement("td");cell.textContent=value;
    cell.style.padding="10px";cell.style.borderBottom="1px solid #344963";row.appendChild(cell);
   });
   body.appendChild(row);
  });
  document.getElementById("qualityResults").classList.remove("hidden");
  status.textContent=d.message;
 }catch(err){status.textContent="Error: "+err.message;}
 finally{button.disabled=false;}
}

async function runAutomaticComparison(){
 if(!imageId)return;
 const button=document.getElementById("compareButton");
 const status=document.getElementById("comparisonDashboardStatus");
 const body=document.getElementById("comparisonDashboardBody");
 button.disabled=true;
 status.textContent="Applying all filters to the same selected slice(s) and calculating metrics...";
 document.getElementById("comparisonDashboardResults").classList.add("hidden");
 try{
  const r=await fetch("/mri-research/compare-all",{method:"POST",headers:{"Content-Type":"application/json"},
   body:JSON.stringify({
    id:imageId,
    slices:getSelectedSlices(),
    strength:Number(document.getElementById("nlmStrength").value)
   })});
  const d=await r.json();
  if(!r.ok)throw Error(d.error||"Automatic comparison failed");
  comparisonResults=d.results;
  body.innerHTML="";
  d.results.forEach(item=>{
   const row=document.createElement("tr");
   const values=[item.plane,item.filter,item.processing_time_ms.toFixed(2),
    item.mse.toFixed(3),item.psnr.toFixed(2),item.ssim.toFixed(4),item.sharpness.toFixed(2)];
   values.forEach(value=>{
    const cell=document.createElement("td");
    cell.textContent=value;
    cell.style.padding="10px";
    cell.style.borderBottom="1px solid #344963";
    row.appendChild(cell);
   });
   body.appendChild(row);
  });
  document.getElementById("comparisonDashboardResults").classList.remove("hidden");
  renderResearchCharts(comparisonResults);
  document.getElementById("researchDashboard").classList.remove("hidden");
  status.textContent=d.message;
 }catch(err){status.textContent="Error: "+err.message;}
 finally{button.disabled=false;}
}


function renderResearchCharts(results){
 const filters=[...new Set(results.map(item=>item.filter))];
 const averageByFilter=filters.map(filter=>{
  const rows=results.filter(item=>item.filter===filter);
  const avg=key=>rows.reduce((sum,item)=>sum+Number(item[key]),0)/rows.length;
  return {filter,psnr:avg("psnr"),ssim:avg("ssim"),mse:avg("mse"),time:avg("processing_time_ms")};
 });
 drawResearchBarChart("psnrChart",averageByFilter,"psnr"," dB");
 drawResearchBarChart("ssimChart",averageByFilter,"ssim","");
 drawResearchBarChart("mseChart",averageByFilter,"mse","");
 drawResearchBarChart("timeChart",averageByFilter,"time"," ms");
}

function drawResearchBarChart(canvasId,items,key,suffix){
 const canvas=document.getElementById(canvasId);
 if(!canvas)return;
 const width=Math.max(300,canvas.clientWidth||560),height=260;
 const ratio=window.devicePixelRatio||1;
 canvas.width=width*ratio;canvas.height=height*ratio;
 const ctx=canvas.getContext("2d");ctx.setTransform(ratio,0,0,ratio,0,0);
 ctx.clearRect(0,0,width,height);
 const left=48,right=14,top=18,bottom=65;
 const plotW=width-left-right,plotH=height-top-bottom;
 const values=items.map(item=>Math.max(0,Number(item[key])||0));
 const maxValue=Math.max(...values,0.000001)*1.15;
 ctx.font="11px Arial";ctx.textAlign="right";ctx.textBaseline="middle";
 ctx.strokeStyle="#526780";ctx.fillStyle="#a9bad0";ctx.lineWidth=1;
 for(let i=0;i<=4;i++){
  const y=top+plotH-(plotH*i/4);
  ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(width-right,y);ctx.stroke();
  ctx.fillText((maxValue*i/4).toFixed(key==="ssim"?2:1),left-7,y);
 }
 const slot=plotW/items.length,barW=Math.min(54,slot*0.58);
 items.forEach((item,index)=>{
  const value=values[index],barH=(value/maxValue)*plotH;
  const x=left+slot*index+(slot-barW)/2,y=top+plotH-barH;
  ctx.fillStyle="#2587e5";ctx.fillRect(x,y,barW,barH);
  ctx.fillStyle="#e9eef7";ctx.textAlign="center";ctx.textBaseline="bottom";
  const decimals=key==="ssim"?3:(key==="time"?1:2);
  ctx.fillText(value.toFixed(decimals)+suffix,x+barW/2,Math.max(top+10,y-4));
  ctx.save();ctx.translate(x+barW/2,top+plotH+12);ctx.rotate(-0.35);
  ctx.fillStyle="#a9bad0";ctx.textAlign="right";ctx.textBaseline="middle";
  ctx.fillText(item.filter,0,0);ctx.restore();
 });
}

function downloadComparisonCsv(){
 if(!comparisonResults.length){alert("Run the automatic comparison first.");return;}
 const columns=["Plane","Filter","Processing Time (ms)","MSE","PSNR (dB)","SSIM","Sharpness"];
 const rows=comparisonResults.map(item=>[
  item.plane,item.filter,item.processing_time_ms,item.mse,item.psnr,item.ssim,item.sharpness
 ]);
 const escapeCsv=value=>'"'+String(value??"").replace(/"/g,'""')+'"';
 const csv=[columns,...rows].map(row=>row.map(escapeCsv).join(",")).join("\\r\\n");
 const blob=new Blob(["\\uFEFF"+csv],{type:"text/csv;charset=utf-8;"});
 const url=URL.createObjectURL(blob);
 const link=document.createElement("a");
 link.href=url;link.download="mri_filter_comparison_results.csv";
 document.body.appendChild(link);link.click();link.remove();URL.revokeObjectURL(url);
}


async function downloadResearchPdf(){
 if(!imageId){alert("Please upload an MRI image first.");return;}
 if(!comparisonResults.length){alert("Please run Automatic Filter Comparison first.");return;}
 const button=document.getElementById("downloadPdfButton");
 const status=document.getElementById("comparisonDashboardStatus");
 button.disabled=true;status.textContent="Generating research PDF with MRI images, comparison table and charts...";
 try{
  const payload={
   id:imageId,
   slices:getSelectedSlices(),
   results:comparisonResults,
   selected_filter:document.getElementById("filterMethod").value,
   strength:Number(document.getElementById("nlmStrength").value)
  };
  const response=await fetch("/mri-research/generate-report",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  if(!response.ok){
   let message="PDF generation failed.";
   try{const data=await response.json();message=data.error||message;}catch(e){}
   throw Error(message);
  }
  const blob=await response.blob();
  const url=URL.createObjectURL(blob);
  const link=document.createElement("a");
  link.href=url;link.download="MRI_Research_Analysis_Report.pdf";
  document.body.appendChild(link);link.click();link.remove();
  URL.revokeObjectURL(url);
  status.textContent="Research PDF generated and downloaded successfully.";
 }catch(error){status.textContent="PDF error: "+error.message;}
 finally{button.disabled=false;}
}

</script></body></html>
"""


def safe_extract(zip_path, destination):
    with zipfile.ZipFile(zip_path) as archive:
        base = os.path.realpath(destination)
        for member in archive.infolist():
            target = os.path.realpath(os.path.join(destination, member.filename))
            if os.path.commonpath([base, target]) != base:
                raise ValueError("Unsafe ZIP file path detected.")
        archive.extractall(destination)


def load_medical_file(path, filename):
    lower = filename.lower()
    if lower.endswith((".jpg", ".jpeg", ".png")):
        return np.asarray(Image.open(path).convert("L")), "2D", "Image"

    if lower.endswith(".zip"):
        temp_dir = tempfile.mkdtemp(dir=UPLOAD_FOLDER)
        safe_extract(path, temp_dir)
        selected = None
        for root, dirs, files in os.walk(temp_dir):
            try:
                ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(root)
                if ids:
                    selected = (root, ids[0])
                    break
            except Exception:
                pass
        if selected is None:
            raise ValueError("No readable DICOM series found in ZIP.")
        folder, series_id = selected
        reader = sitk.ImageSeriesReader()
        dicom_files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(folder, series_id)
        reader.SetFileNames(dicom_files)
        image = reader.Execute()
    elif lower.endswith(".dcm"):
        image = sitk.ReadImage(path)
    elif lower.endswith((".nii", ".nii.gz")):
        image = sitk.ReadImage(path)
    else:
        raise ValueError("Unsupported file format.")

    array = sitk.GetArrayFromImage(image)
    if array.ndim == 2:
        array = array[np.newaxis, :, :]
    if array.ndim != 3:
        raise ValueError("Only 2D and 3D images are supported.")
    if array.shape[0] == 1:
        return array[0], "2D", "DICOM / Medical Image"
    return array, "3D", "Medical Volume"


def normalize_to_uint8(array):
    a = np.asarray(array, dtype=np.float32)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        raise ValueError("Slice contains no finite pixel values.")
    low, high = np.percentile(finite, [1, 99])
    if high <= low:
        low, high = float(finite.min()), float(finite.max())
    if high <= low:
        return np.zeros(a.shape, dtype=np.uint8)
    return np.clip((a-low)*(255.0/(high-low)), 0, 255).astype(np.uint8)


def make_png(array):
    buf = io.BytesIO()
    Image.fromarray(normalize_to_uint8(array)).save(buf, format="PNG")
    return buf.getvalue()


def get_slice(item, plane, index):
    a = item["array"]
    if item["type"] == "2D":
        if plane == "2d" and index == 0:
            return a
        raise ValueError("Invalid slice for a 2D image.")
    if plane == "axial" and 0 <= index < a.shape[0]:
        return a[index, :, :]
    if plane == "coronal" and 0 <= index < a.shape[1]:
        return a[:, index, :]
    if plane == "sagittal" and 0 <= index < a.shape[2]:
        return a[:, :, index]
    raise ValueError("Invalid plane or slice index.")


@mri_research_bp.route("/")
def home():
    return render_template_string(HTML)


@mri_research_bp.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify(error="Please select a file."), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify(error="No file selected."), 400
    filename = secure_filename(f.filename)
    if not filename:
        return jsonify(error="Invalid filename."), 400
    path = os.path.join(UPLOAD_FOLDER, str(uuid.uuid4()) + "_" + filename)
    f.save(path)
    try:
        array, kind, fmt = load_medical_file(path, filename)
        image_id = str(uuid.uuid4())
        volumes[image_id] = {"array": array, "type": kind, "processed": {}}
        if kind == "3D":
            size = [int(v) for v in array.shape]
            message = "3D volume detected. Axial, Coronal and Sagittal views are available."
        else:
            size = [int(array.shape[1]), int(array.shape[0])]
            message = "Single 2D image detected. Other anatomical views cannot be reconstructed."
        return jsonify(id=image_id, format=fmt, type=kind, size=size, message=message)
    except Exception as error:
        return jsonify(error=str(error)), 400


@mri_research_bp.route("/image/<image_id>/<plane>/<int:index>")
def get_image(image_id, plane, index):
    item = volumes.get(image_id)
    if not item:
        return "Image not found.", 404
    try:
        return Response(make_png(get_slice(item, plane, index)), mimetype="image/png")
    except ValueError as error:
        return str(error), 400


@mri_research_bp.route("/image/<image_id>/2d")
def get_2d_image(image_id):
    item = volumes.get(image_id)
    if not item:
        return "Image not found.", 404
    if item["type"] != "2D":
        return "Not a 2D image.", 400
    return Response(make_png(item["array"]), mimetype="image/png")


@mri_research_bp.route("/slice/<image_id>/<plane>/<int:index>")
def original_slice(image_id, plane, index):
    item = volumes.get(image_id)
    if not item:
        return "Image not found.", 404
    try:
        return Response(make_png(get_slice(item, plane, index)), mimetype="image/png")
    except ValueError as error:
        return str(error), 400


def apply_cv_filter(source, method, strength=10):
    if method == "median":
        return cv2.medianBlur(source, 3), "Median filter (3 × 3)"
    if method == "gaussian":
        return cv2.GaussianBlur(source, (5, 5), 0), "Gaussian filter (5 × 5)"
    if method == "histogram":
        return cv2.equalizeHist(source), "Histogram equalization"
    if method == "clahe":
        result = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(source)
        return result, "CLAHE (clip limit 2.0, tile grid 8 × 8)"
    if method == "nlm":
        # fastNlMeansDenoising expects an 8-bit single-channel image here.
        h_value = float(strength)
        if not 1 <= h_value <= 30:
            raise ValueError("NLM strength must be between 1 and 30.")
        result = cv2.fastNlMeansDenoising(
            source,
            None,
            h=h_value,
            templateWindowSize=7,
            searchWindowSize=21
        )
        return result, f"Non-Local Means denoising (strength {h_value:g})"
    raise ValueError("Unknown enhancement method.")


@mri_research_bp.route("/process-all", methods=["POST"])
def process_all_slices():
    payload = request.get_json(silent=True) or {}
    image_id, method = payload.get("id"), payload.get("method")
    slices = payload.get("slices", [])
    strength = payload.get("strength", 10)
    item = volumes.get(image_id)
    if not item:
        return jsonify(error="Image not found. Please upload it again."), 404
    if method not in {"median", "gaussian", "histogram", "clahe", "nlm"}:
        return jsonify(error="Unknown enhancement method."), 400
    if not isinstance(slices, list) or not slices:
        return jsonify(error="No slices supplied for processing."), 400
    try:
        import time
        start_time = time.perf_counter()
        processed_planes = []
        for entry in slices:
            plane = entry.get("plane")
            index = int(entry.get("index", 0))
            source = normalize_to_uint8(get_slice(item, plane, index))
            result, method_name = apply_cv_filter(source, method, strength)
            item["processed"][(plane, index)] = result
            processed_planes.append(plane)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return jsonify(
            message=f"{method_name} applied successfully to: {', '.join(processed_planes)}.",
            processing_time_ms=elapsed_ms
        )
    except (ValueError, cv2.error, TypeError) as error:
        return jsonify(error=str(error)), 400


@mri_research_bp.route("/auto-enhance", methods=["POST"])
def auto_enhance():
    payload = request.get_json(silent=True) or {}
    image_id = payload.get("id")
    slices = payload.get("slices", [])
    strength = payload.get("strength", 10)

    item = volumes.get(image_id)
    if not item:
        return jsonify(error="Image not found. Please upload again."), 404
    if not isinstance(slices, list) or not slices:
        return jsonify(error="No slices supplied."), 400

    try:
        results = []
        for entry in slices:
            plane = entry.get("plane")
            index = int(entry.get("index", 0))
            original = normalize_to_uint8(get_slice(item, plane, index))
            denoised, _ = apply_cv_filter(original, "nlm", strength)
            enhanced, _ = apply_cv_filter(denoised, "clahe", strength)
            item["processed"][(plane, index)] = enhanced
            results.append({"plane": plane, "index": index})

        return jsonify(
            success=True,
            message="Automatic MRI denoising and enhancement completed!",
            results=results
        )
    except (ValueError, TypeError, cv2.error) as error:
        return jsonify(error=str(error)), 400


@mri_research_bp.route("/process", methods=["POST"])
def process_slice():
    # Keep the original single-slice endpoint available for compatibility.
    payload = request.get_json(silent=True) or {}
    item = volumes.get(payload.get("id"))
    if not item:
        return jsonify(error="Image not found."), 404
    try:
        plane = payload.get("plane")
        index = int(payload.get("index", 0))
        source = normalize_to_uint8(get_slice(item, plane, index))
        result, method_name = apply_cv_filter(
            source, payload.get("method"), payload.get("strength", 10)
        )
        item["processed"][(plane, index)] = result
        return jsonify(message=method_name + " applied successfully.")
    except (ValueError, cv2.error, TypeError) as error:
        return jsonify(error=str(error)), 400


@mri_research_bp.route("/reset-all", methods=["POST"])
def reset_all_processed():
    payload = request.get_json(silent=True) or {}
    item = volumes.get(payload.get("id"))
    if not item:
        return jsonify(error="Image not found."), 404
    for entry in payload.get("slices", []):
        try:
            item["processed"].pop((entry.get("plane"), int(entry.get("index", 0))), None)
        except (TypeError, ValueError):
            return jsonify(error="Invalid slice information."), 400
    return jsonify(message="Original uploaded MRI volume remains unchanged.")

def calculate_ssim_uint8(original, processed):
    # SSIM for grayscale 8-bit images using the standard local Gaussian-window formulation.
    x = original.astype(np.float64)
    y = processed.astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
    sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return float(np.mean(numerator / np.maximum(denominator, 1e-12)))


@mri_research_bp.route("/compare-all", methods=["POST"])
def compare_all_filters():
    payload = request.get_json(silent=True) or {}
    item = volumes.get(payload.get("id"))
    slices = payload.get("slices", [])
    strength = payload.get("strength", 10)

    if not item:
        return jsonify(error="Image not found. Please upload again."), 404
    if not isinstance(slices, list) or not slices:
        return jsonify(error="No slices supplied for comparison."), 400

    methods = [
        ("median", "Median"),
        ("gaussian", "Gaussian"),
        ("histogram", "Histogram Equalization"),
        ("clahe", "CLAHE"),
        ("nlm", "Non-Local Means")
    ]
    results = []
    try:
        if not 1 <= float(strength) <= 30:
            raise ValueError("NLM strength must be between 1 and 30.")

        for entry in slices:
            plane = entry.get("plane")
            index = int(entry.get("index", 0))
            original = normalize_to_uint8(get_slice(item, plane, index))
            for method, display_name in methods:
                start_time = time.perf_counter()
                processed, _ = apply_cv_filter(original, method, strength)
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0

                mse = float(np.mean(
                    (original.astype(np.float64) - processed.astype(np.float64)) ** 2
                ))
                psnr = 99.99 if mse == 0 else float(
                    10.0 * np.log10((255.0 ** 2) / mse)
                )
                ssim = calculate_ssim_uint8(original, processed)
                sharpness = float(cv2.Laplacian(processed, cv2.CV_64F).var())

                results.append({
                    "plane": plane.capitalize(),
                    "filter": display_name,
                    "processing_time_ms": elapsed_ms,
                    "mse": mse,
                    "psnr": psnr,
                    "ssim": ssim,
                    "sharpness": sharpness
                })

        return jsonify(
            results=results,
            message=(
                f"Automatic comparison completed: {len(methods)} filters "
                f"evaluated on {len(slices)} selected slice(s)."
            )
        )
    except (ValueError, TypeError, cv2.error) as error:
        return jsonify(error=str(error)), 400


@mri_research_bp.route("/quality-analysis", methods=["POST"])
def quality_analysis():
    payload = request.get_json(silent=True) or {}
    item = volumes.get(payload.get("id"))
    slices = payload.get("slices", [])
    if not item:
        return jsonify(error="Image not found. Please upload again."), 404
    if not isinstance(slices, list) or not slices:
        return jsonify(error="No slices supplied."), 400

    results = []
    try:
        for entry in slices:
            plane = entry.get("plane")
            index = int(entry.get("index", 0))
            key = (plane, index)
            processed = item["processed"].get(key)
            if processed is None:
                return jsonify(error=f"Apply an enhancement to the {plane} slice before analysis."), 400

            original = normalize_to_uint8(get_slice(item, plane, index))
            processed = np.asarray(processed, dtype=np.uint8)
            mse = float(np.mean((original.astype(np.float64) - processed.astype(np.float64)) ** 2))
            psnr = 99.99 if mse == 0 else float(10.0 * np.log10((255.0 ** 2) / mse))
            ssim = calculate_ssim_uint8(original, processed)
            sharpness = float(cv2.Laplacian(processed, cv2.CV_64F).var())
            results.append({
                "plane": plane.capitalize(),
                "mse": mse,
                "psnr": psnr,
                "ssim": ssim,
                "sharpness": sharpness
            })
        return jsonify(
            results=results,
            message="Quality analysis completed for the selected enhanced slices."
        )
    except (ValueError, TypeError, cv2.error) as error:
        return jsonify(error=str(error)), 400


@mri_research_bp.route("/processed/<image_id>/<plane>/<int:index>")
def processed_slice(image_id, plane, index):
    item = volumes.get(image_id)
    if not item:
        return "Image not found.", 404
    result = item["processed"].get((plane, index))
    if result is None:
        return "No processed image for this slice.", 404
    buf = io.BytesIO()
    Image.fromarray(result).save(buf, format="PNG")
    return Response(buf.getvalue(), mimetype="image/png")


@mri_research_bp.route("/download/<image_id>/<plane>/<int:index>")
def download_processed(image_id, plane, index):
    item = volumes.get(image_id)
    if not item:
        return "Image not found.", 404
    result = item["processed"].get((plane, index))
    if result is None:
        return "No processed image available.", 404
    buf = io.BytesIO()
    Image.fromarray(result).save(buf, format="PNG")
    buf.seek(0)
    return send_file(buf, mimetype="image/png", as_attachment=True,
                     download_name=f"mri_{plane}_slice_{index+1}_processed.png")


@mri_research_bp.route("/reset", methods=["POST"])
def reset_processed():
    p = request.get_json(silent=True) or {}
    image_id, plane = p.get("id"), p.get("plane")
    try:
        index = int(p.get("index", 0))
    except (TypeError, ValueError):
        return jsonify(error="Invalid slice index."), 400
    item = volumes.get(image_id)
    if not item:
        return jsonify(error="Image not found."), 404
    item["processed"].pop((plane, index), None)
    return jsonify(message="Original uploaded image data was not changed.")



def create_report_chart(results, metric, title, suffix=""):
    """Create a simple report-ready bar chart using Pillow."""
    width, height = 1100, 520
    margin_left, margin_right, margin_top, margin_bottom = 90, 40, 85, 125
    canvas = Image.new("RGB", (width, height), "white")
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(canvas)
    try:
        title_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
        label_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 19)
        small_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except Exception:
        title_font = label_font = small_font = ImageFont.load_default()

    grouped = {}
    for row in results:
        name = str(row.get("filter", "Unknown"))
        try:
            value = float(row[metric])
        except (KeyError, TypeError, ValueError):
            continue
        grouped.setdefault(name, []).append(value)

    names = list(grouped.keys())
    averages = [sum(grouped[name]) / len(grouped[name]) for name in names]
    draw.text((margin_left, 25), title, fill="#172b45", font=title_font)

    if not averages:
        draw.text((margin_left, 200), "No comparison data available", fill="black", font=label_font)
        output = io.BytesIO()
        canvas.save(output, format="PNG")
        return output.getvalue()

    maximum = max(averages) if max(averages) > 0 else 1.0
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    base_y = margin_top + plot_h
    draw.line((margin_left, margin_top, margin_left, base_y), fill="#45566b", width=2)
    draw.line((margin_left, base_y, width - margin_right, base_y), fill="#45566b", width=2)

    count = len(names)
    slot = plot_w / max(count, 1)
    bar_w = min(105, slot * 0.58)
    for idx, (name, value) in enumerate(zip(names, averages)):
        x_center = margin_left + slot * (idx + 0.5)
        bar_h = (value / maximum) * (plot_h - 25)
        x0, x1 = x_center - bar_w / 2, x_center + bar_w / 2
        y0, y1 = base_y - bar_h, base_y
        draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill="#2587e5")
        label = f"{value:.3f}{suffix}" if metric == "ssim" else f"{value:.2f}{suffix}"
        bbox = draw.textbbox((0, 0), label, font=small_font)
        draw.text((x_center - (bbox[2]-bbox[0])/2, max(8, y0 - 27)), label, fill="#172b45", font=small_font)
        words = name.split()
        if len(name) > 15 and len(words) > 1:
            first = " ".join(words[:2])
            second = " ".join(words[2:])
            for line_no, line in enumerate((first, second)):
                bbox = draw.textbbox((0, 0), line, font=small_font)
                draw.text((x_center - (bbox[2]-bbox[0])/2, base_y + 15 + line_no*20), line, fill="#263950", font=small_font)
        else:
            bbox = draw.textbbox((0, 0), name, font=small_font)
            draw.text((x_center - (bbox[2]-bbox[0])/2, base_y + 18), name, fill="#263950", font=small_font)

    output = io.BytesIO()
    canvas.save(output, format="PNG")
    return output.getvalue()


@mri_research_bp.route("/generate-report", methods=["POST"])
def generate_research_report():
    payload = request.get_json(silent=True) or {}
    image_id = payload.get("id")
    item = volumes.get(image_id)
    slices = payload.get("slices", [])
    results = payload.get("results", [])
    selected_filter = payload.get("selected_filter", "median")
    strength = payload.get("strength", 10)

    if not item:
        return jsonify(error="MRI image not found. Please upload it again."), 404
    if not isinstance(slices, list) or not slices:
        return jsonify(error="No selected MRI slices were supplied."), 400
    if not isinstance(results, list) or not results:
        return jsonify(error="Run the automatic filter comparison before generating the PDF."), 400
    if selected_filter not in {"median", "gaussian", "histogram", "clahe", "nlm"}:
        return jsonify(error="Invalid selected enhancement filter."), 400

    try:
        report_buffer = io.BytesIO()
        document = SimpleDocTemplate(
            report_buffer, pagesize=A4,
            rightMargin=16*mm, leftMargin=16*mm,
            topMargin=15*mm, bottomMargin=15*mm,
            title="MRI Research Analysis Report",
            author="Intelligent MRI Research Platform"
        )
        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(
            name="ReportTitle", parent=styles["Title"],
            fontName="Helvetica-Bold", fontSize=21, leading=26,
            textColor=colors.HexColor("#17324f"), alignment=TA_CENTER,
            spaceAfter=8
        ))
        styles.add(ParagraphStyle(
            name="SectionHeading", parent=styles["Heading2"],
            textColor=colors.HexColor("#1e5b8f"), spaceBefore=12, spaceAfter=7
        ))
        styles.add(ParagraphStyle(
            name="SmallNote", parent=styles["BodyText"],
            fontSize=8, leading=11, textColor=colors.HexColor("#526477")
        ))

        story = []
        story.append(Paragraph("Intelligent MRI Research Analysis Report", styles["ReportTitle"]))
        story.append(Paragraph(
            "MRI image enhancement and comparative filter performance evaluation",
            styles["Heading3"]
        ))
        story.append(Spacer(1, 5*mm))

        shape = item["array"].shape
        dimensions_text = " × ".join(str(int(v)) for v in shape)
        metadata = [
            ["Report generated", datetime.now().strftime("%d %B %Y, %I:%M %p")],
            ["Image type", item["type"]],
            ["Volume dimensions", dimensions_text],
            ["Selected enhancement for image previews", selected_filter.upper()],
            ["NLM strength (when applicable)", str(strength)],
            ["Planes included", ", ".join(str(s.get("plane", "")).capitalize() for s in slices)]
        ]
        meta_table = Table(metadata, colWidths=[62*mm, 105*mm])
        meta_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#eaf1f7")),
            ("TEXTCOLOR", (0,0), (-1,-1), colors.HexColor("#23384d")),
            ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
            ("FONTNAME", (1,0), (1,-1), "Helvetica"),
            ("FONTSIZE", (0,0), (-1,-1), 8),
            ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#c8d4df")),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING", (0,0), (-1,-1), 6),
            ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 5*mm))

        story.append(Paragraph("1. Experiment Overview", styles["SectionHeading"]))
        story.append(Paragraph(
            "Five enhancement methods—Median, Gaussian, Histogram Equalization, CLAHE, "
            "and Non-Local Means—were evaluated on the selected MRI slice(s). Metrics include "
            "MSE, PSNR, SSIM, sharpness, and processing time. The uploaded source volume is "
            "not modified by these operations.",
            styles["BodyText"]
        ))

        story.append(Paragraph("2. Original and Processed MRI Images", styles["SectionHeading"]))
        for entry in slices:
            plane = str(entry.get("plane", ""))
            index = int(entry.get("index", 0))
            original_array = normalize_to_uint8(get_slice(item, plane, index))
            processed_array, filter_label = apply_cv_filter(original_array, selected_filter, strength)
            original_bytes = io.BytesIO()
            processed_bytes = io.BytesIO()
            Image.fromarray(original_array).save(original_bytes, format="PNG")
            Image.fromarray(processed_array).save(processed_bytes, format="PNG")
            original_bytes.seek(0)
            processed_bytes.seek(0)

            story.append(Paragraph(
                f"{plane.capitalize()} plane — slice {index + 1}: {filter_label}",
                styles["Heading3"]
            ))
            image_pair = Table(
                [[PDFImage(original_bytes, width=78*mm, height=65*mm),
                  PDFImage(processed_bytes, width=78*mm, height=65*mm)],
                 [Paragraph("<b>Original MRI</b>", styles["BodyText"]),
                  Paragraph(f"<b>Processed MRI — {selected_filter.upper()}</b>", styles["BodyText"])]],
                colWidths=[83*mm, 83*mm]
            )
            image_pair.setStyle(TableStyle([
                ("ALIGN", (0,0), (-1,-1), "CENTER"),
                ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
                ("BOX", (0,0), (-1,0), 0.5, colors.HexColor("#c8d4df")),
                ("INNERGRID", (0,0), (-1,0), 0.5, colors.HexColor("#c8d4df")),
                ("TOPPADDING", (0,0), (-1,-1), 5),
                ("BOTTOMPADDING", (0,0), (-1,-1), 5),
            ]))
            story.append(image_pair)
            story.append(Spacer(1, 4*mm))

        story.append(PageBreak())
        story.append(Paragraph("3. Filter Performance Comparison", styles["SectionHeading"]))
        table_data = [[
            "Plane", "Filter", "Time (ms)", "MSE", "PSNR (dB)", "SSIM", "Sharpness"
        ]]
        for row in results:
            table_data.append([
                str(row.get("plane", "")),
                str(row.get("filter", "")),
                f"{float(row.get('processing_time_ms', 0)):.2f}",
                f"{float(row.get('mse', 0)):.3f}",
                f"{float(row.get('psnr', 0)):.2f}",
                f"{float(row.get('ssim', 0)):.4f}",
                f"{float(row.get('sharpness', 0)):.2f}"
            ])
        comparison_table = Table(
            table_data,
            repeatRows=1,
            colWidths=[20*mm, 38*mm, 20*mm, 19*mm, 23*mm, 17*mm, 24*mm]
        )
        comparison_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#173d61")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTSIZE", (0,0), (-1,-1), 7),
            ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#c5d0dc")),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f1f5f9")]),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING", (0,0), (-1,-1), 5),
            ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ]))
        story.append(comparison_table)

        story.append(Paragraph("4. Research Charts", styles["SectionHeading"]))
        chart_specs = [
            ("psnr", "Average PSNR by Filter (dB)", " dB"),
            ("ssim", "Average SSIM by Filter", ""),
            ("mse", "Average MSE by Filter", ""),
            ("processing_time_ms", "Average Processing Time by Filter (ms)", " ms")
        ]
        for metric, title, suffix in chart_specs:
            chart_bytes = create_report_chart(results, metric, title, suffix)
            chart_stream = io.BytesIO(chart_bytes)
            story.append(PDFImage(chart_stream, width=170*mm, height=80*mm))
            story.append(Spacer(1, 3*mm))

        story.append(Paragraph("5. Results and Interpretation", styles["SectionHeading"]))
        story.append(Paragraph(
            "Lower MSE and higher PSNR/SSIM indicate greater similarity between the processed "
            "image and the original image. They do not, by themselves, prove better noise removal. "
            "Sharpness may also increase when noise is present. Processing time depends on image "
            "size and hardware. These measurements are research indicators and are not clinical "
            "diagnostic scores.",
            styles["BodyText"]
        ))
        story.append(Paragraph("Research Limitations", styles["Heading3"]))
        story.append(Paragraph(
            "This experiment compares enhanced images with the original uploaded MRI slices. "
            "A known clean reference image, controlled noise experiments, region-of-interest "
            "analysis, and expert review would be needed for stronger denoising validation. "
            "This prototype is intended for research and education, not clinical diagnosis.",
            styles["SmallNote"]
        ))

        document.build(story)
        report_buffer.seek(0)
        return send_file(
            report_buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name="MRI_Research_Analysis_Report.pdf"
        )
    except Exception as error:
        current_app.logger.exception("Research PDF generation failed")
        return jsonify(error=f"Could not generate PDF: {error}"), 500
@mri_research_bp.route("/volume-3d/<image_id>")
def volume_3d(image_id):
    """Interactive 3D volume view of the uploaded MRI data (research preview)."""
    item = volumes.get(image_id)
    if not item:
        return "Image not found", 404
    if item["type"] != "3D":
        return "A 3D MRI volume is required. Upload a DICOM series ZIP or NIfTI volume.", 400

    try:
        array = np.asarray(item["array"], dtype=np.float32)
        # Gentle smoothing suppresses voxel noise while retaining uploaded anatomy.
        array = gaussian_filter(array, sigma=0.8)
        finite = array[np.isfinite(array)]
        if finite.size == 0:
            return "MRI volume contains no valid pixel values.", 400
        low, high = np.percentile(finite, [10, 98])
        if high <= low:
            return "MRI volume has insufficient intensity variation for 3D rendering.", 400
        array = np.clip((array - low) / (high - low), 0, 1)

        # Downsample for browser performance; original uploaded volume stays unchanged.
        step = max(1, int(np.ceil(max(array.shape) / 72)))
        array = array[::step, ::step, ::step]
        z, y, x = np.indices(array.shape)
        fig = go.Figure(data=go.Isosurface(
            x=x.ravel(), y=y.ravel(), z=z.ravel(), value=array.ravel(),
            isomin=0.22, isomax=0.82, surface_count=4,
            opacity=0.18, colorscale="Gray", showscale=False,
            caps=dict(x_show=False, y_show=False, z_show=False),
            lighting=dict(ambient=0.45, diffuse=0.75, specular=0.25, roughness=0.6)
        ))
        fig.update_layout(
            title="Interactive 3D MRI Volume Viewer",
            template="plotly_dark",
            scene=dict(
                xaxis=dict(title="Left ↔ Right", showbackground=False),
                yaxis=dict(title="Anterior ↔ Posterior", showbackground=False),
                zaxis=dict(title="Inferior ↔ Superior", showbackground=False),
                aspectmode="data", camera=dict(eye=dict(x=1.6, y=1.6, z=1.3))
            ),
            margin=dict(l=0, r=0, t=50, b=0), height=720
        )
        config = {"responsive": True, "displaylogo": False,
                  "toImageButtonOptions": {"format": "png", "filename": "MRI_3D_view"}}
        return Response(
            fig.to_html(full_html=True, include_plotlyjs="cdn", config=config),
            mimetype="text/html"
        )
    except Exception as error:
        current_app.logger.exception("3D MRI viewer rendering failed")
        return f"Could not render the 3D MRI volume: {error}", 500
