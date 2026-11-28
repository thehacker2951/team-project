const API_URL = "http://127.0.0.1:8000";
let isOnline = true;
let selectedIssue = "Hill Crack";
let zonesCache = [];
let map = null;
let markersLayer = null;

const REGIONAL_ALERTS = {
    "Assamese": "সতৰ্কবাণী (SDMA): ডিমা হাছাও পথত ভূমিস্খলনৰ তীব্ৰ সম্ভাৱনা। অনুগ্ৰহ কৰি এই পথটো এৰি চলক। 1077 ডায়েল কৰক।",
    "Nagamese / English": "URGENT ALERT (NSDMA): High landslide risk on NH-29 Kohima-Dimapur road. All heavy vehicles halted. Call 1070 for help.",
    "Nepali": "चेतावनी (SSDMA): NH-10 गान्तोक-सिलीगुड़ी राजमार्गमा पहिरोको उच्च जोखिम छ। आपतकालीन नम्बर: 1077।",
    "Manipuri": "চেকশিনৱা (MSDMA): NH-37 ইম্ফাল-জিৰিবাম লম্বীদা লৈখায় তাবগী খুদোংথিবা লৈরি।"
};

function updateRainSlider(val) {
    document.getElementById('rainVal').innerText = val + ' mm';
}

function updateMoistureSlider(val) {
    document.getElementById('moistureVal').innerText = val + ' %';
}

function switchView(mode) {
    const villagerView = document.getElementById("villagerMainView");
    const officerView = document.getElementById("officerMainView");
    if (mode === 'officer') {
        villagerView.style.display = 'none';
        officerView.style.display = 'flex';
        setTimeout(() => {
            if (!map) initMap();
            else map.invalidateSize();
        }, 100);
    } else {
        officerView.style.display = 'none';
        villagerView.style.display = 'flex';
    }
}

function setLang(lang) {
    document.getElementById('lang_en').checked = (lang === 'en');
    document.getElementById('lang_as').checked = (lang === 'as');
    document.getElementById('lang_nag').checked = (lang === 'nag');
    document.getElementById('lang_ne').checked = (lang === 'ne');
}

function initMap() {
    map = L.map('map').setView([25.9000, 92.8000], 6);
    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
        attribution: '&copy; OpenStreetMap'
    }).addTo(map);
    markersLayer = L.layerGroup().addTo(map);
    fetchBackendData();
}

async function fetchBackendData() {
    try {
        const res = await fetch(`${API_URL}/api/zones`);
        const data = await res.json();
        zonesCache = data.zones;
        renderData(data.zones, data.reports);
    } catch (err) {
        console.warn("Backend not running or CORS blocked. Ensure uvicorn main_2:app --reload is active.", err);
    }
}

function renderData(zones, reports) {
    updateVillagerCard(zones);
    
    // Render Officer Table & Map if initialized
    const tbody = document.getElementById("zoneTableBody");
    if (tbody) {
        tbody.innerHTML = "";
        let criticalCount = 0;

        zones.forEach(z => {
            if (z.severity === "CRITICAL") criticalCount++;
            const color = z.severity === "CRITICAL" ? "#ef4444" : (z.severity === "MODERATE" ? "#fbbf24" : "#10b981");
            
            if (markersLayer) {
                L.circleMarker([z.lat, z.lng], {
                    radius: 14,
                    fillColor: color,
                    color: "#ffffff",
                    weight: 2,
                    fillOpacity: 0.8
                }).addTo(markersLayer).bindPopup(`<b>${z.name}</b><br>AI Risk: ${z.risk_percentage}% (${z.severity})`);
            }

            const badgeClass = z.severity === "CRITICAL" ? "badge-critical" : (z.severity === "MODERATE" ? "badge-moderate" : "badge-safe");
            
            tbody.innerHTML += `
                <tr>
                    <td><strong>${z.name}</strong><br><small>${z.state}</small></td>
                    <td><span class="badge ${badgeClass}">${z.risk_percentage}% (${z.severity})</span></td>
                    <td><small>${z.road_status}</small></td>
                    <td><span class="cutoff-text">${z.severity === "CRITICAL" ? "⚠️ Isolated: " : "Connected: "}${z.connected_villages.join(", ")}</span></td>
                    <td><button onclick='triggerSMS(${JSON.stringify(z).replace(/'/g, "&#39;")})' style="padding:4px 8px; background:#e11d48; color:#fff; border:none; border-radius:4px; font-size:11px; font-weight:700; cursor:pointer;">Broadcast</button></td>
                </tr>
            `;
        });
        document.getElementById("kpiCriticalCount").innerText = `${criticalCount} Active`;
    }

    // Render Reports Feed
    const repList = document.getElementById("reportsList");
    if (repList) {
        document.getElementById("kpiReportCount").innerText = `${reports.length} Logged`;
        repList.innerHTML = reports.length === 0 ? '<span style="font-size:12px; color:#64748b;">No reports logged yet.</span>' : '';
        reports.forEach(r => {
            repList.innerHTML += `
                <div class="report-item">
                    <span class="rep-badge">${r.issue_type}</span>
                    <strong>${r.location}</strong>
                    <small>${r.timestamp} (${r.lat.toFixed(2)}, ${r.lng.toFixed(2)})</small>
                </div>
            `;
        });
    }
}

function updateVillagerCard(zonesList) {
    const list = zonesList || zonesCache;
    if (list.length === 0) return;
    const selectedId = parseInt(document.getElementById("citizenZoneSelect").value);
    const z = list.find(item => item.id === selectedId) || list[0];

    document.getElementById("valRain").innerText = z.rainfall_mm;
    document.getElementById("valMoisture").innerText = z.soil_moisture;
    document.getElementById("valRoadStatus").innerText = z.road_status;
    document.getElementById("valVillages").innerText = z.connected_villages.join(", ");

    const banner = document.getElementById("statusBannerCard");
    const icon = document.getElementById("statusIcon");
    const title = document.getElementById("statusTitle");
    const desc = document.getElementById("statusDesc");

    if (z.severity === "CRITICAL") {
        banner.className = "status-banner danger-banner";
        icon.innerText = "🚨";
        title.innerText = "DANGER! HIGH RISK";
        desc.innerText = `AI Predicts ${z.risk_percentage}% Landslide Risk. Road status: ${z.road_status}.`;
    } else if (z.severity === "MODERATE") {
        banner.className = "status-banner danger-banner";
        banner.style.background = "linear-gradient(135deg, #d97706, #fbbf24)";
        icon.innerText = "⚠️";
        title.innerText = "CAUTION - HEAVY RAIN";
        desc.innerText = `AI Predicts ${z.risk_percentage}% Risk. Heavy vehicles restricted.`;
    } else {
        banner.className = "status-banner safe-banner";
        banner.style.background = "linear-gradient(135deg, #059669, #10b981)";
        icon.innerText = "✅";
        title.innerText = "SAFE TO TRAVEL";
        desc.innerText = `Road is open. AI Risk score is low (${z.risk_percentage}%).`;
    }
}

async function simulateWeather() {
    const zone_id = parseInt(document.getElementById("simZoneSelect").value);
    const rainfall_mm = parseFloat(document.getElementById("simRain").value);
    const soil_moisture = parseFloat(document.getElementById("simMoisture").value);

    await fetch(`${API_URL}/api/simulate-weather`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ zone_id, rainfall_mm, soil_moisture })
    });

    document.getElementById("citizenZoneSelect").value = zone_id;
    fetchBackendData();
    alert("⚡ Random Forest AI Model recalculated risk based on simulated weather inputs!");
}

function triggerSMS(zone) {
    const msg = REGIONAL_ALERTS[zone.local_lang] || REGIONAL_ALERTS["Nagamese / English"];
    document.getElementById("smsAlertBox").innerHTML = `
        <div style="color:#059669; font-weight:800; margin-bottom:4px;">✅ Broadcast Sent for ${zone.name}</div>
        <div class="sms-box"><div class="sms-tag">[English]</div>Pushed alert: Risk ${zone.risk_percentage}%. Status: ${zone.road_status}</div>
        <div class="sms-box"><div class="sms-tag">[${zone.local_lang}]</div>${msg}</div>
    `;
}

function toggleNetwork() {
    isOnline = !isOnline;
    const btn = document.getElementById("networkToggle");
    if (isOnline) {
        btn.innerText = "📶 ONLINE (4G)";
        btn.className = "pill-btn safe-pill";
        syncOfflineReports();
    } else {
        btn.innerText = "📵 OFFLINE (0G)";
        btn.className = "pill-btn danger-pill";
    }
}

async function submitCitizenReport() {
    const selectedId = parseInt(document.getElementById("citizenZoneSelect").value);
    const z = zonesCache.find(item => item.id === selectedId) || { lat: 25.75, lng: 94.05, name: "NH-29" };

    const report = {
        location: document.getElementById("repLocation").value || z.name,
        lat: z.lat + 0.01,
        lng: z.lng + 0.01,
        issue_type: selectedIssue,
        description: "Field report from villager app",
        timestamp: new Date().toLocaleTimeString()
    };

    if (!isOnline) {
        const cached = JSON.parse(localStorage.getItem("offline_reports") || "[]");
        cached.push(report);
        localStorage.setItem("offline_reports", JSON.stringify(cached));
        updateSyncBadge();
        alert("📵 Offline 0G Mode: Report saved locally on phone storage. Will sync when online.");
        return;
    }

    await sendReportToServer(report);
    fetchBackendData();
    alert("✅ Geo-tagged report successfully sent to District Authorities!");
    document.getElementById("repLocation").value = "";
}

async function sendReportToServer(report) {
    await fetch(`${API_URL}/api/report`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(report)
    });
}

async function syncOfflineReports() {
    const cached = JSON.parse(localStorage.getItem("offline_reports") || "[]");
    if (cached.length === 0) return;

    for (const r of cached) {
        await sendReportToServer(r);
    }
    localStorage.removeItem("offline_reports");
    updateSyncBadge();
    alert(`✅ Network Restored! Auto-synced ${cached.length} cached offline report(s) to backend.`);
    fetchBackendData();
}

function updateSyncBadge() {
    const cached = JSON.parse(localStorage.getItem("offline_reports") || "[]");
    const badge = document.getElementById("syncBadge");
    if (cached.length > 0) {
        badge.innerText = `${cached.length} Cached Reports`;
        badge.classList.remove("hidden");
    } else {
        badge.classList.add("hidden");
    }
}

// Auto-poll backend every 5 seconds
window.onload = function() {
    fetchBackendData();
    setInterval(fetchBackendData, 5000);
};