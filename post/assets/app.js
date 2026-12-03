// Visitor screen for the 2팀 posture monitor.
// The board pushes one "state" message per analysed frame (about 1 per second)
// through the App Lab WebUI brick; this page only draws it.
(function () {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const TITLES = {
    good: "바른 자세예요", turtle: "목이 앞으로 나왔어요", forward: "상체가 앞으로 기울었어요",
    side_body: "몸이 옆으로 기울었어요", side_head: "고개가 옆으로 기울었어요",
    turned: "옆을 보고 있어요", occluded: "잠깐 판정을 멈췄어요", calibrating: "기준 자세를 재고 있어요",
    ready: "기준 자세를 저장했어요", empty: "의자에 앉아 보세요", error: "카메라를 확인하고 있어요",
    silent: "기록 중 · 알림 꺼짐",
  };
  const WARN = new Set(["turtle", "forward", "side_body", "side_head"]);
  const HISTORY_SPAN = 180;

  let ui = null;
  let connected = false;
  let history = [];
  let lastAlert = false;
  let soundOn = false;
  let audio = null;
  let lastStateAt = 0;

  // ------------------------------------------------------------ connection
  function setConn(on, text) {
    connected = on;
    const c = byId("conn");
    c.textContent = text || (on ? "연결됨" : "연결 끊김");
    c.className = "chip " + (on ? "on" : "off");
  }

  function startSocket() {
    if (typeof io === "undefined" || typeof WebUI === "undefined") return false;
    try {
      ui = new WebUI({ reconnection: true, reconnectionDelay: 1000 });
      ui.on_connect(() => setConn(true));
      ui.on_disconnect(() => setConn(false));
      ui.on_message("state", (s) => render(s));
      ui.on_message("history", (h) => { if (h && Array.isArray(h.items)) { history = h.items; drawTimeline(); } });
      ui.on_message("recalibrate_response", () => flashButton("다시 잡는 중… 바르게 앉아 주세요"));
      return true;
    } catch (e) {
      console.log("socket failed", e);
      return false;
    }
  }

  // Fallback when the WebSocket cannot connect: ask for the state now and then.
  async function poll() {
    if (connected && Date.now() - lastStateAt < 4000) return;
    try {
      const r = await fetch("/api/state", { cache: "no-store" });
      if (r.ok) { render(await r.json()); if (!connected) setConn(false, "느린 연결"); }
    } catch (e) { /* board not reachable: keep the last picture */ }
  }

  // ------------------------------------------------------------ drawing
  function heroClass(s) {
    if (s.kind === "silent") return "k-silent";
    if (s.alert_on) return "k-alert";
    if (WARN.has(s.kind)) return "k-warn";
    if (s.kind === "good" || s.kind === "ready") return "k-good";
    if (s.kind === "calibrating" || s.kind === "occluded" || s.kind === "turned") return "k-info";
    return "k-" + (s.kind || "empty");
  }

  function setLeds(level) {
    const r = byId("led-r"), y = byId("led-y"), g = byId("led-g");
    [r, y, g].forEach((e) => (e.className = ""));
    if (level === 1) g.className = "on-g";
    else if (level === 2) y.className = "on-y";
    else if (level === 3) r.className = "on-r blink";
    else if (level === 4) g.className = "on-g blink";
  }

  function mmss(sec) {
    if (sec === null || sec === undefined) return "–";
    sec = Math.max(0, Math.round(sec));
    const m = Math.floor(sec / 60), s = sec % 60;
    return m + ":" + String(s).padStart(2, "0");
  }

  function render(s) {
    if (!s || typeof s !== "object") return;
    lastStateAt = Date.now();
    window.__lastPostureState = s;
    if (window.Avatar3D) { try { window.Avatar3D.update(s); } catch (e) { console.log("3D", e); } }
    const kind = s.kind || "empty";
    byId("hero").className = "card hero " + heroClass(s);
    byId("title").textContent = s.alert_on ? "빨간불! " + (TITLES[kind] || "") : (TITLES[kind] || s.status || "");
    byId("hint").textContent = s.hint || "";
    setLeds(s.alert_enabled === false ? 0 : s.led);

    // progress: calibration seconds, or seconds until the red light
    const meter = byId("meter"), fill = byId("meter-fill"), mt = byId("meter-text");
    let pct = null, text = "";
    if (kind === "calibrating" && s.calib) {
      pct = 100 * Math.min(1, s.calib.elapsed / s.calib.duration);
      text = "바르게 앉아 주세요 · " + Math.min(s.calib.elapsed, s.calib.duration).toFixed(0) + " / " + s.calib.duration.toFixed(0) + "초";
    } else if (s.alert_on) {
      pct = 100; text = "바른 자세로 돌아오면 바로 초록불로 바뀌어요";
    } else if ((WARN.has(kind) || kind === "turned") && s.hold_sec) {
      pct = 100 * Math.min(1, (s.bad_sec || 0) / s.hold_sec);
      text = "빨간불까지 " + Math.max(0, s.hold_sec - (s.bad_sec || 0)).toFixed(1) + "초";
    }
    meter.classList.toggle("hidden", pct === null);
    if (pct !== null) { fill.style.width = pct.toFixed(0) + "%"; meter.setAttribute("aria-valuenow", pct.toFixed(0)); }
    mt.textContent = text;

    const notice = byId("notice");
    notice.textContent = s.notice || "";
    notice.classList.toggle("hidden", !s.notice);

    if (s.aspect) aspect = s.aspect;
    drawGauges(s.gauges);
    drawStats(s.stats, s.distance_mm);
    drawPose(s.base_pose, s.pose, s.alert_on ? "#EF5A5A" : WARN.has(kind) ? "#F5B841" : "#FFFFFF");

    if (typeof s.t === "number") {
      history.push([s.t, kind, s.led || 0]);
      while (history.length && s.t - history[0][0] > HISTORY_SPAN) history.shift();
      drawTimeline();
    }
    if (s.alert_on && !lastAlert) alarm();
    lastAlert = !!s.alert_on;
    if (s.rules) byId("foot").textContent = "카메라 영상은 저장하거나 보내지 않아요. 점(관절 위치)만 씁니다. · 판정 규칙 " + s.rules + " · 분석 " + (s.fps || 0).toFixed(1) + "회/초";
  }

  function drawGauges(g) {
    document.querySelectorAll(".gauge").forEach((row) => {
      const v = g ? g[row.dataset.key] : null;
      const fill = row.querySelector(".fill"), label = row.querySelector("b");
      if (v === null || v === undefined) { fill.style.width = "0%"; label.textContent = "–"; return; }
      fill.style.width = (100 * Math.min(v, 1.5) / 1.5).toFixed(1) + "%";
      fill.style.background = v >= 1 ? "#EF5A5A" : v >= 0.7 ? "#F5B841" : "#34C38F";
      label.textContent = Math.round(v * 100) + "%";
    });
  }

  function drawStats(st, dist) {
    byId("s-seated").textContent = st ? mmss(st.seated_sec) : "–";
    byId("s-good").textContent = st && st.good_pct !== null && st.good_pct !== undefined ? st.good_pct + "%" : "–";
    byId("s-alerts").textContent = st ? String(st.alerts) : "–";
    byId("s-streak").textContent = st ? mmss(st.best_streak_sec) : "–";
    byId("distance").textContent = dist ? "화면까지 거리 " + Math.round(dist / 10) + "cm (레이저)" : "";
  }

  function color(kind, led) {
    if (led === 3) return "#EF5A5A";
    if (WARN.has(kind)) return "#F5B841";
    if (kind === "good" || kind === "ready") return "#34C38F";
    if (kind === "calibrating") return "#5B8DEF";
    if (kind === "occluded" || kind === "turned") return "#6B7B8F";
    return "#1B2836";
  }

  function drawTimeline() {
    const el = byId("timeline");
    const frag = document.createDocumentFragment();
    history.forEach(([, kind, led]) => {
      const i = document.createElement("i");
      i.style.background = color(kind, led);
      frag.appendChild(i);
    });
    el.replaceChildren(frag);
  }

  // Stick figure, mirrored like a mirror. Both poses share one scale, set by
  // the calibrated shoulders, so a head pushed forward looks bigger.
  let aspect = 0.75;                                             // frame height / width (640x480)
  function drawPose(base, now, nowColor) {
    const cv = byId("pose"), ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const ref = base || now;
    if (!ref) {
      ctx.fillStyle = "#93A3B8"; ctx.font = "16px sans-serif"; ctx.textAlign = "center";
      ctx.fillText("사람이 보이면 여기에 그려져요", W / 2, H / 2);
      return;
    }
    const sh = ref.ls && ref.rs ? ref : null;
    const cx = sh ? (sh.ls[0] + sh.rs[0]) / 2 : (ref.nose ? ref.nose[0] : 0.5);
    const cy = sh ? (sh.ls[1] + sh.rs[1]) / 2 : 0.6;
    const span = sh ? Math.max(0.05, Math.abs(sh.ls[0] - sh.rs[0])) : 0.3;
    const k = (W * 0.5) / span;                                   // shoulders = half the canvas
    // points are 0-1 of the frame width/height: same pixel scale on both axes
    const P = (p) => [W / 2 - (p[0] - cx) * k, H * 0.78 + (p[1] - cy) * k * aspect];

    function figure(pose, stroke, dashed, width) {
      if (!pose) return;
      ctx.save();
      ctx.strokeStyle = stroke; ctx.fillStyle = stroke; ctx.lineWidth = width; ctx.lineCap = "round";
      ctx.setLineDash(dashed ? [8, 6] : []);
      const line = (a, b) => { if (pose[a] && pose[b]) { const p = P(pose[a]), q = P(pose[b]); ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); } };
      line("ls", "rs"); line("ls", "lel"); line("lel", "lw"); line("rs", "rel"); line("rel", "rw");
      const headPts = ["nose", "le", "re", "lea", "rea"].filter((n) => pose[n]).map((n) => P(pose[n]));
      if (headPts.length) {
        const hx = headPts.reduce((a, p) => a + p[0], 0) / headPts.length;
        const hy = headPts.reduce((a, p) => a + p[1], 0) / headPts.length;
        let r = 0;
        if (pose.lea && pose.rea) r = Math.abs(P(pose.lea)[0] - P(pose.rea)[0]) * 0.62;
        else if (pose.le && pose.re) r = Math.abs(P(pose.le)[0] - P(pose.re)[0]) * 1.4;
        r = Math.max(14, r || 30);
        if (pose.ls && pose.rs) {                                   // neck: shoulder centre -> chin
          const m = P([(pose.ls[0] + pose.rs[0]) / 2, (pose.ls[1] + pose.rs[1]) / 2]);
          ctx.beginPath(); ctx.moveTo(m[0], m[1]); ctx.lineTo(hx, hy + r); ctx.stroke();
        }
        ctx.beginPath(); ctx.arc(hx, hy, r, 0, Math.PI * 2); ctx.stroke();
        ["le", "re"].forEach((n) => { if (pose[n]) { const p = P(pose[n]); ctx.beginPath(); ctx.arc(p[0], p[1], 3, 0, Math.PI * 2); ctx.fill(); } });
      }
      ctx.restore();
    }
    figure(base, "#34C38F", true, 3);
    figure(now, nowColor, false, 4);
  }

  // ------------------------------------------------------------ sound, buttons
  function alarm() {
    if (navigator.vibrate) { try { navigator.vibrate([250, 120, 250]); } catch (e) { /* not allowed */ } }
    if (!soundOn || !audio) return;
    const t0 = audio.currentTime;
    [0, 0.25].forEach((dt, i) => {
      const o = audio.createOscillator(), g = audio.createGain();
      o.type = "sine"; o.frequency.value = i ? 660 : 880;
      g.gain.setValueAtTime(0.0001, t0 + dt);
      g.gain.exponentialRampToValueAtTime(0.3, t0 + dt + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dt + 0.2);
      o.connect(g).connect(audio.destination);
      o.start(t0 + dt); o.stop(t0 + dt + 0.22);
    });
  }

  byId("sound").addEventListener("click", () => {
    soundOn = !soundOn;
    if (soundOn && !audio) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) audio = new AC();
    }
    if (audio && audio.state === "suspended") audio.resume();
    byId("sound").setAttribute("aria-pressed", String(soundOn));
    byId("sound").textContent = soundOn ? "소리 켜짐" : "소리 꺼짐";
  });

  let confirmTimer = null;
  function flashButton(text) {
    const b = byId("recal");
    b.textContent = text; b.classList.remove("confirm");
    clearTimeout(confirmTimer);
    confirmTimer = setTimeout(() => { b.textContent = "기준 자세 다시 잡기"; }, 4000);
  }
  byId("recal").addEventListener("click", () => {
    const b = byId("recal");
    if (!b.classList.contains("confirm")) {          // two taps, so a passer-by cannot reset it by accident
      b.classList.add("confirm");
      b.textContent = "한 번 더 누르면 다시 잡아요";
      clearTimeout(confirmTimer);
      confirmTimer = setTimeout(() => { b.classList.remove("confirm"); b.textContent = "기준 자세 다시 잡기"; }, 3000);
      return;
    }
    if (ui && connected) { ui.send_message("recalibrate", {}); flashButton("요청을 보냈어요"); }
    else flashButton("연결이 끊겨 보낼 수 없어요");
  });

  // ------------------------------------------------------------ start
  drawPose(null, null);
  if (!startSocket()) setConn(false, "실시간 연결 없음");
  setInterval(poll, 1500);
})();
