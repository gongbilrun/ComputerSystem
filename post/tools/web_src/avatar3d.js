// 3D upper-body figure for the visitor screen.
//
// The board sends state.pose3d (python/pose3d.py) about once a second: joint
// angles relative to the calibrated upright posture. This file poses a simple
// mannequin with them, eases between updates, and lets the visitor turn the
// figure around (drag), zoom (wheel / pinch) and jump to front / side / top.
//
// Build (only when this file changes; the board serves the bundle):
//   npx esbuild tools/web_src/avatar3d.js --bundle --minify --format=iife \
//       --outfile=assets/avatar3d.bundle.js
//
// The figure is NOT mirrored: seen from the front, the person's LEFT is on
// the viewer's right, as when facing someone (12-03: the mirror view read
// as left/right swapped).
//
// state.laser (python/laser_tracker.py) adds the tracking laser: the sensor
// on its pan servo at the side of the monitor, turned to the angle the MCU
// reports, its beam and its ~25 deg cone. Board coordinates are mm seen from
// the camera (x + = the person's left, z + = toward the person).
import {
  WebGLRenderer, Scene, PerspectiveCamera, Group, Mesh, MeshStandardMaterial, MeshBasicMaterial,
  SphereGeometry, CapsuleGeometry, CylinderGeometry, BoxGeometry, ConeGeometry, CircleGeometry,
  RingGeometry, HemisphereLight, DirectionalLight, Vector3, Quaternion, Color, MathUtils,
} from "three";

const CONE_HALF = 12.5;          // VL53L0X field of view: ~25 deg cone
const HEAD_Y = 0.68;             // figure's head centre height (upright)
const LASER_COLORS = { track: 0xff4d4d, hold: 0xff4d4d, search: 0xffb020, park: 0x8796a8, mismatch: 0xff8a3d };

const LEFT = 1;                  // person's left = +x (facing view, not a mirror)
const COLORS = {
  body: 0xc9d3df, good: 0x34c38f, warn: 0xf5b841, alert: 0xef5a5a, info: 0x5b8def, idle: 0x6b7b8f,
  ghost: 0x34c38f, props: 0x3a4a5e,
};
const WARN = new Set(["turtle", "forward", "side_body", "side_head"]);
// which part to colour for each warning
const PART = { turtle: "neck", forward: "torso", side_body: "torso", side_head: "head" };

// body measures (m), hips at the origin
const M = {
  torso: 0.46, chestW: 0.17, shoulder: 0.19, neck: 0.10, headR: 0.095,
  upper: 0.27, fore: 0.25, c7: 0.49,
};

const deg = MathUtils.degToRad;

function mat(color, opts = {}) {
  return new MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.05, ...opts });
}

// ------------------------------------------------------------------ one figure
class Figure {
  constructor(ghost = false) {
    this.ghost = ghost;
    const m = ghost
      ? () => new MeshBasicMaterial({ color: COLORS.ghost, transparent: true, opacity: 0.16, depthWrite: false })
      : () => mat(COLORS.body);
    this.mats = { torso: m(), neck: m(), head: m(), arms: m(), legs: m() };
    this.root = new Group();

    // torso (rotates about the hips)
    this.torso = new Group();
    this.root.add(this.torso);
    const pelvis = new Mesh(new SphereGeometry(0.13, 24, 16), this.mats.torso);
    pelvis.scale.set(1.25, 0.7, 0.9);
    const trunk = new Mesh(new CapsuleGeometry(M.chestW * 0.62, M.torso - 0.16, 8, 24), this.mats.torso);
    trunk.position.y = M.torso / 2 + 0.02;
    trunk.scale.set(1.45, 1, 0.78);
    this.torso.add(pelvis, trunk);
    for (const side of [LEFT, -LEFT]) {
      const j = new Mesh(new SphereGeometry(0.058, 20, 14), this.mats.torso);
      j.position.set(side * M.shoulder, M.torso, 0);
      this.torso.add(j);
    }

    // seated legs (static): thighs forward on the seat, shins down
    for (const side of ghost ? [] : [LEFT, -LEFT]) {
      const thigh = new Mesh(new CapsuleGeometry(0.062, 0.34, 6, 16), this.mats.legs);
      thigh.rotation.x = Math.PI / 2;
      thigh.position.set(side * 0.1, -0.02, 0.2);
      const shin = new Mesh(new CapsuleGeometry(0.05, 0.34, 6, 16), this.mats.legs);
      shin.position.set(side * 0.1, -0.24, 0.4);
      this.root.add(thigh, shin);
    }

    // neck: drawn between C7 (fixed on the torso) and C1 (moves with a turtle neck)
    this.neck = new Mesh(new CylinderGeometry(0.042, 0.05, 1, 16), this.mats.neck);
    this.torso.add(this.neck);
    this.c7 = new Vector3(0, M.c7, -0.01);

    // head (rotates about C1)
    this.head = new Group();
    this.torso.add(this.head);
    const skull = new Mesh(new SphereGeometry(M.headR, 32, 24), this.mats.head);
    skull.scale.set(0.92, 1.12, 1.0);
    skull.position.set(0, 0.095, 0.0);
    const nose = new Mesh(new ConeGeometry(0.02, 0.05, 12), this.mats.head);
    nose.rotation.x = Math.PI / 2;
    nose.position.set(0, 0.075, M.headR * 0.98);
    this.head.add(skull, nose);
    if (!ghost) {
      const eyeMat = new MeshBasicMaterial({ color: 0x17202a });
      for (const side of [LEFT, -LEFT]) {
        const e = new Mesh(new SphereGeometry(0.012, 10, 8), eyeMat);
        e.position.set(side * 0.035, 0.11, M.headR * 0.9);
        const ear = new Mesh(new SphereGeometry(0.022, 12, 8), this.mats.head);
        ear.scale.set(0.5, 1, 0.8);
        ear.position.set(side * M.headR * 0.92, 0.09, -0.005);
        this.head.add(e, ear);
      }
    }

    // arms: shoulder -> elbow -> wrist, posed by direction vectors
    this.arms = {};
    for (const [name, side] of [["left", LEFT], ["right", -LEFT]]) {
      const upper = new Mesh(new CapsuleGeometry(0.04, M.upper - 0.06, 6, 16), this.mats.arms);
      const fore = new Mesh(new CapsuleGeometry(0.034, M.fore - 0.05, 6, 16), this.mats.arms);
      const hand = new Mesh(new SphereGeometry(0.042, 14, 10), this.mats.arms);
      hand.scale.set(0.8, 1, 0.55);
      this.torso.add(upper, fore, hand);
      this.arms[name] = { side, upper, fore, hand };
    }
  }

  setColors(kind, alert) {
    if (this.ghost) return;
    const good = kind === "good" || kind === "ready";
    const info = kind === "calibrating" || kind === "occluded" || kind === "turned";
    const base = new Color(good ? 0xbfe8d6 : info ? 0xc8d6f2 : COLORS.body);
    for (const m of Object.values(this.mats)) m.color.copy(base);
    if (WARN.has(kind)) {
      const hot = new Color(alert ? COLORS.alert : COLORS.warn);
      this.mats[PART[kind]].color.copy(hot);
      if (kind === "turtle") this.mats.head.color.copy(hot);
    }
  }

  // p: eased pose (all numbers)
  apply(p) {
    this.torso.rotation.set(deg(p.body_pitch), 0, deg(-LEFT * p.body_roll));

    // C1 sits above C7; a turtle neck slides it forward and a little down
    const fwd = p.neck_fwd / 1000;
    const c1 = new Vector3(LEFT * (p.head_shift / 1000), M.c7 + M.neck - 0.25 * Math.max(0, fwd), 0.01 + fwd);
    this.head.position.copy(c1);
    // + yaw turns the nose toward the person's left; + roll lowers the left side
    this.head.rotation.set(deg(p.head_pitch - p.body_pitch), deg(LEFT * p.head_yaw),
                           deg(-LEFT * (p.head_roll - p.body_roll)), "YXZ");
    placeBetween(this.neck, this.c7, c1);

    for (const name of ["left", "right"]) {
      const a = this.arms[name];
      const s = new Vector3(a.side * M.shoulder, M.torso - 0.01, 0);
      let dU, dF;
      const arm = p.arms[name];
      if (arm && arm.face) {              // hand on the cheek: two-bone reach to the face
        const cheek = new Vector3(a.side * 0.055, 0.07, 0.085).applyEuler(this.head.rotation).add(this.head.position);
        const [e, w] = reach(s, cheek, M.upper, M.fore, new Vector3(a.side * 0.5, -1, 0.4));
        placeBetween(a.upper, s, e, true);
        placeBetween(a.fore, e, w, true);
        a.hand.position.copy(w);
        a.hand.quaternion.copy(a.fore.quaternion);
        continue;
      }
      if (arm) {                         // raised / hand at the face: front-plane angles
        dU = new Vector3(a.side * Math.sin(deg(arm.upper)), -Math.cos(deg(arm.upper)), 0.12).normalize();
        dF = new Vector3(a.side * Math.sin(deg(arm.fore)), -Math.cos(deg(arm.fore)), arm.face ? 0.55 : 0.12).normalize();
      } else {                           // resting: hands forward on the desk
        dU = new Vector3(a.side * 0.12, -0.93, 0.34).normalize();
        dF = new Vector3(-a.side * 0.12, -0.08, 1).normalize();
      }
      const e = s.clone().addScaledVector(dU, M.upper);
      const w = e.clone().addScaledVector(dF, M.fore);
      placeBetween(a.upper, s, e, true);
      placeBetween(a.fore, e, w, true);
      a.hand.position.copy(w.clone().addScaledVector(dF, 0.035));
      a.hand.quaternion.copy(a.fore.quaternion);
    }
  }
}

const UP = new Vector3(0, 1, 0);
// shoulder s reaches for target t with bone lengths a, b; the elbow bends toward pole
function reach(s, t, a, b, pole) {
  const d = new Vector3().subVectors(t, s);
  const len = MathUtils.clamp(d.length(), 0.05, a + b - 1e-3);
  const dir = d.clone().normalize();
  const x = (a * a - b * b + len * len) / (2 * len);          // along dir to the elbow's foot
  const h = Math.sqrt(Math.max(0, a * a - x * x));
  const side = pole.clone().sub(dir.clone().multiplyScalar(pole.dot(dir))).normalize();
  const e = s.clone().addScaledVector(dir, x).addScaledVector(side, h);
  const w = s.clone().addScaledVector(dir, len);
  return [e, w];
}
function placeBetween(mesh, a, b, capsule = false) {
  const d = new Vector3().subVectors(b, a);
  const len = Math.max(1e-3, d.length());
  mesh.position.copy(a).addScaledVector(d, 0.5);
  mesh.quaternion.copy(new Quaternion().setFromUnitVectors(UP, d.clone().normalize()));
  if (!capsule) mesh.scale.set(1, len, 1);
}

// ------------------------------------------------------------------ scene
const ZERO = { body_pitch: 0, body_roll: 0, neck_fwd: 0, head_pitch: 0, head_roll: 0, head_yaw: 0, head_shift: 0 };
const KEYS = Object.keys(ZERO);

function start(container) {
  let renderer;
  try {
    renderer = new WebGLRenderer({ antialias: true, alpha: true });
  } catch (e) {
    return null;                                     // no WebGL: the 2D drawing stays
  }
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  container.appendChild(renderer.domElement);
  renderer.domElement.style.touchAction = "none";

  const scene = new Scene();
  const camera = new PerspectiveCamera(35, 1, 0.05, 20);
  scene.add(new HemisphereLight(0xffffff, 0x223344, 1.6));
  const sun = new DirectionalLight(0xffffff, 1.6);
  sun.position.set(1.5, 2.5, 2);
  scene.add(sun);

  // floor ring and props (chair behind, desk + monitor in front)
  const floor = new Mesh(new CircleGeometry(0.75, 64), new MeshBasicMaterial({ color: 0x1b2836 }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = -0.47;
  const ring = new Mesh(new RingGeometry(0.73, 0.75, 64), new MeshBasicMaterial({ color: 0x2c3a4b }));
  ring.rotation.x = -Math.PI / 2; ring.position.y = -0.469;
  scene.add(floor, ring);
  const propMat = mat(COLORS.props, { transparent: true, opacity: 0.9 });
  const backMat = mat(COLORS.props, { transparent: true, opacity: 0.9 });
  const seat = new Mesh(new BoxGeometry(0.46, 0.05, 0.44), propMat);
  seat.position.set(0, -0.1, -0.02);
  const back = new Mesh(new BoxGeometry(0.42, 0.5, 0.04), backMat);
  back.position.set(0, 0.22, -0.2);
  const leg = new Mesh(new CylinderGeometry(0.025, 0.025, 0.34, 10), propMat);
  leg.position.set(0, -0.3, -0.02);
  const front = new Group();
  const frontMat = mat(COLORS.props, { transparent: true, opacity: 0.9 });
  const desk = new Mesh(new BoxGeometry(0.9, 0.03, 0.36), frontMat);
  desk.position.set(0, 0.22, 0.5);
  const monitor = new Mesh(new BoxGeometry(0.46, 0.28, 0.02), frontMat);
  monitor.position.set(0, 0.62, 0.66);
  const stand = new Mesh(new BoxGeometry(0.04, 0.24, 0.02), frontMat);
  stand.position.set(0, 0.36, 0.67);
  const cam = new Mesh(new BoxGeometry(0.07, 0.03, 0.03), mat(0x111820));
  cam.position.set(0, 0.775, 0.65);
  front.add(desk, monitor, stand, cam);
  scene.add(seat, back, leg, front);
  // monitor plane: head centre + calibrated depth (moves only when a new baseline is set)
  let monitorZ = 0.66;
  function placeFront(z) {
    monitorZ = z;
    desk.position.z = z - 0.16; monitor.position.z = z; stand.position.z = z + 0.01; cam.position.z = z - 0.01;
  }

  // ---- tracking laser: bracket, servo, sensor on the horn, beam and cone
  const rig = new Group();
  rig.visible = false;
  scene.add(rig);
  const metalMat = mat(0x5d6b7c);
  const arm = new Mesh(new BoxGeometry(1, 0.012, 0.03), metalMat);        // monitor edge -> sensor
  const servoBody = new Mesh(new BoxGeometry(0.036, 0.04, 0.03), mat(0x2f6fd6));
  servoBody.position.y = -0.03;
  const pivot = new Group();                                                // turns with the servo
  const horn = new Mesh(new CylinderGeometry(0.008, 0.008, 0.012, 12), mat(0xf2f2f2));
  horn.position.y = -0.006;
  const board = new Mesh(new BoxGeometry(0.03, 0.022, 0.005), mat(0x6b2fa3));
  board.position.set(0, 0.008, -0.004);
  const lens = new Mesh(new CircleGeometry(0.004, 12), new MeshBasicMaterial({ color: 0x0b0b0b }));
  lens.rotation.y = Math.PI; lens.position.set(0, 0.008, -0.0068);
  const beamMat = new MeshBasicMaterial({ color: LASER_COLORS.track, transparent: true, opacity: 0.85 });
  const beam = new Mesh(new CylinderGeometry(0.0035, 0.0035, 1, 8), beamMat);
  beam.rotation.x = -Math.PI / 2;
  const coneMat = new MeshBasicMaterial({ color: LASER_COLORS.track, transparent: true, opacity: 0.07,
                                          depthWrite: false, side: 2 });
  const cone = new Mesh(new ConeGeometry(Math.tan(deg(CONE_HALF)), 1, 32, 1, true), coneMat);
  cone.rotation.x = Math.PI / 2;
  const dot = new Mesh(new SphereGeometry(0.014, 12, 10), new MeshBasicMaterial({ color: LASER_COLORS.track }));
  pivot.add(horn, board, lens, beam, cone, dot);
  rig.add(arm, servoBody, pivot);
  const laserCur = { beam: 0 }, laserTgt = { beam: 0 };
  let laser = null;

  // beam direction in figure space for a board bearing (deg, + = person's left)
  const beamDir = (b) => new Vector3(LEFT * Math.sin(deg(b)), 0, -Math.cos(deg(b)));
  const headWorld = new Vector3();
  function poseLaser() {
    if (!laser) { rig.visible = false; return; }
    rig.visible = true;
    const realX = (laser.side === "left" ? 1 : -1) * (laser.offset_mm || 300);   // board x: + = person's left
    const sx = LEFT * realX / 1000;
    const sz = monitorZ - (laser.forward_mm || 0) / 1000;
    rig.position.set(sx, HEAD_Y, sz);
    const edge = 0.24 * Math.sign(sx);                                       // monitor edge
    arm.scale.x = Math.max(0.01, Math.abs(sx - edge));
    arm.position.set((edge - sx) / 2, -0.055, 0.0);
    pivot.rotation.y = deg(-LEFT * laserCur.beam);
    const mode = laser.status === "mismatch" ? "mismatch" : (laser.mode || "park");
    const color = LASER_COLORS[mode] || LASER_COLORS.park;
    beamMat.color.setHex(color); coneMat.color.setHex(color); dot.material.color.setHex(color);
    const locked = (laser.mode === "track" || laser.mode === "hold") && laser.raw_mm;
    // beam length: to the figure's head along the beam when the laser is on
    // the head; the raw reading otherwise; short when parked
    let len = 0.25;
    if (locked && laser.status === "ok" && fig.root.visible) {
      fig.head.getWorldPosition(headWorld); headWorld.y += 0.095;
      const rel = headWorld.clone().sub(rig.position);
      len = Math.max(0.15, rel.dot(beamDir(laserCur.beam)) - 0.07);
    } else if (laser.raw_mm) {
      len = Math.min(1.6, laser.raw_mm / 1000);
    }
    beam.scale.y = len; beam.position.set(0, 0.008, -len / 2);
    beam.visible = laser.mode !== "park";
    dot.visible = !!locked;
    dot.position.set(0, 0.008, -len);
    const coneLen = Math.max(0.25, len + 0.08);
    cone.scale.set(coneLen, coneLen, coneLen);
    cone.position.set(0, 0.008, -coneLen / 2);
    cone.visible = laser.mode !== "park";
  }

  const ghost = new Figure(true);
  const fig = new Figure(false);
  scene.add(ghost.root, fig.root);
  ghost.apply({ ...ZERO, arms: { left: null, right: null } });

  // ---------------------------------------------------------------- view
  const view = { yaw: deg(55), pitch: deg(14), dist: 2.45, auto: false };
  const target = new Vector3(0, 0.2, 0.12);
  const goal = { yaw: view.yaw, pitch: view.pitch };
  let snapping = false;
  function placeCamera() {
    // with the laser shown, look between the figure and the monitor so both fit
    target.z = rig.visible ? 0.12 + Math.max(0, monitorZ - 0.5) * 0.45 : 0.12;
    camera.position.set(
      target.x + view.dist * Math.cos(view.pitch) * Math.sin(view.yaw),
      target.y + view.dist * Math.sin(view.pitch),
      target.z + view.dist * Math.cos(view.pitch) * Math.cos(view.yaw));
    camera.lookAt(target);
    // fade the desk and monitor when they stand between camera and figure
    const facing = Math.cos(view.yaw) * Math.cos(view.pitch);
    frontMat.opacity = MathUtils.clamp(1.05 - Math.max(0, facing) * 1.1, 0.12, 0.9);
    frontMat.depthWrite = frontMat.opacity > 0.5;
    backMat.opacity = MathUtils.clamp(1.05 - Math.max(0, -facing) * 1.3, 0.15, 0.9);   // chair back, seen from behind
    backMat.depthWrite = backMat.opacity > 0.5;
  }

  const pointers = new Map();
  let pinch0 = 0, dist0 = view.dist;
  const el = renderer.domElement;
  el.addEventListener("pointerdown", (e) => {
    el.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, [e.clientX, e.clientY]);
    view.auto = false; snapping = false; api.onUserMove && api.onUserMove();
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinch0 = Math.hypot(a[0] - b[0], a[1] - b[1]); dist0 = view.dist;
    }
  });
  el.addEventListener("pointermove", (e) => {
    if (!pointers.has(e.pointerId)) return;
    const prev = pointers.get(e.pointerId);
    pointers.set(e.pointerId, [e.clientX, e.clientY]);
    if (pointers.size === 1) {
      view.yaw -= (e.clientX - prev[0]) * 0.012;
      view.pitch = MathUtils.clamp(view.pitch + (e.clientY - prev[1]) * 0.008, deg(-8), deg(80));
    } else if (pointers.size === 2 && pinch0) {
      const [a, b] = [...pointers.values()];
      const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      view.dist = MathUtils.clamp(dist0 * pinch0 / Math.max(10, d), 1.2, 4);
    }
  });
  const up = (e) => { pointers.delete(e.pointerId); if (pointers.size < 2) pinch0 = 0; };
  el.addEventListener("pointerup", up);
  el.addEventListener("pointercancel", up);
  el.addEventListener("wheel", (e) => {
    e.preventDefault();
    view.dist = MathUtils.clamp(view.dist * (1 + Math.sign(e.deltaY) * 0.08), 1.2, 4);
  }, { passive: false });

  function resize() {
    const w = container.clientWidth || 300, h = container.clientHeight || 300;
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(container);
  resize();

  // ---------------------------------------------------------------- pose easing
  const cur = { ...ZERO }, tgt = { ...ZERO };
  const curArms = { left: null, right: null };
  let kind = "empty", alert = false, seen = false;
  let last = performance.now();
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    const k = 1 - Math.exp(-dt * 5);                  // ~0.6 s to settle: smooth at 1 update/s
    for (const key of KEYS) cur[key] += (tgt[key] - cur[key]) * k;
    if (view.auto) view.yaw += dt * 0.6;
    if (snapping) {
      let dy = ((goal.yaw - view.yaw + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
      view.yaw += dy * Math.min(1, dt * 6);
      view.pitch += (goal.pitch - view.pitch) * Math.min(1, dt * 6);
      if (Math.abs(dy) < 0.002 && Math.abs(goal.pitch - view.pitch) < 0.002) snapping = false;
    }
    fig.root.visible = seen;
    fig.apply({ ...cur, arms: curArms });
    laserCur.beam += (laserTgt.beam - laserCur.beam) * (1 - Math.exp(-dt * 8));
    poseLaser();
    placeCamera();
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  const api = {
    update(s) {
      kind = s.kind || "empty"; alert = !!s.alert_on;
      const p = s.pose3d;
      seen = !!p;
      if (p) {
        for (const key of KEYS) if (typeof p[key] === "number") tgt[key] = p[key];
        if (p.arms) { curArms.left = p.arms.left || null; curArms.right = p.arms.right || null; }
      }
      fig.setColors(kind, alert);
      ghost.root.visible = api.showGhost && !!s.base_pose;
      laser = s.laser || null;
      if (laser && typeof laser.beam_deg === "number") laserTgt.beam = laser.beam_deg;
      if (s.laser_base_mm) placeFront(MathUtils.clamp(0.01 + (s.laser_base_mm + 80) / 1000, 0.6, 0.95));
      return { ...tgt };
    },
    view(name) {
      const v = { front: [0, 8], side: [90, 6], top: [35, 72], three: [55, 12] }[name];
      if (!v) return;
      view.auto = false; snapping = true; goal.yaw = deg(v[0]); goal.pitch = deg(v[1]);
    },
    toggleAuto() { view.auto = !view.auto; snapping = false; return view.auto; },
    showGhost: true,
    onUserMove: null,
  };
  return api;
}

// ------------------------------------------------------------------ page glue
function readout(p) {
  if (!p) return "";
  const parts = [];
  if (p.neck_fwd >= 20) parts.push(`목 ${(p.neck_fwd / 10).toFixed(1)}cm 앞으로`);
  const hp = p.head_pitch - p.body_pitch;
  if (hp >= 8) parts.push(`고개 ${hp.toFixed(0)}° 숙임`);
  if (p.body_pitch >= 5) parts.push(`상체 ${p.body_pitch.toFixed(0)}° 숙임`);
  if (Math.abs(p.body_roll) >= 2.5) parts.push(`몸 ${Math.abs(p.body_roll).toFixed(0)}° ${p.body_roll > 0 ? "왼쪽" : "오른쪽"}으로`);
  if (Math.abs(p.head_roll - p.body_roll) >= 6) parts.push(`고개 ${Math.abs(p.head_roll - p.body_roll).toFixed(0)}° 기울임`);
  if (Math.abs(p.head_yaw) >= 25) parts.push(`고개 ${Math.abs(p.head_yaw).toFixed(0)}° ${p.head_yaw > 0 ? "왼쪽" : "오른쪽"}으로 돌림`);
  return parts.length ? parts.join(" · ") : "기준 자세와 거의 같아요";
}

const MODE_TEXT = { park: "대기", search: "머리 찾는 중", track: "추적 중", hold: "추적 중 (고정)" };
function laserText(l) {
  if (!l) return "";
  let t = "레이저: " + (MODE_TEXT[l.mode] || l.mode);
  if (l.status === "mismatch") t += " · 머리가 아닌 곳을 보고 있어 이번 값은 버려요";
  else if ((l.mode === "track" || l.mode === "hold") && l.raw_mm) t += ` · 센서 값 ${(l.raw_mm / 10).toFixed(1)}cm`;
  if (typeof l.servo_deg === "number") t += ` · 서보 ${l.servo_deg.toFixed(0)}°`;
  return t;
}

function init() {
  const box = document.getElementById("avatar3d");
  if (!box) return;
  const api = start(box);
  const card = document.getElementById("avatar-card");
  if (!api) { if (card) card.classList.add("hidden"); return; }
  const out = document.getElementById("avatar-readout");
  const lout = document.getElementById("laser-readout");
  const autoBtn = document.getElementById("v-auto");
  document.querySelectorAll("[data-view]").forEach((b) =>
    b.addEventListener("click", () => { api.view(b.dataset.view); autoBtn && autoBtn.setAttribute("aria-pressed", "false"); }));
  if (autoBtn) autoBtn.addEventListener("click", () => autoBtn.setAttribute("aria-pressed", String(api.toggleAuto())));
  api.onUserMove = () => autoBtn && autoBtn.setAttribute("aria-pressed", "false");
  const ghostBtn = document.getElementById("v-ghost");
  if (ghostBtn) ghostBtn.addEventListener("click", () => {
    api.showGhost = !api.showGhost; ghostBtn.setAttribute("aria-pressed", String(api.showGhost));
  });
  window.Avatar3D = {
    update(s) {
      if (!s || typeof s !== "object") return;
      const pose = api.update(s);
      if (lout) { lout.textContent = laserText(s.laser); lout.classList.toggle("hidden", !s.laser); }
      if (out) {
        if (!s.pose3d) out.textContent = s.kind === "silent" ? "" : "사람이 보이면 3D로 보여 줘요";
        else if (s.kind === "calibrating") out.textContent = "기준 자세를 재는 중이에요";
        else if (s.kind === "occluded") out.textContent = "손·팔에 가려 마지막 자세를 보여 주고 있어요";
        else out.textContent = readout(pose);
      }
    },
  };
  if (window.__lastPostureState) window.Avatar3D.update(window.__lastPostureState);
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
else init();
