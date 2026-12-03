// ============================================================
// Laser head tracker: a "line tracer" for one ToF sensor on a pan servo.
//
// A line-following robot reads left / centre / right sensors, turns the
// readings into a position error (weighted centre of the line) and steers
// with a P controller; when every sensor is off the line it turns back
// toward the side where the line was last seen.
//
// Here the "line" is the head and the "floor" is whatever is behind it.
// One VL53L0X on a servo becomes three virtual sensors by probing
//   aim, aim - probe, aim + probe
// in turn. The VL53L0X reports a weighted average of everything in its
// ~25 deg cone, so the nearer a probe reads, the more of the head it sees:
//   score_i = exp(-(d_i - d_min) / score_mm)       (1 = most head)
//   error   = (score_R - score_L) / (score_L + score_C + score_R)
//   aim    += kp * error * probe                   (P control)
// The camera (Linux, ~1 frame/s) sends a set point. Until Linux has LEARNED
// how camera bearing maps to servo angle (python/laser_tracker.py AimModel:
// it watches where the laser actually finds the head), the set point is
// only a hint: searches sweep the servo's whole range and the camera never
// pulls the aim. Once learned ("trusted"), searches stay near the camera
// bearing and the camera pulls the aim back when the laser has locked onto
// something else (a hand, a shoulder, the wall). A wrong installation guess
// can therefore never drag the servo away from the head. When the head is
// lost the tracker sweeps once across the camera bearing, like a line
// robot's calibration sweep, and locks onto the nearest dip: the cone mixes
// the head with whatever is behind it, so absolute readings run long, but
// the head is always where the reading is lowest.
// Once steady it stops probing and only re-probes now and then, so the
// servo does not buzz all day. And like a real line robot it keeps going
// without the map: if the camera loses the head (face out of the picture)
// the laser keeps tracking on its own for a while; only a lost head with no
// camera parks the servo.
//
// Pure C, no Arduino calls: sketch.ino drives it on the board, and
// tools/sim compiles the very same file for the PC simulation.
// ============================================================
#ifndef POSTURE_TRACKER_H
#define POSTURE_TRACKER_H

#include <stdint.h>
#include <math.h>

#define TRK_PARK 0      // no camera set point: servo rests at its centre
#define TRK_SEARCH 1    // sweeping around the camera bearing for the head
#define TRK_TRACK 2     // locked, probing left / centre / right
#define TRK_HOLD 3      // locked and steady: centre readings only

#define TRK_FAR_MM 9999.0f

typedef struct {
  // ---------------- settings (tracker_defaults) ----------------
  float center_deg;          // servo angle of the mount direction
  float min_deg, max_deg;    // servo limits
  float probe_deg;           // half spacing of the three virtual sensors
  uint32_t settle_ms;        // after a move: servo travel + one full ToF integration
  float score_mm;            // how fast "head-ness" falls with extra distance
  float kp;                  // P gain (in units of probe_deg per unit error)
  float jump_mm;             // centre this much farther than the head = beam slid off
  float near_mm;             // this much nearer than the head = something in front
  float acquire_mm;          // search: accept a reading this close to the expected range ...
  float dip_mm;              // ... or any clear dip: this much nearer than the rest of the sweep
  float cam_pull;            // share of (camera - aim) applied per probe cycle
  float cam_gate_deg;        // farther than this from the camera = wrong target
  float search_step_deg;     // search sweep spacing
  float search_max_deg;      // search half width around the camera bearing
  float search_deg_mm;       // sweep score: mm added per degree away from the camera bearing
  float min_mm;              // nearer than this is the monitor, the desk or the bracket: never the head
  float excl_width_deg;      // half width of an excluded angle
  uint32_t target_timeout_ms;// no camera set point this long = laser on its own
  uint32_t laser_only_ms;    // ... for at most this long, then park
  int steady_cycles;         // this many small corrections in a row = HOLD
  uint32_t hold_reprobe_ms;  // HOLD: probe again after this long ...
  float hold_change_mm;      // ... or when the centre reading changes this much

  // ---------------- state ----------------
  int mode;
  float aim;                 // best estimate of the head bearing (servo deg)
  float cmd;                 // servo command now
  int phase;                 // 0 centre, 1 left, 2 right
  uint32_t moved_at;
  float d[3];
  float head_mm;             // ToF reading of the head at the aim
  int lost_cycles;
  int steady;
  uint32_t hold_since;
  float last_err;            // sign = side the head was last seen on
  // camera set point (written from the Bridge callback through sketch.ino)
  float target_deg;
  float expect_mm;
  uint32_t target_at;
  int has_target;
  int trusted;               // set point comes from a learned camera->servo map
  float excl_deg;            // Linux said "not this": skip near this angle in the next sweep
  int excl_on;
  float fixed_deg[3];        // angles Linux found to be fixed objects: skipped by every sweep
  int n_fixed;
  // search sweep
  int search_i, search_n;
  float search_start, search_dir;
  float best_score, best_deg, best_mm;
  float sweep_max;           // farthest finite reading in this sweep
  int sweep_far;             // some probe saw nothing (open background)
  // last locked measurement, for Linux: servo angle and raw reading at the aim
  float out_deg;
  int out_mm;
} Tracker;

static inline float trk_clamp(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

static inline void tracker_defaults(Tracker *t) {
  t->center_deg = 90.0f; t->min_deg = 40.0f; t->max_deg = 140.0f;  // 90 = toward the seat, 50 each way:
  // wider looks along the (curved) monitor, and the servo end stops (0/180) stall it
  t->probe_deg = 3.0f;
  t->settle_ms = 70;
  t->score_mm = 40.0f;
  t->kp = 0.8f;
  t->jump_mm = 180.0f;
  t->near_mm = 250.0f;
  t->acquire_mm = 600.0f;
  t->dip_mm = 100.0f;
  t->cam_pull = 0.12f;
  t->cam_gate_deg = 9.0f;
  t->search_step_deg = 4.0f;
  t->search_max_deg = 24.0f;
  t->search_deg_mm = 6.0f;
  t->min_mm = 120.0f;
  t->excl_width_deg = 10.0f;
  t->target_timeout_ms = 2500;
  t->laser_only_ms = 20000;
  t->steady_cycles = 4;
  t->hold_reprobe_ms = 1500;
  t->hold_change_mm = 25.0f;
}

static inline void tracker_reset(Tracker *t) {
  t->mode = TRK_PARK; t->aim = t->center_deg; t->cmd = t->center_deg; t->phase = 0;
  t->moved_at = 0; t->d[0] = t->d[1] = t->d[2] = TRK_FAR_MM; t->head_mm = 0;
  t->lost_cycles = 0; t->steady = 0; t->hold_since = 0; t->last_err = 0;
  t->target_deg = t->center_deg; t->expect_mm = 0; t->target_at = 0; t->has_target = 0;
  t->trusted = 0; t->excl_deg = 0; t->excl_on = 0; t->n_fixed = 0;
  t->search_i = 0; t->search_n = 0; t->search_start = t->center_deg; t->search_dir = 1.0f;
  t->best_score = TRK_FAR_MM * 2; t->best_deg = t->center_deg; t->best_mm = 0;
  t->sweep_max = 0; t->sweep_far = 0;
  t->out_deg = t->center_deg; t->out_mm = 0;
}

// Camera set point: servo angle toward the head, the expected reading
// (0 = unknown) and whether Linux trusts the angle (learned map).
static inline void tracker_set_target(Tracker *t, float deg, float expect_mm, int trusted, uint32_t now) {
  t->target_deg = trk_clamp(deg, t->min_deg, t->max_deg);
  t->expect_mm = expect_mm;
  t->trusted = trusted;
  t->target_at = now;
  t->has_target = 1;
}

// Linux: fixed objects (a pen holder, the monitor edge) at these angles;
// up to 3 slots of 9 bits, value = deg*2 + 1 (0 = empty slot).
static inline void tracker_set_fixed(Tracker *t, uint32_t packed) {
  t->n_fixed = 0;
  for (int i = 0; i < 3; i++) {
    uint32_t v = (packed >> (9 * i)) & 511u;
    if (v) t->fixed_deg[t->n_fixed++] = (v - 1) / 2.0f;
  }
}

static inline int trk_is_fixed(const Tracker *t, float deg) {
  for (int i = 0; i < t->n_fixed; i++)
    if (fabsf(deg - t->fixed_deg[i]) < t->excl_width_deg) return 1;
  return 0;
}

static inline void trk_start_search(Tracker *t, uint32_t now);
// Linux: "the laser is on something that is not the head" -> sweep again,
// skipping the current angle.
static inline void tracker_rescan(Tracker *t, uint32_t now) {
  t->excl_deg = t->aim; t->excl_on = 1;
  trk_start_search(t, now);
}

// Linux, while learning the aim: "sweep once more" (a new find to pair with
// the camera; nothing is skipped).
static inline void tracker_search_again(Tracker *t, uint32_t now) {
  if (t->mode == TRK_TRACK || t->mode == TRK_HOLD) trk_start_search(t, now);
}

static inline void tracker_clear_target(Tracker *t) { t->has_target = 0; }

static inline void trk_move(Tracker *t, float deg, uint32_t now) {
  deg = trk_clamp(deg, t->min_deg, t->max_deg);
  if (fabsf(deg - t->cmd) > 0.05f) t->moved_at = now;
  t->cmd = deg;
}

// One sweep from one side of the camera bearing to the other, starting at
// the end nearer the servo (no long jump), the last-seen side first on ties.
static inline void trk_start_search(Tracker *t, uint32_t now) {
  t->mode = TRK_SEARCH; t->out_mm = 0; t->steady = 0;
  // untrusted set point: sweep the whole range (the head may be anywhere)
  float half = t->trusted ? t->search_max_deg : 180.0f;
  float lo = trk_clamp(t->target_deg - half, t->min_deg, t->max_deg);
  float hi = trk_clamp(t->target_deg + half, t->min_deg, t->max_deg);
  int from_lo = fabsf(t->cmd - lo) < fabsf(t->cmd - hi) ||
                (fabsf(t->cmd - lo) == fabsf(t->cmd - hi) && t->last_err < 0);
  t->search_start = from_lo ? lo : hi;
  t->search_dir = from_lo ? 1.0f : -1.0f;
  t->search_n = (int)((hi - lo) / t->search_step_deg) + 1;
  t->search_i = 0;
  t->best_score = TRK_FAR_MM * 2; t->best_mm = 0;
  t->sweep_max = 0; t->sweep_far = 0;
  trk_move(t, t->search_start, now);
}

static inline void trk_lock(Tracker *t, float deg, float mm, uint32_t now) {
  t->mode = TRK_TRACK; t->aim = deg; t->head_mm = mm; t->phase = 0; t->lost_cycles = 0;
  t->steady = 0; t->out_deg = deg; t->out_mm = (int)mm;
  trk_move(t, t->aim, now);
}

// Call once per new ToF reading (mm <= 0: nothing in range / timeout).
// Returns the servo angle to command now.
static inline float tracker_step(Tracker *t, uint32_t now, int mm) {
  uint32_t age = (uint32_t)(now - t->target_at);
  int cam = t->has_target && age < t->target_timeout_ms;          // camera set point is fresh
  int locked = t->mode == TRK_TRACK || t->mode == TRK_HOLD;
  if (!cam && !(locked && t->target_at != 0 && age < t->laser_only_ms)) {
    if (t->mode != TRK_PARK) { t->mode = TRK_PARK; t->out_mm = 0; }
    trk_move(t, t->center_deg, now);
    return t->cmd;
  }
  if (t->mode == TRK_PARK) { trk_start_search(t, now); return t->cmd; }
  if ((uint32_t)(now - t->moved_at) < t->settle_ms) return t->cmd;   // still moving / old light

  float d = mm > 0 ? (float)mm : TRK_FAR_MM;

  if (t->mode == TRK_SEARCH) {
    // candidates: anything there that is not far nearer than the head should
    // be (a hand); the camera bearing breaks ties
    if (d >= TRK_FAR_MM) t->sweep_far = 1;
    else if (d > t->sweep_max) t->sweep_max = d;
    int excluded = (t->excl_on && fabsf(t->cmd - t->excl_deg) < t->excl_width_deg) || trk_is_fixed(t, t->cmd);
    int candidate = d < TRK_FAR_MM && d >= t->min_mm && !excluded &&
                    (t->expect_mm <= 0 || d > t->expect_mm - t->near_mm);
    float score = d + (t->trusted ? t->search_deg_mm * fabsf(t->cmd - t->target_deg) : 0.0f);
    if (candidate && score < t->best_score) { t->best_score = score; t->best_deg = t->cmd; t->best_mm = d; }
    t->search_i++;
    if (t->search_i < t->search_n) {
      trk_move(t, t->search_start + t->search_dir * t->search_i * t->search_step_deg, now);
      return t->cmd;
    }
    // end of the sweep: the head is the nearest dip. Accept it if it is where
    // the camera expects the head, or if it clearly stands out of the rest
    // (open background, or a wall well behind it).
    int expected = t->expect_mm <= 0 || t->best_mm < t->expect_mm + t->acquire_mm;
    int dip = t->sweep_far || t->sweep_max - t->best_mm >= t->dip_mm;
    if (t->best_mm > 0 && (expected || dip)) { t->excl_on = 0; trk_lock(t, t->best_deg, t->best_mm, now); }
    else trk_start_search(t, now);                        // nothing: sweep again (target may have moved)
    return t->cmd;
  }

  if (t->mode == TRK_HOLD) {
    // centre only; a steady centre keeps the measurement fresh
    int on = d < t->head_mm + t->jump_mm && d > t->head_mm - t->near_mm;
    if (on) {
      t->out_deg = t->aim; t->out_mm = (int)d;
      float change = fabsf(d - t->head_mm);
      t->head_mm = 0.8f * t->head_mm + 0.2f * d;
      int cam_far = cam && t->trusted && fabsf(t->target_deg - t->aim) > t->cam_gate_deg * 0.5f;
      if (change < t->hold_change_mm && !cam_far &&
          (uint32_t)(now - t->hold_since) < t->hold_reprobe_ms) return t->cmd;
    }
    t->mode = TRK_TRACK; t->phase = 0; t->steady = 0;
    // fall through into a fresh probe cycle using this reading as the centre
  }

  // ---------------- TRACK: three virtual sensors ----------------
  t->d[t->phase] = d;
  if (t->phase == 0) {
    int on = d < t->head_mm + t->jump_mm && d > t->head_mm - t->near_mm;
    if (on) { t->out_deg = t->aim; t->out_mm = (int)d; }
  }
  if (t->phase < 2) {
    t->phase++;
    trk_move(t, t->aim + (t->phase == 1 ? -t->probe_deg : t->probe_deg), now);
    return t->cmd;
  }
  t->phase = 0;

  float dC = t->d[0], dL = t->d[1], dR = t->d[2];
  float lo = t->head_mm - t->near_mm, hi = t->head_mm + t->jump_mm;
  if (lo < t->min_mm) lo = t->min_mm;
  int onC = dC > lo && dC < hi, onL = dL > lo && dL < hi, onR = dR > lo && dR < hi;
  float step = 0.0f;
  if (onC || onL || onR) {
    float dmin = TRK_FAR_MM;
    if (onC && dC < dmin) dmin = dC;
    if (onL && dL < dmin) dmin = dL;
    if (onR && dR < dmin) dmin = dR;
    float sC = onC ? expf(-(dC - dmin) / t->score_mm) : 0.0f;
    float sL = onL ? expf(-(dL - dmin) / t->score_mm) : 0.0f;
    float sR = onR ? expf(-(dR - dmin) / t->score_mm) : 0.0f;
    float err = (sR - sL) / (sL + sC + sR);           // -1 .. 1, like a line position
    step = t->kp * err * t->probe_deg;
    if (!onC) step = (onR ? 1.0f : -1.0f) * t->probe_deg;   // centre off the head: turn hard
    if (fabsf(err) > 0.05f) t->last_err = err;
    t->lost_cycles = 0;
    t->head_mm = 0.5f * t->head_mm + 0.5f * dmin;
  } else if (++t->lost_cycles >= 2) {                // all three off the line
    if (cam) trk_start_search(t, now);
    else { t->mode = TRK_PARK; t->out_mm = 0; trk_move(t, t->center_deg, now); }
    return t->cmd;
  }

  // camera: gentle pull always, hard pull when the laser disagrees; none
  // without camera or while the camera->servo map is not learned yet
  float gap = t->target_deg - t->aim;
  float pull = (!cam || !t->trusted) ? 0.0f : (fabsf(gap) > t->cam_gate_deg ? 0.6f : t->cam_pull);
  t->aim = trk_clamp(t->aim + step + pull * gap, t->min_deg, t->max_deg);

  t->steady = (fabsf(step) < 0.35f * t->probe_deg && onC) ? t->steady + 1 : 0;
  if (t->steady >= t->steady_cycles) { t->mode = TRK_HOLD; t->hold_since = now; t->steady = 0; }
  trk_move(t, t->aim, now);
  return t->cmd;
}

// Packed for one Bridge call: reading [0..13] | angle x10 [14..25] | mode [26..28]
static inline int32_t tracker_packed(const Tracker *t) {
  int32_t mm = t->out_mm > 0 && t->out_mm < 16383 ? t->out_mm : 0;
  int32_t ang = (int32_t)lroundf(trk_clamp(t->out_deg, 0.0f, 204.7f) * 10.0f);
  return ((int32_t)t->mode << 26) | (ang << 14) | mm;
}

#endif
