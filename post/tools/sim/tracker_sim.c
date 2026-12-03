#include "/home/claude/proj/sketch/tracker.h"
Tracker T;
void t_init(void){ tracker_defaults(&T); tracker_reset(&T); }
void t_target(float deg, float expect, unsigned now){ tracker_set_target(&T, deg, expect, 1, now); }
void t_target2(float deg, float expect, int trusted, unsigned now){ tracker_set_target(&T, deg, expect, trusted, now); }
void t_rescan(unsigned now){ tracker_rescan(&T, now); }
void t_again(unsigned now){ tracker_search_again(&T, now); }
void t_clear(void){ tracker_clear_target(&T); }
float t_step(unsigned now, int mm){ return tracker_step(&T, now, mm); }
int t_packed(void){ return tracker_packed(&T); }
int t_mode(void){ return T.mode; }
float t_aim(void){ return T.aim; }
void t_set(const char* k, float v){
  if(!__builtin_strcmp(k,"kp")) T.kp=v; else if(!__builtin_strcmp(k,"probe")) T.probe_deg=v;
  else if(!__builtin_strcmp(k,"pull")) T.cam_pull=v; else if(!__builtin_strcmp(k,"gate")) T.cam_gate_deg=v;
}
void t_fixed(unsigned p){ tracker_set_fixed(&T, p); }
