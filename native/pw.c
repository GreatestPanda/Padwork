/* Padwork engine: plays the sounds, keeps the song's time and talks to the Launchpad MK2.
   It runs on its own threads, so a busy window or a busy PC does not make the sound stutter.

   build.sh builds it. */
#define MA_NO_ENCODING
#define MA_NO_DECODING
#define MA_NO_GENERATION
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"
#define TSF_IMPLEMENTATION
#define TSF_NO_STDIO
#include "tsf.h"
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#include <mmsystem.h>
#define API __declspec(dllexport)
#else
#include <alsa/asoundlib.h>
#include <dlfcn.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <semaphore.h>
#define API __attribute__((visibility("default")))
#endif

#define SLOTS 2048
#define VOICES 160
#define LAYERS 24
#define PADS 64
#define LEDS 80 /* 0-63 pads from the top left, 64-71 top round buttons, 72-79 right round buttons */
#define RING 1024
#define CAP (1 << 20) /* about 20 seconds */
#define INBUFS 8

enum { C_PLAY = 1, C_PAUSE, C_SEEK, C_SPEED, C_LOOP, C_WAIT, C_AUTO, C_LGAIN, C_MASTER, C_ORIG, C_HIT, C_LIFT, C_SILENCE, C_ALONG, C_MUTE };

typedef struct { float *pcm; int frames; float gain, tap; int gate; float release; int choke, layer; float col[3]; } Slot;
typedef struct { int on, slot, delay, pad; int64_t pos, stop; float g, env, step, in, instep; uint32_t age; } Voice;
typedef struct { double t; float dur, gain; int slot; } Event;
typedef struct { int type, a; float f, g; } Cmd;
typedef struct { Cmd q[RING]; atomic_uint w, r; } Ring;

typedef struct Engine {
    Slot slot[SLOTS];
    Voice v[VOICES];
    Event *ev; uint8_t *evhit; int nev, idx;
    int rate, playing, waiting, wait_mode, along, loop_on;
    double pos, speed, loop_a, loop_b, length;
    float orig_mix, orig_now, master, lim, peak[2];
    Slot orig;
    int autoplay[LAYERS], mute[LAYERS]; float lgain[LAYERS];
    int map[PADS]; int held[PADS]; uint8_t onpage[SLOTS];
    float level[SLOTS], flash[SLOTS];
    uint32_t age;
    int hits, misses; double offs, offs2;
    Ring gui, midi, out;
    atomic_flag lock;
    float ctrl[16][3]; float idle;
    uint8_t led[LEDS][3], sent[LEDS][3];
    double load; int late; double last_cb;
    /* recording of what was played */
    struct { double t; int slot; float gain, dur; } *rec; int nrec, rec_on; double rec_t; int recheld[SLOTS];
    float *cap; atomic_uint capw, capr; int cap_on;         /* what is heard, handed over for saving */
    ma_context ctx; ma_device dev; int have_ctx, have_dev; char devname[256];
    atomic_int quit; int thread_on;
    /* the Launchpad */
    atomic_int midi_ok, relay, ask, shorts, longs, replies; int force; uint8_t sysex[400]; char note[1200];
    int seen, played, asked, tries, heard_since; int64_t checked;   /* watching the connection, see pw_midi_check */
#ifdef _WIN32
    HMIDIIN hin; HMIDIOUT hout; HANDLE wake, thread; MIDIHDR hdr;
    struct InBuf { MIDIHDR h; uint8_t d[256]; } *inbuf;
    atomic_int in_closing, in_cb; SRWLOCK out_lock;
#else
    snd_seq_t *seq_in, *seq_out, *seq_look; int port_in, port_out, dev_client, dev_port, listening;
    pthread_t thread, listener; sem_t wake; atomic_int hush; pthread_mutex_t out_lock;
#endif
} Engine;

static void lock(Engine *e) { while (atomic_flag_test_and_set_explicit(&e->lock, memory_order_acquire)) { } }
static void unlock(Engine *e) { atomic_flag_clear_explicit(&e->lock, memory_order_release); }

static void push(Ring *r, int type, int a, float f, float g) {
    unsigned w = atomic_load_explicit(&r->w, memory_order_relaxed);
    if (w - atomic_load_explicit(&r->r, memory_order_acquire) >= RING) return;
    Cmd *c = &r->q[w % RING]; c->type = type; c->a = a; c->f = f; c->g = g;
    atomic_store_explicit(&r->w, w + 1, memory_order_release);
}
static int pull(Ring *r, Cmd *c) {
    unsigned i = atomic_load_explicit(&r->r, memory_order_relaxed);
    if (i == atomic_load_explicit(&r->w, memory_order_acquire)) return 0;
    *c = r->q[i % RING];
    atomic_store_explicit(&r->r, i + 1, memory_order_release);
    return 1;
}
static double now_s(void) {
#ifdef _WIN32
    static LARGE_INTEGER f; LARGE_INTEGER t;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t); return (double)t.QuadPart / f.QuadPart;
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9;
#endif
}

/* ------------------------------------------------------------------ voices */

static void release_voice(Engine *e, Voice *v, float seconds) {
    float step = 1.0f / fmaxf(1.0f, seconds * e->rate);
    if (v->step == 0 || step > v->step) v->step = step;
}
static void start_voice(Engine *e, int s, float g, float dur, int delay, double offset, int pad) {
    Slot *sl = &e->slot[s];
    if (!sl->pcm) return;
    int64_t from = (int64_t)(offset * e->rate);
    if (from >= sl->frames) return;
    Voice *best = NULL; uint32_t oldest = 0xffffffffu;
    for (int i = 0; i < VOICES; i++) {
        Voice *v = &e->v[i];
        if (v->on && (v->slot == s || (sl->choke && e->slot[v->slot].choke == sl->choke)) && v->delay <= 0)
            release_voice(e, v, v->slot == s ? 0.012f : 0.02f);
        if (!v->on) { if (!best || best->on) best = v; }
        else if ((!best || best->on) && v->age < oldest) { oldest = v->age; best = v; }
    }
    Voice *v = best;
    memset(v, 0, sizeof *v);
    v->on = 1; v->slot = s; v->delay = delay; v->pos = from; v->pad = pad; v->g = g; v->env = 1; v->age = ++e->age;
    v->stop = dur > 0 ? from + (int64_t)(dur * e->rate) : -1;
    v->in = from ? 0.0f : 1.0f; v->instep = 1.0f / (0.004f * e->rate);
    if (v->g > 0.0005f) { e->flash[s] = 1; e->level[s] = 1; }
}
static void silence(Engine *e, float sec) { for (int i = 0; i < VOICES; i++) if (e->v[i].on) release_voice(e, &e->v[i], sec); }

static int first_event(Engine *e, double t) {
    int a = 0, b = e->nev;
    while (a < b) { int m = (a + b) / 2; if (e->ev[m].t < t) a = m + 1; else b = m; }
    return a;
}
/* a sound is the player's job only if its layer is theirs and its pad is on the page they are looking at */
static int is_off(Engine *e, int slot) { return e->mute[e->slot[slot].layer]; }
static int is_user(Engine *e, int slot) { return e->along && e->onpage[slot] && !is_off(e, slot) && !e->autoplay[e->slot[slot].layer]; }

static void chase(Engine *e) { /* long sounds that were already ringing when playback starts here */
    for (int i = e->idx - 1; i >= 0 && e->ev[i].t > e->pos - 12; i--) {
        Event *q = &e->ev[i]; Slot *s = &e->slot[q->slot];
        if (is_user(e, q->slot) || is_off(e, q->slot) || !s->pcm) continue;
        double into = (e->pos - q->t) / e->speed, len = (double)s->frames / e->rate;
        if (q->dur > 0 && q->dur / e->speed < len) len = q->dur / e->speed;
        if (into > 0.02 && into < len - 0.05)
            start_voice(e, q->slot, q->gain * s->gain * e->lgain[s->layer], q->dur > 0 ? (float)(len - into) : 0, 0, into, -1);
    }
}
static void seek(Engine *e, double t) {
    silence(e, 0.02f);
    e->pos = t < 0 ? 0 : t; e->idx = first_event(e, e->pos - 1e-6); e->waiting = 0;
    for (int i = e->idx; i < e->nev; i++) e->evhit[i] = 0;
    if (e->playing) chase(e);
}

/* a pad (or mouse click) starts a sound */
static void hit(Engine *e, int slot, int pad, float vel) {
    if (slot < 0 || slot >= SLOTS || !e->slot[slot].pcm) return;
    Slot *s = &e->slot[slot];
    float g = s->tap, dur = 0; int matched = 0;
    if (e->playing && e->along && is_user(e, slot)) {
        double early = e->wait_mode ? 0.35 : 0.18, bestd = 9; int best = -1;
        for (int i = first_event(e, e->pos - 0.18 * e->speed); i < e->nev && e->ev[i].t <= e->pos + early * e->speed; i++)
            if (e->ev[i].slot == slot && !e->evhit[i]) { double d = fabs(e->ev[i].t - e->pos); if (d < bestd) { bestd = d; best = i; } }
        if (best >= 0) {
            double off = (e->pos - e->ev[best].t) / e->speed;
            e->evhit[best] = 1; e->hits++; e->offs += off; e->offs2 += off * off;
            g = e->ev[best].gain; dur = e->ev[best].dur / e->speed; matched = 1;
        }
    }
    start_voice(e, slot, g * s->gain * vel * e->lgain[s->layer], dur, 0, 0, matched || !s->gate ? -1 : pad);
    if (e->rec_on && e->nrec < 200000) {
        e->rec[e->nrec].t = e->rec_t; e->rec[e->nrec].slot = slot; e->rec[e->nrec].gain = g * vel; e->rec[e->nrec].dur = dur;
        e->recheld[slot] = e->nrec++;
    }
}
static void lift(Engine *e, int slot, int pad) {
    for (int i = 0; i < VOICES; i++) { Voice *v = &e->v[i]; if (v->on && v->pad == pad && pad >= 0) release_voice(e, v, e->slot[v->slot].release); }
    if (slot >= 0 && slot < SLOTS && e->rec_on && e->recheld[slot] >= 0 && e->slot[slot].gate) {
        int k = e->recheld[slot]; if (e->rec[k].dur <= 0) e->rec[k].dur = (float)(e->rec_t - e->rec[k].t); e->recheld[slot] = -1;
    }
}

static void command(Engine *e, Cmd *c) {
    switch (c->type) {
    case C_PLAY: if (!e->playing) { e->playing = 1; e->idx = first_event(e, e->pos - 1e-6); chase(e); } break;
    case C_PAUSE: e->playing = 0; e->waiting = 0; silence(e, 0.04f); break;
    case C_SEEK: seek(e, c->f); break;
    case C_SPEED: e->speed = c->f; break;
    case C_LOOP: e->loop_on = c->a; e->loop_a = c->f; e->loop_b = c->g; break;
    case C_WAIT: e->wait_mode = c->a; e->waiting = 0; break;
    case C_ALONG: e->along = c->a; e->waiting = 0; break;
    case C_AUTO: e->autoplay[c->a] = c->f > 0; break;
    case C_MUTE: e->mute[c->a] = c->f > 0; /* the song stops playing this layer; its pads still work by hand */
        if (c->f > 0) for (int i = 0; i < VOICES; i++) if (e->v[i].on && e->v[i].pad < 0 && e->slot[e->v[i].slot].layer == c->a) release_voice(e, &e->v[i], 0.03f);
        break;
    case C_LGAIN: e->lgain[c->a] = c->f;
        if (c->f <= 0) for (int i = 0; i < VOICES; i++) if (e->v[i].on && e->slot[e->v[i].slot].layer == c->a) release_voice(e, &e->v[i], 0.03f);
        break;
    case C_MASTER: e->master = c->f; break;
    case C_ORIG: e->orig_mix = c->f; break;
    case C_HIT: hit(e, c->a, (int)c->g, c->f); break;
    case C_LIFT: lift(e, c->a, (int)c->g); break;
    case C_SILENCE: silence(e, 0.03f); break;
    }
}

/* ------------------------------------------------------------------ mixing */

static int chord_done(Engine *e) {
    double t = e->ev[e->idx].t;
    for (int i = e->idx; i < e->nev && e->ev[i].t <= t + 0.03; i++)
        if (is_user(e, e->ev[i].slot) && !e->evhit[i]) return 0;
    return 1;
}

static void sequence(Engine *e, int n) {
    double dt = e->speed / e->rate; int i = 0;
    while (i < n && e->playing) {
        if (e->waiting) { if (!chord_done(e)) return; e->waiting = 0; }
        double stop = e->pos + (n - i) * dt;
        if (e->loop_on && e->loop_b > e->loop_a + 0.05 && e->pos < e->loop_b && stop >= e->loop_b) stop = e->loop_b;
        if (e->idx < e->nev && e->ev[e->idx].t < stop) {
            Event *q = &e->ev[e->idx];
            int k = (int)ceil((q->t - e->pos) / dt - 1e-9); if (k < 0) k = 0; if (k > n - i) k = n - i;
            i += k; e->pos += k * dt;
            if (is_user(e, q->slot)) {
                if (!e->evhit[e->idx]) { if (e->wait_mode) { e->pos = q->t; e->waiting = 1; return; } e->evhit[e->idx] = 2; e->misses++; }
            } else if (!is_off(e, q->slot)) {
                Slot *s = &e->slot[q->slot];
                start_voice(e, q->slot, q->gain * s->gain * e->lgain[s->layer], (float)(q->dur / e->speed), i < n ? i : n - 1, 0, -1);
            }
            e->idx++;
            continue;
        }
        int k = (int)ceil((stop - e->pos) / dt - 1e-9); if (k < 1) k = 1; if (k > n - i) k = n - i;
        i += k; e->pos += k * dt;
        if (e->loop_on && e->loop_b > e->loop_a + 0.05 && e->pos >= e->loop_b - 1e-9 && e->pos < e->loop_b + 0.5) {
            e->pos = e->loop_a; e->idx = first_event(e, e->pos - 1e-6);
            for (int j = e->idx; j < e->nev; j++) e->evhit[j] = 0;
        }
        if (e->pos > e->length + 1.0) { e->playing = 0; e->waiting = 0; }
    }
}

static void mix(Engine *e, float *out, int n) {
    Cmd c;
    memset(out, 0, sizeof(float) * 2 * n);
    lock(e);
    while (pull(&e->midi, &c)) command(e, &c);
    while (pull(&e->gui, &c)) command(e, &c);
    double start = e->pos; int was = e->playing && !e->waiting && e->speed == 1.0;
    if (e->playing) sequence(e, n);
    if (e->rec_on) e->rec_t += (double)n / e->rate;
    float sounds = 1.0f - e->orig_mix;                      /* crossfade: rebuilt from the pads <-> original file */
    int have = e->orig.pcm != NULL;
    float o0 = e->orig_now, target = was && have ? e->orig_mix : 0.0f, os = 1.0f / (0.006f * e->rate);
    for (int i = 0; i < VOICES; i++) {
        Voice *v = &e->v[i];
        if (!v->on) continue;
        Slot *s = &e->slot[v->slot];
        if (!s->pcm) { v->on = 0; continue; }
        float g = v->g * ((v->pad < 0 && have && e->playing && e->speed == 1.0) ? sounds : 1.0f), pk = 0;
        int k = v->delay; v->delay = 0;
        for (; k < n; k++) {
            if (v->pos >= s->frames) { v->on = 0; break; }
            if (v->stop >= 0 && v->pos >= v->stop && v->step == 0) v->step = 1.0f / fmaxf(1.0f, s->release * e->rate);
            float a = g * v->env;
            if (v->in < 1) { a *= v->in; v->in += v->instep; }
            float l = s->pcm[2 * v->pos] * a, r = s->pcm[2 * v->pos + 1] * a;
            out[2 * k] += l; out[2 * k + 1] += r;
            float m = fabsf(l) + fabsf(r); if (m > pk) pk = m;
            v->pos++;
            if (v->step > 0) { v->env -= v->step; if (v->env <= 0) { v->on = 0; break; } }
        }
        float shown = fminf(1.0f, sqrtf(pk) * 1.1f);
        if (shown > e->level[v->slot]) e->level[v->slot] = shown;
    }
    if (have && (target > 0 || o0 > 0)) {
        int64_t p = (int64_t)llround(start * e->rate);
        for (int k = 0; k < n; k++) {
            if (o0 < target) o0 = fminf(target, o0 + os); else if (o0 > target) o0 = fmaxf(target, o0 - os);
            if (p + k >= 0 && p + k < e->orig.frames) { out[2 * k] += e->orig.pcm[2 * (p + k)] * o0; out[2 * k + 1] += e->orig.pcm[2 * (p + k) + 1] * o0; }
        }
        e->orig_now = o0;
    }
    float rel = 1.0f - expf(-1.0f / (0.09f * e->rate)), att = 1.0f - expf(-1.0f / (0.0007f * e->rate)), pl = 0, pr = 0;
    for (int k = 0; k < n; k++) {                           /* gentle limiter so piled-up pads never crackle */
        float l = out[2 * k] * e->master, r = out[2 * k + 1] * e->master, a = fmaxf(fabsf(l), fabsf(r));
        float want = a > 0.89f ? 0.89f / a : 1.0f;
        e->lim += (want - e->lim) * (want < e->lim ? att : rel);
        l *= e->lim; r *= e->lim;
        if (fabsf(l) > 0.89f) l = copysignf(0.89f + 0.1f * tanhf((fabsf(l) - 0.89f) * 10.0f), l);
        if (fabsf(r) > 0.89f) r = copysignf(0.89f + 0.1f * tanhf((fabsf(r) - 0.89f) * 10.0f), r);
        out[2 * k] = l; out[2 * k + 1] = r;
        if (fabsf(l) > pl) pl = fabsf(l);
        if (fabsf(r) > pr) pr = fabsf(r);
    }
    if (e->cap_on && e->cap) {
        unsigned w = atomic_load_explicit(&e->capw, memory_order_relaxed);
        if (w - atomic_load_explicit(&e->capr, memory_order_acquire) + n <= CAP) {
            for (int k = 0; k < n; k++) { unsigned p = (w + k) % CAP; e->cap[2 * p] = out[2 * k]; e->cap[2 * p + 1] = out[2 * k + 1]; }
            atomic_store_explicit(&e->capw, w + n, memory_order_release);
        }
    }
    if (pl > e->peak[0]) e->peak[0] = pl;
    if (pr > e->peak[1]) e->peak[1] = pr;
    unlock(e);
}

static void on_audio(ma_device *d, void *out, const void *in, ma_uint32 n) {
    Engine *e = d->pUserData; (void)in;
    double t = now_s();
    if (e->last_cb > 0 && t - e->last_cb > 3.5 * n / e->rate + 0.004) e->late++;
    e->last_cb = t;
    mix(e, out, (int)n);
    double l = (now_s() - t) * e->rate / n;
    e->load += (l - e->load) * 0.05;
}

API void pw_midi_in(Engine *e, int st, int d1, int d2);

/* ------------------------------------------------------------------ lights */

static int led_note(int i) { return i < 64 ? (8 - i / 8) * 10 + i % 8 + 1 : i < 72 ? 104 + i - 64 : (8 - (i - 72)) * 10 + 9; }

static void paint(Engine *e, float dt) {
    float hint[PADS]; int now[PADS];
    memset(hint, 0, sizeof hint); memset(now, 0, sizeof now);
    lock(e);
    if (e->playing && e->along) {
        double lead = 0.9 * e->speed;
        for (int i = first_event(e, e->pos - 0.1 * e->speed); i < e->nev && e->ev[i].t < e->pos + lead; i++) {
            if (e->evhit[i] || !is_user(e, e->ev[i].slot)) continue;
            double d = (e->ev[i].t - e->pos) / lead; float h = (float)(d <= 0 ? 1 : 1 - d);
            for (int p = 0; p < PADS; p++) if (e->map[p] == e->ev[i].slot) {
                if (h > hint[p]) hint[p] = h;
                if (d < 0.07) now[p] = 1;
            }
        }
    }
    float blink = 0.6f + 0.4f * (float)sin(now_s() * 12.0);
    for (int p = 0; p < PADS; p++) {
        int s = e->map[p]; float c[3] = {0, 0, 0};
        if (s >= 0 && e->slot[s].pcm) {
            float lv = e->level[s], fl = e->flash[s], base = e->along && e->playing ? e->idle * 0.45f : e->idle;
            float b = fmaxf(base, fmaxf(0.95f * lv, 0.9f * hint[p] * hint[p]));
            for (int k = 0; k < 3; k++) c[k] = e->slot[s].col[k] * b;
            float w = fmaxf(fl * 0.75f, now[p] ? (e->waiting ? blink : 1.0f) : 0);
            for (int k = 0; k < 3; k++) c[k] += (1.0f - c[k]) * w;
        }
        for (int k = 0; k < 3; k++) e->led[p][k] = (uint8_t)(63.0f * fminf(1, fmaxf(0, c[k])) + 0.5f);
    }
    for (int s = 0; s < SLOTS; s++) if (e->level[s] > 0) {
        e->level[s] *= expf(-dt / 0.11f); e->flash[s] *= expf(-dt / 0.035f);
        if (e->level[s] < 0.01f) e->level[s] = e->flash[s] = 0;
    }
    for (int i = 0; i < 16; i++) for (int k = 0; k < 3; k++) e->led[64 + i][k] = (uint8_t)(63.0f * fminf(1, fmaxf(0, e->ctrl[i][k])) + 0.5f);
    unlock(e);
}

#define BOARD "Launchpad MK2"
#ifdef _WIN32
#define OUT_LOCK(e) AcquireSRWLockExclusive(&(e)->out_lock)
#define OUT_UNLOCK(e) ReleaseSRWLockExclusive(&(e)->out_lock)
#define OUT_TRY(e) TryAcquireSRWLockExclusive(&(e)->out_lock)
#else
#define OUT_LOCK(e) pthread_mutex_lock(&(e)->out_lock)
#define OUT_UNLOCK(e) pthread_mutex_unlock(&(e)->out_lock)
#define OUT_TRY(e) !pthread_mutex_trylock(&(e)->out_lock)
#endif
static void send_sysex(Engine *e, int len);
static void wake(Engine *e) {
#ifdef _WIN32
    SetEvent(e->wake);
#else
    sem_post(&e->wake);
#endif
}
static void send_layout(Engine *e) { /* Session layout: pads are notes 11-88 */
    static const uint8_t layout[9] = {0xF0, 0x00, 0x20, 0x29, 0x02, 0x18, 0x22, 0x00, 0xF7};
    memcpy(e->sysex, layout, 9); send_sysex(e, 9); e->force = 1;
}
static void send_leds(Engine *e) {
    if (atomic_exchange(&e->relay, 0)) send_layout(e);
    if (atomic_load(&e->ask) && atomic_fetch_sub(&e->ask, 1) == 1) { /* "who are you?": the answer shows that it can be heard */
        static const uint8_t inquiry[6] = {0xF0, 0x7E, 0x7F, 0x06, 0x01, 0xF7};
        memcpy(e->sysex, inquiry, 6); send_sysex(e, 6);
    }
    static const uint8_t head[7] = {0xF0, 0x00, 0x20, 0x29, 0x02, 0x18, 0x0B};
    int n = 7, k = 0; memcpy(e->sysex, head, 7);
    for (int i = 0; i < LEDS; i++) {
        if (!e->force && !memcmp(e->led[i], e->sent[i], 3)) continue;
        e->sysex[n++] = (uint8_t)led_note(i); memcpy(&e->sysex[n], e->led[i], 3); n += 3; memcpy(e->sent[i], e->led[i], 3); k++;
    }
    e->force = 0;
    if (k) { e->sysex[n++] = 0xF7; send_sysex(e, n); }
}
/* the lights: repainted about 35 times a second, and at once when a pad is pressed */
#ifdef _WIN32
static DWORD WINAPI light_thread(LPVOID u)
#else
static void *light_thread(void *u)
#endif
{
    Engine *e = u; double last = now_s();
    while (!atomic_load(&e->quit)) {
#ifdef _WIN32
        WaitForSingleObject(e->wake, 22);
#else
        struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_nsec += 22000000;
        if (ts.tv_nsec >= 1000000000) { ts.tv_nsec -= 1000000000; ts.tv_sec++; }
        while (sem_timedwait(&e->wake, &ts) == 0) { if (sem_trywait(&e->wake)) break; } /* several presses are one repaint */
#endif
        double t = now_s(); paint(e, (float)(t - last)); last = t;
        if (OUT_TRY(e)) { if (atomic_load(&e->midi_ok)) send_leds(e); OUT_UNLOCK(e); } /* else the connection is being made */
#ifdef _WIN32
        Sleep(6);
#else
        ts = (struct timespec){0, 6000000}; nanosleep(&ts, NULL);
#endif
    }
    return 0;
}

/* ------------------------------------------------------------------ the connection to the Launchpad */

static void heard(Engine *e, int st, int d1, int d2) {
    atomic_fetch_add(&e->shorts, 1);
    pw_midi_in(e, st, d1, d2); wake(e);
}
static void heard_long(Engine *e, const uint8_t *d, int n) {
    atomic_fetch_add(&e->longs, 1);
    if (n >= 9 && d[0] == 0xF0 && d[1] == 0x7E && d[3] == 0x06 && d[4] == 0x02) atomic_fetch_add(&e->replies, 1); /* the answer to "who are you?" */
}
static void say(Engine *e, const char *fmt, ...) {
    size_t n = strlen(e->note); va_list a; va_start(a, fmt);
    if (n < sizeof e->note - 1) vsnprintf(e->note + n, sizeof e->note - n, fmt, a);
    va_end(a);
}

#ifdef _WIN32
static void send_sysex(Engine *e, int len) {
    e->hdr.dwBufferLength = e->hdr.dwBytesRecorded = len; e->hdr.dwFlags = 0; e->hdr.lpData = (LPSTR)e->sysex;
    if (midiOutPrepareHeader(e->hout, &e->hdr, sizeof e->hdr) != MMSYSERR_NOERROR) { atomic_store(&e->midi_ok, 0); return; }
    if (midiOutLongMsg(e->hout, &e->hdr, sizeof e->hdr) != MMSYSERR_NOERROR) { atomic_store(&e->midi_ok, 0); midiOutUnprepareHeader(e->hout, &e->hdr, sizeof e->hdr); return; }
    for (int i = 0; i < 200 && !(e->hdr.dwFlags & MHDR_DONE); i++) Sleep(1);
    midiOutUnprepareHeader(e->hout, &e->hdr, sizeof e->hdr);
}
static void CALLBACK on_midi(HMIDIIN h, UINT msg, DWORD_PTR user, DWORD_PTR p1, DWORD_PTR p2) {
    Engine *e = (Engine *)user; (void)p2;
    if (msg != MIM_DATA && msg != MIM_LONGDATA && msg != MIM_LONGERROR) return;
    atomic_fetch_add(&e->in_cb, 1);
    if (msg == MIM_DATA) {
        heard(e, (int)(p1 & 255), (int)((p1 >> 8) & 127), (int)((p1 >> 16) & 127));
    } else if (!atomic_load(&e->in_closing)) {
        /* A long message uses up one buffer, which has to be handed back. Without any, early versions of the
           new Windows 11 MIDI system stop delivering everything from this device, presses included. */
        MIDIHDR *b = (MIDIHDR *)p1;
        if (msg == MIM_LONGDATA) heard_long(e, (const uint8_t *)b->lpData, (int)b->dwBytesRecorded);
        b->dwBytesRecorded = 0;
        midiInAddBuffer(h, b, sizeof *b);
    }
    atomic_fetch_sub(&e->in_cb, 1);
}
/* returns 1 when Windows has let go of everything */
static int close_in(Engine *e) {
    if (!e->hin) return 1;
    atomic_store(&e->in_closing, 1); /* from here on no buffer is handed back, which must not happen while closing */
    for (int i = 0; i < 100 && atomic_load(&e->in_cb); i++) Sleep(1);
    midiInStop(e->hin); midiInReset(e->hin);
    for (int i = 0; i < INBUFS; i++) if (e->inbuf[i].h.dwFlags & MHDR_PREPARED) midiInUnprepareHeader(e->hin, &e->inbuf[i].h, sizeof(MIDIHDR));
    MMRESULT r = midiInClose(e->hin);
    /* When the device has been unplugged, Windows 11 can keep the buffers and refuse to close. They are left
       alone then, because Windows still points at them. A new input opens all the same. */
    if (r == MMSYSERR_NOERROR) free(e->inbuf);
    e->inbuf = NULL; e->hin = NULL;
    return r == MMSYSERR_NOERROR;
}
static int is_ours(const wchar_t *name) { return wcsstr(name, L"" BOARD) != NULL; }
static MMRESULT open_in(Engine *e) {
    int ids[8], n = 0; MIDIINCAPSW c;
    for (UINT i = 0; i < midiInGetNumDevs(); i++) if (!midiInGetDevCapsW(i, &c, sizeof c)) {
        say(e, "in %u \"%ls\"; ", i, c.szPname);
        if (n < 8 && is_ours(c.szPname)) ids[n++] = (int)i;
    }
    if (!n) return MMSYSERR_NODRIVER;
    int id = ids[e->tries % n]; /* normally there is one; if there are more, they take turns */
    atomic_store(&e->in_closing, 0);
    MMRESULT r = midiInOpen(&e->hin, id, (DWORD_PTR)on_midi, (DWORD_PTR)e, CALLBACK_FUNCTION);
    if (r) { e->hin = NULL; say(e, "opening in %d failed (%u); ", id, r); return r; }
    int ready = 0; /* the buffers have to be there before the input starts */
    e->inbuf = calloc(INBUFS, sizeof *e->inbuf);
    for (int i = 0; i < INBUFS; i++) {
        MIDIHDR *b = &e->inbuf[i].h;
        b->lpData = (LPSTR)e->inbuf[i].d; b->dwBufferLength = sizeof e->inbuf[i].d;
        if (!midiInPrepareHeader(e->hin, b, sizeof *b) && !midiInAddBuffer(e->hin, b, sizeof *b)) ready++;
    }
    r = midiInStart(e->hin);
    say(e, "using in %d, %d buffers, start %u; ", id, ready, r);
    if (r) close_in(e);
    return r;
}
#else
/* Linux: the ALSA sequencer. It is looked up when the program runs, so the engine also loads where there is none. */
#define CALLS(X) X(snd_seq_open) X(snd_seq_close) X(snd_seq_set_client_name) X(snd_seq_create_simple_port) X(snd_seq_connect_from) X(snd_seq_connect_to) \
    X(snd_seq_event_input) X(snd_seq_event_input_pending) X(snd_seq_event_output_direct) X(snd_seq_poll_descriptors) \
    X(snd_seq_client_info_malloc) X(snd_seq_client_info_free) X(snd_seq_client_info_set_client) X(snd_seq_client_info_get_client) X(snd_seq_client_info_get_name) \
    X(snd_seq_query_next_client) X(snd_seq_port_info_malloc) X(snd_seq_port_info_free) X(snd_seq_port_info_set_client) X(snd_seq_port_info_set_port) \
    X(snd_seq_port_info_get_port) X(snd_seq_port_info_get_name) X(snd_seq_port_info_get_capability) X(snd_seq_query_next_port) X(snd_lib_error_set_handler)
#define FIELD(n) __typeof__(n) *n;
static struct { CALLS(FIELD) } A;
static void quiet_alsa(const char *file, int line, const char *function, int err, const char *fmt, ...) { }
static int alsa(void) {
    static int state; /* 0 = not looked yet, 1 = there, -1 = missing */
    if (!state) {
        void *h = dlopen("libasound.so.2", RTLD_NOW); state = h ? 1 : -1;
#define FIND(n) if (h && !(A.n = (__typeof__(n) *)dlsym(h, #n))) state = -1;
        CALLS(FIND)
        if (state > 0) A.snd_lib_error_set_handler(quiet_alsa); /* what goes wrong is told in the window instead */
    }
    return state > 0;
}
static void send_sysex(Engine *e, int len) {
    snd_seq_event_t ev; snd_seq_ev_clear(&ev);
    snd_seq_ev_set_source(&ev, e->port_out); snd_seq_ev_set_subs(&ev); snd_seq_ev_set_direct(&ev); snd_seq_ev_set_sysex(&ev, len, e->sysex);
    int r = A.snd_seq_event_output_direct(e->seq_out, &ev);
    if (r < 0 && r != -EAGAIN) atomic_store(&e->midi_ok, 0);
}
/* finds the port of the Launchpad: 1 = found */
static int find_board(Engine *e, int *client, int *port, int tell) {
    snd_seq_client_info_t *c; snd_seq_port_info_t *p; int found = 0;
    const char *want = getenv("PADWORK_BOARD"); if (!want || !*want) want = BOARD; /* another name is only used for testing */
    unsigned rd = SND_SEQ_PORT_CAP_READ | SND_SEQ_PORT_CAP_SUBS_READ, wr = SND_SEQ_PORT_CAP_WRITE | SND_SEQ_PORT_CAP_SUBS_WRITE;
    if (A.snd_seq_client_info_malloc(&c) < 0) return 0;
    if (A.snd_seq_port_info_malloc(&p) < 0) { A.snd_seq_client_info_free(c); return 0; }
    A.snd_seq_client_info_set_client(c, -1);
    while (A.snd_seq_query_next_client(e->seq_look, c) >= 0) {
        int id = A.snd_seq_client_info_get_client(c); const char *name = A.snd_seq_client_info_get_name(c);
        A.snd_seq_port_info_set_client(p, id); A.snd_seq_port_info_set_port(p, -1);
        while (A.snd_seq_query_next_port(e->seq_look, p) >= 0) {
            unsigned cap = A.snd_seq_port_info_get_capability(p); int n = A.snd_seq_port_info_get_port(p); const char *pn = A.snd_seq_port_info_get_name(p);
            if ((cap & rd) != rd || (cap & wr) != wr) continue;
            if (tell) say(e, "%d:%d \"%s\" \"%s\"; ", id, n, name, pn);
            if (!found && (strstr(name, want) || strstr(pn, want))) { found = 1; *client = id; *port = n; }
        }
    }
    A.snd_seq_port_info_free(p); A.snd_seq_client_info_free(c);
    return found;
}
static void *listen_thread(void *u) {
    Engine *e = u; struct pollfd p[4]; int n = A.snd_seq_poll_descriptors(e->seq_in, p, 4, POLLIN);
    while (!atomic_load(&e->hush)) {
        if (poll(p, n, 100) <= 0) continue;
        do {
            snd_seq_event_t *v = NULL; int r = A.snd_seq_event_input(e->seq_in, &v);
            if (r == -ENOSPC) continue; /* some were lost, but there are more */
            if (r < 0 || !v) break;
            if (v->type == SND_SEQ_EVENT_NOTEON) heard(e, 0x90 | (v->data.note.channel & 15), v->data.note.note, v->data.note.velocity);
            else if (v->type == SND_SEQ_EVENT_NOTEOFF) heard(e, 0x80 | (v->data.note.channel & 15), v->data.note.note, 0);
            else if (v->type == SND_SEQ_EVENT_CONTROLLER) heard(e, 0xB0 | (v->data.control.channel & 15), (int)v->data.control.param & 127, v->data.control.value & 127);
            else if (v->type == SND_SEQ_EVENT_SYSEX) heard_long(e, v->data.ext.ptr, (int)v->data.ext.len);
            else if ((v->type == SND_SEQ_EVENT_CLIENT_EXIT || v->type == SND_SEQ_EVENT_PORT_EXIT) && v->data.addr.client == e->dev_client) atomic_store(&e->midi_ok, 0);
        } while (A.snd_seq_event_input_pending(e->seq_in, 0) > 0);
    }
    return NULL;
}
static int close_in(Engine *e) {
    atomic_store(&e->midi_ok, 0);
    if (e->listening) { atomic_store(&e->hush, 1); pthread_join(e->listener, NULL); e->listening = 0; }
    if (e->seq_in) { A.snd_seq_close(e->seq_in); e->seq_in = NULL; }
    return 1;
}
#endif

/* one message from the Launchpad: pads go straight to the sound, round buttons go to the window */
API void pw_midi_in(Engine *e, int st, int d1, int d2) {
    int kind = st & 0xF0, down = d2 > 0 && kind != 0x80;
    if (kind == 0x90 || kind == 0x80) {
        int row = 8 - d1 / 10, col = d1 % 10 - 1;
        if (row < 0 || row > 7 || col < 0 || col > 8) return;
        if (col == 8) { push(&e->out, down ? 3 : 4, 8 + row, 0, 0); return; }
        int p = row * 8 + col, s = down ? e->map[p] : e->held[p];
        if (down) e->held[p] = s;
        if (s >= 0) push(&e->midi, down ? C_HIT : C_LIFT, s, 1.0f, (float)p);
        push(&e->out, down ? 1 : 2, p, 0, 0);
    } else if (kind == 0xB0 && d1 >= 104 && d1 <= 111) {
        push(&e->out, down ? 3 : 4, d1 - 104, 0, 0);
        if (!down && d1 >= 108) atomic_store(&e->relay, 1);     /* Session, User 1, User 2, Mixer: make sure the pads keep their numbers */
    }
}

/* ------------------------------------------------------------------ set-up */

API Engine *pw_new(int rate) {
    Engine *e = calloc(1, sizeof *e);
#ifndef _WIN32
    pthread_mutex_init(&e->out_lock, NULL);
#endif
    e->rate = rate; e->speed = 1; e->master = 0.9f; e->lim = 1; e->idle = 0.16f;
    atomic_flag_clear(&e->lock);
    for (int i = 0; i < LAYERS; i++) { e->autoplay[i] = 1; e->lgain[i] = 1; }
    for (int i = 0; i < PADS; i++) e->map[i] = e->held[i] = -1;
    return e;
}
API int pw_audio_open(Engine *e, int device, int period_frames, int null_backend) {
    if (!e->have_ctx) {
        ma_backend nb = ma_backend_null;
        if (ma_context_init(null_backend ? &nb : NULL, null_backend ? 1 : 0, NULL, &e->ctx) != MA_SUCCESS) return -1;
        e->have_ctx = 1;
    }
    if (e->have_dev) { ma_device_uninit(&e->dev); e->have_dev = 0; }
    ma_device_info *info; ma_uint32 count = 0;
    if (ma_context_get_devices(&e->ctx, &info, &count, NULL, NULL) != MA_SUCCESS) return -2;
    ma_device_config c = ma_device_config_init(ma_device_type_playback);
    if (device >= 0 && device < (int)count) c.playback.pDeviceID = &info[device].id;
    c.playback.format = ma_format_f32; c.playback.channels = 2; c.sampleRate = 0;
    c.periodSizeInFrames = period_frames; c.periods = 3; c.performanceProfile = ma_performance_profile_low_latency;
    c.dataCallback = on_audio; c.pUserData = e; c.wasapi.noAutoConvertSRC = MA_TRUE;
    if (ma_device_init(&e->ctx, &c, &e->dev) != MA_SUCCESS) return -3;
    e->have_dev = 1; e->rate = (int)e->dev.sampleRate;
    ma_device_get_name(&e->dev, ma_device_type_playback, e->devname, sizeof e->devname, NULL);
    return e->rate;
}
API int pw_audio_start(Engine *e) { e->last_cb = 0; e->late = 0; return e->have_dev && ma_device_start(&e->dev) == MA_SUCCESS; }
API void pw_audio_stop(Engine *e) { if (e->have_dev) ma_device_stop(&e->dev); }
API int pw_audio_devices(Engine *e, char *out, int size) {
    ma_device_info *info; ma_uint32 count = 0; int n = 0; out[0] = 0;
    if (!e->have_ctx || ma_context_get_devices(&e->ctx, &info, &count, NULL, NULL) != MA_SUCCESS) return 0;
    for (ma_uint32 i = 0; i < count; i++) { int l = (int)strlen(info[i].name); if (n + l + 2 >= size) break; memcpy(out + n, info[i].name, l); n += l; out[n++] = '\n'; out[n] = 0; }
    return (int)count;
}
API const char *pw_audio_name(Engine *e) { return e->devname; }
API int pw_audio_period(Engine *e) { return e->have_dev ? (int)e->dev.playback.internalPeriodSizeInFrames : 0; }

API void pw_lights_start(Engine *e) {
    if (e->thread_on) return;
    e->thread_on = 1; atomic_store(&e->quit, 0);
#ifdef _WIN32
    e->wake = CreateEventW(NULL, FALSE, FALSE, NULL);
    e->thread = CreateThread(NULL, 0, light_thread, e, 0, NULL);
    SetThreadPriority(e->thread, THREAD_PRIORITY_ABOVE_NORMAL);
#else
    sem_init(&e->wake, 0, 0);
    pthread_create(&e->thread, NULL, light_thread, e);
#endif
}

#ifdef _WIN32
static int still_there(Engine *e) {
    MIDIOUTCAPSW c;
    for (UINT i = 0; i < midiOutGetNumDevs(); i++) if (!midiOutGetDevCapsW(i, &c, sizeof c) && is_ours(c.szPname)) return 1;
    return 0;
}
static int open_ports(Engine *e) {
    int out = -1; MIDIOUTCAPSW oc;
    for (UINT i = 0; i < midiOutGetNumDevs(); i++) if (!midiOutGetDevCapsW(i, &oc, sizeof oc)) {
        say(e, "out %u \"%ls\"; ", i, oc.szPname);
        if (out < 0 && is_ours(oc.szPname)) out = (int)i;
    }
    if (out < 0) return 0;
    MMRESULT r = open_in(e);
    if (r) return r == MMSYSERR_NODRIVER ? 0 : r == MMSYSERR_ALLOCATED ? -1 : -2;
    r = midiOutOpen(&e->hout, out, 0, 0, CALLBACK_NULL);
    say(e, "using out %d (%u)", out, r);
    if (r) { close_in(e); e->hout = NULL; return r == MMSYSERR_ALLOCATED ? -1 : -2; }
    return 1;
}
static void close_out(Engine *e) {
    if (!e->hout) return;
    if (midiOutClose(e->hout)) { midiOutReset(e->hout); midiOutClose(e->hout); } /* it refuses while something is still waiting to be sent */
    e->hout = NULL;
}
#else
static int still_there(Engine *e) { int c, p; return find_board(e, &c, &p, 0) && c == e->dev_client && p == e->dev_port; }
static int open_ports(Engine *e) {
    if (!alsa()) { say(e, "no ALSA"); return 0; }
    if (!e->seq_look) {
        int r = A.snd_seq_open(&e->seq_look, "default", SND_SEQ_OPEN_DUPLEX, SND_SEQ_NONBLOCK);
        if (r < 0) { e->seq_look = NULL; say(e, "the ALSA sequencer does not open (%d)", r); return 0; }
        A.snd_seq_set_client_name(e->seq_look, "Padwork search");
    }
    if (!find_board(e, &e->dev_client, &e->dev_port, 1)) return 0;
    if (!e->seq_out) { /* a connection of its own for each direction, so the two threads never meet */
        if (A.snd_seq_open(&e->seq_out, "default", SND_SEQ_OPEN_OUTPUT, 0) < 0) { e->seq_out = NULL; return -2; }
        A.snd_seq_set_client_name(e->seq_out, "Padwork lights");
        e->port_out = A.snd_seq_create_simple_port(e->seq_out, "lights", SND_SEQ_PORT_CAP_READ | SND_SEQ_PORT_CAP_SUBS_READ, SND_SEQ_PORT_TYPE_MIDI_GENERIC | SND_SEQ_PORT_TYPE_APPLICATION);
    }
    if (A.snd_seq_open(&e->seq_in, "default", SND_SEQ_OPEN_DUPLEX, SND_SEQ_NONBLOCK) < 0) { e->seq_in = NULL; return -2; }
    A.snd_seq_set_client_name(e->seq_in, "Padwork pads");
    e->port_in = A.snd_seq_create_simple_port(e->seq_in, "pads", SND_SEQ_PORT_CAP_WRITE | SND_SEQ_PORT_CAP_SUBS_WRITE, SND_SEQ_PORT_TYPE_MIDI_GENERIC | SND_SEQ_PORT_TYPE_APPLICATION);
    int in = A.snd_seq_connect_from(e->seq_in, e->port_in, e->dev_client, e->dev_port);
    A.snd_seq_connect_from(e->seq_in, e->port_in, SND_SEQ_CLIENT_SYSTEM, SND_SEQ_PORT_SYSTEM_ANNOUNCE); /* tells when something is unplugged */
    int out = A.snd_seq_connect_to(e->seq_out, e->port_out, e->dev_client, e->dev_port);
    say(e, "using %d:%d, in %d, out %d", e->dev_client, e->dev_port, in, out);
    if (in < 0 || (out < 0 && out != -EBUSY)) { close_in(e); return in == -EBUSY || out == -EBUSY ? -1 : -2; }
    atomic_store(&e->hush, 0);
    if (pthread_create(&e->listener, NULL, listen_thread, e)) { close_in(e); return -2; }
    e->listening = 1;
    return 1;
}
static void close_out(Engine *e) { if (e->seq_out) { A.snd_seq_close(e->seq_out); e->seq_out = NULL; } }
#endif

/* Connects to the Launchpad, or connects again. 1 = connected, 2 = the lights work but nothing has been heard yet,
   0 = not plugged in, -1 = another program is using it, -2 = other error */
static int connect_board(Engine *e, const char *why) {
    OUT_LOCK(e);
    close_in(e); close_out(e);
    if (!e->tries || strlen(e->note) > 700) e->note[0] = 0;
    if (e->tries) {
        say(e, " | %s, try %d: ", why, e->tries);
#ifdef _WIN32
        Sleep(60); /* time for Windows to let go */
#else
        nanosleep(&(struct timespec){0, 60000000}, NULL);
#endif
    }
    int r = open_ports(e);
    e->seen = atomic_load(&e->shorts) + atomic_load(&e->longs); e->asked = 1; e->heard_since = 0;
    if (r > 0) {
        send_layout(e);
        atomic_store(&e->ask, 5); /* a few rounds of the light thread later: Windows can drop an answer that comes right after the start */
        atomic_store(&e->midi_ok, 1);
        r = 2;
    }
    OUT_UNLOCK(e);
    return r;
}
API int pw_midi_open(Engine *e) { return atomic_load(&e->midi_ok) ? e->heard_since ? 1 : 2 : connect_board(e, "failed"); }
API int pw_midi_ok(Engine *e) { return atomic_load(&e->midi_ok); }
/* Called about every two seconds. Is the Launchpad still there, and can it still be heard? Windows 11 can stop passing on what a
   device sends while the lights go on working, for example when the PC or the USB port has slept: either its reader has given
   up, or its time stamps are off and it takes every press for an old one. So the Launchpad is asked "who are you?" while no pad
   is played. When two questions stay without an answer, or the PC has just slept, everything is closed and opened again. It has
   to be both directions: Windows shares one connection to the device between them and only starts afresh when both are closed. */
API int pw_midi_check(Engine *e) {
    int64_t t = (int64_t)time(NULL); int slept = e->checked && t - e->checked > 10;
    e->checked = t;
    if (!atomic_load(&e->midi_ok)) return 0;
    if (!still_there(e)) { atomic_store(&e->midi_ok, 0); e->tries = 0; return 0; }
    int shorts = atomic_load(&e->shorts), n = shorts + atomic_load(&e->longs), playing = shorts != e->played;
    e->played = shorts;
    if (n != e->seen) { e->seen = n; e->heard_since = 1; e->asked = e->tries = 0; }
    /* one that sends presses but has never answered the question is left in peace */
    int answers = atomic_load(&e->replies) || !e->heard_since;
    if (slept || (answers && e->asked >= (e->tries < 6 ? 2 : 15))) {
        e->tries++;
        atomic_store(&e->midi_ok, 0);
        return connect_board(e, slept ? "after sleep" : "silent");
    }
    if (!playing) { e->asked++; atomic_store(&e->ask, 1); wake(e); }
    return e->heard_since ? 1 : 2;
}
/* for the log: which ports there are, which ones are used, and what has come in */
API const char *pw_midi_note(Engine *e, int *shorts, int *longs, int *replies) {
    *shorts = atomic_load(&e->shorts); *longs = atomic_load(&e->longs); *replies = atomic_load(&e->replies);
    return e->note;
}

API void pw_free(Engine *e) {
    static const uint8_t off[9] = {0xF0, 0x00, 0x20, 0x29, 0x02, 0x18, 0x0E, 0x00, 0xF7}; /* all lights out */
    if (e->thread_on) {
        atomic_store(&e->quit, 1); wake(e);
#ifdef _WIN32
        WaitForSingleObject(e->thread, 1000); CloseHandle(e->thread); CloseHandle(e->wake);
#else
        pthread_join(e->thread, NULL); sem_destroy(&e->wake);
#endif
    }
#ifdef _WIN32
    if (e->hout) { memcpy(e->sysex, off, 9); send_sysex(e, 9); }
    close_out(e);
    int gone = close_in(e);
#else
    if (e->seq_out && atomic_load(&e->midi_ok)) { memcpy(e->sysex, off, 9); send_sysex(e, 9); }
    int gone = close_in(e);
    close_out(e);
    if (e->seq_look) A.snd_seq_close(e->seq_look);
#endif
    if (e->have_dev) ma_device_uninit(&e->dev);
    if (e->have_ctx) ma_context_uninit(&e->ctx);
    for (int i = 0; i < SLOTS; i++) free(e->slot[i].pcm);
    free(e->orig.pcm); free(e->ev); free(e->evhit); free(e->rec); free(e->cap);
    if (gone) free(e);
}

/* ------------------------------------------------------------------ sounds */

static double bessel0(double x) { double s = 1, t = 1; for (int k = 1; k < 40; k++) { t *= (x / 2 / k) * (x / 2 / k); s += t; if (t < 1e-12 * s) break; } return s; }

/* high-quality conversion to the sound card's own rate, done once when a sound is loaded */
static float *convert(const float *in, int n, int from, int to, int *out_n) {
    if (from == to) { float *o = malloc(sizeof(float) * 2 * (n + 1)); memcpy(o, in, sizeof(float) * 2 * n); *out_n = n; return o; }
    enum { Z = 24, RES = 512 };
    static float table[Z * RES + 2]; static atomic_int ready;
    if (!atomic_load(&ready)) {
        for (int i = 0; i <= Z * RES; i++) { double x = (double)i / RES, w = bessel0(9.0 * sqrt(1 - (x / Z) * (x / Z))) / bessel0(9.0); table[i] = (float)((i ? sin(M_PI * x) / (M_PI * x) : 1) * w); }
        atomic_store(&ready, 1);
    }
    double ratio = (double)from / to, cut = ratio > 1 ? 0.97 / ratio : 0.97; int m = (int)((int64_t)n * to / from);
    float *o = calloc(2 * (m + 1), sizeof(float)); int reach = (int)ceil(Z / cut);
    for (int i = 0; i < m; i++) {
        double x = i * ratio; int c = (int)x; float l = 0, r = 0;
        int a = c - reach + 1 < 0 ? 0 : c - reach + 1, b = c + reach >= n ? n - 1 : c + reach;
        for (int k = a; k <= b; k++) {
            float d = (float)(fabs(x - k) * cut * RES); int j = (int)d; if (j >= Z * RES) continue;
            float w = table[j] + (table[j + 1] - table[j]) * (d - j); l += in[2 * k] * w; r += in[2 * k + 1] * w;
        }
        o[2 * i] = l * (float)cut; o[2 * i + 1] = r * (float)cut;
    }
    *out_n = m; return o;
}
static void swap_pcm(Engine *e, Slot *s, float *pcm, int n, int id) {
    lock(e);
    float *old = s->pcm; s->pcm = pcm; s->frames = n;
    if (id >= 0) for (int i = 0; i < VOICES; i++) if (e->v[i].on && e->v[i].slot == id) e->v[i].on = 0;
    unlock(e);
    free(old);
}
API void pw_sample(Engine *e, int id, const float *stereo, int frames, int rate) {
    int n = 0; float *p = frames > 0 ? convert(stereo, frames, rate, e->rate, &n) : NULL;
    if (id < 0) swap_pcm(e, &e->orig, p, n, -1); else if (id < SLOTS) swap_pcm(e, &e->slot[id], p, n, id); else free(p);
}
API void pw_slot(Engine *e, int id, float gain, float tap, int gate, float release, int choke, int layer, float r, float g, float b) {
    lock(e); Slot *s = &e->slot[id];
    s->gain = gain; s->tap = tap; s->gate = gate; s->release = release; s->choke = choke; s->layer = layer % LAYERS; s->col[0] = r; s->col[1] = g; s->col[2] = b;
    unlock(e);
}
API void pw_events(Engine *e, const double *t, const float *dur, const float *gain, const int *slot, int n, double length) {
    Event *ev = malloc(sizeof(Event) * (n + 1)); uint8_t *h = calloc(n + 1, 1);
    for (int i = 0; i < n; i++) { ev[i].t = t[i]; ev[i].dur = dur[i]; ev[i].gain = gain[i]; ev[i].slot = slot[i]; }
    lock(e);
    Event *o = e->ev; uint8_t *oh = e->evhit; e->ev = ev; e->evhit = h; e->nev = n; e->length = length; e->idx = first_event(e, e->pos); e->waiting = 0;
    unlock(e);
    free(o); free(oh);
}
API void pw_clear(Engine *e) {
    lock(e); e->playing = e->waiting = 0; e->pos = 0; e->nev = e->idx = 0; e->hits = e->misses = 0; e->offs = e->offs2 = 0;
    for (int i = 0; i < VOICES; i++) e->v[i].on = 0;
    for (int i = 0; i < PADS; i++) e->map[i] = -1;
    memset(e->onpage, 0, sizeof e->onpage);
    unlock(e);
    for (int i = 0; i < SLOTS; i++) if (e->slot[i].pcm) swap_pcm(e, &e->slot[i], NULL, 0, i);
    swap_pcm(e, &e->orig, NULL, 0, -1);
}
API void pw_map(Engine *e, const int *slots) {
    lock(e); memcpy(e->map, slots, sizeof e->map); memset(e->onpage, 0, sizeof e->onpage);
    for (int i = 0; i < PADS; i++) if (slots[i] >= 0 && slots[i] < SLOTS) e->onpage[slots[i]] = 1;
    unlock(e);
}
API void pw_buttons(Engine *e, const float *rgb48) { lock(e); memcpy(e->ctrl, rgb48, sizeof e->ctrl); unlock(e); }
API void pw_idle(Engine *e, float b) { e->idle = b; }
API void pw_send(Engine *e, int type, int a, float f, float g) { push(&e->gui, type, a, f, g); }
API void pw_leds(Engine *e, uint8_t *out) { memcpy(out, e->led, sizeof e->led); }
API void pw_paint(Engine *e, float dt) { paint(e, dt); }
API int pw_poll(Engine *e, int *type, int *a) { Cmd c; if (!pull(&e->out, &c)) return 0; *type = c.type; *a = c.a; return 1; }
API void pw_state(Engine *e, double *o) {
    o[0] = e->pos; o[1] = e->playing; o[2] = e->waiting; o[3] = e->peak[0]; o[4] = e->peak[1]; o[5] = e->hits; o[6] = e->misses;
    o[7] = e->hits ? e->offs / e->hits : 0; o[8] = e->load; o[9] = e->late; o[10] = e->rate; int n = 0;
    for (int i = 0; i < VOICES; i++) n += e->v[i].on;
    o[11] = n; o[12] = e->rec_on ? e->rec_t : 0; o[13] = e->nrec; o[14] = e->hits ? sqrt(fmax(0, e->offs2 / e->hits - (e->offs / e->hits) * (e->offs / e->hits))) : 0;
    o[15] = e->last_cb > 0 ? now_s() - e->last_cb : 0;
    e->peak[0] *= 0.8f; e->peak[1] *= 0.8f;
}
API void pw_score_reset(Engine *e) { lock(e); e->hits = e->misses = 0; e->offs = e->offs2 = 0; unlock(e); }
API void pw_record(Engine *e, int on) {
    lock(e);
    if (on) { if (!e->rec) e->rec = malloc(sizeof(*e->rec) * 200000); e->nrec = 0; e->rec_t = 0; for (int i = 0; i < SLOTS; i++) e->recheld[i] = -1; }
    e->rec_on = on && e->rec;
    if (on && !e->cap) e->cap = malloc(sizeof(float) * 2 * CAP);
    if (on) { atomic_store(&e->capw, 0); atomic_store(&e->capr, 0); }
    e->cap_on = on;
    unlock(e);
}
API int pw_captured(Engine *e, float *out, int max) {
    unsigned r = atomic_load_explicit(&e->capr, memory_order_relaxed), w = atomic_load_explicit(&e->capw, memory_order_acquire);
    int n = (int)(w - r); if (n > max) n = max;
    for (int k = 0; k < n; k++) { unsigned p = (r + k) % CAP; out[2 * k] = e->cap[2 * p]; out[2 * k + 1] = e->cap[2 * p + 1]; }
    atomic_store_explicit(&e->capr, r + n, memory_order_release);
    return n;
}
API int pw_recorded(Engine *e, double *t, int *slot, float *gain, float *dur, int max) {
    int n = e->nrec < max ? e->nrec : max;
    for (int i = 0; i < n; i++) { t[i] = e->rec[i].t; slot[i] = e->rec[i].slot; gain[i] = e->rec[i].gain; dur[i] = e->rec[i].dur; }
    return n;
}
/* the same mixer, without a sound card: used for saving to a file and for tests */
API void pw_render(Engine *e, float *out, int frames) { for (int i = 0; i < frames; i += 256) mix(e, out + 2 * i, frames - i < 256 ? frames - i : 256); }

/* ------------------------------------------------------------------ library instruments (.sf2) */

API tsf *pw_sf_open(const void *data, int size) { tsf *f = tsf_load_memory(data, size); if (f) tsf_set_output(f, TSF_STEREO_INTERLEAVED, 44100, 0); return f; }
API void pw_sf_close(tsf *f) { tsf_close(f); }
API int pw_sf_has(tsf *f, int bank, int preset) { return tsf_get_presetindex(f, bank, preset); }
API const char *pw_sf_name(tsf *f, int bank, int preset) { return tsf_bank_get_presetname(f, bank, preset); }
API int pw_sf_render(tsf *f, int bank, int preset, int key, float vel, int hold, int total, float *out) {
    int p = tsf_get_presetindex(f, bank, preset); if (p < 0) return 0;
    memset(out, 0, sizeof(float) * 2 * total);
    tsf_reset(f);
    if (!tsf_note_on(f, p, key, vel)) return 0;
    int a = hold < total ? hold : total;
    tsf_render_float(f, out, a, 0); tsf_note_off(f, p, key);
    if (total > a) tsf_render_float(f, out + 2 * a, total - a, 0);
    tsf_note_off_all(f); tsf_reset(f);
    return 1;
}
