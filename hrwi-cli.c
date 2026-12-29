/* hrwi-cli - one dependency-free C program for HRWI models.
 *
 *   build:   gcc -O2 -o hrwi-cli hrwi-cli.c -lm            (add -fopenmp for multi-threaded training; -ldl is not needed)
 *
 *   hrwi-cli run MODEL [--once TEXT] [-t T] [-k K] [-n N] [-s SEED] [--history N] [--raw]   chat (or one reply)
 *   hrwi-cli list [DIR ...]                      find .hrbf / .hruf files (default: . ./models ~/.hrwi next to the program)
 *   hrwi-cli server PORT [MODEL] [--host H] [--key SECRET] [-t T] [-k K] [-n N]            HTTP server (one model, one request at a time)
 *   hrwi-cli train NAME hruf|hrbf:BITS PARAMS DATASET [EXPERTS] [PER_EXPERT] [STEPCOUNT] [--device cpu|gpu|hybrid|auto]
 *   hrwi-cli gpucheck                              (compare GPU gradients with the CPU path; needs NVIDIA driver + libnvrtc, nothing at build time) [--threads MAX] [--steps N] ...  (see cmd_train)
 *   hrwi-cli client PORT [--host ADDR] [--key KEY] [--message JSON] [--loop true|false] [--once TEXT]   (OpenAI-style, plain http)
 *   hrwi-cli measure [tps|parameters|moe|readout|prefill|all] MODEL [--tokens N] [--prompt N]
 *   (old style still works:  hrwi-cli MODEL.hrbf --once "hi" | --info | --bench | --check 'U: hi\nB:')
 *
 * Formats it can run:
 *   .hrbf v1  float oscillator bank + GELU resolver, block-floating-point weights (Tiny-Hardware)
 *   .hruf v3  ternary oscillator language model, kind 1 (plain, optional 2 hidden layers; e.g. Tensor-1) and kind 2 (bigram belt; Echobot)
 * Recognised but NOT runnable here: .hruf v1/v2 (intent / slot taggers, e.g. Runnerbot), .hruf v3 kinds 3 and 4.
 * No model in these formats has mixture-of-experts layers, so `measure moe` reports zero experts.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <ctype.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <stdarg.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netdb.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>


/* ------------------------------------------------------------------ terminal styling (auto-off when piped, NO_COLOR set, or --no-color) */
#include <sys/ioctl.h>
static int UI_COLOR = 0, UI_UTF8 = 0, UI_ERR = 0, UI_W = 80;
static const char *sty(const char *code) { return UI_COLOR ? code : ""; }
static const char *esty(const char *code) { return UI_ERR ? code : ""; }
#define BOLD sty("\033[1m")
#define DIM  sty("\033[2m")
#define RED  sty("\033[38;5;203m")
#define GRN  sty("\033[38;5;78m")
#define YEL  sty("\033[38;5;221m")
#define BLU  sty("\033[38;5;75m")
#define MAG  sty("\033[38;5;177m")
#define CYN  sty("\033[38;5;80m")
#define GRY  sty("\033[38;5;245m")
#define RST  sty("\033[0m")
static void ui_init(int *argc, char **argv) {
    int force = 0, off = 0; for (int i = 1; i < *argc;) { if (!strcmp(argv[i], "--no-color")) off = 1; else if (!strcmp(argv[i], "--color")) force = 1; else { i++; continue; } memmove(argv + i, argv + i + 1, sizeof(char *) * (*argc - i)); (*argc)--; }
    const char *nc = getenv("NO_COLOR"), *fc = getenv("FORCE_COLOR"), *term = getenv("TERM"), *lang = getenv("LC_ALL"); if (!lang || !*lang) lang = getenv("LC_CTYPE"); if (!lang || !*lang) lang = getenv("LANG");
    int dumb = term && !strcmp(term, "dumb"); int want = force || (fc && *fc && strcmp(fc, "0")); int okout = !off && !(nc && *nc) && !dumb;
    UI_COLOR = okout && (want || isatty(1)); UI_ERR = okout && (want || isatty(2));
    UI_UTF8 = UI_COLOR || UI_ERR; if (lang && *lang) { UI_UTF8 = 0; for (const char *p = lang; *p; p++) if (!strncasecmp(p, "utf", 3)) UI_UTF8 = 1; } else if (term && !strcmp(term, "linux")) UI_UTF8 = 0;
    if (!(UI_COLOR || UI_ERR)) UI_UTF8 = 0; struct winsize ws; if (!ioctl(1, TIOCGWINSZ, &ws) && ws.ws_col >= 40) UI_W = ws.ws_col > 110 ? 110 : ws.ws_col;
}
static int vlen(const char *s) { int n = 0; for (; *s; s++) { if (*s == '\033') { while (*s && *s != 'm') s++; if (!*s) break; continue; } if (((unsigned char)*s & 0xC0) != 0x80) n++; } return n; }
static void rule(int n) { for (int i = 0; i < n; i++) fputs(UI_UTF8 ? "\xe2\x94\x80" : "-", stdout); }
static void head(const char *t) { printf("\n%s%s%s %s%s%s\n", CYN, UI_UTF8 ? "\xe2\x96\x8c" : "|", RST, BOLD, t, RST); }
static void panel(const char *title, const char **lines, int n) {      /* boxed block; lines may contain colour codes */
    int w = vlen(title) + 6; for (int i = 0; i < n; i++) if (vlen(lines[i]) + 6 > w) w = vlen(lines[i]) + 6; 
    const char *tl = UI_UTF8 ? "\xe2\x95\xad" : "+", *tr = UI_UTF8 ? "\xe2\x95\xae" : "+", *bl = UI_UTF8 ? "\xe2\x95\xb0" : "+", *br = UI_UTF8 ? "\xe2\x95\xaf" : "+", *vb = UI_UTF8 ? "\xe2\x94\x82" : "|";
    printf("%s%s%s %s%s%s %s", GRY, tl, RST, BOLD, title, RST, GRY); rule(w - vlen(title) - 4); printf("%s%s\n", tr, RST);
    for (int i = 0; i < n; i++) { printf("%s%s%s  %s", GRY, vb, RST, lines[i]); for (int k = vlen(lines[i]) + 4; k < w; k++) putchar(' '); printf("%s%s%s\n", GRY, vb, RST); }
    printf("%s%s", GRY, bl); rule(w - 2); printf("%s%s\n", br, RST);
}
static void bar(double f, int w) { if (f < 0) f = 0; if (f > 1) f = 1; int n = (int)(f * w + 0.5); printf("%s", CYN); for (int i = 0; i < w; i++) { if (i == n) printf("%s%s", RST, GRY); fputs(i < n ? (UI_UTF8 ? "\xe2\x96\x88" : "#") : (UI_UTF8 ? "\xe2\x96\x91" : "-"), stdout); } printf("%s", RST); }
static void fmt_time(double s, char *o) { if (s < 90) snprintf(o, 16, "%.0fs", s); else if (s < 5400) snprintf(o, 16, "%.0fm%02.0fs", floor(s / 60), fmod(s, 60)); else snprintf(o, 16, "%.1fh", s / 3600); }
static void print_help(void) {
    const char *c0 = "hrwi-cli  High Refining Waveform Input"; char l1[200], l2[200]; snprintf(l1, sizeof l1, "%srun%s, %sserver%s, %sclient%s, %strain%s, %smeasure%s, %slist%s  -  one dependency-free C file", CYN, RST, CYN, RST, CYN, RST, CYN, RST, CYN, RST, CYN, RST); snprintf(l2, sizeof l2, "%s.hrbf (BFP float)  .hruf (ternary)   CPU + optional CUDA via dlopen%s", GRY, RST);
    const char *ls[] = {l1, l2}; panel(c0, ls, 2);
    struct { const char *cmd, *args, *what; } t[] = {
        {"run", "MODEL [--once TEXT] [-t T] [-k K] [-n N]", "chat with a model, or answer one prompt"},
        {"list", "[DIR ...]", "find .hrbf / .hruf files and show what each is"},
        {"server", "PORT [MODEL] [--host A] [--key K]", "OpenAI-style HTTP endpoint (/v1/chat/completions, /generate)"},
        {"mcp", "MODEL [-t T] [-k K] [-n N] [--tools yes:[..]]", "MCP server on stdin/stdout: tools generate and model_info (for Claude Desktop, Cursor, etc.)"},
        {"squish", "A.hrbf B.hrbf [--out C.hrbf]", "join two models into one (channels and hidden units appended, outputs summed; bigger vocabulary wins)"},
        {"web", "PORT [MODEL] [--host A] [--key K]", "same as server, plus a chat page at http://HOST:PORT/"},
        {"client", "PORT [--host A] [--key K] [--once T|--message J] [--loop true]", "talk to any plain-http OpenAI-style endpoint"},
        {"measure", "[tps|parameters|moe|readout|prefill|all] MODEL", "speed and size of the readout, prefill, parameters"},
        {"train", "NAME hrbf:BITS|hruf PARAMS DATASET [EXPERTS] [PER] [STEPS]", "train on CPU, GPU or both; --tokenizer true:VOCAB  --readout N  --checkpoint yes --every N --resume"},
        {"qlora", "BASE.hrbf DATA.(jsonl|csv|parquet) [STEPS]", "fine-tune a base model into a chat model with low-rank adapters on the frozen BFP base"},
        {"tool", "NAME [ARG...]", "run one tool call directly (test the tool layer); models use them with --tools yes:[...]"},
        {"tokenize", "FILE [--vocab N | --model M]", "token count of a corpus and how long tokenizing took"},
        {"ctrain", "NAME hrbf:BITS PARAMS DATASET [STEPS] --ram MB", "chunked training: only one slice of the weights in RAM at a time; --resume"},
        {"gpucheck", "", "verify GPU gradients against the CPU path"}};
    head("commands"); for (unsigned i = 0; i < sizeof t / sizeof *t; i++) printf("  %s%s%-9s%s %s%s%s\n    %s%s%s\n", BOLD, CYN, t[i].cmd, RST, GRY, t[i].args, RST, DIM, t[i].what, RST);
    head("examples"); printf("  %s$%s hrwi-cli train mybot hrbf:6 2M notes.txt --steps 4000 --device auto\n  %s$%s hrwi-cli train big hruf 3M corpus.txt --tokenizer true:2048 --readout 256\n  %s$%s hrwi-cli server 8080 mybot.hrbf --key secret\n  %s$%s hrwi-cli web 8080 mybot.hrbf   %s# then open http://127.0.0.1:8080/%s\n  %s$%s hrwi-cli client 8080 --key secret --loop true\n", GRY, RST, GRY, RST, GRY, RST, GRY, RST, GRY, RST, GRY, RST);
    printf("\n  %sglobal:%s --no-color / --color   (colour is off automatically when piped or NO_COLOR is set)\n\n", GRY, RST);
}
static long parse_count(const char *s);
/* ------------------------------------------------------------------ small utilities */
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static unsigned long long rs = 88172645463325252ULL;
static float urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (rs >> 11) * (1.0f / 9007199254740992.0f); }
static uint32_t rd32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static float rdf(const uint8_t *p) { uint32_t v = rd32(p); float f; memcpy(&f, &v, 4); return f; }
static uint32_t crc32_(const uint8_t *u, size_t n) { uint32_t c = 0xFFFFFFFFu; for (size_t i = 0; i < n; i++) { c ^= u[i]; for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & -(c & 1)); } return ~c; }
static void die(const char *fmt, const char *a) { fprintf(stderr, "%s%serror%s ", esty("\033[1m"), esty("\033[38;5;203m"), esty("\033[0m")); fprintf(stderr, fmt, a); fputc('\n', stderr); exit(1); }
static uint8_t *slurp(const char *path, long *n) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL; fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(*n + 1); if (!b || fread(b, 1, *n, f) != (size_t)*n) { fclose(f); free(b); return NULL; } fclose(f); b[*n] = 0; return b;
}

/* ------------------------------------------------------------------ model description (also filled by `inspect` without loading weights) */
typedef struct {
    char path[1024], name[256], format[96]; long file_bytes;
    int ok, runnable, fmt;                 /* fmt: 1 = hrbf, 3 = hruf v3 (kinds 1,2), 2 = hruf v1/v2 (not runnable), 0 = unknown */
    int V, M, kind, hidden, H1, H2, bits_k, blk, H;
    long p_embed, p_state, p_readout, p_hidden, p_belt, p_total;   /* parameter counts by role */
    long moe_total, moe_active; int experts;
    double bits_per_weight; int state_floats;
    char note[160];
} Info;

#define KB 1024
static void inspect(const char *path, Info *I) {
    memset(I, 0, sizeof *I); snprintf(I->path, sizeof I->path, "%s", path);
    const char *b = strrchr(path, '/'); snprintf(I->name, sizeof I->name, "%s", b ? b + 1 : path);
    FILE *f = fopen(path, "rb"); if (!f) { snprintf(I->note, sizeof I->note, "cannot open"); return; }
    uint8_t h[64]; size_t got = fread(h, 1, 64, f); fseek(f, 0, SEEK_END); I->file_bytes = ftell(f); fclose(f);
    if (got < 12) { snprintf(I->note, sizeof I->note, "too short"); return; }
    if (!memcmp(h, "HRBF", 4)) {
        I->fmt = 1; I->M = rd32(h + 8); I->H = rd32(h + 12); I->V = rd32(h + 16); I->bits_k = rd32(h + 20); I->blk = rd32(h + 24); int D = 2 * I->M;
        I->p_embed = (long)I->V * D; I->p_state = 2L * I->M + I->H + I->V; I->p_readout = (long)D * I->H + (long)I->H * I->V; I->p_total = I->p_embed + I->p_state + I->p_readout;
        I->bits_per_weight = I->bits_k + 8.0 / I->blk; I->state_floats = D; I->ok = 1; I->runnable = (rd32(h + 4) == 1 && I->V <= 256) || (rd32(h + 4) == 3 && I->V <= 256) || ((rd32(h + 4) == 2 || rd32(h + 4) == 4) && I->V >= 256 && (int)rd32(h + 28) == I->V - 256);
        snprintf(I->format, sizeof I->format, ".hrbf v%u  BFP-%d  M=%d H=%d%s%s", rd32(h + 4), I->bits_k, I->M, I->H, (rd32(h + 4) == 2 || rd32(h + 4) == 4) ? "  +pieces" : "", rd32(h + 4) >= 3 ? "  +token rotation" : ""); I->experts = 1;
    } else if (!memcmp(h, "HRUF", 4)) {
        int ver = rd32(h + 4); I->ok = 1;
        if (ver == 3 && got >= 56) {
            I->fmt = 3; I->M = rd32(h + 8); I->V = rd32(h + 12); I->H1 = rd32(h + 16); I->H2 = rd32(h + 20); int np = rd32(h + 24); I->kind = rd32(h + 28); I->hidden = rd32(h + 32);
            long D = 2L * I->M, F = 2 * D; I->p_embed = I->V * D; I->p_state = 2L * I->M + D; I->p_readout = F * I->V;
            if (I->hidden) I->p_hidden = F * I->H1 + (long)I->H1 * I->H2 + (long)(I->H1 + I->H2) * I->V;
            if (I->kind >= 2) I->p_belt = (long)I->V * KB * (I->kind == 3 ? 3 : 2) + F + 3;
            I->p_total = I->p_embed + I->p_state + I->p_readout + I->p_hidden + I->p_belt; I->bits_per_weight = 1.6; I->state_floats = D; I->experts = 1;
            I->runnable = (I->kind == 1 || I->kind == 2) && !(I->kind == 2 && I->hidden) && I->M <= 512;
            snprintf(I->format, sizeof I->format, ".hruf v3 ternary kind %d%s  M=%d V=%d%s", I->kind, I->hidden ? " +hidden" : "", I->M, I->V, np ? " +pieces" : " bytes");
            if (!I->runnable) snprintf(I->note, sizeof I->note, "kind %d is not supported by this program", I->kind);
        } else {
            I->fmt = 2; I->V = ver >= 2 ? (int)rd32(h + 12) : 0; I->M = (int)rd32(h + 8); I->p_total = 0; I->bits_per_weight = 1.6;
            snprintf(I->format, sizeof I->format, ".hruf v%d ternary %s", ver, ver == 1 ? "intent classifier" : "intent+slot tagger");
            snprintf(I->note, sizeof I->note, "tagger/classifier format: not runnable here");
        }
    } else snprintf(I->note, sizeof I->note, "not an HRWI model file");
}

/* ------------------------------------------------------------------ loaded model (one at a time) */
static Info INFO;
static int V, M, D;
/* hrbf */
static int H, K_, BLK; static unsigned char vocab[256]; static int byte2idx[256]; static float *a_, *b_, *b1, *b2, *Bw, *W1, *W2; static float *zr, *zi;
/* hruf v3 */
static float *ETA = NULL, *ETB = NULL; static int HTOK; static void build_piece_hash(void);
static int KIND, NP, F, H1, H2, HON; static float wR, wR2, sc1, sc2, scG, beta_, gbias; static float *la, *lb, *sc;
static int8_t *E, *R, *Wh1, *Wh2, *R2, *CK, *CV, *Gs; static float *mrun; static int gprev, gprev2; static uint8_t **pc; static int *pl; static int maxl = 1;
static int *hkey, hsz; /* piece hash table: slot -> piece index or -1 */

static void dief(const char *fmt, ...) { fprintf(stderr, "%s%serror%s ", esty("\033[1m"), esty("\033[38;5;203m"), esty("\033[0m")); va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap); fputc('\n', stderr); exit(1); }
static void rdx(void *dst, size_t n, FILE *f, const char *what) { if (fread(dst, 1, n, f) != n) die("short read in %s", what); }
static float *read_matrix(FILE *f, int rows, int cols, int axis, const char *name) {
    int nb = (axis == 1) ? rows * (cols / BLK) : (rows / BLK) * cols; int8_t *ex = malloc(nb); rdx(ex, nb, f, name);
    size_t n = (size_t)rows * cols, rawn = (K_ <= 4) ? (n + 1) / 2 : n; unsigned char *raw = malloc(rawn); rdx(raw, rawn, f, name); float *w = malloc(n * sizeof(float));
    for (int i = 0; i < rows; i++) for (int j = 0; j < cols; j++) {
        size_t idx = (size_t)i * cols + j; int q;
        if (K_ <= 4) { unsigned char byte = raw[idx >> 1]; int u = (idx & 1) ? (byte >> 4) : (byte & 15); q = u - 8; } else q = (int8_t)raw[idx];
        int e = (axis == 1) ? ex[(size_t)i * (cols / BLK) + j / BLK] : ex[(size_t)(i / BLK) * cols + j]; w[idx] = ldexpf((float)q, e);
    }
    free(ex); free(raw); return w;
}
static void unpack5(const uint8_t *u, int8_t *o, size_t n) { for (size_t i = 0; i < n; i += 5) { int v = u[i / 5]; for (int k = 0; k < 5 && i + k < n; k++) { o[i + k] = v % 3 - 1; v /= 3; } } }
static uint32_t hash_b(const uint8_t *s, int n) { uint32_t h = 2166136261u; for (int i = 0; i < n; i++) { h ^= s[i]; h *= 16777619u; } return h; }

static void build_piece_hash(void) {
    hsz = 1; while (hsz < 4 * (NP + 1)) hsz <<= 1; hkey = malloc(sizeof(int) * hsz); for (int i = 0; i < hsz; i++) hkey[i] = -1;
    for (int i = NP - 1; i >= 0; i--) { uint32_t s = hash_b(pc[i], pl[i]) & (hsz - 1); while (hkey[s] >= 0 && !(pl[hkey[s]] == pl[i] && !memcmp(pc[hkey[s]], pc[i], pl[i]))) s = (s + 1) & (hsz - 1); hkey[s] = i; }   /* lowest index wins, as in the JS loader */
}
static void load_model(const char *path) {
    inspect(path, &INFO); if (!INFO.ok || !INFO.fmt) die("%s: not an HRWI model file", path);
    if (!INFO.runnable) { fprintf(stderr, "%s: %s (%s)\n", path, INFO.format, INFO.note[0] ? INFO.note : "unsupported"); exit(1); }
    if (INFO.fmt == 1) {
        FILE *f = fopen(path, "rb"); char mg[4]; rdx(mg, 4, f, "magic"); uint32_t h[7]; rdx(h, sizeof h, f, "header"); M = h[1]; H = h[2]; V = h[3]; K_ = h[4]; BLK = h[5]; D = 2 * M;
        if (D % BLK || H % BLK) die("unsupported block layout in %s", path); uint32_t selflag = 0; if (h[0] >= 3) rdx(&selflag, 4, f, "select flag");
        for (int i = 0; i < 256; i++) byte2idx[i] = -1;
        if (h[0] == 2 || h[0] == 4) { HTOK = 1; NP = (int)h[6]; for (int i = 0; i < 256; i++) { vocab[i] = i; byte2idx[i] = i; } pc = malloc(sizeof *pc * (NP + 1)); pl = malloc(sizeof(int) * (NP + 1));
            for (int i = 0; i < NP; i++) { uint8_t l; rdx(&l, 1, f, "piece length"); pl[i] = l; pc[i] = malloc(l + 1); rdx(pc[i], l, f, "piece"); if (l > maxl) maxl = l; } build_piece_hash(); }
        else { rdx(vocab, V, f, "vocab"); for (int i = 0; i < V; i++) byte2idx[vocab[i]] = i; }
        a_ = malloc(M * 4); b_ = malloc(M * 4); b1 = malloc(H * 4); b2 = malloc(V * 4); rdx(a_, M * 4, f, "a"); rdx(b_, M * 4, f, "b"); rdx(b1, H * 4, f, "b1"); rdx(b2, V * 4, f, "b2");
        if (selflag) { ETA = malloc(4L * V * M); ETB = malloc(4L * V * M); rdx(ETA, 4L * V * M, f, "rotation table a"); rdx(ETB, 4L * V * M, f, "rotation table b"); }
        Bw = read_matrix(f, V, D, 1, "Bw"); W1 = read_matrix(f, D, H, 0, "W1"); W2 = read_matrix(f, H, V, 0, "W2"); fclose(f); zr = calloc(M, 4); zi = calloc(M, 4); return;
    }
    long n; uint8_t *file = slurp(path, &n); if (!file) die("cannot read %s", path);
    M = rd32(file + 8); V = rd32(file + 12); H1 = rd32(file + 16); H2 = rd32(file + 20); NP = rd32(file + 24); KIND = rd32(file + 28); HON = rd32(file + 32);
    wR = rdf(file + 36); wR2 = rdf(file + 40); sc1 = rdf(file + 44); sc2 = rdf(file + 48); D = 2 * M; F = 2 * D;
    if (crc32_(file + 56, n - 56) != rd32(file + 52)) die("%s: checksum mismatch - the file is damaged", path);
    const uint8_t *p = file + 56; pc = malloc(sizeof *pc * (NP + 1)); pl = malloc(sizeof(int) * (NP + 1));
    for (int i = 0; i < NP; i++) { pl[i] = *p++; pc[i] = (uint8_t *)p; p += pl[i]; if (pl[i] > maxl) maxl = pl[i]; }
    la = malloc(4 * M); lb = malloc(4 * M); sc = malloc(4 * D); for (int i = 0; i < M; i++) { la[i] = rdf(p); p += 4; } for (int i = 0; i < M; i++) { lb[i] = rdf(p); p += 4; } for (int i = 0; i < D; i++) { sc[i] = rdf(p); p += 4; }
    E = malloc((size_t)V * D); R = malloc((size_t)F * V); unpack5(p, E, (size_t)V * D); p += ((size_t)V * D + 4) / 5; unpack5(p, R, (size_t)F * V); p += ((size_t)F * V + 4) / 5;
    if (HON) { Wh1 = malloc((size_t)F * H1); Wh2 = malloc((size_t)H1 * H2); R2 = malloc((size_t)(H1 + H2) * V);
        unpack5(p, Wh1, (size_t)F * H1); p += ((size_t)F * H1 + 4) / 5; unpack5(p, Wh2, (size_t)H1 * H2); p += ((size_t)H1 * H2 + 4) / 5; unpack5(p, R2, (size_t)(H1 + H2) * V); p += ((size_t)(H1 + H2) * V + 4) / 5; }
    if (KIND == 2) { CK = malloc((size_t)V * KB); CV = malloc((size_t)V * KB); Gs = malloc(F); unpack5(p, CK, (size_t)V * KB); p += ((size_t)V * KB + 4) / 5; unpack5(p, CV, (size_t)V * KB); p += ((size_t)V * KB + 4) / 5;
        unpack5(p, Gs, F); p += (F + 4) / 5; scG = rdf(p); beta_ = rdf(p + 4); gbias = rdf(p + 8); mrun = calloc(KB, 4); }
    zr = calloc(M, 4); zi = calloc(M, 4);
    build_piece_hash();
}

/* ------------------------------------------------------------------ model interface: reset / step / encode / decode */
static void model_reset(void) {
    memset(zr, 0, 4 * M); memset(zi, 0, 4 * M);
    if (INFO.fmt == 3 && KIND == 2) { memset(mrun, 0, 4 * KB); gprev = gprev2 = -1; }
}
/* ------------------------------------------------------------------ readout kernels: y[0..m) += sum_i x[i] * W[i*ld + j]; 4 rows per pass, vectorised whatever the build flags, AVX2 picked at run time */
#if defined(__GNUC__) && defined(__x86_64__) && !defined(__clang__)
#define HOT __attribute__((optimize("O3"), target_clones("avx2,fma", "default")))
#elif defined(__GNUC__) && !defined(__clang__)
#define HOT __attribute__((optimize("O3")))
#else
#define HOT
#endif
#define GEMV_BODY(WT) \
    int i = 0; for (; i + 4 <= n; i += 4) { float x0 = x[i], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3]; if (x0 == 0 && x1 == 0 && x2 == 0 && x3 == 0) continue; \
        const WT *restrict w0 = W + (size_t)i * ld, *restrict w1 = w0 + ld, *restrict w2 = w1 + ld, *restrict w3 = w2 + ld; \
        for (int j = 0; j < m; j++) y[j] += x0 * w0[j] + x1 * w1[j] + x2 * w2[j] + x3 * w3[j]; } \
    for (; i < n; i++) { float x0 = x[i]; if (x0 == 0) continue; const WT *restrict w0 = W + (size_t)i * ld; for (int j = 0; j < m; j++) y[j] += x0 * w0[j]; }
#if defined(__ARM_NEON) || defined(HRWI_NEON_TEST)
/* hand-written NEON loop: GCC will not auto-vectorise float code for 32-bit ARM NEON without -ffast-math, so the readout would stay scalar. Build with -mfpu=neon (and -march=armv7-a if the compiler asks) */
#if defined(__ARM_NEON)
#include <arm_neon.h>
#else
typedef struct { float v[4]; } float32x4_t;                                     /* plain-C stand-in used only to test this loop on a PC (-DHRWI_NEON_TEST) */
static inline float32x4_t vld1q_f32(const float *p) { float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = p[i]; return r; }
static inline void vst1q_f32(float *p, float32x4_t a) { for (int i = 0; i < 4; i++) p[i] = a.v[i]; }
static inline float32x4_t vmlaq_n_f32(float32x4_t a, float32x4_t b, float c) { for (int i = 0; i < 4; i++) a.v[i] += b.v[i] * c; return a; }
#endif
static void gemv_f_blk(float *restrict y, const float *restrict x, const float *restrict W, int n, int m, int ld) {
    int i = 0;
    for (; i + 4 <= n; i += 4) { float x0 = x[i], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3]; if (x0 == 0 && x1 == 0 && x2 == 0 && x3 == 0) continue;
        const float *w0 = W + (size_t)i * ld, *w1 = w0 + ld, *w2 = w1 + ld, *w3 = w2 + ld; int j = 0;
        for (; j + 4 <= m; j += 4) { float32x4_t a = vld1q_f32(y + j); a = vmlaq_n_f32(a, vld1q_f32(w0 + j), x0); a = vmlaq_n_f32(a, vld1q_f32(w1 + j), x1); a = vmlaq_n_f32(a, vld1q_f32(w2 + j), x2); a = vmlaq_n_f32(a, vld1q_f32(w3 + j), x3); vst1q_f32(y + j, a); }
        for (; j < m; j++) y[j] += x0 * w0[j] + x1 * w1[j] + x2 * w2[j] + x3 * w3[j]; }
    for (; i < n; i++) { float x0 = x[i]; if (x0 == 0) continue; const float *w0 = W + (size_t)i * ld; int j = 0;
        for (; j + 4 <= m; j += 4) vst1q_f32(y + j, vmlaq_n_f32(vld1q_f32(y + j), vld1q_f32(w0 + j), x0));
        for (; j < m; j++) y[j] += x0 * w0[j]; }
}
#else
HOT static void gemv_f_blk(float *restrict y, const float *restrict x, const float *restrict W, int n, int m, int ld) { GEMV_BODY(float) }
#endif
HOT static void gemv_i8_blk(float *restrict y, const float *restrict x, const int8_t *restrict W, int n, int m, int ld) { GEMV_BODY(int8_t) }
static int GEN_THREADS = 1;                      /* --threads for generation: big readout layers are split over output columns */
#ifdef _OPENMP
#define GEMV_PAR(BLK) if (GEN_THREADS > 1 && (long)n * m > 60000 && m >= 32 * GEN_THREADS) { int nt_ = GEN_THREADS, ch = ((m + nt_ - 1) / nt_ + 15) & ~15, nc = (m + ch - 1) / ch; \
        _Pragma("omp parallel for num_threads(GEN_THREADS) schedule(static)") for (int c_ = 0; c_ < nc; c_++) { int j0 = c_ * ch, mc = m - j0 < ch ? m - j0 : ch; BLK(y + j0, x, W + j0, n, mc, m); } return; }
#else
#define GEMV_PAR(BLK)
#endif
static void gemv_f(float *y, const float *x, const float *W, int n, int m) { GEMV_PAR(gemv_f_blk) gemv_f_blk(y, x, W, n, m, m); }
static void gemv_i8(float *y, const float *x, const int8_t *W, int n, int m) { GEMV_PAR(gemv_i8_blk) gemv_i8_blk(y, x, W, n, m, m); }
static void set_threads(int n) {
    if (n < 1) n = 1; if (n > 64) n = 64; GEN_THREADS = n;
#ifndef _OPENMP
    if (n > 1) { fprintf(stderr, "%snote%s this build has no OpenMP, so --threads %d is ignored (rebuild with -fopenmp)\n", esty("\033[38;5;221m"), esty("\033[0m"), n); GEN_THREADS = 1; }
#endif
}
static void hrbf_logits(float *lg) {
    static float *pre = NULL, *z = NULL; static int cap_h = 0, cap_d = 0; if (cap_h < H) { free(pre); pre = malloc(H * 4); cap_h = H; } if (cap_d < D) { free(z); z = malloc(D * 4); cap_d = D; }
    memcpy(z, zr, M * 4); memcpy(z + M, zi, M * 4);
    memcpy(pre, b1, H * 4); gemv_f(pre, z, W1, D, H);
    for (int j = 0; j < H; j++) { float x = pre[j]; pre[j] = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }
    memcpy(lg, b2, V * 4); gemv_f(lg, pre, W2, H, V);
}
static void belt_kw(int p2, int p1, int8_t *o) { (void)p2; for (int k = 0; k < KB; k++) o[k] = CK[(size_t)p1 * KB + k]; }
static inline float clip1(float x) { return x > 1 ? 1 : x < -1 ? -1 : x; }
/* push one token; if lg != NULL also compute next-token scores */
static void model_step(int id, float *lg) {
    if (INFO.fmt == 1) {
        const float *w = Bw + (size_t)id * D;
        const float *aa = ETA ? ETA + (size_t)id * M : a_, *bb = ETA ? ETB + (size_t)id * M : b_;
        for (int m = 0; m < M; m++) { float r = aa[m] * zr[m] - bb[m] * zi[m] + w[m], i = bb[m] * zr[m] + aa[m] * zi[m] + w[M + m]; zr[m] = r; zi[m] = i; }
        if (lg) hrbf_logits(lg); return;
    }
    const int8_t *e = E + (size_t)id * D;
    for (int m = 0; m < M; m++) { float r = la[m] * zr[m] - lb[m] * zi[m] + e[m] * sc[m], i = lb[m] * zr[m] + la[m] * zi[m] + e[M + m] * sc[M + m]; zr[m] = r; zi[m] = i; }
    if (!lg && KIND != 2) return;
    float phi[2048], ms = 0, z[1024]; for (int m = 0; m < M; m++) { z[m] = zr[m]; z[M + m] = zi[m]; } for (int d = 0; d < D; d++) ms += z[d] * z[d];
    float s = 1.0f / sqrtf(ms / D + 1e-5f); for (int d = 0; d < D; d++) { float x = z[d] * s; phi[d] = x; phi[D + d] = x * x - 1.0f; }
    if (KIND == 2) {                                   /* write gate of the bigram belt */
        float zz = gbias, g_ = 0; for (int f = 0; f < F; f++) g_ += Gs[f] * phi[f]; zz += scG * g_; float g = 1.0f / (1.0f + expf(-zz));
        if (gprev >= 0) { int8_t kp[KB]; belt_kw(gprev2, gprev, kp); const int8_t *cv = CV + (size_t)id * KB; for (int k = 0; k < KB; k++) mrun[k] += g * kp[k] * cv[k]; }
        gprev2 = gprev; gprev = id;
    }
    if (!lg) return;
    for (int v = 0; v < V; v++) lg[v] = 0;
    gemv_i8(lg, phi, R, F, V);
    for (int v = 0; v < V; v++) lg[v] *= wR;
    if (HON) {
        float *a1 = calloc(H1, 4), *hh = calloc(H1 + H2, 4), *a2 = calloc(H2, 4), *o = calloc(V, 4);
        gemv_i8(a1, phi, Wh1, F, H1);
        for (int j = 0; j < H1; j++) hh[j] = clip1(a1[j] * sc1);
        gemv_i8(a2, hh, Wh2, H1, H2);
        for (int k = 0; k < H2; k++) hh[H1 + k] = clip1(a2[k] * sc2);
        gemv_i8(o, hh, R2, H1 + H2, V);
        for (int v = 0; v < V; v++) lg[v] += o[v] * wR2; free(a1); free(hh); free(a2); free(o);
    }
    if (KIND == 2) {
        float U[KB]; int8_t ck[KB]; for (int k = 0; k < KB; k++) ck[k] = CK[(size_t)id * KB + k]; for (int k = 0; k < KB; k++) U[k] = mrun[k] * ck[k];
        float c = beta_ / KB; for (int v = 0; v < V; v++) { const int8_t *cv = CV + (size_t)v * KB; float a = 0; for (int k = 0; k < KB; k++) a += U[k] * cv[k]; lg[v] += c * a; }
    }
}
/* text -> token ids (hrbf: byte -> vocab index; hruf: raw bytes, or longest-match pieces) */
static int model_encode(const char *s, int *out, int cap) {
    int n = 0; const uint8_t *u = (const uint8_t *)s, *e = u + strlen(s);
    if (INFO.fmt == 1 && !HTOK) { for (; u < e && n < cap; u++) { int i = byte2idx[*u]; if (i < 0) i = byte2idx[' ']; out[n++] = i >= 0 ? i : 0; } return n; }
    while (u < e && n < cap) {
        int len = maxl < (int)(e - u) ? maxl : (int)(e - u), id = -1;
        for (; len > 1 && NP; len--) { uint32_t s2 = hash_b(u, len) & (hsz - 1); while (hkey[s2] >= 0) { int c = hkey[s2]; if (pl[c] == len && !memcmp(pc[c], u, len)) { id = 256 + c; break; } s2 = (s2 + 1) & (hsz - 1); } if (id >= 0) break; }
        if (id < 0) { id = *u; len = 1; } out[n++] = id; u += len;
    }
    return n;
}
static int model_decode(int id, uint8_t *out) {                /* token id -> bytes */
    if (INFO.fmt == 1 && !HTOK) { out[0] = vocab[id]; return 1; }
    if (id < 256) { out[0] = (uint8_t)id; return 1; }
    if (id - 256 < NP) { memcpy(out, pc[id - 256], pl[id - 256]); return pl[id - 256]; } return 0;
}
static int argmax_(const float *l) { int b = 0; for (int v = 1; v < V; v++) if (l[v] > l[b]) b = v; return b; }
static int sample(const float *lg, float temp, int topk) {
    int *idx = malloc(sizeof(int) * V); for (int i = 0; i < V; i++) idx[i] = i; if (topk > V) topk = V; if (topk < 1) topk = 1;
    for (int i = 0; i < topk; i++) { int best = i; for (int j = i + 1; j < V; j++) if (lg[idx[j]] > lg[idx[best]]) best = j; int t = idx[i]; idx[i] = idx[best]; idx[best] = t; }
    int pick = idx[0];
    if (temp > 0.01f) { float *p = malloc(4 * topk), mx = lg[idx[0]], s = 0; for (int i = 0; i < topk; i++) { p[i] = expf((lg[idx[i]] - mx) / temp); s += p[i]; }
        float r = urand() * s; pick = idx[topk - 1]; for (int i = 0; i < topk; i++) { r -= p[i]; if (r <= 0) { pick = idx[i]; break; } } free(p); }
    free(idx); return pick;
}

/* ------------------------------------------------------------------ generation (what "answering" means depends on the model) */
typedef struct { float temp; int topk, maxn, raw, preformatted; } Gen;     /* raw: plain continuation; preformatted: prompt already holds the "U: ..\nB:" turns but the reply still stops at a newline */
/* ------------------------------------------------------------------ tools: let the model act (time, files, commands)
 * The model writes   <tool>NAME|arg|arg</tool>   in its reply; the runtime executes it, appends   <result>...</result>   and lets the model continue its turn.
 * Safe tools run directly; tools that change things ask first (run/serve without a terminal: they are refused unless --tools-confirm no).
 * File tools are confined to --tools-dir. `run` is NOT a sandbox: it runs a shell command as you, in that directory, with a time limit.
 */
#include <time.h>
#include <dirent.h>
#include <limits.h>
#include <sys/stat.h>
static const char *ltrim(const char *s);
enum { T_TIME = 1, T_LIST = 2, T_READ = 4, T_CREATE = 8, T_WRITE = 16, T_APPEND = 32, T_REPLACE = 64, T_MKDIR = 128, T_DELETE = 256, T_RUN = 512 };
static const struct { const char *name; int bit, danger; const char *usage; } TOOLDEF[] = {
    {"time", T_TIME, 0, "time"}, {"list", T_LIST, 0, "list|DIR"}, {"read", T_READ, 0, "read|FILE"}, {"create", T_CREATE, 1, "create|FILE"}, {"write", T_WRITE, 1, "write|FILE|TEXT"},
    {"append", T_APPEND, 1, "append|FILE|TEXT"}, {"replace", T_REPLACE, 1, "replace|FILE|OLD|NEW"}, {"mkdir", T_MKDIR, 1, "mkdir|DIR"}, {"delete", T_DELETE, 1, "delete|FILE"}, {"run", T_RUN, 1, "run|COMMAND"}};
#define NTOOLDEF ((int)(sizeof TOOLDEF / sizeof *TOOLDEF))
static char *SYSTEM_TXT = NULL;
static int TOOLS_MASK = 0, TOOLS_CONFIRM = 1, TOOLS_TIMEOUT = 10, TOOLS_ROUNDS = 4; static char TOOLS_DIR[PATH_MAX] = "."; static void (*tool_log_cb)(const char *) = NULL; static int TOOLS_NOTTY_OK = 0;
static int tools_parse_list(const char *spec) {              /* "yes", "all", "yes:[time,read]", "yes:time,read", "no" */
    if (!strcmp(spec, "no") || !strcmp(spec, "false") || !strcmp(spec, "0")) return 0;
    if (!strcmp(spec, "yes") || !strcmp(spec, "true") || !strcmp(spec, "1")) return T_TIME | T_LIST | T_READ;     /* the read-only set */
    if (!strcmp(spec, "all") || !strcmp(spec, "yes:all") || !strcmp(spec, "yes:*")) return (1 << 10) - 1;
    if (strncmp(spec, "yes:", 4)) die("--tools must be no, yes, all or yes:[time,list,read,create,write,append,replace,mkdir,delete,run] (got %s)", spec);
    int m = 0; char *s = strdup(spec + 4), *p = s; while (*p) { while (*p == '[' || *p == ']' || *p == ',' || *p == ' ' || *p == '"' || *p == '\'') p++; if (!*p) break; char *e = p; while (*e && *e != ',' && *e != ']' && *e != ' ') e++; char sv = *e; *e = 0;
        int f = 0; for (int i = 0; i < NTOOLDEF; i++) if (!strcmp(TOOLDEF[i].name, p)) { m |= TOOLDEF[i].bit; f = 1; } if (!strcmp(p, "all")) { m = (1 << 10) - 1; f = 1; } if (!f && *p) die("unknown tool \"%s\" (tools: time list read create write append replace mkdir delete run)", p); *e = sv; p = e; }
    free(s); return m;
}
static int tools_strip(int argc, char **argv) {               /* consume the --tools* options from argv; returns the new argc */
    int o = 0; char rp[PATH_MAX]; for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--tools") && i + 1 < argc) TOOLS_MASK = tools_parse_list(argv[++i]);
        else if (!strncmp(argv[i], "--tools=", 8)) TOOLS_MASK = tools_parse_list(argv[i] + 8);
        else if (!strcmp(argv[i], "--system") && i + 1 < argc) { SYSTEM_TXT = strdup(argv[++i]); }
        else if (!strcmp(argv[i], "--system-file") && i + 1 < argc) { long sn; uint8_t *sb = slurp(argv[i + 1], &sn); if (!sb) die("cannot read --system-file %s", argv[i + 1]); SYSTEM_TXT = (char *)sb; i++; }
        else if (!strcmp(argv[i], "--tools-dir") && i + 1 < argc) { if (!realpath(argv[i + 1], rp)) die("--tools-dir %s: no such directory", argv[i + 1]); snprintf(TOOLS_DIR, sizeof TOOLS_DIR, "%s", rp); i++; }
        else if (!strcmp(argv[i], "--tools-confirm") && i + 1 < argc) { i++; TOOLS_CONFIRM = strcmp(argv[i], "no") && strcmp(argv[i], "false") && strcmp(argv[i], "0"); }
        else if (!strcmp(argv[i], "--tools-timeout") && i + 1 < argc) { TOOLS_TIMEOUT = atoi(argv[++i]); if (TOOLS_TIMEOUT < 1) TOOLS_TIMEOUT = 1; }
        else if (!strcmp(argv[i], "--tools-rounds") && i + 1 < argc) { TOOLS_ROUNDS = atoi(argv[++i]); if (TOOLS_ROUNDS < 1) TOOLS_ROUNDS = 1; }
        else argv[o++] = argv[i]; }
    if (SYSTEM_TXT) { size_t l = strlen(SYSTEM_TXT); while (l && (SYSTEM_TXT[l - 1] == '\n' || SYSTEM_TXT[l - 1] == ' ')) SYSTEM_TXT[--l] = 0; if (l > 6000) die("--system text is %s bytes; keep it under 6000 (it is re-read by the model on every turn)", "too long"); if (!l) SYSTEM_TXT = NULL; }
    if (!realpath(TOOLS_DIR, rp)) die("--tools-dir %s is not a directory", TOOLS_DIR); snprintf(TOOLS_DIR, sizeof TOOLS_DIR, "%s", rp); return o;
}
static int tool_path(const char *rel, char *out, int must_exist) {       /* resolve inside TOOLS_DIR only: no .., no symlink escapes */
    char cand[PATH_MAX * 2], rp[PATH_MAX]; if (!rel || !*rel) return 0; size_t rl = strlen(TOOLS_DIR);
    if (rel[0] == '/') snprintf(cand, sizeof cand, "%s", rel); else snprintf(cand, sizeof cand, "%s/%s", TOOLS_DIR, rel);
    if (must_exist) { if (!realpath(cand, rp)) return 0; }
    else { char *sl = strrchr(cand, '/'); if (!sl || !sl[1] || !strcmp(sl + 1, "..") || !strcmp(sl + 1, ".")) return 0; *sl = 0; char par[PATH_MAX]; if (!realpath(cand[0] ? cand : "/", par)) return 0; snprintf(rp, sizeof rp, "%s/%s", par, sl + 1); }
    if (strncmp(rp, TOOLS_DIR, rl) || (rp[rl] && rp[rl] != '/')) return 0; snprintf(out, PATH_MAX, "%s", rp); return 1;
}
static int tool_ask(const char *what) {
    if (!TOOLS_CONFIRM) return 1; if (!isatty(0) || TOOLS_NOTTY_OK == -1) return 0;
    fprintf(stderr, "\n  %s? tool wants to:%s %s\n  allow? [y/N] ", sty("\033[38;5;221m"), RST, what); fflush(stderr); char a[32]; if (!fgets(a, sizeof a, stdin)) return 0; return a[0] == 'y' || a[0] == 'Y';
}
static void tool_trunc(char *s, size_t cap) { size_t n = strlen(s); if (n >= cap) { s[cap - 12] = 0; strcat(s, "...[cut]"); } }
static void tool_exec(const char *name, char *a1, char *a2, char *a3, char *res, size_t cap) {
    int bit = 0, danger = 0; for (int i = 0; i < NTOOLDEF; i++) if (!strcmp(TOOLDEF[i].name, name)) { bit = TOOLDEF[i].bit; danger = TOOLDEF[i].danger; }
    if (!bit) { snprintf(res, cap, "error: unknown tool %s", name); return; } if (!(TOOLS_MASK & bit)) { snprintf(res, cap, "error: tool %s is not enabled", name); return; }
    char p[PATH_MAX], what[600]; res[0] = 0;
    #define NEED(x, msg) if (!(x) || !*(x)) { snprintf(res, cap, "error: %s", msg); return; }
    #define PATHOK(f, ex) if (!tool_path(f, p, ex)) { snprintf(res, cap, "error: path %s is outside the allowed directory or does not exist", f ? f : ""); return; }
    #define ASK(...) if (danger) { snprintf(what, sizeof what, __VA_ARGS__); if (!tool_ask(what)) { snprintf(res, cap, "error: the user did not allow this action"); return; } }
    if (bit == T_TIME) { time_t n = time(NULL); struct tm tm; localtime_r(&n, &tm); char b[96]; strftime(b, sizeof b, "%Y-%m-%d %H:%M:%S %Z, %A", &tm); snprintf(res, cap, "%s (unix %ld)", b, (long)n); return; }
    if (bit == T_LIST) { PATHOK(a1 && *a1 ? a1 : ".", 1); DIR *d = opendir(p); if (!d) { snprintf(res, cap, "error: cannot open directory"); return; } struct dirent *e; size_t o = 0;
        while ((e = readdir(d)) && o + 300 < cap) { if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue; char fp[PATH_MAX * 2]; struct stat st; snprintf(fp, sizeof fp, "%s/%s", p, e->d_name); int isd = !stat(fp, &st) && S_ISDIR(st.st_mode); o += snprintf(res + o, cap - o, "%s%s\n", e->d_name, isd ? "/" : ""); }
        closedir(d); if (!o) snprintf(res, cap, "(empty)"); return; }
    if (bit == T_READ) { NEED(a1, "usage read|FILE"); PATHOK(a1, 1); FILE *f = fopen(p, "rb"); if (!f) { snprintf(res, cap, "error: cannot open file"); return; } size_t n = fread(res, 1, cap - 1, f); res[n] = 0; int more = fgetc(f) != EOF; fclose(f); if (more) tool_trunc(res, cap); if (!n) snprintf(res, cap, "(empty file)"); return; }
    if (bit == T_CREATE) { NEED(a1, "usage create|FILE"); PATHOK(a1, 0); ASK("create file %s", p); int fd = open(p, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0644); if (fd < 0) { snprintf(res, cap, "error: cannot create (does it already exist?)"); return; } close(fd); snprintf(res, cap, "ok: created %s", a1); return; }
    if (bit == T_WRITE || bit == T_APPEND) { NEED(a1, "usage write|FILE|TEXT"); PATHOK(a1, 0); const char *tx = a2 ? a2 : ""; ASK("%s %zu bytes %s %s", bit == T_WRITE ? "write" : "append", strlen(tx), bit == T_WRITE ? "to (overwriting)" : "to", p);
        int fd = open(p, O_WRONLY | O_CREAT | O_NOFOLLOW | (bit == T_WRITE ? O_TRUNC : O_APPEND), 0644); if (fd < 0) { snprintf(res, cap, "error: cannot open file for writing"); return; } size_t n = strlen(tx); ssize_t w = write(fd, tx, n); close(fd); if (w != (ssize_t)n) { snprintf(res, cap, "error: short write"); return; } snprintf(res, cap, "ok: %s %zu bytes", bit == T_WRITE ? "wrote" : "appended", n); return; }
    if (bit == T_REPLACE) { NEED(a1, "usage replace|FILE|OLD|NEW"); NEED(a2, "usage replace|FILE|OLD|NEW"); PATHOK(a1, 1); ASK("edit %s: replace \"%.60s\" with \"%.60s\"", p, a2, a3 ? a3 : ""); FILE *f = fopen(p, "rb"); if (!f) { snprintf(res, cap, "error: cannot open file"); return; }
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); if (n > (8 << 20)) { fclose(f); snprintf(res, cap, "error: file too large to edit"); return; } char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) n = 0; b[n] = 0; fclose(f);
        char *hit = strstr(b, a2); if (!hit) { free(b); snprintf(res, cap, "error: the text to replace was not found"); return; } const char *nw = a3 ? a3 : ""; size_t pre = hit - b, ol = strlen(a2), nl = strlen(nw); char *o = malloc(n + nl + 1); memcpy(o, b, pre); memcpy(o + pre, nw, nl); memcpy(o + pre + nl, hit + ol, n - pre - ol); size_t tot = n - ol + nl;
        int fd = open(p, O_WRONLY | O_TRUNC | O_NOFOLLOW); int ok = fd >= 0 && write(fd, o, tot) == (ssize_t)tot; if (fd >= 0) close(fd); free(b); free(o); snprintf(res, cap, ok ? "ok: replaced 1 occurrence" : "error: could not write the file"); return; }
    if (bit == T_MKDIR) { NEED(a1, "usage mkdir|DIR"); PATHOK(a1, 0); ASK("create directory %s", p); snprintf(res, cap, mkdir(p, 0755) ? "error: cannot create directory" : "ok: created directory"); return; }
    if (bit == T_DELETE) { NEED(a1, "usage delete|FILE"); PATHOK(a1, 1); if (!strcmp(p, TOOLS_DIR)) { snprintf(res, cap, "error: refusing to delete the tools directory"); return; } struct stat st; if (lstat(p, &st) || S_ISDIR(st.st_mode)) { snprintf(res, cap, "error: not a file (directories are not deleted)"); return; } ASK("DELETE file %s", p); snprintf(res, cap, unlink(p) ? "error: cannot delete" : "ok: deleted"); return; }
    if (bit == T_RUN) { NEED(a1, "usage run|COMMAND"); ASK("run shell command in %s: %s", TOOLS_DIR, a1); int pf[2]; if (pipe(pf)) { snprintf(res, cap, "error: pipe failed"); return; } fflush(NULL); pid_t pid = fork();
        if (pid == 0) { close(pf[0]); dup2(pf[1], 1); dup2(pf[1], 2); close(pf[1]); int dn = open("/dev/null", O_RDONLY); if (dn >= 0) dup2(dn, 0); if (chdir(TOOLS_DIR)) _exit(126); alarm(TOOLS_TIMEOUT); execl("/bin/sh", "sh", "-c", a1, (char *)NULL); _exit(127); }
        close(pf[1]); size_t o = 0; ssize_t r; while (o + 1 < cap && (r = read(pf[0], res + o, cap - 1 - o)) > 0) o += r; res[o] = 0; char junk[256]; while (read(pf[0], junk, sizeof junk) > 0) {} close(pf[0]); int st = 0; waitpid(pid, &st, 0);
        if (WIFSIGNALED(st) && WTERMSIG(st) == SIGALRM) { size_t l = strlen(res); snprintf(res + l, cap - l, "%s[stopped: more than %d s]", l ? "\n" : "", TOOLS_TIMEOUT); } else if (WIFEXITED(st) && WEXITSTATUS(st)) { size_t l = strlen(res); snprintf(res + l, cap - l, "%s[exit code %d]", l ? "\n" : "", WEXITSTATUS(st)); } else if (!res[0]) snprintf(res, cap, "(no output)"); return; }
}
/* run the call text between <tool> and </tool>; the result is written to res */
static void tool_call(const char *body, char *res, size_t cap) {
    char *b = strdup(body), *a[3] = {NULL, NULL, NULL}; char *name = b; while (*name == ' ' || *name == '\n') name++; char *bar = strchr(name, '|'); int n = 0;
    if (bar) { *bar = 0; char *rest = bar + 1; int bit = 0; for (int i = 0; i < NTOOLDEF; i++) if (!strcmp(TOOLDEF[i].name, name)) bit = TOOLDEF[i].bit;
        int maxa = bit == T_REPLACE ? 3 : (bit == T_WRITE || bit == T_APPEND) ? 2 : 1; a[n++] = rest; while (n < maxa) { char *nx = strchr(a[n - 1], '|'); if (!nx) break; *nx = 0; a[n++] = nx + 1; } }
    char *e = name + strlen(name); while (e > name && (e[-1] == ' ' || e[-1] == '\n')) *--e = 0;
    for (int i = 0; i < 3; i++) if (a[i] && i == 0) { char *s = a[0]; while (*s == ' ') s++; a[0] = s; if (n == 1) { char *t = s + strlen(s); while (t > s && (t[-1] == '\n' || t[-1] == ' ')) *--t = 0; } }
    tool_exec(name, a[0], a[1], a[2], res, cap); tool_trunc(res, cap); free(b);
}
static const char *tools_hint(void) {
    static char h[1200]; if (h[0]) return h; size_t o = snprintf(h, sizeof h, "Tools: "); int first = 1; for (int i = 0; i < NTOOLDEF; i++) if (TOOLS_MASK & TOOLDEF[i].bit) { o += snprintf(h + o, sizeof h - o, "%s<tool>%s</tool>", first ? "" : " ", TOOLDEF[i].usage); first = 0; }
    snprintf(h + o, sizeof h - o, "\nThe result comes back as <result>...</result>.\n\n"); return h;
}
static int open_tool(const char *s) { const char *o = strstr(s, "<tool>"); if (!o) return 0; return strstr(o, "</tool>") == NULL; }
static int cmd_tool(int argc, char **argv) {                 /* hrwi-cli tool NAME [ARG...]  runs one tool call directly (to test the tool layer) */
    argc = tools_strip(argc, argv); if (argc < 1) { printf("usage: hrwi-cli tool NAME [ARG...] [--tools yes:[...]] [--tools-dir DIR] [--tools-confirm no]\n  tools:"); for (int i = 0; i < NTOOLDEF; i++) printf(" %s", TOOLDEF[i].usage); printf("\n"); return 1; }
    if (!TOOLS_MASK) TOOLS_MASK = (1 << 10) - 1; char body[8192]; size_t o = snprintf(body, sizeof body, "%s", argv[0]); for (int i = 1; i < argc && o + 2 < sizeof body; i++) o += snprintf(body + o, sizeof body - o, "|%s", argv[i]);
    char res[8192]; tool_call(body, res, sizeof res); printf("%s\n", res); return !strncmp(res, "error:", 6); 
}

static long CACHE_HIT_TOKENS = 0;
static int gen_reply_core(const char *text, char *out, int cap, const Gen *g, int *ntok_out) {
    size_t tl_ = strlen(text) + 64; float *lg = malloc(4 * V); int *ids = malloc(sizeof(int) * tl_); char *prompt = malloc(tl_ + 16); int n = 0, ntok = 0; out[0] = 0; model_reset();
    if (INFO.fmt == 3 && KIND == 2) {                  /* Echobot: feed  \x01 text \x02  then read what it writes until \x03 or \x02 */
        int k = model_encode(text, ids, (int)tl_); model_step(2, NULL); for (int i = 0; i < k; i++) model_step(ids[i], NULL); model_step(2, lg);
        while (n < cap - 1 && n < g->maxn) { int t = argmax_(lg); if (t == 3 || t == 2) break; out[n++] = (char)t; ntok++; model_step(t, lg); } out[n] = 0; *ntok_out = ntok + k + 2; free(lg); free(ids); free(prompt); return n;
    }
    if (g->raw || g->preformatted) snprintf(prompt, tl_ + 16, "%s", text); else if (INFO.fmt == 1) snprintf(prompt, tl_ + 16, "U: %s\nB:", text); else snprintf(prompt, tl_ + 16, "You: %s\nBot:", text);
    int k = model_encode(prompt, ids, (int)strlen(prompt) + 8); if (k == 0) { free(lg); free(ids); free(prompt); *ntok_out = 0; return 0; }
    /* prompt-state cache: the state after a prompt is a function of its tokens only, so when a new prompt starts with the tokens of the previous one (chat history, tool rounds, a repeated system prompt) the saved state is restored and only the new tokens are read */
    static int *c_ids = NULL; static int c_n = 0, c_cap = 0; static float *c_zr = NULL, *c_zi = NULL; static int c_off = -1; if (c_off < 0) c_off = getenv("HRWI_NOCACHE") != NULL;
    int start = 0; if (!c_off && c_n > 0 && c_n <= k - 1 && !memcmp(ids, c_ids, sizeof(int) * c_n)) { memcpy(zr, c_zr, 4 * M); memcpy(zi, c_zi, 4 * M); start = c_n; CACHE_HIT_TOKENS += c_n; }
    for (int i = start; i < k; i++) { if (!c_off && i == k - 1) { if (k - 1 > c_cap) { c_cap = k + 256; c_ids = realloc(c_ids, sizeof(int) * c_cap); } if (!c_zr) { c_zr = malloc(4 * M); c_zi = malloc(4 * M); } memcpy(c_ids, ids, sizeof(int) * (k - 1)); c_n = k - 1; memcpy(c_zr, zr, 4 * M); memcpy(c_zi, zi, 4 * M); } model_step(ids[i], i == k - 1 ? lg : NULL); }
    ntok = k;
    for (int i = 0; i < g->maxn; i++) {
        int t = sample(lg, g->temp, g->topk); uint8_t bb[64]; int bl = model_decode(t, bb);
        if (n + bl >= cap - 1) break; memcpy(out + n, bb, bl); n += bl; out[n] = 0; ntok++; model_step(t, lg);
        if (TOOLS_MASK && !g->raw) { if (n >= 7 && !strcmp(out + n - 7, "</tool>")) break; if (n > 0 && out[n - 1] == '\n' && !open_tool(out)) { n--; break; } continue; }     /* a tool call may span lines */
        if (!g->raw && n > 0 && out[n - 1] == '\n') { n--; break; }              /* chat replies are one line */
    }
    out[n] = 0; while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == ' ')) out[--n] = 0; *ntok_out = ntok; free(lg); free(ids); free(prompt); return n;
}
/* generation with tools: run the model; when it ends its text with a tool call, execute it, feed the result back and let it continue the same turn */
static int gen_reply(const char *text, char *out, int cap, const Gen *g, int *ntok_out) {
    if ((!TOOLS_MASK && !SYSTEM_TXT) || g->raw || (INFO.fmt == 3 && KIND == 2)) return gen_reply_core(text, out, cap, g, ntok_out);
    const char *pu = INFO.fmt == 1 ? "U:" : "You:", *pb = INFO.fmt == 1 ? "B:" : "Bot:"; static char *hbuf; free(hbuf); size_t hl = (SYSTEM_TXT ? strlen(SYSTEM_TXT) + 2 : 0) + (TOOLS_MASK ? strlen(tools_hint()) : 0) + 1; hbuf = malloc(hl); snprintf(hbuf, hl, "%s%s%s", SYSTEM_TXT ? SYSTEM_TXT : "", SYSTEM_TXT ? "\n\n" : "", TOOLS_MASK ? tools_hint() : ""); const char *hint = hbuf;
    size_t plen = strlen(text) + strlen(hint) + 64; char *prompt = malloc(plen + (size_t)TOOLS_ROUNDS * 20000), *seg = malloc(cap), *res = malloc(8192); int total = 0; size_t o = 0; out[0] = 0;
    if (g->preformatted) o = snprintf(prompt, plen, "%s%s", hint, text); else o = snprintf(prompt, plen, "%s%s %s\n%s", hint, pu, text, pb);
    Gen g2 = *g; g2.preformatted = 1; size_t ol = 0; char failed[8][512]; int nfail = 0;
    for (int round = 0; round <= TOOLS_ROUNDS; round++) {
        int nt = 0; gen_reply_core(prompt, seg, cap, &g2, &nt); total += nt; char *c = strstr(seg, "<tool>"), *e = c ? strstr(c, "</tool>") : NULL;
        if (!c || !e || round == TOOLS_ROUNDS) { if (c && !e) *c = 0; ol += snprintf(out + ol, cap - ol, "%s%s", ol ? " " : "", ltrim(seg)); break; }
        *e = 0; char body[8192]; snprintf(body, sizeof body, "%s", c + 6); *c = 0; { const char *s = ltrim(seg); if (*s) ol += snprintf(out + ol, cap - ol, "%s%s", ol ? " " : "", s); }
        { int rep = 0; for (int f = 0; f < nfail; f++) if (!strcmp(failed[f], body)) rep = 1;                       /* same call that already failed: do not run it again */
          if (rep) snprintf(res, 8192, "error: you already sent this exact call and it failed. Change the arguments or answer without it."); else { tool_call(body, res, 8192);
              if ((!strncmp(res, "error", 5) || strstr(res, "[exit code ") || strstr(res, "timed out")) && nfail < 8) snprintf(failed[nfail++], 512, "%s", body); } }
        char line[700]; snprintf(line, sizeof line, "tool %.80s -> %.400s", body, res); for (char *q = line; *q; q++) if (*q == '\n') *q = ' '; if (tool_log_cb) tool_log_cb(line); else fprintf(stderr, "  %s%s%s\n", sty("\033[2m"), line, RST);
        o += snprintf(prompt + o, plen + (size_t)TOOLS_ROUNDS * 20000 - o, "%s<tool>%s</tool>\n<result>%s</result>\n", ltrim(seg)[0] ? ltrim(seg) : "", body, res);
    }
    *ntok_out = total; free(prompt); free(seg); free(res); return (int)strlen(out);
}
static const char *ltrim(const char *s) { while (*s == ' ' || *s == '\n') s++; return s; }
static void unescape_(char *s) { char *w = s; for (char *r = s; *r; r++) { if (r[0] == '\\' && r[1] == 'n') { *w++ = '\n'; r++; } else *w++ = *r; } *w = 0; }

/* ------------------------------------------------------------------ run */
static char TERM_BUF[3000]; static size_t TERM_N = 0; static char TERM_MSG[3400];
/* "!command" in the chat runs a shell command and feeds its output to the model along with the next message */
static char *term_apply(char *line) { if (!TERM_N) return line; snprintf(TERM_MSG, sizeof TERM_MSG, "<terminal>%s</terminal> %s", TERM_BUF, line); TERM_N = 0; for (char *p = TERM_MSG; *p; p++) if (*p == '\n') *p = ' '; return TERM_MSG; }
static int cmd_run(int argc, char **argv) {
    argc = tools_strip(argc, argv);
    const char *path = NULL, *once = NULL, *check = NULL; Gen g = {0.5f, 20, 160, 0}; int info = 0, bench = 0, hist = 0, nthreads = 1; long ctx_size = 8192;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--once") && i + 1 < argc) once = argv[++i]; else if (!strcmp(argv[i], "--check") && i + 1 < argc) check = argv[++i];
        else if (!strcmp(argv[i], "--info")) info = 1; else if (!strcmp(argv[i], "--bench")) bench = 1; else if (!strcmp(argv[i], "--raw")) g.raw = 1;
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) g.temp = atof(argv[++i]); else if (!strcmp(argv[i], "-k") && i + 1 < argc) g.topk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) g.maxn = atoi(argv[++i]); else if (!strcmp(argv[i], "-s") && i + 1 < argc) rs ^= (unsigned long long)atoll(argv[++i]) * 2654435761ULL;
        else if (!strcmp(argv[i], "--history") && i + 1 < argc) hist = atoi(argv[++i]); else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if ((!strcmp(argv[i], "--context-size") || !strcmp(argv[i], "--ctx")) && i + 1 < argc) { ctx_size = parse_count(argv[++i]); if (ctx_size < 64 || ctx_size > (1L << 30)) die("--context-size must be 64 bytes .. 1 GB (got %s)", argv[i]); hist = hist ? hist : 1; }
        else if (argv[i][0] != '-' && !path) path = argv[i]; else die("unknown option %s", argv[i]);
    }
    if (!path) die("usage: hrwi-cli run MODEL [--once TEXT | --info | --bench | --check PROMPT] [-t T] [-k K] [-n N] [-s SEED] [--threads N] [--context-size BYTES] [--history N] [--raw]%s", "");
    if (g.maxn > 1000) g.maxn = 1000; set_threads(nthreads); load_model(path);
    if (info) {
        printf("%s\n%ld parameters (%.2f bits/weight), file %ld bytes (%.0f KB), vocabulary %d, state per conversation %d floats (%d bytes), no cache that grows with length\ncontext: %ld bytes of text RAM (+%ld bytes of token ids) kept and re-read each turn; the oldest text is dropped when it does not fit; generation threads: %d\n",
               INFO.format, INFO.p_total, INFO.bits_per_weight, INFO.file_bytes, INFO.file_bytes / 1024.0, V, INFO.state_floats, INFO.state_floats * 4, ctx_size, ctx_size * 4, GEN_THREADS); return 0; }
    if (check) { char *p = strdup(check); unescape_(p); float *lg = malloc(4 * V); int *ids = malloc(sizeof(int) * (strlen(p) + 8)); int k = model_encode(p, ids, (int)strlen(p) + 8); model_reset();
        for (int i = 0; i < k; i++) model_step(ids[i], i == k - 1 ? lg : NULL);
        int idx[5]; for (int i = 0; i < V && i < 5; i++) idx[i] = i;
        int *o = malloc(sizeof(int) * V); for (int i = 0; i < V; i++) o[i] = i; for (int i = 0; i < 5; i++) { int best = i; for (int j = i + 1; j < V; j++) if (lg[o[j]] > lg[o[best]]) best = j; int t = o[i]; o[i] = o[best]; o[best] = t; idx[i] = o[i]; }
        for (int i = 0; i < 5; i++) { uint8_t bb[64]; int bl = model_decode(idx[i], bb); (void)bl; printf("%d:%.4f%s", INFO.fmt == 1 ? bb[0] : idx[i], lg[idx[i]], i < 4 ? " " : "\n"); } return 0; }
    if (bench) { float *lg = malloc(4 * V); model_reset(); double t0 = now_s(); int n = 2000; for (int i = 0; i < n; i++) model_step(i % V, lg); double s = now_s() - t0; printf("%d tokens in %.3f s = %.0f tokens/s (state update + full next-token scores, 1 thread)\n", n, s, n / s); return 0; }
    char out[8192]; const char *ru = INFO.fmt == 1 ? "U:" : "You:", *rb = INFO.fmt == 1 ? "B:" : "Bot:";
    char *ctx = malloc(ctx_size + 1), *prompt = malloc(ctx_size + 1); size_t clen = 0, dropped_total = 0; ctx[0] = 0;                     /* the context: ctx_size bytes of RAM */
    if (once) { char *t = strdup(once); size_t room = ctx_size > 32 ? ctx_size - 32 : 1; if (strlen(t) > room) { size_t cut = strlen(t) - room; while (cut < strlen(t) && ((unsigned char)t[cut] & 0xC0) == 0x80) cut++; fprintf(stderr, "%snote%s prompt is %zu bytes; the oldest %zu were dropped to fit --context-size %ld\n", esty("\033[38;5;221m"), esty("\033[0m"), strlen(t), cut, ctx_size); memmove(t, t + cut, strlen(t + cut) + 1); }
        int nt; gen_reply(t, out, sizeof out, &g, &nt); printf("%s\n", ltrim(out)); return 0; }
    printf("%s%s%s %s(%ld parameters)%s  %s/reset clears the context, !cmd feeds terminal output to the model, /quit exits%s\n", BOLD, INFO.format, RST, GRY, INFO.p_total, RST, GRY, RST);
    printf("%scontext %ld bytes%s%s  threads %d%s\n", GRY, ctx_size, hist ? "" : " (single messages; add --history to keep earlier turns)", "", GEN_THREADS, RST); char line[4096];
    while (printf(UI_COLOR ? "%s%syou \xe2\x80\xba%s " : "you> ", BLU, BOLD, RST), fflush(stdout), fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0; if (!strcmp(line, "/quit")) break; if (!strcmp(line, "/reset")) { clen = 0; ctx[0] = 0; TERM_N = 0; continue; } if (!line[0]) continue;
        if (line[0] == '!') { FILE *pp = popen(line[1] ? line + 1 : "true", "r"); if (!pp) { printf("  cannot run that\n"); continue; } size_t tn = fread(TERM_BUF, 1, sizeof TERM_BUF - 1, pp); TERM_BUF[tn] = 0; int more = fgetc(pp) != EOF; pclose(pp); TERM_N = tn;
            printf("%s%s%s%s\n  %s(%zu bytes fed to the model with your next message%s)%s\n", GRY, TERM_BUF, more ? "\n[cut]" : "", RST, GRY, tn, more ? ", output was cut" : "", RST); continue; }
        int nt; char *msg = term_apply(line); size_t room = ctx_size > 48 ? ctx_size - 48 : 1;                                 /* room for "U: ... \nB:" around the message */
        if (strlen(msg) > room) { size_t cut = strlen(msg) - room; while (msg[cut] && ((unsigned char)msg[cut] & 0xC0) == 0x80) cut++; msg += cut; dropped_total += cut; }
        size_t need = strlen(ru) + strlen(msg) + strlen(rb) + 4; size_t dropped = 0;
        if (hist && !(INFO.fmt == 3 && KIND == 2)) {                                       /* keep the newest turns that fit with the new message */
            while (clen + need > (size_t)ctx_size && clen > 0) { char *nx = strstr(ctx, "\n\n"); size_t cut = nx ? (size_t)(nx - ctx) + 2 : clen; if (cut > clen) cut = clen; memmove(ctx, ctx + cut, clen - cut + 1); clen -= cut; dropped += cut; }
            snprintf(prompt, ctx_size + 1, "%s%s %s\n%s", ctx, ru, msg, rb); Gen g2 = g; g2.preformatted = 1; gen_reply(prompt, out, sizeof out, &g2, &nt); }
        else gen_reply(msg, out, sizeof out, &g, &nt);
        dropped_total += dropped;
        if (UI_COLOR) printf("%s%sbot \xe2\x80\xba%s %s\n", GRN, BOLD, RST, ltrim(out)); else printf("bot> %s\n", ltrim(out));
        if (hist) { size_t add = strlen(ru) + strlen(msg) + strlen(rb) + strlen(ltrim(out)) + 6; while (clen + add > (size_t)ctx_size && clen > 0) { char *nx = strstr(ctx, "\n\n"); size_t cut = nx ? (size_t)(nx - ctx) + 2 : clen; if (cut > clen) cut = clen; memmove(ctx, ctx + cut, clen - cut + 1); clen -= cut; dropped_total += cut; }
            if (add <= (size_t)ctx_size) clen += snprintf(ctx + clen, ctx_size + 1 - clen, "%s %s\n%s %s\n\n", ru, msg, rb, ltrim(out)); }
        if (UI_COLOR) printf("%s  context %zu/%ld bytes%s%s%s\n", GRY, clen, ctx_size, dropped_total ? ", oldest text dropped: " : "", dropped_total ? (snprintf(out, 32, "%zu B", dropped_total), out) : "", RST);
    }
    return 0;
}

/* ------------------------------------------------------------------ list */
static int list_dir(const char *dir, int depth, int *count) {
    DIR *d = opendir(dir); if (!d) return 0; struct dirent *de; int found = 0;
    while ((de = readdir(d))) {
        if (de->d_name[0] == '.') continue; char p[2048]; snprintf(p, sizeof p, "%s/%s", dir, de->d_name); struct stat st; if (stat(p, &st)) continue;
        if (S_ISDIR(st.st_mode)) { if (depth > 0) found += list_dir(p, depth - 1, count); continue; }
        size_t l = strlen(de->d_name); if (!((l > 5 && !strcmp(de->d_name + l - 5, ".hrbf")) || (l > 5 && !strcmp(de->d_name + l - 5, ".hruf")))) continue;
        Info I; inspect(p, &I); char ps[32]; if (I.p_total > 0) snprintf(ps, sizeof ps, "%.2fM", I.p_total / 1e6); else snprintf(ps, sizeof ps, "n/a");
        printf("%s%-34.34s%s %s%-52.52s%s %9s %5.2f %9.0f KB  %s%s%s\n", BOLD, I.name, RST, GRY, I.format[0] ? I.format : "?", RST, ps, I.bits_per_weight, I.file_bytes / 1024.0, I.runnable ? GRN : YEL, I.runnable ? "yes" : (I.note[0] ? I.note : "no"), RST);
        found++; (*count)++;
    }
    closedir(d); return found;
}
static int cmd_list(int argc, char **argv, const char *self) {
    printf("%s%-34s %-52s %9s %5s %12s  %s%s\n%s", GRY, "NAME", "FORMAT", "PARAMS", "BITS", "SIZE", "RUNS HERE", RST, GRY); rule(UI_W > 126 ? 126 : (UI_W < 100 ? 100 : UI_W)); printf("%s\n", RST); int count = 0;
    if (argc > 0) { for (int i = 0; i < argc; i++) list_dir(argv[i], 3, &count); }
    else { const char *home = getenv("HOME"); char a[1024], sd[1024] = "."; list_dir(".", 1, &count); list_dir("./models", 1, &count);
        if (home) { snprintf(a, sizeof a, "%s/.hrwi", home); list_dir(a, 2, &count); } snprintf(sd, sizeof sd, "%s", self); char *sl = strrchr(sd, '/'); if (sl) { *sl = 0; if (strcmp(sd, ".")) list_dir(sd, 1, &count); } }
    if (!count) printf("(no .hrbf / .hruf files found)\n"); return 0;
}

/* ------------------------------------------------------------------ measure */
static void print_params(void) {
    const Info *I = &INFO; head("parameters"); printf("  total:            %ld\n  input embedding:  %ld\n  oscillator/state: %ld\n  readout:          %ld  (%.1f%% of all)\n", I->p_total, I->p_embed, I->p_state, I->p_readout, 100.0 * I->p_readout / I->p_total);
    if (I->p_hidden) printf("  hidden layers:    %ld\n", I->p_hidden); if (I->p_belt) printf("  belt (memory):    %ld\n", I->p_belt);
    printf("  bits per weight:  %.2f   file: %ld bytes   state per sequence: %d floats = %d bytes (constant)\n", I->bits_per_weight, I->file_bytes, I->state_floats, I->state_floats * 4);
}
static void print_moe(void) {
    head("moe"); printf("  experts per layer: 1 (dense)\n  MoE parameters:    0 total / 0 active\n  active per token:  %ld of %ld (all of them)\n  note: none of the supported formats has expert layers; the MoE trainer's models have no exportable file yet\n", INFO.p_total, INFO.p_total);
}
static void bench_tps(int ntok) {
    float *lg = malloc(4 * V); int *ids = malloc(sizeof(int) * 64); const char *pr = INFO.fmt == 1 ? "U: tell me something\nB:" : "You: hello there\nBot:"; int k = model_encode(pr, ids, 64); double best = 0, sum = 0; const int runs = 3;
    for (int r = 0; r < runs; r++) { model_reset(); for (int i = 0; i < k; i++) model_step(ids[i], i == k - 1 ? lg : NULL); double t0 = now_s(); for (int i = 0; i < ntok; i++) { int t = argmax_(lg); model_step(t, lg); } double s = now_s() - t0; double tps = ntok / s; sum += tps; if (tps > best) best = tps; }
    head("tps"); printf("  generation: %.0f tokens/s mean, %.0f best  (%d greedy tokens x %d runs, one thread, includes full next-token scores)\n", sum / runs, best, ntok, runs); free(lg); free(ids);
}
static void bench_readout(int ntok) {
    float *lg = malloc(4 * V); model_reset(); double t0 = now_s(); for (int i = 0; i < ntok; i++) model_step(i % V, NULL); double t_state = (now_s() - t0) / ntok;
    model_reset(); t0 = now_s(); for (int i = 0; i < ntok; i++) model_step(i % V, lg); double t_full = (now_s() - t0) / ntok; double t_read = t_full > t_state ? t_full - t_state : 0;
    head("readout"); printf("  state update only: %.1f us/token\n  state + readout:   %.1f us/token\n  readout alone:     %.1f us/token = %.0f%% of the time, using %.1f%% of the parameters (%ld of %ld)\n",
           t_state * 1e6, t_full * 1e6, t_read * 1e6, 100.0 * t_read / t_full, 100.0 * INFO.p_readout / INFO.p_total, INFO.p_readout, INFO.p_total);
    if (INFO.fmt == 3 && KIND == 2 && !(0)) printf("  (for the belt model, state update includes the belt write; belt read is part of the readout)\n"); free(lg);
}
static void bench_prefill(int plen) {
    int *ids = malloc(sizeof(int) * (plen + 8)); float *lg = malloc(4 * V); const char *seed = "the quick brown fox jumps over the lazy dog and keeps running through the long grass. "; char *txt = malloc(plen * 4 + 400); txt[0] = 0;
    while ((int)strlen(txt) < plen * 3) strcat(txt, seed); int k = model_encode(txt, ids, plen); model_reset(); double t0 = now_s(); for (int i = 0; i < k; i++) model_step(ids[i], i == k - 1 ? lg : NULL); double s = now_s() - t0;
    head("prefill"); printf("  %d tokens in %.1f ms = %.0f tokens/s; state after prefill is still %d floats (%d bytes), independent of prompt length\n", k, s * 1000, k / s, INFO.state_floats, INFO.state_floats * 4); free(ids); free(lg); free(txt);
}
static int cmd_measure(int argc, char **argv) {
    const char *path = NULL; int want[5] = {0, 0, 0, 0, 0}, any = 0, ntok = 500, plen = 2048; /* tps, parameters, moe, readout, prefill */
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "tps")) want[0] = any = 1; else if (!strcmp(a, "parameters") || !strcmp(a, "params")) want[1] = any = 1; else if (!strcmp(a, "moe") || !strcmp(a, "moeparameters")) want[2] = any = 1;
        else if (!strcmp(a, "readout")) want[3] = any = 1; else if (!strcmp(a, "prefill")) want[4] = any = 1; else if (!strcmp(a, "all")) { for (int j = 0; j < 5; j++) want[j] = 1; any = 1; }
        else if (!strcmp(a, "--threads") && i + 1 < argc) set_threads(atoi(argv[++i])); else if (!strcmp(a, "--tokens") && i + 1 < argc) ntok = atoi(argv[++i]); else if (!strcmp(a, "--prompt") && i + 1 < argc) plen = atoi(argv[++i]); else if (a[0] != '-' && !path) path = a; else die("unknown argument %s", a);
    }
    if (!path) die("usage: hrwi-cli measure [tps|parameters|moe|readout|prefill|all] MODEL [--tokens N] [--prompt N]%s", ""); if (!any) for (int j = 0; j < 5; j++) want[j] = 1;
    if (ntok < 10) ntok = 10; if (plen < 16) plen = 16; if (plen > 100000) plen = 100000;
    Info I0; inspect(path, &I0);
    if (!I0.runnable) {                                    /* can still report what the header tells */
        INFO = I0; printf("%s: %s%s%s\n", I0.name, I0.format, I0.note[0] ? " - " : "", I0.note);
        if (I0.p_total > 0 && (want[1] || want[2])) { if (want[1]) print_params(); if (want[2]) print_moe(); } else if (want[1]) printf("parameters: not available for this format\n");
        if (want[0] || want[3] || want[4]) printf("(speed measures need a runnable model)\n"); return 0; }
    load_model(path); printf("%s%s%s  %s[%s]%s\n", BOLD, INFO.name, RST, GRY, INFO.format, RST);
    if (want[1]) print_params(); if (want[2]) print_moe(); if (want[0]) bench_tps(ntok); if (want[3]) bench_readout(ntok * 2); if (want[4]) bench_prefill(plen); return 0;
}

/* ------------------------------------------------------------------ server */
static int json_str(const char *body, const char *key, int last, char *out, size_t cap) {   /* value of "key": "string" (unescapes); last=1 -> last occurrence */
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\"", key); const char *p = NULL, *q = body;
    while ((q = strstr(q, pat))) { const char *r = q + strlen(pat); while (*r == ' ' || *r == '\t' || *r == '\n' || *r == '\r') r++; if (*r == ':') { p = r + 1; if (!last) break; } q += strlen(pat); }
    if (!p) return 0; while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++; if (*p != '"') return 0; p++; size_t n = 0;
    while (*p && *p != '"' && n + 4 < cap) {
        if (*p == '\\') { p++; switch (*p) { case 'n': out[n++] = '\n'; break; case 't': out[n++] = '\t'; break; case 'r': break; case '"': out[n++] = '"'; break; case '\\': out[n++] = '\\'; break; case '/': out[n++] = '/'; break;
            case 'u': { unsigned c = 0; for (int i = 1; i <= 4 && isxdigit((unsigned char)p[i]); i++) c = c * 16 + (isdigit((unsigned char)p[i]) ? p[i] - '0' : (tolower(p[i]) - 'a' + 10)); p += 4; if (c < 0x80) out[n++] = (char)c; else if (c < 0x800) { out[n++] = 0xC0 | (c >> 6); out[n++] = 0x80 | (c & 63); } else { out[n++] = 0xE0 | (c >> 12); out[n++] = 0x80 | ((c >> 6) & 63); out[n++] = 0x80 | (c & 63); } break; }
            default: out[n++] = *p; } if (*p) p++; } else out[n++] = *p++;
    }
    out[n] = 0; return 1;
}
static int json_num(const char *body, const char *key, double *v) { char pat[64]; snprintf(pat, sizeof pat, "\"%s\"", key); const char *p = strstr(body, pat); if (!p) return 0; p += strlen(pat); while (*p == ' ' || *p == ':') p++; char *e; double x = strtod(p, &e); if (e == p) return 0; *v = x; return 1; }
static void jesc(const char *s, char *o, size_t cap) { size_t n = 0; for (; *s && n + 8 < cap; s++) { unsigned char c = *s; if (c == '"' || c == '\\') { o[n++] = '\\'; o[n++] = c; } else if (c == '\n') { o[n++] = '\\'; o[n++] = 'n'; } else if (c < 32) n += snprintf(o + n, 8, "\\u%04x", c); else o[n++] = c; } o[n] = 0; }
/* ------------------------------------------------------------------ server (asynchronous: one thread per connection; generation is serialised on the single model) */
#include <pthread.h>
#include <signal.h>
#include <poll.h>
#include <errno.h>
#pragma weak pthread_create
#pragma weak pthread_detach
static volatile sig_atomic_t SRV_STOP = 0;
static void on_sig(int s) { (void)s; SRV_STOP = 1; }
static pthread_mutex_t LOG_MU = PTHREAD_MUTEX_INITIALIZER, MODEL_MU = PTHREAD_MUTEX_INITIALIZER;
static int LOG_LV = 2; static FILE *LOG_F = NULL;                       /* 0 errors only, 1 requests, 2 every step */
static long ST_REQ, ST_OK, ST_ERR, ST_TOK, ST_OPEN, ST_WAIT, ST_ID; static double ST_GEN_S, ST_T0; static const char *SRV_KEY; static Gen SRV_G;
static void slog(int lv, long cid, const char *fmt, ...) {
    if (lv > LOG_LV) return; char msg[1800]; va_list ap; va_start(ap, fmt); vsnprintf(msg, sizeof msg, fmt, ap); va_end(ap);
    struct timeval tv; gettimeofday(&tv, NULL); struct tm tm; time_t tt = tv.tv_sec; localtime_r(&tt, &tm); char ts[24], who[24] = ""; snprintf(ts, sizeof ts, "%02d:%02d:%02d.%03d", tm.tm_hour, tm.tm_min, tm.tm_sec, (int)(tv.tv_usec / 1000)); if (cid > 0) snprintf(who, sizeof who, "#%ld", cid);
    const char *lab = lv == 0 ? "ERROR" : lv == 1 ? "INFO " : "DEBUG", *col = lv == 0 ? "\033[38;5;203m" : lv == 1 ? "\033[38;5;78m" : "\033[38;5;245m";
    pthread_mutex_lock(&LOG_MU);
    fprintf(stderr, "%s%s%s %s%s%s %s%-5s%s %s\n", esty("\033[38;5;245m"), ts, esty("\033[0m"), esty(col), lab, esty("\033[0m"), esty("\033[1m"), who, esty("\033[0m"), msg);
    if (LOG_F) { fprintf(LOG_F, "%s %s %-5s %s\n", ts, lab, who, msg); fflush(LOG_F); }
    pthread_mutex_unlock(&LOG_MU);
}
static void preview(const char *s, char *o, size_t cap) { size_t n = 0; for (; *s && n + 6 < cap && n < 90; s++) { if (*s == '\n') { o[n++] = '\\'; o[n++] = 'n'; } else if ((unsigned char)*s < 32) o[n++] = '?'; else o[n++] = *s; } if (*s) { o[n++] = '.'; o[n++] = '.'; o[n++] = '.'; } o[n] = 0; }
static int WEB_MODE = 0;                                                  /* `hrwi-cli web`: the same server, plus a chat page at / */
static const char WEB_HTML[] =
"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content=\"width=device-width,initial-scale=1\"><title>hrwi-cli</title>\n"
"<style>\n"
":root{--bg:#f4f6f8;--fg:#1b1f24;--mut:#677180;--card:#fff;--line:#dfe3e8;--acc:#0b8a80;--you:#dbeafe;--bot:#fff}\n"
"@media(prefers-color-scheme:dark){:root{--bg:#0e1217;--fg:#e6e9ee;--mut:#8a94a2;--card:#161b22;--line:#262d37;--acc:#3dd6c6;--you:#1b2a40;--bot:#161b22}}\n"
"*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;display:flex;flex-direction:column;height:100dvh}\n"
"header{padding:10px 16px;border-bottom:1px solid var(--line);background:var(--card);display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}\n"
"header b{color:var(--acc);font-family:ui-monospace,monospace}header span{color:var(--mut);font-size:13px}\n"
"#log{flex:1;overflow:auto;padding:16px;display:flex;flex-direction:column;gap:10px}\n"
".m{max-width:min(46rem,88%);padding:8px 12px;border:1px solid var(--line);border-radius:12px;white-space:pre-wrap;word-wrap:break-word}\n"
".you{align-self:flex-end;background:var(--you)}.bot{align-self:flex-start;background:var(--bot)}.err{align-self:center;color:#d33;border-color:#d33}\n"
".m small{display:block;color:var(--mut);font-size:12px;margin-top:4px}\n"
"form{display:flex;gap:8px;padding:10px 16px;border-top:1px solid var(--line);background:var(--card)}\n"
"textarea{flex:1;resize:none;border:1px solid var(--line);border-radius:10px;padding:8px 10px;background:var(--bg);color:var(--fg);font:inherit;max-height:30vh}\n"
"button{border:0;border-radius:10px;background:var(--acc);color:#fff;padding:0 18px;font:inherit;font-weight:600;cursor:pointer}button:disabled{opacity:.5}\n"
"details{padding:6px 16px;background:var(--card);border-top:1px solid var(--line);font-size:13px;color:var(--mut)}\n"
"details label{margin-right:14px;white-space:nowrap}details input{width:6.5em;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:2px 6px}\n"
"</style>\n"
"<header><b>hrwi-cli</b><span id=info>connecting...</span></header>\n"
"<div id=log></div>\n"
"<details><summary>settings</summary><p>\n"
"<label>temperature <input id=t type=number step=.1 min=0 max=2 value=.5></label>\n"
"<label>top-k <input id=k type=number min=1 max=500 value=20></label>\n"
"<label>max tokens <input id=n type=number min=1 max=1000 value=160></label>\n"
"<label>context bytes <input id=c type=number min=64 max=8000 value=2048></label>\n"
"<label>key <input id=key type=password placeholder=\"if required\"></label>\n"
"<button type=button id=clr style=\"padding:2px 12px\">clear chat</button></p></details>\n"
"<form id=f><textarea id=q rows=1 placeholder=\"Message (Enter sends, Shift+Enter for a new line)\" autofocus></textarea><button id=go>Send</button></form>\n"
"<script>\n"
"const $=i=>document.getElementById(i);let info={},turns=[],busy=false;\n"
"try{$('key').value=sessionStorage.getItem('k')||''}catch(e){}\n"
"const hdr=()=>{const h={'Content-Type':'application/json'};const k=$('key').value;if(k)h.Authorization='Bearer '+k;return h};\n"
"function add(cls,text,note){const d=document.createElement('div');d.className='m '+cls;d.textContent=text;if(note){const s=document.createElement('small');s.textContent=note;d.appendChild(s)}$('log').appendChild(d);$('log').scrollTop=1e9;return d}\n"
"async function load(){try{const r=await fetch('/info',{headers:hdr()});if(r.status==401){$('info').textContent='enter the key under settings';return}info=await r.json();\n"
"$('info').textContent=info.name+' - '+info.format+' - '+(info.parameters/1e6).toFixed(2)+'M parameters - '+info.bits_per_weight+' bits/weight';sessionStorage.setItem('k',$('key').value)}catch(e){$('info').textContent='server not reachable'}}\n"
"$('key').onchange=load;$('clr').onclick=()=>{turns=[];$('log').textContent=''};\n"
"function prompt(msg){const ru=info.user_prefix||'U:',rb=info.bot_prefix||'B:',tail=ru+' '+msg+'\\n'+rb;if(info.echo)return msg;let budget=+$('c').value-tail.length,keep=[];\n"
"for(let i=turns.length-1;i>=0;i--){const s=ru+' '+turns[i][0]+'\\n'+rb+' '+turns[i][1]+'\\n\\n';if(s.length>budget)break;budget-=s.length;keep.unshift(s)}return keep.join('')+tail}\n"
"async function send(){if(busy)return;const msg=$('q').value.trim();if(!msg)return;$('q').value='';busy=true;$('go').disabled=true;add('you',msg);const w=add('bot','...');\n"
"try{const r=await fetch('/generate',{method:'POST',headers:hdr(),body:JSON.stringify({prompt:prompt(msg),preformatted:!info.echo,max_tokens:+$('n').value,temperature:+$('t').value,top_k:+$('k').value})});\n"
"const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);const txt=j.text.trim();w.firstChild.textContent=txt||'(empty reply)';const s=document.createElement('small');s.textContent=j.tokens+' tokens, '+j.tokens_per_second+' tok/s';w.appendChild(s);turns.push([msg,txt])}\n"
"catch(e){w.className='m err';w.textContent=String(e.message||e)}busy=false;$('go').disabled=false;$('q').focus()}\n"
"$('f').onsubmit=e=>{e.preventDefault();send()};$('q').onkeydown=e=>{if(e.key=='Enter'&&!e.shiftKey){e.preventDefault();send()}};load();\n"
"</script></html>\n";
typedef struct { int fd; long id; char peer[56]; double t_accept; } Conn;
static void send_all(int c, const char *p, size_t n) { while (n) { ssize_t w = write(c, p, n); if (w <= 0) return; p += w; n -= w; } }
static void reply(const Conn *cn, int code, const char *ctype, const char *body, double qms, double gms) {
    const char *st = code == 200 ? "OK" : code == 204 ? "No Content" : code == 400 ? "Bad Request" : code == 401 ? "Unauthorized" : code == 404 ? "Not Found" : code == 413 ? "Payload Too Large" : code == 503 ? "Service Unavailable" : "Error";
    char h[400]; int n = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nX-Request-Id: %ld\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: authorization, content-type\r\nConnection: close\r\n\r\n", code, st, ctype, strlen(body), cn->id);
    send_all(cn->fd, h, n); send_all(cn->fd, body, strlen(body)); __sync_fetch_and_add(code < 400 ? &ST_OK : &ST_ERR, 1);
    slog(code < 400 ? 1 : 0, cn->id, "%s%d %s%s  %zu B in %.1f ms%s", esty(code < 400 ? "\033[38;5;78m" : "\033[38;5;203m"), code, st, esty("\033[0m"), strlen(body), (now_s() - cn->t_accept) * 1e3, gms > 0 ? (qms > 0.05 ? "  (queued, then generated)" : "  (generated)") : "");
}
static void *conn_main(void *arg) {
    Conn cn = *(Conn *)arg; free(arg); int c = cn.fd; __sync_fetch_and_add(&ST_OPEN, 1);
    char *req = malloc(70000), *out = malloc(8192), *esc = malloc(20000), *js = malloc(24000), *prompt = malloc(9000), pv[160];
    struct timeval tv = {5, 0}; setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); size_t have = 0; char *hend = NULL; long clen = 0; int tmo = 0;
    while (have < 69999) { ssize_t r = read(c, req + have, 69999 - have); if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) { tmo = 1; break; } if (r <= 0) break; have += r; req[have] = 0; slog(2, cn.id, "read %zd bytes (%zu total)", r, have);
        hend = strstr(req, "\r\n\r\n"); if (hend) { const char *cl = strcasestr(req, "content-length:"); clen = cl && cl < hend ? atol(cl + 15) : 0; if (have >= (size_t)(hend + 4 - req) + clen) break; } }
    if (!hend) { slog(0, cn.id, tmo ? "client sent an incomplete request and stalled (5 s read timeout), %zu bytes received" : "malformed or empty request, %zu bytes received", have); if (have) reply(&cn, 400, "application/json", "{\"error\":\"bad request\"}", 0, 0); goto done; }
    if (clen > 60000) { slog(0, cn.id, "body of %ld bytes exceeds the 60000 byte limit", clen); reply(&cn, 413, "application/json", "{\"error\":\"body too large\"}", 0, 0); goto done; }
    { char method[16] = "", url[256] = ""; sscanf(req, "%15s %255s", method, url); const char *body = hend + 4; char *q = strchr(url, '?'); if (q) *q = 0; __sync_fetch_and_add(&ST_REQ, 1);
      slog(1, cn.id, "%s%s %s%s  from %s, body %ld B", esty("\033[1m"), method, url, esty("\033[0m"), cn.peer, clen);
      { char ua[100] = ""; const char *u = strcasestr(req, "user-agent:"); if (u && u < hend) { u += 11; while (*u == ' ') u++; size_t k = strcspn(u, "\r\n"); if (k > 90) k = 90; memcpy(ua, u, k); ua[k] = 0; } slog(2, cn.id, "headers: content-length %ld, user-agent \"%s\", authorization %s", clen, ua, strcasestr(req, "authorization:") ? "present" : "absent"); }
      if (!strcmp(method, "OPTIONS")) { slog(2, cn.id, "CORS preflight"); reply(&cn, 204, "text/plain", "", 0, 0); goto done; }
      int open_route = WEB_MODE && !strcmp(method, "GET") && (!strcmp(url, "/") || !strcmp(url, "/favicon.ico"));
      if (SRV_KEY && !open_route) { const char *au = strcasestr(req, "authorization:"); char want[300]; snprintf(want, sizeof want, "Bearer %s", SRV_KEY); int ok = 0; if (au && au < hend) { au += 14; while (*au == ' ') au++; ok = !strncmp(au, want, strlen(want)); }
          if (!ok) { slog(0, cn.id, "rejected: %s", au && au < hend ? "wrong bearer key" : "no Authorization header"); reply(&cn, 401, "application/json", "{\"error\":\"missing or wrong bearer key\"}", 0, 0); goto done; } slog(2, cn.id, "bearer key accepted"); }
      if (!strcmp(method, "GET") && !strcmp(url, "/health")) reply(&cn, 200, "application/json", "{\"status\":\"ok\"}", 0, 0);
      else if (!strcmp(method, "GET") && !strcmp(url, "/stats")) { double up = now_s() - ST_T0; snprintf(js, 24000, "{\"uptime_s\":%.1f,\"requests\":%ld,\"ok\":%ld,\"errors\":%ld,\"open_connections\":%ld,\"waiting_for_model\":%ld,\"generated_tokens\":%ld,\"generation_s\":%.3f,\"avg_tokens_per_s\":%.1f}", up, ST_REQ, ST_OK, ST_ERR, ST_OPEN, ST_WAIT, ST_TOK, ST_GEN_S, ST_GEN_S > 0 ? ST_TOK / ST_GEN_S : 0.0); reply(&cn, 200, "application/json", js, 0, 0); }
      else if (!strcmp(method, "GET") && !strcmp(url, "/info")) { char nm[300], fm[200]; jesc(INFO.name, nm, sizeof nm); jesc(INFO.format, fm, sizeof fm);
          snprintf(js, 24000, "{\"name\":\"%s\",\"format\":\"%s\",\"parameters\":%ld,\"readout_parameters\":%ld,\"moe_parameters\":0,\"bits_per_weight\":%.2f,\"file_bytes\":%ld,\"vocabulary\":%d,\"state_bytes\":%d,\"user_prefix\":\"%s\",\"bot_prefix\":\"%s\",\"echo\":%s}", nm, fm, INFO.p_total, INFO.p_readout, INFO.bits_per_weight, INFO.file_bytes, V, INFO.state_floats * 4, INFO.fmt == 1 ? "U:" : "You:", INFO.fmt == 1 ? "B:" : "Bot:", (INFO.fmt == 3 && KIND == 2) ? "true" : "false"); reply(&cn, 200, "application/json", js, 0, 0); }
      else if (!strcmp(method, "GET") && !strcmp(url, "/v1/models")) { char nm[300]; jesc(INFO.name, nm, sizeof nm); snprintf(js, 24000, "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"hrwi-cli\"}]}", nm); reply(&cn, 200, "application/json", js, 0, 0); }
      else if (WEB_MODE && !strcmp(method, "GET") && !strcmp(url, "/favicon.ico")) reply(&cn, 204, "image/x-icon", "", 0, 0);
      else if (WEB_MODE && !strcmp(method, "GET") && !strcmp(url, "/")) { slog(2, cn.id, "serving the chat page (%zu B)", sizeof WEB_HTML - 1); reply(&cn, 200, "text/html; charset=utf-8", WEB_HTML, 0, 0); }
      else if (!strcmp(method, "GET") && !strcmp(url, "/")) reply(&cn, 200, "text/plain", "hrwi-cli server\nPOST /generate {\"prompt\":\"...\",\"max_tokens\":N,\"temperature\":T,\"top_k\":K,\"raw\":false}\nPOST /v1/chat/completions {\"messages\":[{\"role\":\"user\",\"content\":\"...\"}]}\nGET /info /health /stats /v1/models\n", 0, 0);
      else if (!strcmp(method, "POST") && (!strcmp(url, "/generate") || !strcmp(url, "/v1/chat/completions"))) {
          int chat = url[1] == 'v'; int ok = chat ? json_str(body, "content", 1, prompt, 9000) : json_str(body, "prompt", 0, prompt, 9000);
          if (!ok) { slog(0, cn.id, "bad request: %s", chat ? "no messages[].content in the JSON body" : "no \"prompt\" string in the JSON body"); reply(&cn, 400, "application/json", chat ? "{\"error\":\"need messages[].content\"}" : "{\"error\":\"need \\\"prompt\\\"\"}", 0, 0); goto done; }
          Gen gg = SRV_G; double v; if (json_num(body, "max_tokens", &v) && v > 0) gg.maxn = v > 1000 ? 1000 : (int)v; if (json_num(body, "temperature", &v)) gg.temp = (float)v; if (json_num(body, "top_k", &v) && v >= 1) gg.topk = (int)v; if (strstr(body, "\"raw\":true") || strstr(body, "\"raw\": true")) gg.raw = 1; if (strstr(body, "\"preformatted\":true") || strstr(body, "\"preformatted\": true")) gg.preformatted = 1;
          preview(ltrim(prompt), pv, sizeof pv); slog(2, cn.id, "prompt %zu chars \"%s\"  max_tokens=%d temperature=%.2f top_k=%d raw=%s", strlen(prompt), pv, gg.maxn, gg.temp, gg.topk, gg.raw ? "true" : "false");
          double tq = now_s(); if (pthread_mutex_trylock(&MODEL_MU)) { long w = __sync_add_and_fetch(&ST_WAIT, 1); slog(2, cn.id, "model is busy with another request; waiting in queue (%ld waiting)", w); pthread_mutex_lock(&MODEL_MU); __sync_sub_and_fetch(&ST_WAIT, 1); }
          double qms = (now_s() - tq) * 1e3; slog(2, cn.id, "model acquired after %.1f ms; generating", qms);
          int nt = 0; double t0 = now_s(); gen_reply(prompt, out, 8192, &gg, &nt); double dt = now_s() - t0; pthread_mutex_unlock(&MODEL_MU);
          __sync_fetch_and_add(&ST_TOK, nt); { static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER; pthread_mutex_lock(&m); ST_GEN_S += dt; pthread_mutex_unlock(&m); }
          preview(ltrim(out), pv, sizeof pv); slog(1, cn.id, "generated %d tokens in %.1f ms (%.0f tok/s): \"%s\"", nt, dt * 1e3, dt > 0 ? nt / dt : 0.0, pv); jesc(ltrim(out), esc, 20000);
          if (chat) { char nm[300]; jesc(INFO.name, nm, sizeof nm); snprintf(js, 24000, "{\"id\":\"hrwi-%ld\",\"object\":\"chat.completion\",\"model\":\"%s\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],\"usage\":{\"total_tokens\":%d}}", (long)time(NULL), nm, esc, nt); }
          else snprintf(js, 24000, "{\"text\":\"%s\",\"tokens\":%d,\"seconds\":%.4f,\"tokens_per_second\":%.0f}", esc, nt, dt, dt > 0 ? nt / dt : 0.0);
          reply(&cn, 200, "application/json", js, qms, dt);
      } else { slog(0, cn.id, "no route for %s %s", method, url); reply(&cn, 404, "application/json", "{\"error\":\"not found\"}", 0, 0); } }
done:
    close(c); slog(2, cn.id, "connection closed (%.1f ms total)", (now_s() - cn.t_accept) * 1e3); __sync_fetch_and_sub(&ST_OPEN, 1); free(req); free(out); free(esc); free(js); free(prompt); return NULL;
}
static int cmd_server(int argc, char **argv);
static int cmd_web(int argc, char **argv) { WEB_MODE = 1; return cmd_server(argc, argv); }
static void srv_tool_log(const char *m) { slog(1, 0, "%s", m); }
static int cmd_server(int argc, char **argv) {
    argc = tools_strip(argc, argv); if (TOOLS_MASK) { tool_log_cb = srv_tool_log; TOOLS_NOTTY_OK = -1; }
    const char *path = NULL, *host = "127.0.0.1", *key = NULL, *logfile = NULL; int port = 0, maxconn = 64; Gen g = {0.5f, 20, 160, 0};
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i]; else if (!strcmp(argv[i], "--key") && i + 1 < argc) key = argv[++i]; else if (!strcmp(argv[i], "-t") && i + 1 < argc) g.temp = atof(argv[++i]);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) g.topk = atoi(argv[++i]); else if (!strcmp(argv[i], "-n") && i + 1 < argc) g.maxn = atoi(argv[++i]); else if (!strcmp(argv[i], "--max-conn") && i + 1 < argc) maxconn = atoi(argv[++i]); else if (!strcmp(argv[i], "--threads") && i + 1 < argc) set_threads(atoi(argv[++i]));
        else if (!strcmp(argv[i], "--log") && i + 1 < argc) { i++; LOG_LV = !strcmp(argv[i], "quiet") ? 0 : !strcmp(argv[i], "info") ? 1 : !strcmp(argv[i], "debug") ? 2 : -1; if (LOG_LV < 0) die("--log must be quiet, info or debug (got %s)", argv[i]); }
        else if (!strcmp(argv[i], "--log-file") && i + 1 < argc) logfile = argv[++i];
        else if (argv[i][0] != '-' && !port && atoi(argv[i]) > 0) port = atoi(argv[i]); else if (argv[i][0] != '-' && !path) path = argv[i]; else die("unknown argument %s", argv[i]);
    }
    if (port <= 0 || port > 65535) die("usage: hrwi-cli server PORT [MODEL] [--host ADDR] [--key SECRET] [-t T] [-k K] [-n N] [--log quiet|info|debug] [--log-file PATH] [--max-conn N]%s", "");
    if (logfile) { LOG_F = fopen(logfile, "a"); if (!LOG_F) die("cannot open log file %s", logfile); }
    char found[1024] = "";
    if (!path) { const char *dirs[] = {".", "./models", NULL}; for (int d = 0; dirs[d] && !found[0]; d++) { DIR *dd = opendir(dirs[d]); struct dirent *de; while (dd && (de = readdir(dd))) { size_t l = strlen(de->d_name); if (l > 5 && (!strcmp(de->d_name + l - 5, ".hrbf") || !strcmp(de->d_name + l - 5, ".hruf"))) { char p[1024]; snprintf(p, sizeof p, "%s/%s", dirs[d], de->d_name); Info I; inspect(p, &I); if (I.runnable) { snprintf(found, sizeof found, "%s", p); break; } } } if (dd) closedir(dd); }
        if (!found[0]) die("no MODEL given and no runnable .hrbf/.hruf found in . or ./models%s", ""); path = found; slog(1, 0, "no model given; using %s", path); }
    double tl = now_s(); load_model(path); if (g.maxn > 1000) g.maxn = 1000; SRV_G = g; SRV_KEY = key; ST_T0 = now_s(); slog(2, 0, "loaded %s in %.1f ms", path, (now_s() - tl) * 1e3);
    int srv = socket(AF_INET, SOCK_STREAM, 0); int one = 1; setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = htons(port); if (inet_pton(AF_INET, host, &a.sin_addr) != 1) die("bad --host %s", host);
    if (bind(srv, (struct sockaddr *)&a, sizeof a) < 0) { slog(0, 0, "cannot bind %s:%d: %s", host, port, strerror(errno)); return 1; } if (listen(srv, 64) < 0) { slog(0, 0, "listen failed: %s", strerror(errno)); return 1; }
    signal(SIGPIPE, SIG_IGN); signal(SIGINT, on_sig); signal(SIGTERM, on_sig);
    char l1[300], l2[300], l3[300], l4[300]; snprintf(l1, sizeof l1, "%s%s%s  %s[%s]%s  %ld parameters", BOLD, INFO.name, RST, GRY, INFO.format, RST, INFO.p_total); if (vlen(l1) > 70) snprintf(l1, sizeof l1, "%s%s%s  %s%ld parameters%s", BOLD, INFO.name, RST, GRY, INFO.p_total, RST); snprintf(l2, sizeof l2, "%shttp://%s:%d%s   key: %s   log: %s%s", CYN, host, port, RST, key ? "required" : "none", LOG_LV == 0 ? "errors" : LOG_LV == 1 ? "requests" : "every step", logfile ? " + file" : "");
    snprintf(l3, sizeof l3, "%sPOST%s /generate  /v1/chat/completions   %sGET%s /info /health /stats /v1/models", MAG, RST, BLU, RST); snprintf(l4, sizeof l4, "%s%s%s", GRY, WEB_MODE ? "web UI: open the address above in a browser (the API stays available)" : pthread_create ? "async: a thread per connection, generation queued" : "no threads in this build: one request at a time", RST);
    const char *pl[] = {l1, l2, l3, l4}; panel("hrwi-cli server", pl, 4); fflush(stdout);
    slog(1, 0, "listening on %s:%d (max %d connections, %s)", host, port, maxconn, pthread_create ? "threaded" : "sequential"); slog(2, 0, "defaults: temperature=%.2f top_k=%d max_tokens=%d; Ctrl-C stops the server gracefully", g.temp, g.topk, g.maxn);
    struct pollfd pf = {srv, POLLIN, 0};
    while (!SRV_STOP) {
        int r = poll(&pf, 1, 500); if (r < 0) { if (errno == EINTR) continue; slog(0, 0, "poll failed: %s", strerror(errno)); break; } if (r == 0) continue;
        struct sockaddr_in pa; socklen_t pl2 = sizeof pa; int c = accept(srv, (struct sockaddr *)&pa, &pl2); if (c < 0) { if (errno != EINTR) slog(0, 0, "accept failed: %s", strerror(errno)); continue; }
        Conn *cn = malloc(sizeof *cn); cn->fd = c; cn->id = __sync_add_and_fetch(&ST_ID, 1); cn->t_accept = now_s(); char ip[40] = "?"; inet_ntop(AF_INET, &pa.sin_addr, ip, sizeof ip); snprintf(cn->peer, sizeof cn->peer, "%s:%d", ip, ntohs(pa.sin_port));
        slog(2, cn->id, "accepted %s (%ld open)", cn->peer, ST_OPEN + 1);
        if (ST_OPEN >= maxconn) { slog(0, cn->id, "too many open connections (%ld); refusing", ST_OPEN); reply(cn, 503, "application/json", "{\"error\":\"server busy\"}", 0, 0); close(c); free(cn); continue; }
        if (pthread_create) { pthread_t th; if (pthread_create(&th, NULL, conn_main, cn) == 0) pthread_detach(th); else { slog(0, cn->id, "could not start a thread: %s", strerror(errno)); close(c); free(cn); } } else conn_main(cn);
    }
    slog(1, 0, "stopping: no new connections; waiting for %ld open", ST_OPEN); for (int i = 0; i < 100 && ST_OPEN > 0; i++) usleep(100000); close(srv);
    slog(1, 0, "stopped. %ld requests (%ld ok, %ld errors), %ld tokens generated in %.2f s, up %.0f s", ST_REQ, ST_OK, ST_ERR, ST_TOK, ST_GEN_S, now_s() - ST_T0); return 0;
}


/* ------------------------------------------------------------------ train
 *   hrwi-cli train NAME FORMAT PARAMS DATASET [EXPERTS] [PARAMS_PER_EXPERT] [--steps N] [--batch B] [--seq T] [--lr X] [--minutes N] [--threads N] [--out DIR] [--seed S] [--log N] [--force]
 *   FORMAT = hrbf:K  (float oscillator bank + GELU resolver; weights trained through K-bit block floating point, K=2..8)
 *          | hruf    (ternary oscillator LM, kind 1, no hidden layer; tops out near 0.8M parameters because the format's own loader limits M to 512)
 *   Training = backprop through time inside a window of SEQ bytes (the oscillator bank is a diagonal linear recurrence, so this is exact within the window),
 *   Adam with per-tensor step multipliers, quantisation-aware (straight-through). Dense only: no file format here stores experts.
 */
#ifdef _OPENMP
#include <omp.h>
#endif
static long parse_count(const char *s) { char *e; double v = strtod(s, &e); if (e == s || v < 0) return -1; if (*e == 'k' || *e == 'K') v *= 1e3; else if (*e == 'm' || *e == 'M') v *= 1e6; else if (*e == 'b' || *e == 'B' || *e == 'g' || *e == 'G') v *= 1e9; return (long)v; }
static float gauss(void) { float u = urand() + 1e-9f, v = urand(); return sqrtf(-2 * logf(u)) * cosf(6.2831853f * v); }
static const float RMAX = 0.9995f;
static float SEL_INIT = 1.0f; static int SEL_MODE = 0; static float *SEL_TA = NULL, *SEL_TB = NULL;       /* token-dependent rotation (--select): per-token a,b tables for the oscillator update */
typedef struct { long Bw, rho, th, W1, b1, W2, b2, Rf, sc, lw, Dt, Dr, total; } Lay;
static Lay make_lay(int hruf, int Vv, int Mm, int Hh) {
    Lay L; long o = 0; int Dd = 2 * Mm, Ff = 2 * Dd; memset(&L, 0, sizeof L);
    L.Bw = o; o += (long)Vv * Dd; L.rho = o; o += Mm; L.th = o; o += Mm;
    if (!hruf) { L.W1 = o; o += (long)Dd * Hh; L.b1 = o; o += Hh; L.W2 = o; o += (long)Hh * Vv; L.b2 = o; o += Vv; if (SEL_MODE) { L.Dt = o; o += (long)Vv * Mm; if (SEL_MODE == 2) { L.Dr = o; o += (long)Vv * Mm; } } }
    else { L.Rf = o; o += (long)Ff * Vv; L.sc = o; o += Dd; L.lw = o; o += 1; }
    L.total = o; return L;
}
typedef struct { int hruf, k, V, M, D, H, F; float *P; } Net;
typedef struct { float *Bq, *W1q, *W2q, *a, *b, wR; int8_t *Et, *Rt; } Q;
typedef struct { float *Z, *dZ, *pre, *h, *dpre, *lg, *dl, *u, *phi, *dphi; const int *cand, *cmap; const float *logq; int nc; const uint8_t *lm; } Th;

/* block floating point: blocks of 32 along the contraction axis share one power-of-two exponent, signed k-bit mantissa */
static void bfp_q(const float *w, int rows, int cols, int axis, int k, float *deq, int8_t *ex, int8_t *qo) {
    const int qmax = (1 << (k - 1)) - 1;
    if (axis == 1) { for (int i = 0; i < rows; i++) for (int jb = 0; jb < cols / 32; jb++) {
        float am = 0; for (int j = 0; j < 32; j++) { float a = fabsf(w[(size_t)i * cols + jb * 32 + j]); if (a > am) am = a; }
        int e = (int)ceil(log2(((double)am + 1e-30) / qmax)); if (e < -127) e = -127; if (e > 127) e = 127; if (ex) ex[(size_t)i * (cols / 32) + jb] = (int8_t)e; float sc = ldexpf(1.0f, e);
        for (int j = 0; j < 32; j++) { size_t id = (size_t)i * cols + jb * 32 + j; float q = rintf(w[id] / sc); if (q > qmax) q = qmax; if (q < -qmax) q = -qmax; if (deq) deq[id] = q * sc; if (qo) qo[id] = (int8_t)q; } } }
    else { for (int ib = 0; ib < rows / 32; ib++) for (int j = 0; j < cols; j++) {
        float am = 0; for (int i = 0; i < 32; i++) { float a = fabsf(w[(size_t)(ib * 32 + i) * cols + j]); if (a > am) am = a; }
        int e = (int)ceil(log2(((double)am + 1e-30) / qmax)); if (e < -127) e = -127; if (e > 127) e = 127; if (ex) ex[(size_t)ib * cols + j] = (int8_t)e; float sc = ldexpf(1.0f, e);
        for (int i = 0; i < 32; i++) { size_t id = (size_t)(ib * 32 + i) * cols + j; float q = rintf(w[id] / sc); if (q > qmax) q = qmax; if (q < -qmax) q = -qmax; if (deq) deq[id] = q * sc; if (qo) qo[id] = (int8_t)q; } } }
}
static void tern(const float *w, long n, int8_t *t) { double s = 0; for (long i = 0; i < n; i++) s += fabsf(w[i]); float d = (float)(0.7 * s / (n ? n : 1)); for (long i = 0; i < n; i++) t[i] = w[i] > d ? 1 : w[i] < -d ? -1 : 0; }
static void osc_ab(const Net *n, const Lay *L, float *a, float *b) { for (int m = 0; m < n->M; m++) { float r = RMAX / (1 + expf(-n->P[L->rho + m])), th = n->P[L->th + m]; a[m] = r * cosf(th); b[m] = r * sinf(th); } }
static void sel_tables(const Net *n, const Lay *L) {
    const int M = n->M, V = n->V; if (!SEL_TA) { SEL_TA = malloc(4L * V * M); SEL_TB = malloc(4L * V * M); }
    for (int v = 0; v < V; v++) for (int m = 0; m < M; m++) { float th = n->P[L->th + m] + n->P[L->Dt + (size_t)v * M + m], rh = n->P[L->rho + m] + (L->Dr ? n->P[L->Dr + (size_t)v * M + m] : 0.0f), r = RMAX / (1 + expf(-rh)); SEL_TA[(size_t)v * M + m] = r * cosf(th); SEL_TB[(size_t)v * M + m] = r * sinf(th); }
}
static void refresh_q(const Net *n, const Lay *L, Q *q) {
    osc_ab(n, L, q->a, q->b); if (SEL_MODE && !n->hruf) sel_tables(n, L);
    if (!n->hruf) { bfp_q(n->P + L->Bw, n->V, n->D, 1, n->k, q->Bq, NULL, NULL); bfp_q(n->P + L->W1, n->D, n->H, 0, n->k, q->W1q, NULL, NULL); bfp_q(n->P + L->W2, n->H, n->V, 0, n->k, q->W2q, NULL, NULL); }
    else { tern(n->P + L->Bw, (long)n->V * n->D, q->Et); tern(n->P + L->Rf, (long)n->F * n->V, q->Rt); const float *sc = n->P + L->sc;
        for (int v = 0; v < n->V; v++) for (int d = 0; d < n->D; d++) q->Bq[(size_t)v * n->D + d] = q->Et[(size_t)v * n->D + d] * sc[d]; q->wR = expf(n->P[L->lw]); }
}
static inline float gelu_(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }
static inline float gelu_d(float x) { float u = 0.7978845608f * (x + 0.044715f * x * x * x), t = tanhf(u); return 0.5f * (1 + t) + 0.5f * x * (1 - t * t) * 0.7978845608f * (1 + 3 * 0.044715f * x * x); }

/* one window: forward (always) and backward (if g != NULL); x holds T+1 tokens; returns summed negative log-likelihood in nats */
static double seq_pass(const Net *n, const Lay *L, const Q *q, const int *x, int T, float *g, float scale, Th *S) {
    const int M = n->M, D = n->D, H = n->H, V = n->V, F = n->F; float *Z = S->Z, *dZ = S->dZ, *lg = S->lg, *dl = S->dl; double nll = 0; const int nc = S->nc, nv = nc ? nc : V; const int *cand = S->cand;
    for (int d = 0; d < D; d++) Z[d] = q->Bq[(size_t)x[0] * D + d];
    for (int t = 1; t < T; t++) { const float *w = q->Bq + (size_t)x[t] * D, *p = Z + (size_t)(t - 1) * D; float *o = Z + (size_t)t * D; const float *aa = SEL_TA ? SEL_TA + (size_t)x[t] * M : q->a, *bb = SEL_TA ? SEL_TB + (size_t)x[t] * M : q->b;
        for (int m = 0; m < M; m++) { o[m] = aa[m] * p[m] - bb[m] * p[M + m] + w[m]; o[M + m] = bb[m] * p[m] + aa[m] * p[M + m] + w[M + m]; } }
    for (int t = 0; t < T; t++) {
        const float *z = Z + (size_t)t * D; float *dz = dZ + (size_t)t * D; int y = nc ? S->cmap[x[t + 1]] : x[t + 1];
        if (!n->hruf) {
            float *pre = S->pre, *h = S->h; const float *b1 = n->P + L->b1, *b2 = n->P + L->b2;
            for (int j = 0; j < H; j++) pre[j] = b1[j];
            for (int i = 0; i < D; i++) { float zv = z[i]; const float *row = q->W1q + (size_t)i * H; for (int j = 0; j < H; j++) pre[j] += zv * row[j]; }
            for (int j = 0; j < H; j++) h[j] = gelu_(pre[j]);
            if (nc) { for (int c = 0; c < nc; c++) lg[c] = b2[cand[c]] - S->logq[c]; for (int j = 0; j < H; j++) { float hv = h[j]; const float *row = q->W2q + (size_t)j * V; for (int c = 0; c < nc; c++) lg[c] += hv * row[cand[c]]; } }
            else { for (int v = 0; v < V; v++) lg[v] = b2[v]; for (int j = 0; j < H; j++) { float hv = h[j]; const float *row = q->W2q + (size_t)j * V; for (int v = 0; v < V; v++) lg[v] += hv * row[v]; } }
        } else {
            float ms = 0, *phi = S->phi, *u = S->u; for (int d = 0; d < D; d++) ms += z[d] * z[d]; float s = 1.0f / sqrtf(ms / D + 1e-5f);
            for (int d = 0; d < D; d++) { float xv = z[d] * s; phi[d] = xv; phi[D + d] = xv * xv - 1.0f; }
            for (int v = 0; v < nv; v++) u[v] = 0;
            if (!nc) { for (int f = 0; f < F; f++) { float p = phi[f]; const int8_t *row = q->Rt + (size_t)f * V; for (int v = 0; v < V; v++) u[v] += p * row[v]; } for (int v = 0; v < V; v++) lg[v] = q->wR * u[v]; }
            else { for (int f = 0; f < F; f++) { float p = phi[f]; const int8_t *row = q->Rt + (size_t)f * V; for (int c = 0; c < nc; c++) u[c] += p * row[cand[c]]; } for (int c = 0; c < nc; c++) lg[c] = q->wR * u[c] - S->logq[c]; }
        }
        float mx = lg[0]; for (int v = 1; v < nv; v++) if (lg[v] > mx) mx = lg[v];
        float sum = 0; for (int v = 0; v < nv; v++) { dl[v] = expf(lg[v] - mx); sum += dl[v]; }
        if (S->lm && !S->lm[t]) continue;                                  /* loss mask (qlora: response tokens only) */
        nll += log((double)sum) - (lg[y] - mx);
        if (!g) continue;
        float inv = scale / sum; for (int v = 0; v < nv; v++) dl[v] *= inv; dl[y] -= scale;
        if (!n->hruf) {
            float *h = S->h, *pre = S->pre, *dpre = S->dpre;
            if (nc) { for (int j = 0; j < H; j++) { const float *row = q->W2q + (size_t)j * V; float *gr = g + L->W2 + (size_t)j * V, hv = h[j], acc = 0; for (int c = 0; c < nc; c++) { int v = cand[c]; gr[v] += hv * dl[c]; acc += row[v] * dl[c]; } dpre[j] = acc * gelu_d(pre[j]); }
                for (int c = 0; c < nc; c++) g[L->b2 + cand[c]] += dl[c]; }
            else {
            for (int j = 0; j < H; j++) { const float *row = q->W2q + (size_t)j * V; float *gr = g + L->W2 + (size_t)j * V, hv = h[j], acc = 0; for (int v = 0; v < V; v++) { gr[v] += hv * dl[v]; acc += row[v] * dl[v]; } dpre[j] = acc * gelu_d(pre[j]); }
            for (int v = 0; v < V; v++) g[L->b2 + v] += dl[v]; }
            for (int j = 0; j < H; j++) g[L->b1 + j] += dpre[j];
            for (int i = 0; i < D; i++) { const float *row = q->W1q + (size_t)i * H; float *gr = g + L->W1 + (size_t)i * H, zv = z[i], acc = 0; for (int j = 0; j < H; j++) { gr[j] += zv * dpre[j]; acc += row[j] * dpre[j]; } dz[i] = acc; }
        } else {
            float *phi = S->phi, *u = S->u, *dphi = S->dphi, wR = q->wR, dw = 0; for (int v = 0; v < nv; v++) dw += dl[v] * u[v]; g[L->lw] += dw * wR;
            for (int f = 0; f < F; f++) { const int8_t *row = q->Rt + (size_t)f * V; float *gr = g + L->Rf + (size_t)f * V, p = phi[f], acc = 0;
                if (!nc) { for (int v = 0; v < V; v++) { gr[v] += wR * p * dl[v]; acc += row[v] * dl[v]; } } else { for (int c = 0; c < nc; c++) { int v = cand[c]; gr[v] += wR * p * dl[c]; acc += row[v] * dl[c]; } } dphi[f] = wR * acc; }
            float ms = 0, dot = 0; for (int d = 0; d < D; d++) ms += z[d] * z[d]; float s = 1.0f / sqrtf(ms / D + 1e-5f);
            for (int d = 0; d < D; d++) { float dx = dphi[d] + 2 * phi[d] * dphi[D + d]; dphi[d] = dx; dot += dx * phi[d]; }
            for (int d = 0; d < D; d++) dz[d] = s * (dphi[d] - phi[d] * dot / D);
        }
    }
    if (!g) return nll;
    for (int t = T - 1; t >= 0; t--) {
        const float *gt = dZ + (size_t)t * D; float *gB = g + L->Bw + (size_t)x[t] * D; for (int d = 0; d < D; d++) gB[d] += gt[d];
        if (t > 0) { const float *zp = Z + (size_t)(t - 1) * D; float *gp = dZ + (size_t)(t - 1) * D;
            if (SEL_TA) { const float *aa = SEL_TA + (size_t)x[t] * M, *bb = SEL_TB + (size_t)x[t] * M; float *gdt = g + L->Dt + (size_t)x[t] * M, *gdr = L->Dr ? g + L->Dr + (size_t)x[t] * M : NULL;
                for (int m = 0; m < M; m++) { float gr = gt[m], gi = gt[M + m], da = gr * zp[m] + gi * zp[M + m], db = -gr * zp[M + m] + gi * zp[m], a_ = aa[m], b_ = bb[m]; gdt[m] += -da * b_ + db * a_;
                    if (gdr) { float r = sqrtf(a_ * a_ + b_ * b_) + 1e-20f; gdr[m] += (da * a_ + db * b_) / r * r * (1.0f - r / RMAX); }
                    gp[m] += a_ * gr + b_ * gi; gp[M + m] += -b_ * gr + a_ * gi; } }
            else
            for (int m = 0; m < M; m++) { float gr = gt[m], gi = gt[M + m]; g[L->rho + m] += gr * zp[m] + gi * zp[M + m]; g[L->th + m] += -gr * zp[M + m] + gi * zp[m]; gp[m] += q->a[m] * gr + q->b[m] * gi; gp[M + m] += -q->b[m] * gr + q->a[m] * gi; } }
    }
    return nll;
}
static void th_alloc(Th *S, const Net *n, int T) { memset(S, 0, sizeof *S); size_t D = n->D, H = n->hruf ? 1 : n->H, V = n->V, F = n->hruf ? n->F : 1;
    S->Z = malloc(4 * T * D); S->dZ = malloc(4 * T * D); S->pre = malloc(4 * H); S->h = malloc(4 * H); S->dpre = malloc(4 * H); S->lg = malloc(4 * V); S->dl = malloc(4 * V); S->u = malloc(4 * V); S->phi = malloc(4 * F); S->dphi = malloc(4 * F); }
static void th_free(Th *S) { free(S->Z); free(S->dZ); free(S->pre); free(S->h); free(S->dpre); free(S->lg); free(S->dl); free(S->u); free(S->phi); free(S->dphi); }

static void pack5(const int8_t *t, size_t n, uint8_t *o) { for (size_t i = 0; i < n; i += 5) { int v = 0, mul = 1; for (int k = 0; k < 5; k++) { int tv = (i + k < n) ? t[i + k] + 1 : 1; v += tv * mul; mul *= 3; } o[i / 5] = (uint8_t)v; } }
static void put32(uint8_t *p, uint32_t v) { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; }
static void putf(uint8_t *p, float f) { uint32_t v; memcpy(&v, &f, 4); put32(p, v); }
static int tr_np = 0; static uint8_t **tr_pc = NULL; static int *tr_pl = NULL;   /* learned tokenizer pieces (hruf) */
static long export_model(const char *path, const Net *n, const Lay *L, const uint8_t *vocab) {
    FILE *f = fopen(path, "wb"); if (!f) { perror(path); return -1; } const int M = n->M, D = n->D, V = n->V, H = n->H, F = n->F; float *a = malloc(4 * M), *b = malloc(4 * M); osc_ab(n, L, a, b);
    if (!n->hruf) {
        uint8_t hd[32]; memcpy(hd, "HRBF", 4); put32(hd + 4, (SEL_MODE ? 3 : 1) + (tr_np ? 1 : 0)); put32(hd + 8, M); put32(hd + 12, H); put32(hd + 16, V); put32(hd + 20, n->k); put32(hd + 24, 32); put32(hd + 28, tr_np); fwrite(hd, 1, 32, f); if (SEL_MODE) { uint8_t sf[4]; put32(sf, (uint32_t)SEL_MODE); fwrite(sf, 1, 4, f); }
        if (tr_np) { for (int i = 0; i < tr_np; i++) { uint8_t l = (uint8_t)tr_pl[i]; fwrite(&l, 1, 1, f); fwrite(tr_pc[i], 1, l, f); } } else fwrite(vocab, 1, V, f);
        fwrite(a, 4, M, f); fwrite(b, 4, M, f); fwrite(n->P + L->b1, 4, H, f); fwrite(n->P + L->b2, 4, V, f);
        if (SEL_MODE) { sel_tables(n, L); fwrite(SEL_TA, 4, (size_t)V * M, f); fwrite(SEL_TB, 4, (size_t)V * M, f); }        /* per-token rotation tables */
        struct { const float *w; int r, c, ax; } mm[3] = {{n->P + L->Bw, V, D, 1}, {n->P + L->W1, D, H, 0}, {n->P + L->W2, H, V, 0}};
        for (int i = 0; i < 3; i++) { size_t cnt = (size_t)mm[i].r * mm[i].c, nex = mm[i].ax == 1 ? (size_t)mm[i].r * (mm[i].c / 32) : (size_t)(mm[i].r / 32) * mm[i].c; int8_t *ex = malloc(nex), *qq = malloc(cnt);
            bfp_q(mm[i].w, mm[i].r, mm[i].c, mm[i].ax, n->k, NULL, ex, qq); fwrite(ex, 1, nex, f);
            if (n->k <= 4) { size_t nb = (cnt + 1) / 2; uint8_t *pk = calloc(nb, 1); for (size_t j = 0; j < cnt; j++) { int u = qq[j] + 8; pk[j >> 1] |= (j & 1) ? (u << 4) : u; } fwrite(pk, 1, nb, f); free(pk); } else fwrite(qq, 1, cnt, f);
            free(ex); free(qq); }
    } else {
        size_t nE = (size_t)V * D, nR = (size_t)F * V, body = (size_t)(8 * M + 4 * D) + (nE + 4) / 5 + (nR + 4) / 5; for (int i = 0; i < tr_np; i++) body += 1 + tr_pl[i]; uint8_t *buf = calloc(56 + body, 1); uint8_t *p = buf + 56;
        for (int i = 0; i < tr_np; i++) { *p++ = (uint8_t)tr_pl[i]; memcpy(p, tr_pc[i], tr_pl[i]); p += tr_pl[i]; }
        for (int m = 0; m < M; m++) putf(p + 4 * m, a[m]); p += 4 * M; for (int m = 0; m < M; m++) putf(p + 4 * m, b[m]); p += 4 * M; for (int d = 0; d < D; d++) putf(p + 4 * d, n->P[L->sc + d]); p += 4 * D;
        int8_t *Et = malloc(nE), *Rt = malloc(nR); tern(n->P + L->Bw, nE, Et); tern(n->P + L->Rf, nR, Rt); pack5(Et, nE, p); p += (nE + 4) / 5; pack5(Rt, nR, p); p += (nR + 4) / 5; free(Et); free(Rt);
        memcpy(buf, "HRUF", 4); put32(buf + 4, 3); put32(buf + 8, M); put32(buf + 12, V); put32(buf + 16, 0); put32(buf + 20, 0); put32(buf + 24, tr_np); put32(buf + 28, 1); put32(buf + 32, 0);
        putf(buf + 36, expf(n->P[L->lw])); putf(buf + 40, 0); putf(buf + 44, 0); putf(buf + 48, 0); put32(buf + 52, crc32_(buf + 56, body)); fwrite(buf, 1, 56 + body, f); free(buf);
    }
    long sz = ftell(f); fclose(f); free(a); free(b); return sz;
}
/* ------------------------------------------------------------------ GPU
 * Nothing to install or link at build time: at run time the NVIDIA driver (libcuda.so.1) and NVRTC (libnvrtc.so, ships with the CUDA toolkit / Colab) are
 * opened with dlopen, the kernels below are compiled by NVRTC for the installed GPU, and launched through the driver API.
 *   gpu    : oscillator scan, readout and their gradients on the GPU (weights/gradients move over PCIe each step; Adam stays on the CPU)
 *   hybrid : CPU threads run the oscillator scan, the GPU runs the readout matrix products (the heavy part)
 * hrbf format only. `hrwi-cli gpucheck` compares GPU gradients with the CPU path.
 */
static int gk_open(char *msg, size_t n);
static void *gk_alloc(size_t bytes);
static void gk_free(void *p);
static void gk_h2d(void *d, const void *h, size_t n);
static void gk_d2h(void *h, const void *d, size_t n);
static void gk_zero(void *d, size_t n);
static void gk_launch(const char *name, long gx, long gy, int bx, int by, void **args);
static void gk_sync(void);
static const char *gk_name(void);
static const char KERN_SRC[] =
"/* kernels: valid CUDA C (NVRTC) and, with a small shim, plain C (host emulation for testing) */\n"
"#define GELU_C 0.7978845608f\n"
"KERNEL void k_scan_fwd(const int *x, const float *Bq, const float *a, const float *b, float *Z, int B, int T, int M, const float *ta, const float *tb) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= B * M) return;\n"
"    int bb = idx / M, m = idx % M, D = 2 * M; float zr = 0.0f, zi = 0.0f, am = a[m], bm = b[m];\n"
"    for (int t = 0; t < T; t++) {\n"
"        long long w = x[bb * (T + 1) + t]; if (ta) { am = ta[w * M + m]; bm = tb[w * M + m]; } float r = am * zr - bm * zi + Bq[w * D + m]; float q = bm * zr + am * zi + Bq[w * D + M + m]; zr = r; zi = q;\n"
"        long long o = ((long long)bb * T + t) * D; Z[o + m] = zr; Z[o + M + m] = zi;\n"
"    }\n"
"}\n"
"KERNEL void k_scan_bwd(const int *x, const float *Z, const float *dZ, const float *a, const float *b, float *gBw, float *ga, float *gb, int B, int T, int M) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= B * M) return;\n"
"    int bb = idx / M, m = idx % M, D = 2 * M; float cr = 0.0f, ci = 0.0f, da = 0.0f, db = 0.0f, am = a[m], bm = b[m];\n"
"    for (int t = T - 1; t >= 0; t--) {\n"
"        long long o = ((long long)bb * T + t) * D; float gr = dZ[o + m] + cr, gi = dZ[o + M + m] + ci; long long w = x[bb * (T + 1) + t];\n"
"        atomicAdd(&gBw[w * D + m], gr); atomicAdd(&gBw[w * D + M + m], gi);\n"
"        if (t > 0) { long long p = ((long long)bb * T + t - 1) * D; float zr = Z[p + m], zi = Z[p + M + m];\n"
"            da += gr * zr + gi * zi; db += -gr * zi + gi * zr; cr = am * gr + bm * gi; ci = -bm * gr + am * gi; }\n"
"    }\n"
"    atomicAdd(&ga[m], da); atomicAdd(&gb[m], db);\n"
"}\n"
"/* out[i,j] = bias[j] + sum_k A[i*sai + k*sak] * Bm[k*sbk + j*sbj]; act=1 also stores the pre-activation in aux and writes GELU of it to out */\n"
"KERNEL void gemm(const float *A, const float *Bm, const float *bias, float *out, float *aux, int N, int K, int C, int sai, int sak, int sbk, int sbj, int act) {\n"
"    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y; if (i >= N || j >= C) return;\n"
"    float acc = bias ? bias[j] : 0.0f; long long ai = (long long)i * sai, bj = (long long)j * sbj;\n"
"    for (int k = 0; k < K; k++) acc += A[ai + (long long)k * sak] * Bm[(long long)k * sbk + bj];\n"
"    if (act) { aux[(long long)i * C + j] = acc; acc = 0.5f * acc * (1.0f + tanhf(GELU_C * (acc + 0.044715f * acc * acc * acc))); }\n"
"    out[(long long)i * C + j] = acc;\n"
"}\n"
"KERNEL void k_loss(float *lg, const int *x, float *nll, int N, int V, int T, float scale, const int *mk) {\n"
"    int r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= N) return; if (!mk[r]) { nll[r] = 0.0f; for (int v = 0; v < V; v++) lg[(long long)r * V + v] = 0.0f; return; }\n"
"    float *l = lg + (long long)r * V; int y = x[(r / T) * (T + 1) + (r % T) + 1]; float mx = l[0]; for (int v = 1; v < V; v++) if (l[v] > mx) mx = l[v];\n"
"    float s = 0.0f; for (int v = 0; v < V; v++) s += expf(l[v] - mx); nll[r] = logf(s) - (l[y] - mx);\n"
"    for (int v = 0; v < V; v++) l[v] = expf(l[v] - mx) / s * scale; l[y] -= scale;\n"
"}\n"
"KERNEL void k_gelu_bwd(float *dh, const float *pre, long long n) {\n"
"    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; float x = pre[i], u = GELU_C * (x + 0.044715f * x * x * x), t = tanhf(u);\n"
"    dh[i] *= 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * GELU_C * (1.0f + 3.0f * 0.044715f * x * x);\n"
"}\n"
"KERNEL void k_colsum(const float *A, float *out, int N, int C) {\n"
"    int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= C) return; float s = 0.0f; for (int i = 0; i < N; i++) s += A[(long long)i * C + j]; out[j] = s;\n"
"}\n";
#ifndef HRWI_GPU_BACKEND_EXTERNAL
#include <dlfcn.h>
#pragma weak dlopen
#pragma weak dlsym
typedef unsigned long long dptr_t;
static struct {
    int ok; char name[128]; void *ctx, *mod;
    int (*Init)(unsigned); int (*DevGet)(int *, int); int (*DevName)(char *, int, int); int (*DevAttr)(int *, int, int); int (*Retain)(void **, int); int (*SetCtx)(void *);
    int (*Alloc)(dptr_t *, size_t); int (*Free)(dptr_t); int (*H2D)(dptr_t, const void *, size_t); int (*D2H)(void *, dptr_t, size_t); int (*Set32)(dptr_t, unsigned, size_t);
    int (*ModLoad)(void **, const void *); int (*ModFn)(void **, void *, const char *); int (*Launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **); int (*Sync)(void);
    void *fn[16]; char fname[16][32]; int nfn;
} GK;
static void *open_first(const char **names, int n) { for (int i = 0; i < n; i++) if (names[i]) { void *h = dlopen(names[i], RTLD_NOW); if (h) return h; } return NULL; }
#define GKLOAD(h, field, sym) do { *(void **)&GK.field = dlsym(h, sym); if (!GK.field) { snprintf(msg, n, "the driver library has no %s", sym); return -1; } } while (0)
static int gk_open(char *msg, size_t n) {
    if (GK.ok) return 0;
    if (!dlopen || !dlsym) { snprintf(msg, n, "this build has no dlopen; rebuild with -ldl"); return -1; }
    const char *cun[] = {"libcuda.so.1", "libcuda.so"}; void *cu = open_first(cun, 2);
    if (!cu) { snprintf(msg, n, "no NVIDIA driver found (libcuda.so.1 not loadable); on Colab choose a GPU runtime"); return -1; }
    GKLOAD(cu, Init, "cuInit"); GKLOAD(cu, DevGet, "cuDeviceGet"); GKLOAD(cu, DevName, "cuDeviceGetName"); GKLOAD(cu, DevAttr, "cuDeviceGetAttribute"); GKLOAD(cu, Retain, "cuDevicePrimaryCtxRetain"); GKLOAD(cu, SetCtx, "cuCtxSetCurrent");
    GKLOAD(cu, Alloc, "cuMemAlloc_v2"); GKLOAD(cu, Free, "cuMemFree_v2"); GKLOAD(cu, H2D, "cuMemcpyHtoD_v2"); GKLOAD(cu, D2H, "cuMemcpyDtoH_v2"); GKLOAD(cu, Set32, "cuMemsetD32_v2");
    GKLOAD(cu, ModLoad, "cuModuleLoadData"); GKLOAD(cu, ModFn, "cuModuleGetFunction"); GKLOAD(cu, Launch, "cuLaunchKernel"); GKLOAD(cu, Sync, "cuCtxSynchronize");
    int r, dev = 0; if ((r = GK.Init(0))) { snprintf(msg, n, "cuInit failed (%d): no usable GPU", r); return -1; }
    if ((r = GK.DevGet(&dev, 0))) { snprintf(msg, n, "cuDeviceGet failed (%d)", r); return -1; } GK.DevName(GK.name, sizeof GK.name, dev);
    if ((r = GK.Retain(&GK.ctx, dev)) || (r = GK.SetCtx(GK.ctx))) { snprintf(msg, n, "cannot create a CUDA context (%d)", r); return -1; }
    int major = 0, minor = 0; GK.DevAttr(&major, 75, dev); GK.DevAttr(&minor, 76, dev);
    const char *nvn[] = {getenv("HRWI_NVRTC"), "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2", "/usr/local/cuda/lib64/libnvrtc.so"}; void *nv = open_first(nvn, 6);
    if (!nv) { snprintf(msg, n, "libnvrtc not found (it ships with the CUDA toolkit; or pip install nvidia-cuda-nvrtc-cu12 and set HRWI_NVRTC=/path/to/libnvrtc.so.12)"); return -1; }
    int (*Create)(void **, const char *, const char *, int, const char *const *, const char *const *) = (void *)dlsym(nv, "nvrtcCreateProgram");
    int (*Compile)(void *, int, const char **) = (void *)dlsym(nv, "nvrtcCompileProgram"); int (*LogSz)(void *, size_t *) = (void *)dlsym(nv, "nvrtcGetProgramLogSize"); int (*Log)(void *, char *) = (void *)dlsym(nv, "nvrtcGetProgramLog");
    int (*CbSz)(void *, size_t *) = (void *)dlsym(nv, "nvrtcGetCUBINSize"), (*Cb)(void *, char *) = (void *)dlsym(nv, "nvrtcGetCUBIN"), (*PtxSz)(void *, size_t *) = (void *)dlsym(nv, "nvrtcGetPTXSize"), (*Ptx)(void *, char *) = (void *)dlsym(nv, "nvrtcGetPTX");
    if (!Create || !Compile) { snprintf(msg, n, "libnvrtc lacks the expected functions"); return -1; }
    static char src[sizeof KERN_SRC + 128]; snprintf(src, sizeof src, "#define KERNEL extern \"C\" __global__\n%s", KERN_SRC); void *prog = NULL; char arch[48]; int usecubin = CbSz && Cb;
    snprintf(arch, sizeof arch, "--gpu-architecture=%s_%d%d", usecubin ? "sm" : "compute", major, minor); const char *opts[] = {arch};
    if ((r = Create(&prog, src, "hrwi.cu", 0, NULL, NULL))) { snprintf(msg, n, "nvrtcCreateProgram failed (%d)", r); return -1; }
    if ((r = Compile(prog, 1, opts))) { size_t ls = 0; char *lg = NULL; if (LogSz && Log && !LogSz(prog, &ls) && ls > 1) { lg = calloc(ls + 1, 1); Log(prog, lg); } snprintf(msg, n, "kernel compile failed (%d): %.300s", r, lg ? lg : "no log"); free(lg); return -1; }
    size_t sz = 0; char *img; if (usecubin) { CbSz(prog, &sz); img = malloc(sz); Cb(prog, img); } else { if (!PtxSz || !Ptx) { snprintf(msg, n, "libnvrtc cannot return code"); return -1; } PtxSz(prog, &sz); img = malloc(sz); Ptx(prog, img); }
    if ((r = GK.ModLoad(&GK.mod, img))) { snprintf(msg, n, "the driver rejected the compiled kernels (%d); the driver may be older than libnvrtc", r); return -1; } free(img);
    GK.ok = 1; return 0;
}
static const char *gk_name(void) { return GK.name; }
static void gk_check(int r, const char *what) { if (r) { fprintf(stderr, "CUDA error %d in %s\n", r, what); exit(3); } }
static void *gk_alloc(size_t bytes) { dptr_t p = 0; if (GK.Alloc(&p, bytes ? bytes : 4)) return NULL; return (void *)p; }
static void gk_free(void *p) { if (p) GK.Free((dptr_t)p); }
static void gk_h2d(void *d, const void *h, size_t n) { gk_check(GK.H2D((dptr_t)d, h, n), "host-to-device copy"); }
static void gk_d2h(void *h, const void *d, size_t n) { gk_check(GK.D2H(h, (dptr_t)d, n), "device-to-host copy"); }
static void gk_zero(void *d, size_t n) { gk_check(GK.Set32((dptr_t)d, 0, n / 4), "memset"); }
static void gk_sync(void) { gk_check(GK.Sync(), "kernel execution"); }
static void gk_launch(const char *name, long gx, long gy, int bx, int by, void **args) {
    void *f = NULL; for (int i = 0; i < GK.nfn; i++) if (!strcmp(GK.fname[i], name)) f = GK.fn[i];
    if (!f) { gk_check(GK.ModFn(&f, GK.mod, name), name); if (GK.nfn < 16) { snprintf(GK.fname[GK.nfn], 32, "%s", name); GK.fn[GK.nfn++] = f; } }
    gk_check(GK.Launch(f, (unsigned)gx, (unsigned)gy, 1, bx, by, 1, 0, NULL, args, NULL), name);
}
#endif

typedef struct { int B, T, N, M, D, H, V, hybrid; void *x, *mk, *ta, *tb, *Bq, *W1, *b1, *W2, *b2, *a, *b, *Z, *pre, *h, *lg, *dh, *dZ, *gBw, *gW1, *gb1, *gW2, *gb2, *ga, *gb, *nll; int *xb, *hmk; float *hZ, *hdZ, *hnll; } Gpu;
static const uint8_t *GPU_LM; static float GPU_SCALE; static int GPU_FWDONLY;
#define GA(p, bytes) do { size_t by_ = (size_t)(bytes); (p) = gk_alloc(by_); if (!(p)) { fprintf(stderr, "GPU out of memory (%.0f MB for %s); lower --batch/--seq or the model size\n", by_ / 1e6, #p); return -1; } } while (0)
static int gpu_setup(Gpu *g, const Net *n, int B, int T, int hybrid) {
    memset(g, 0, sizeof *g); g->B = B; g->T = T; g->N = B * T; g->M = n->M; g->D = n->D; g->H = n->H; g->V = n->V; g->hybrid = hybrid; size_t N = g->N, D = g->D, H = g->H, V = g->V;
    GA(g->x, 4 * B * (T + 1)); GA(g->mk, 4 * N); if (SEL_MODE) { GA(g->ta, 4 * V * g->M); GA(g->tb, 4 * V * g->M); } GA(g->Bq, 4 * V * D); GA(g->W1, 4 * D * H); GA(g->b1, 4 * H); GA(g->W2, 4 * H * V); GA(g->b2, 4 * V); GA(g->a, 4 * g->M); GA(g->b, 4 * g->M);
    GA(g->Z, 4 * N * D); GA(g->pre, 4 * N * H); GA(g->h, 4 * N * H); GA(g->lg, 4 * N * V); GA(g->dh, 4 * N * H); GA(g->dZ, 4 * N * D);
    GA(g->gBw, 4 * V * D); GA(g->gW1, 4 * D * H); GA(g->gb1, 4 * H); GA(g->gW2, 4 * H * V); GA(g->gb2, 4 * V); GA(g->ga, 4 * g->M); GA(g->gb, 4 * g->M); GA(g->nll, 4 * N);
    g->xb = malloc(4 * B * (T + 1)); g->hmk = malloc(4 * N); g->hnll = malloc(4 * N); if (hybrid) { g->hZ = malloc(4 * N * D); g->hdZ = malloc(4 * N * D); } return 0;
}
static void gpu_release(Gpu *g) { void **p[] = {&g->x, &g->mk, &g->ta, &g->tb, &g->Bq, &g->W1, &g->b1, &g->W2, &g->b2, &g->a, &g->b, &g->Z, &g->pre, &g->h, &g->lg, &g->dh, &g->dZ, &g->gBw, &g->gW1, &g->gb1, &g->gW2, &g->gb2, &g->ga, &g->gb, &g->nll}; for (unsigned i = 0; i < sizeof p / sizeof *p; i++) gk_free(*p[i]); free(g->xb); free(g->hnll); free(g->hZ); free(g->hdZ); }
static void L_gemm(void *A, void *Bm, void *bias, void *out, void *aux, int N, int K, int C, int sai, int sak, int sbk, int sbj, int act) {
    void *args[] = {&A, &Bm, &bias, &out, &aux, &N, &K, &C, &sai, &sak, &sbk, &sbj, &act}; gk_launch("gemm", (C + 15) / 16, (N + 15) / 16, 16, 16, args); }
static void host_scan_fwd(const Net *n, const Q *q, const int *xb, int B, int T, float *Z) {
    const int M = n->M, D = n->D;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int b = 0; b < B; b++) { const int *x = xb + (size_t)b * (T + 1); float *z = Z + (size_t)b * T * D;
        for (int d = 0; d < D; d++) z[d] = q->Bq[(size_t)x[0] * D + d];
        for (int t = 1; t < T; t++) { const float *w = q->Bq + (size_t)x[t] * D, *p = z + (size_t)(t - 1) * D; float *o = z + (size_t)t * D; const float *ra = SEL_MODE ? SEL_TA + (size_t)x[t] * M : q->a, *rb = SEL_MODE ? SEL_TB + (size_t)x[t] * M : q->b;
            for (int m = 0; m < M; m++) { o[m] = ra[m] * p[m] - rb[m] * p[M + m] + w[m]; o[M + m] = rb[m] * p[m] + ra[m] * p[M + m] + w[M + m]; } } }
}
static void host_scan_bwd(const Net *n, const Lay *L, const Q *q, const int *xb, int B, int T, const float *Z, float *dZ, float *g) {
    const int M = n->M, D = n->D;
    for (int b = 0; b < B; b++) { const int *x = xb + (size_t)b * (T + 1); const float *z = Z + (size_t)b * T * D; float *dz = dZ + (size_t)b * T * D;
        for (int t = T - 1; t >= 0; t--) { const float *gt = dz + (size_t)t * D; float *gB = g + L->Bw + (size_t)x[t] * D; for (int d = 0; d < D; d++) gB[d] += gt[d];
            if (t > 0) { const float *zp = z + (size_t)(t - 1) * D; float *gp = dz + (size_t)(t - 1) * D;
                for (int m = 0; m < M; m++) { float gr = gt[m], gi = gt[M + m]; g[L->rho + m] += gr * zp[m] + gi * zp[M + m]; g[L->th + m] += -gr * zp[M + m] + gi * zp[m]; gp[m] += q->a[m] * gr + q->b[m] * gi; gp[M + m] += -q->b[m] * gr + q->a[m] * gi; } } } }
}
/* one training step's forward+backward over B windows; fills G with the same layout the CPU path produces (before finalisation); returns summed nll in nats */
static double gpu_step(Gpu *g, const Net *n, const Lay *L, const Q *q, const int *tok, const int *starts, float *G) {
    const int B = g->B, T = g->T, N = g->N, M = g->M, D = g->D, H = g->H, V = g->V; const float scale = GPU_SCALE > 0 ? GPU_SCALE : 1.0f / (T * B);
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) g->hmk[b * T + t] = GPU_LM ? GPU_LM[starts[b] + t + 1] : 1;
    gk_h2d(g->mk, g->hmk, 4 * N);
    for (int b = 0; b < B; b++) memcpy(g->xb + (size_t)b * (T + 1), tok + starts[b], 4 * (T + 1));
    gk_h2d(g->x, g->xb, 4 * B * (T + 1)); gk_h2d(g->W1, q->W1q, 4 * D * H); gk_h2d(g->W2, q->W2q, 4 * H * V); gk_h2d(g->b1, n->P + L->b1, 4 * H); gk_h2d(g->b2, n->P + L->b2, 4 * V); gk_h2d(g->a, q->a, 4 * M); gk_h2d(g->b, q->b, 4 * M); if (SEL_MODE && g->ta) { gk_h2d(g->ta, SEL_TA, 4 * (size_t)V * M); gk_h2d(g->tb, SEL_TB, 4 * (size_t)V * M); }
    gk_zero(g->gW1, 4 * D * H); gk_zero(g->gW2, 4 * H * V); gk_zero(g->gb1, 4 * H); gk_zero(g->gb2, 4 * V);
    if (!g->hybrid) { gk_h2d(g->Bq, q->Bq, 4 * V * D); gk_zero(g->gBw, 4 * V * D); gk_zero(g->ga, 4 * M); gk_zero(g->gb, 4 * M);
        int B_ = B, T_ = T, M_ = M; void *tap = SEL_MODE ? g->ta : NULL, *tbp = SEL_MODE ? g->tb : NULL; void *a1[10]; a1[0] = &g->x; a1[1] = &g->Bq; a1[2] = &g->a; a1[3] = &g->b; a1[4] = &g->Z; a1[5] = &B_; a1[6] = &T_; a1[7] = &M_; a1[8] = &tap; a1[9] = &tbp; gk_launch("k_scan_fwd", (B * M + 127) / 128, 1, 128, 1, a1); }
    else { host_scan_fwd(n, q, g->xb, B, T, g->hZ); gk_h2d(g->Z, g->hZ, 4 * (size_t)N * D); }
    L_gemm(g->Z, g->W1, g->b1, g->h, g->pre, N, D, H, D, 1, H, 1, 1);
    L_gemm(g->h, g->W2, g->b2, g->lg, NULL, N, H, V, H, 1, V, 1, 0);
    { void *lgp = g->lg, *xp = g->x, *np = g->nll; int N_ = N, V_ = V, T_ = T; float sc = scale; void *mkp = g->mk; void *a[] = {&lgp, &xp, &np, &N_, &V_, &T_, &sc, &mkp}; gk_launch("k_loss", (N + 127) / 128, 1, 128, 1, a); }
    L_gemm(g->h, g->lg, NULL, g->gW2, NULL, H, N, V, 1, H, V, 1, 0);
    L_gemm(g->lg, g->W2, NULL, g->dh, NULL, N, V, H, V, 1, 1, V, 0);
    { void *dhp = g->dh, *prp = g->pre; long long nn = (long long)N * H; void *a[] = {&dhp, &prp, &nn}; gk_launch("k_gelu_bwd", (nn + 255) / 256, 1, 256, 1, a); }
    L_gemm(g->Z, g->dh, NULL, g->gW1, NULL, D, N, H, 1, D, H, 1, 0);
    L_gemm(g->dh, g->W1, NULL, g->dZ, NULL, N, H, D, H, 1, 1, H, 0);
    { void *s1 = g->lg, *o1 = g->gb2, *s2 = g->dh, *o2 = g->gb1; int N_ = N, V_ = V, H_ = H; void *a[] = {&s1, &o1, &N_, &V_}; gk_launch("k_colsum", (V + 127) / 128, 1, 128, 1, a); void *b[] = {&s2, &o2, &N_, &H_}; gk_launch("k_colsum", (H + 127) / 128, 1, 128, 1, b); }
    if (!g->hybrid && !GPU_FWDONLY) { void *xp = g->x, *zp = g->Z, *dzp = g->dZ, *ap = g->a, *bp = g->b, *gB = g->gBw, *ga = g->ga, *gb = g->gb; int B_ = B, T_ = T, M_ = M;
        void *a[] = {&xp, &zp, &dzp, &ap, &bp, &gB, &ga, &gb, &B_, &T_, &M_}; gk_launch("k_scan_bwd", (B * M + 127) / 128, 1, 128, 1, a); }
    gk_sync();
    gk_d2h(G + L->W1, g->gW1, 4 * D * H); gk_d2h(G + L->b1, g->gb1, 4 * H); gk_d2h(G + L->W2, g->gW2, 4 * H * V); gk_d2h(G + L->b2, g->gb2, 4 * V); gk_d2h(g->hnll, g->nll, 4 * N);
    if (GPU_FWDONLY) { }
    else if (!g->hybrid) { gk_d2h(G + L->Bw, g->gBw, 4 * V * D); gk_d2h(G + L->rho, g->ga, 4 * M); gk_d2h(G + L->th, g->gb, 4 * M); }
    else { gk_d2h(g->hdZ, g->dZ, 4 * (size_t)N * D); host_scan_bwd(n, L, q, g->xb, B, T, g->hZ, g->hdZ, G); }
    double nll = 0; for (int i = 0; i < N; i++) nll += g->hnll[i]; return nll;
}
static double rel_err(const float *a, const float *c, long n) { double mx = 0, ref = 0; for (long i = 0; i < n; i++) { double d = fabs((double)a[i] - c[i]); if (d > mx) mx = d; if (fabs((double)c[i]) > ref) ref = fabs((double)c[i]); } return mx / (ref + 1e-12); }
/* compares GPU gradients (both modes) with the CPU path on a small random model; returns 1 if they agree */
static int gpu_check_(int verbose);
static int gpu_check(int verbose) { int sm = SEL_MODE; float *sa = SEL_TA, *sb = SEL_TB; SEL_MODE = 0; SEL_TA = SEL_TB = NULL; int r = gpu_check_(verbose); SEL_MODE = sm; SEL_TA = sa; SEL_TB = sb; return r; }
static int gpu_check_(int verbose) {
    Net N; memset(&N, 0, sizeof N); N.hruf = 0; N.k = 6; N.V = 24; N.M = 16; N.D = 32; N.H = 64; N.F = 64; const int B = 5, T = 12; Lay L = make_lay(0, N.V, N.M, N.H);
    N.P = calloc(L.total, 4); for (long i = 0; i < (long)N.V * N.D; i++) N.P[L.Bw + i] = 0.3f * gauss();
    for (int m = 0; m < N.M; m++) { float r = 0.8f + 0.19f * urand(); N.P[L.rho + m] = logf((r / RMAX) / (1 - r / RMAX)); N.P[L.th + m] = 3.14159265f * urand(); }
    for (long i = 0; i < (long)N.D * N.H; i++) N.P[L.W1 + i] = gauss() / sqrtf((float)N.D); for (long i = 0; i < (long)N.H * N.V; i++) N.P[L.W2 + i] = 0.5f * gauss() / sqrtf((float)N.H);
    for (int i = 0; i < N.H; i++) N.P[L.b1 + i] = 0.1f * gauss(); for (int i = 0; i < N.V; i++) N.P[L.b2 + i] = 0.1f * gauss();
    Q q; q.Bq = malloc(4L * N.V * N.D); q.W1q = malloc(4L * N.D * N.H); q.W2q = malloc(4L * N.H * N.V); q.a = malloc(4 * N.M); q.b = malloc(4 * N.M); q.Et = q.Rt = NULL; q.wR = 1; refresh_q(&N, &L, &q);
    int *tok = malloc(4 * 600), starts[B]; for (int i = 0; i < 600; i++) tok[i] = (int)(urand() * N.V) % N.V; for (int b = 0; b < B; b++) starts[b] = (int)(urand() * (600 - T - 2));
    float *Gc = calloc(L.total, 4), *Gg = calloc(L.total, 4); Th S; th_alloc(&S, &N, T); double nllc = 0; for (int b = 0; b < B; b++) nllc += seq_pass(&N, &L, &q, tok + starts[b], T, Gc, 1.0f / (T * B), &S);
    int ok = 1;
    for (int mode = 0; mode < 2; mode++) {
        Gpu g; if (gpu_setup(&g, &N, B, T, mode) < 0) return 0; memset(Gg, 0, 4 * L.total); double nllg = gpu_step(&g, &N, &L, &q, tok, starts, Gg);
        double e[5] = {rel_err(Gg + L.Bw, Gc + L.Bw, (long)N.V * N.D), rel_err(Gg + L.rho, Gc + L.rho, 2L * N.M), rel_err(Gg + L.W1, Gc + L.W1, (long)N.D * N.H + N.H), rel_err(Gg + L.W2, Gc + L.W2, (long)N.H * N.V + N.V), fabs(nllg - nllc) / fabs(nllc)};
        int pass = 1; for (int i = 0; i < 5; i++) if (!(e[i] < 2e-3)) pass = 0; ok &= pass;
        if (verbose) printf("  %-6s: relative difference to CPU gradients - embedding %.1e, oscillator %.1e, W1/b1 %.1e, W2/b2 %.1e, loss %.1e  %s\n", mode ? "hybrid" : "gpu", e[0], e[1], e[2], e[3], e[4], pass ? "OK" : "MISMATCH");
        gpu_release(&g);
    }
    { /* masked loss (qlora): GPU mask + custom scale must equal the CPU path with Th.lm */
        uint8_t *lm = malloc(600); int cnt = 0; for (int i = 0; i < 600; i++) lm[i] = urand() < 0.4; for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) cnt += lm[starts[b] + t + 1]; if (!cnt) { lm[starts[0] + 1] = 1; cnt = 1; }
        float sc = 1.0f / cnt; memset(Gc, 0, 4 * L.total); memset(Gg, 0, 4 * L.total); double n1 = 0; for (int b = 0; b < B; b++) { S.lm = lm + starts[b] + 1; n1 += seq_pass(&N, &L, &q, tok + starts[b], T, Gc, sc, &S); } S.lm = NULL;
        for (int mode = 0; mode < 2; mode++) { Gpu g; if (gpu_setup(&g, &N, B, T, mode) < 0) return 0; memset(Gg, 0, 4 * L.total); GPU_LM = lm; GPU_SCALE = sc; double n2 = gpu_step(&g, &N, &L, &q, tok, starts, Gg); GPU_LM = NULL; GPU_SCALE = 0;
            double e1 = rel_err(Gg + L.W1, Gc + L.W1, (long)N.D * N.H + N.H), e2 = rel_err(Gg + L.W2, Gc + L.W2, (long)N.H * N.V + N.V), e3 = fabs(n2 - n1) / fabs(n1); int pass = e1 < 2e-3 && e2 < 2e-3 && e3 < 2e-3; ok &= pass;
            if (verbose) printf("  %-6s masked loss: W1 %.1e, W2 %.1e, loss %.1e  %s\n", mode ? "hybrid" : "gpu", e1, e2, e3, pass ? "OK" : "MISMATCH"); gpu_release(&g); }
        free(lm); }
    th_free(&S); free(Gc); free(Gg); free(N.P); free(q.Bq); free(q.W1q); free(q.W2q); free(q.a); free(q.b); free(tok); return ok;
}
static int cmd_gpucheck(void) {
    char msg[512] = ""; if (gk_open(msg, sizeof msg)) { printf("GPU not available: %s\n", msg); return 2; } printf("GPU: %s\n", gk_name());
    int ok = gpu_check(1); printf(ok ? "gpucheck PASSED: GPU gradients match the CPU path\n" : "gpucheck FAILED: do not train on this GPU with this build\n"); return ok ? 0 : 3;
}

/* ------------------------------------------------------------------ byte chunker: learned byte-pair pieces over RAW BYTES, greedy longest match (same rule as the loader).
   Only one rule about bytes: a space (0x20) is glued to the bytes AFTER it, so spaces only start pieces (" understand"), never end them; no words, no UTF-8: the input is any byte stream (text, images, audio, executables). Ids 0..255 are always the raw bytes, so every input encodes, and decoding is concatenation. */
#define CH_MAXLEN 24            /* longest piece in bytes (< 32 because of the length bitmask) */
typedef struct { uint64_t key; int cnt; } PairC;
static int pc_cmp(const void *a, const void *b) { const PairC *x = a, *y = b; if (x->cnt != y->cnt) return y->cnt - x->cnt; return x->key < y->key ? -1 : x->key > y->key; }
static int learn_pieces(const uint8_t *r, long n, int want) {
    const long CAP = 4L << 20; long m = 0; int *s = malloc(sizeof(int) * (size_t)(n < CAP ? n : CAP) + 8);
    if (n <= CAP) { for (long i = 0; i < n; i++) s[m++] = r[i]; }
    else { long blk = 65536, nb = CAP / blk, stride = n / nb; for (long b = 0; b < nb; b++) { long o = b * stride; for (long i = 0; i < blk && o + i < n; i++) s[m++] = r[o + i]; } }       /* evenly spaced blocks cover mixed files */
    tr_pc = malloc(sizeof *tr_pc * (want + 1)); tr_pl = malloc(sizeof(int) * (want + 1)); int np = 0;
    size_t tcap = 1 << 16; while (tcap < (size_t)m * 2 && tcap < (1u << 23)) tcap <<= 1; uint64_t *tk = malloc(8 * tcap); int *tc = malloc(4 * tcap);
    size_t dcap = 1; while (dcap < (size_t)want * 4 + 4) dcap <<= 1; int *dset = malloc(4 * dcap);                         /* piece-string set, to skip duplicates */
    for (size_t i = 0; i < dcap; i++) dset[i] = -1;
    while (np < want) {
        memset(tc, 0, 4 * tcap); size_t used = 0;
        for (long i = 0; i + 1 < m; i++) { uint64_t key = ((uint64_t)s[i] << 32) | (uint32_t)s[i + 1]; size_t h = (size_t)(key * 0x9E3779B97F4A7C15ULL >> 20) & (tcap - 1);
            while (tc[h] && tk[h] != key) h = (h + 1) & (tcap - 1);
            if (tc[h]) tc[h]++; else if (used < tcap / 2) { tk[h] = key; tc[h] = 1; used++; } }
        PairC *arr = malloc(sizeof(PairC) * (used + 1)); size_t k = 0; for (size_t h = 0; h < tcap; h++) if (tc[h] >= 2) { arr[k].key = tk[h]; arr[k].cnt = tc[h]; k++; }
        if (!k) { free(arr); break; } qsort(arr, k, sizeof(PairC), pc_cmp);
        int K = (want - np) / 6; if (K < 1) K = 1; if (K > 512) K = 512; if (K > want - np) K = want - np;
        size_t scap = 1; while (scap < (size_t)K * 4 + 4) scap <<= 1; uint64_t *sk = malloc(8 * scap); int *sv = malloc(4 * scap); for (size_t i = 0; i < scap; i++) sv[i] = -1;
        int got = 0, np0 = np;
        for (size_t j = 0; j < k && got < K; j++) { int a = (int)(arr[j].key >> 32), b = (int)(arr[j].key & 0xffffffffu);
            int la = a < 256 ? 1 : tr_pl[a - 256], lb = b < 256 ? 1 : tr_pl[b - 256]; if (la + lb > CH_MAXLEN) continue;
            uint8_t buf[CH_MAXLEN + 1]; if (a < 256) buf[0] = (uint8_t)a; else memcpy(buf, tr_pc[a - 256], la); if (b < 256) buf[la] = (uint8_t)b; else memcpy(buf + la, tr_pc[b - 256], lb);
            { int allsp = 1; for (int z = 0; z < la; z++) if (buf[z] != ' ') allsp = 0; if (buf[la] == ' ' && !allsp) continue; }       /* a space may only START a piece (" understand"), never end one or sit inside one */
            size_t h = hash_b(buf, la + lb) & (dcap - 1); int dup = 0; while (dset[h] >= 0) { int c = dset[h]; if (tr_pl[c] == la + lb && !memcmp(tr_pc[c], buf, la + lb)) { dup = 1; break; } h = (h + 1) & (dcap - 1); } if (dup) continue;
            tr_pl[np] = la + lb; tr_pc[np] = malloc(la + lb); memcpy(tr_pc[np], buf, la + lb); dset[h] = np;
            size_t q = (size_t)(arr[j].key * 0x9E3779B97F4A7C15ULL >> 20) & (scap - 1); while (sv[q] >= 0) q = (q + 1) & (scap - 1); sk[q] = arr[j].key; sv[q] = np; np++; got++; }
        free(arr); if (!got) { free(sk); free(sv); break; }
        long o = 0; for (long i = 0; i < m;) {                                                     /* apply this round's merges left to right */
            if (i + 1 < m) { uint64_t key = ((uint64_t)s[i] << 32) | (uint32_t)s[i + 1]; size_t q = (size_t)(key * 0x9E3779B97F4A7C15ULL >> 20) & (scap - 1); int hit = -1;
                while (sv[q] >= 0) { if (sk[q] == key) { hit = sv[q]; break; } q = (q + 1) & (scap - 1); } if (hit >= 0) { s[o++] = 256 + hit; i += 2; continue; } }
            s[o++] = s[i++]; }
        m = o; free(sk); free(sv); (void)np0; }
    free(s); free(tk); free(tc); free(dset); tr_np = np; return np;
}
static long encode_tok(const uint8_t *r, long n, int *out, int *tl) {
    size_t cap = 1; while (cap < (size_t)tr_np * 4 + 4) cap <<= 1; int *tab = malloc(sizeof(int) * cap); for (size_t i = 0; i < cap; i++) tab[i] = -1; int maxl = 1; unsigned lenmask = 0;
    for (int i = tr_np - 1; i >= 0; i--) { size_t s = hash_b(tr_pc[i], tr_pl[i]) & (cap - 1); while (tab[s] >= 0 && !(tr_pl[tab[s]] == tr_pl[i] && !memcmp(tr_pc[tab[s]], tr_pc[i], tr_pl[i]))) s = (s + 1) & (cap - 1); tab[s] = i; if (tr_pl[i] > maxl) maxl = tr_pl[i]; lenmask |= 1u << tr_pl[i]; }
    long k = 0; for (long i = 0; i < n;) { int len = maxl < n - i ? maxl : (int)(n - i), id = -1;
        for (; len > 1 && tr_np; len--) { if (!((lenmask >> len) & 1)) continue; size_t s = hash_b(r + i, len) & (cap - 1); while (tab[s] >= 0) { int cc = tab[s]; if (tr_pl[cc] == len && !memcmp(tr_pc[cc], r + i, len)) { id = 256 + cc; break; } s = (s + 1) & (cap - 1); } if (id >= 0) break; }
        if (id < 0) { id = r[i]; len = 1; } out[k] = id; tl[k] = len; k++; i += len; }
    free(tab); return k;
}
/* ------------------------------------------------------------------ training checkpoints (.hrbfc / .hrufc): weights + Adam state + step + RNG, to pick up later with --resume */
static volatile sig_atomic_t TR_STOP = 0; static void on_tr_sig(int s) { (void)s; TR_STOP = 1; }
static int ckpt_save(const char *path, int hruf, int k, int Vv, int Mm, int Hh, long NP, long step, int steps_total, double best_val, double elapsed, int bad_evals, int have_best, long dn, const uint8_t *vocab, const float *P, const float *Am, const float *Av) {
    char tmp[1300]; snprintf(tmp, sizeof tmp, "%s.tmp", path); FILE *f = fopen(tmp, "wb"); if (!f) { perror(tmp); return -1; }
    int32_t h32[8] = {1, hruf, k, Vv, Mm, Hh, steps_total, tr_np}; int64_t h64[3] = {NP, step, dn}; uint64_t r = rs; double d2[2] = {best_val, elapsed}; int32_t s2[2] = {bad_evals, have_best};
    fwrite("HRCK", 1, 4, f); fwrite(h32, 4, 8, f); fwrite(h64, 8, 3, f); fwrite(&r, 8, 1, f); fwrite(d2, 8, 2, f); fwrite(s2, 4, 2, f);
    if (!hruf && !tr_np) fwrite(vocab, 1, Vv, f); for (int i = 0; i < tr_np; i++) { uint8_t l = (uint8_t)tr_pl[i]; fwrite(&l, 1, 1, f); fwrite(tr_pc[i], 1, l, f); }
    fwrite(P, 4, NP, f); fwrite(Am, 4, NP, f); fwrite(Av, 4, NP, f); int bad = ferror(f); if (fclose(f) || bad) { fprintf(stderr, "could not write checkpoint %s (disk full?)\n", tmp); return -1; }
    if (rename(tmp, path)) { perror("rename"); return -1; } return 0;
}
/* returns 1 if loaded, 0 if the file does not exist; dies when it does not match this run */
static int ckpt_load(const char *path, int hruf, int k, int Vv, int Mm, int Hh, long NP, long dn, const uint8_t *vocab, float *P, float *Am, float *Av, long *step, int *steps_total, double *best_val, double *elapsed, int *bad_evals, int *have_best) {
    FILE *f = fopen(path, "rb"); if (!f) return 0; char mg[4]; int32_t h32[8]; int64_t h64[3]; uint64_t r; double d2[2]; int32_t s2[2];
    if (fread(mg, 1, 4, f) != 4 || memcmp(mg, "HRCK", 4) || fread(h32, 4, 8, f) != 8 || fread(h64, 8, 3, f) != 3 || fread(&r, 8, 1, f) != 1 || fread(d2, 8, 2, f) != 2 || fread(s2, 4, 2, f) != 2) die("%s is not a valid training checkpoint", path);
    if (h32[0] != 1 || h32[1] != hruf || h32[2] != k || h32[3] != Vv || h32[4] != Mm || h32[5] != Hh || h64[0] != NP) { fprintf(stderr, "checkpoint %s was made for a different model (format/bits/vocabulary/size); delete it or use the same arguments\n", path); exit(2); }
    if (h64[2] != dn) fprintf(stderr, "%snote%s the dataset size changed since the checkpoint (%ld -> %ld bytes); continuing anyway\n", esty("\033[38;5;221m"), esty("\033[0m"), (long)h64[2], dn);
    if (!hruf && !tr_np) { uint8_t v2[256]; if (fread(v2, 1, Vv, f) != (size_t)Vv || memcmp(v2, vocab, Vv)) die("checkpoint vocabulary differs from this dataset%s", ""); }
    if (h32[7] != tr_np) die("checkpoint tokenizer has %d pieces but this run learned a different tokenizer (is the dataset the same?)%s", ""); for (int i = 0; i < tr_np; i++) { uint8_t l; uint8_t b[256]; if (fread(&l, 1, 1, f) != 1 || l != tr_pl[i] || fread(b, 1, l, f) != l || memcmp(b, tr_pc[i], l)) die("checkpoint tokenizer differs from this dataset's%s", ""); }
    if (fread(P, 4, NP, f) != (size_t)NP || fread(Am, 4, NP, f) != (size_t)NP || fread(Av, 4, NP, f) != (size_t)NP) die("checkpoint %s is truncated", path);
    fclose(f); *step = h64[1]; *steps_total = h32[6]; rs = r; *best_val = d2[0]; *elapsed = d2[1]; *bad_evals = s2[0]; *have_best = s2[1]; return 1;
}
typedef struct { long o, n; float m; } Grp;
static int cmd_train(int argc, char **argv) {
    const char *pos[7] = {0}; int ckpt = 0, resume = 0; long ckpt_every = 500; const char *device = "cpu"; const char *tokspec = "false"; long readout = 0; int patience = 8; int np = 0, steps = 3000, B = 8, T = 64, nth = 0, logn = 0, force = 0; double lr = -1, minutes = 0; const char *outdir = "."; unsigned long long seed = 1;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--steps") && i + 1 < argc) steps = atoi(argv[++i]); else if (!strcmp(a, "--batch") && i + 1 < argc) B = atoi(argv[++i]); else if (!strcmp(a, "--seq") && i + 1 < argc) T = atoi(argv[++i]);
        else if (!strcmp(a, "--lr") && i + 1 < argc) lr = atof(argv[++i]); else if (!strcmp(a, "--minutes") && i + 1 < argc) minutes = atof(argv[++i]); else if ((!strcmp(a, "--threads") || !strcmp(a, "--max-threads")) && i + 1 < argc) nth = atoi(argv[++i]); else if (!strcmp(a, "--device") && i + 1 < argc) device = argv[++i];
        else if (!strcmp(a, "--checkpoint") && i + 1 < argc) { i++; ckpt = !strcmp(argv[i], "yes") || !strcmp(argv[i], "true") || !strcmp(argv[i], "1"); if (!ckpt && strcmp(argv[i], "no") && strcmp(argv[i], "false") && strcmp(argv[i], "0")) die("--checkpoint must be yes or no (got %s)", argv[i]); }
        else if ((!strcmp(a, "--every") || !strcmp(a, "--ckpt-every")) && i + 1 < argc) { ckpt_every = parse_count(argv[++i]); if (ckpt_every < 1) die("--every must be a positive number of steps (got %s)", argv[i]); }
        else if (!strcmp(a, "--select-init") && i + 1 < argc) { SEL_INIT = (float)atof(argv[++i]); }
        else if (!strcmp(a, "--select") && i + 1 < argc) { i++; SEL_MODE = !strcmp(argv[i], "theta") || !strcmp(argv[i], "yes") ? 1 : !strcmp(argv[i], "both") ? 2 : 0; if (strcmp(argv[i], "no") && !SEL_MODE) { fprintf(stderr, "--select must be theta, both or no (got %s)\n", argv[i]); return 2; } }
        else if (!strcmp(a, "--resume")) { resume = 1; if (i + 1 < argc && (!strcmp(argv[i + 1], "yes") || !strcmp(argv[i + 1], "no") || !strcmp(argv[i + 1], "true") || !strcmp(argv[i + 1], "false"))) { i++; resume = !strcmp(argv[i], "yes") || !strcmp(argv[i], "true"); } } else if (!strcmp(a, "--tokenizer") && i + 1 < argc) tokspec = argv[++i]; else if (!strcmp(a, "--readout") && i + 1 < argc) readout = parse_count(argv[++i]); else if (!strcmp(a, "--patience") && i + 1 < argc) patience = atoi(argv[++i]);
        else if (!strcmp(a, "--out") && i + 1 < argc) outdir = argv[++i]; else if (!strcmp(a, "--seed") && i + 1 < argc) seed = atoll(argv[++i]); else if (!strcmp(a, "--log") && i + 1 < argc) logn = atoi(argv[++i]);
        else if (!strcmp(a, "--force")) force = 1; else if (a[0] != '-' && np < 7) pos[np++] = a; else die("unknown argument %s", a);
    }
    if (np < 4) die("usage: hrwi-cli train MODELNAME FORMAT(hruf | hrbf:BITS) PARAMETERS DATASET [TOTAL_EXPERTS] [PARAMS_PER_EXPERT] [STEPCOUNT] [--device cpu|gpu|hybrid] [--tokenizer true[:VOCAB]|false] [--readout N] [--patience N] [--checkpoint yes|no] [--every N] [--resume] [--threads MAX] [--steps N] [--batch B] [--seq T] [--lr X] [--minutes N] [--threads N] [--out DIR] [--seed S] [--force]%s", "");
    const char *name = pos[0], *fmt = pos[1]; long target = parse_count(pos[2]); const char *dataset = pos[3]; long experts = np > 4 ? parse_count(pos[4]) : 1, perexp = np > 5 ? parse_count(pos[5]) : 0; if (np > 6) { long sc_ = parse_count(pos[6]); if (sc_ < 1) die("STEPCOUNT must be a positive number (got %s)", pos[6]); steps = (int)sc_; }
    int dev_mode = !strcmp(device, "gpu") ? 1 : !strcmp(device, "hybrid") ? 2 : 0; int explicit_dev = dev_mode != 0;
    if (!dev_mode && strcmp(device, "cpu") && strcmp(device, "auto")) die("--device must be cpu, gpu, hybrid or auto (got %s)", device);
    if (!strcmp(device, "auto")) dev_mode = 2;
    int hruf, k = 0; if (!strcmp(fmt, "hruf")) hruf = 1; else if (!strncmp(fmt, "hrbf", 4) && (fmt[4] == 0 || fmt[4] == ':')) { hruf = 0; k = fmt[4] ? atoi(fmt + 5) : 8; if (k < 2 || k > 8) die("BFP bits must be 2..8 (got %s)", fmt); } else die("FORMAT must be hruf or hrbf:BITS (got %s)", fmt);
    if (target < 10000) die("PARAMETERS must be at least 10k (got %s)", pos[2]);
    if (experts > 1 || perexp > 0) { fprintf(stderr, "refusing: TOTAL_EXPERTS=%ld / PARAMS_PER_EXPERT=%ld asks for a mixture-of-experts model, but neither .hrbf nor .hruf can store experts, so I would be training something I cannot save.\n"
        "Use experts=1 (or leave both out). The MoE trainer is smolhw_et.py (saves .npz, no hrwi-cli loader yet).\n", experts, perexp); return 2; }
    if (T < 8 || T > 4096 || B < 1 || B > 512 || steps < 1) die("bad --seq/--batch/--steps%s", "");
    long dn; uint8_t *raw = slurp(dataset, &dn); if (!raw) die("cannot read dataset %s", dataset); if (dn > 64L << 20) dn = 64L << 20; if (dn < 4096) die("dataset %s is too small (need at least 4096 bytes)", dataset);
    /* vocabulary and tokens */
    int use_tok = !strncmp(tokspec, "true", 4) || !strncmp(tokspec, "1", 1), tvocab = 2048; if (use_tok && strchr(tokspec, ':')) tvocab = atoi(strchr(tokspec, ':') + 1);
    if (!use_tok && strcmp(tokspec, "false") && strncmp(tokspec, "false:", 6) && strcmp(tokspec, "0")) die("--tokenizer must be true, true:VOCAB or false (got %s)", tokspec);
    if (use_tok && (tvocab < 300 || tvocab > 65536)) die("--tokenizer VOCAB must be between 300 and 65536 (got %s)", tokspec);
    uint8_t vocab[256]; int map[256], Vv = 0; if (hruf || use_tok) { Vv = 256; for (int i = 0; i < 256; i++) { map[i] = i; vocab[i] = i; } } else { int used[256] = {0}; for (long i = 0; i < dn; i++) used[raw[i]] = 1; for (int i = 0; i < 256; i++) { map[i] = -1; if (used[i]) { map[i] = Vv; vocab[Vv++] = i; } } }
    long nt = dn; int *tok = malloc(sizeof(int) * dn), *tl = malloc(sizeof(int) * dn); uint8_t *rawhead = malloc(20001); long rh = dn < 20000 ? dn : 20000; memcpy(rawhead, raw, rh);
    if (use_tok) { long ntrain_b = dn - dn / 25; int got = learn_pieces(raw, ntrain_b, tvocab - 256); Vv = 256 + got; nt = encode_tok(raw, dn, tok, tl); }
    else for (long i = 0; i < dn; i++) { tok[i] = map[raw[i]]; tl[i] = 1; }
    free(raw);
    long nvt = nt / 25, want_v = 64L * (T + 1); if (nvt < want_v) nvt = want_v < nt / 5 ? want_v : nt / 5; long ntr = nt - nvt;
    if (nvt < 2L * (T + 1) || ntr < 2L * (T + 2)) die("dataset too small for --seq %s (use a longer file or a smaller --seq)", "");
    /* choose dimensions */
    int Mm = 0, Hh = 0; long best = 0;
    if (!hruf) { for (int m = 16; m <= 4096; m += 16) { long D = 2L * m, H = 2 * D, p = (long)Vv * D + 2L * m + H + Vv + D * H + H * Vv; if (p >= target || m == 4096) { long pp = 0; if (m > 16) { long D0 = 2L * (m - 16), H0 = 2 * D0; pp = (long)Vv * D0 + 2L * (m - 16) + H0 + Vv + D0 * H0 + H0 * Vv; } if (pp && labs(pp - target) < labs(p - target)) { m -= 16; D = 2L * m; H = 2 * D; p = pp; } Mm = m; Hh = (int)H; best = p; break; } } }
    else { for (int m = 8; m <= 512; m += 8) { long D = 2L * m, p = (long)Vv * D + 2L * m + D + 4 * D * Vv; best = p; Mm = m; if (p >= target) break; }
        if (best + best / 10 < target) { fprintf(stderr, "hruf kind 1 can hold at most about %ld parameters (the format's loader limits M to 512); asked for %ld. Use hrbf:K for larger models.\n", best, target); return 2; } }
    Net N; memset(&N, 0, sizeof N); N.hruf = hruf; N.k = k; N.V = Vv; N.M = Mm; N.D = 2 * Mm; N.H = Hh; N.F = 4 * Mm; Lay L = make_lay(hruf, Vv, Mm, Hh);
    double gflop = 6.0 * best * (double)B * T / 1e9;
    printf("%s%s%s  %s%s%s  V=%d M=%d  %s%ld parameters%s %s(asked %ld)%s\n", BOLD, name, RST, CYN, hruf ? "hruf v3 kind 1 (ternary)" : use_tok ? "hrbf v2 (+pieces)" : "hrbf v1", RST, Vv, Mm, BOLD, best, RST, GRY, target, RST);
    if (!hruf) printf("  hidden H=%d, BFP-%d (%.2f bits/weight)\n", Hh, k, k + 8.0 / 32);
    printf("  data %ld bytes -> %ld %s (%ld train / %ld validation), batch %d x window %d, about %.1f GFLOP per step\n", dn, nt, use_tok ? "tokens" : "bytes", ntr, nvt, B, T, gflop);
    if (use_tok) printf("  tokenizer: %d pieces learned + 256 bytes = vocabulary %d, %.2f bytes per token\n", tr_np, Vv, (double)dn / nt);
    { double epochs = (double)steps * B * T / ntr; printf("  this run shows the model each training token about %.1f times\n", epochs);
      if (epochs > 30) printf("  %sWARNING%s %.0f passes over %ld tokens will memorise the data (the output turns to gibberish on new text). The best-validation checkpoint is kept, and training stops after %d evaluations without improvement; more data or fewer --steps is the real fix.\n", YEL, RST, epochs, ntr, patience > 0 ? patience : 0);
      if ((long)(nvt / (T + 1)) * T < 2000) printf("  %sWARNING%s validation set is only %ld tokens, so validation numbers are rough\n", YEL, RST, (nvt / (T + 1)) * T); }
    fflush(stdout);
    if (best > 30000000L && !force) { fprintf(stderr, "refusing: %ld parameters on CPU would take hours per few hundred steps. Add --force if you really want it.\n", best); return 2; }
    if (!hruf && (N.D % 32 || Hh % 32)) die("internal: dimensions not multiples of 32%s", "");
    if (readout >= Vv) readout = 0;
    if (dev_mode && !hruf && readout > 0) { if (explicit_dev) { fprintf(stderr, "--device %s with --readout: sampled readout runs on the CPU only for now.\n", device); return 2; } dev_mode = 0; }
    if (SEL_MODE && hruf) { fprintf(stderr, "--select works with the hrbf format only\n"); return 2; }
    if (dev_mode && SEL_MODE) { if (explicit_dev) { fprintf(stderr, "--device %s with --select: token-dependent rotation runs on the CPU only for now.\n", device); return 2; } dev_mode = 0; }
    if (dev_mode && hruf) { if (explicit_dev) { fprintf(stderr, "--device %s: the GPU path covers hrbf only (hruf ternary training stays on the CPU).\n", device); return 2; } dev_mode = 0; }
    if (dev_mode) { char gm[600] = ""; int bad = gk_open(gm, sizeof gm);
        if (!bad && !gpu_check(0)) { snprintf(gm, sizeof gm, "GPU self-check failed: GPU gradients do not match the CPU path (run hrwi-cli gpucheck)"); bad = 1; }
        if (bad) { if (explicit_dev) { fprintf(stderr, "--device %s: %s\n", device, gm); return 2; } printf("  (auto: no usable GPU - %s; using the CPU)\n", gm); dev_mode = 0; } }
#ifdef _OPENMP
    if (nth <= 0) nth = omp_get_max_threads(); if (nth > 16) nth = 16; omp_set_num_threads(nth);
#else
    nth = 1;
#endif
    if (nth > B) nth = B;
    /* parameters, gradients, optimiser state */
    long NP = L.total; int ngb = dev_mode ? 1 : nth; N.P = calloc(NP, 4); float *G = calloc((size_t)ngb * NP, 4), *Am = calloc(NP, 4), *Av = calloc(NP, 4); rs ^= seed * 0x9E3779B97F4A7C15ULL; for (int i = 0; i < 10; i++) urand();
    for (long i = 0; i < (long)Vv * N.D; i++) N.P[L.Bw + i] = hruf ? 0.05f * gauss() : 0.3f * gauss();
    if (SEL_MODE) { for (long i = 0; i < (long)Vv * Mm; i++) N.P[L.Dt + i] = SEL_INIT * gauss(); if (L.Dr) for (long i = 0; i < (long)Vv * Mm; i++) N.P[L.Dr + i] = 0.3f * SEL_INIT * gauss(); }
    for (int m = 0; m < Mm; m++) { float r = 1.0f - powf(10.0f, -3.0f + 2.5f * urand()); if (r > 0.9985f) r = 0.9985f; N.P[L.rho + m] = logf((r / RMAX) / (1 - r / RMAX)); N.P[L.th + m] = 3.14159265f * urand(); }
    if (!hruf) { for (long i = 0; i < (long)N.D * Hh; i++) N.P[L.W1 + i] = gauss() / sqrtf((float)N.D); for (long i = 0; i < (long)Hh * Vv; i++) N.P[L.W2 + i] = 0.5f * gauss() / sqrtf((float)Hh); }
    else { for (long i = 0; i < (long)N.F * Vv; i++) N.P[L.Rf + i] = 0.05f * gauss(); for (int d = 0; d < N.D; d++) N.P[L.sc + d] = 0.3f; N.P[L.lw] = logf(0.5f / sqrtf((float)N.F)); }
    Grp grp[8]; int ng = 0; grp[ng++] = (Grp){L.Bw, (long)Vv * N.D, hruf ? 1.0f : 3.0f}; grp[ng++] = (Grp){L.rho, 2L * Mm, 0.2f};
    if (SEL_MODE) { grp[ng++] = (Grp){L.Dt, (long)Vv * Mm, 1.0f}; if (L.Dr) grp[ng++] = (Grp){L.Dr, (long)Vv * Mm, 1.0f}; }
    if (!hruf) { grp[ng++] = (Grp){L.W1, (long)N.D * Hh + Hh, 0.2f}; grp[ng++] = (Grp){L.W2, (long)Hh * Vv + Vv, 0.3f}; } else grp[ng++] = (Grp){L.Rf, (long)N.F * Vv + N.D + 1, 1.0f};
    if (lr <= 0) lr = 2e-3 * fmin(1.0, sqrt(1.5e6 / (double)best));
    Q q; q.Bq = malloc(4L * Vv * N.D); q.W1q = hruf ? NULL : malloc(4L * N.D * Hh); q.W2q = hruf ? NULL : malloc(4L * Hh * Vv); q.a = malloc(4 * Mm); q.b = malloc(4 * Mm); q.Et = hruf ? malloc((size_t)Vv * N.D) : NULL; q.Rt = hruf ? malloc((size_t)N.F * Vv) : NULL; q.wR = 1;
    Th *S = malloc(sizeof(Th) * nth); for (int i = 0; i < nth; i++) th_alloc(&S[i], &N, T);
    /* validation windows (fixed) and a context-free baseline */
    long nval = nvt / (T + 1); if (nval > 100) nval = 100; double *cnt = calloc(Vv, sizeof(double)), ctot = 0; for (long i = 0; i < ntr; i++) { cnt[tok[i]]++; ctot++; } double vbytes = 0; for (long w = 0; w < nval; w++) for (int t = 1; t <= T; t++) vbytes += tl[ntr + w * (T + 1) + t];
    double uni = 0, nv = 0; for (long w = 0; w < nval; w++) for (int t = 1; t <= T; t++) { int y = tok[ntr + w * (T + 1) + t]; uni += -log2((cnt[y] + 1) / (ctot + Vv)); nv++; } uni /= vbytes;
    char outp[1200]; size_t ln = strlen(name); snprintf(outp, sizeof outp, "%s/%s%s", outdir, name, (ln > 5 && !strcmp(name + ln - 5, hruf ? ".hruf" : ".hrbf")) ? "" : (hruf ? ".hruf" : ".hrbf"));
    if (logn <= 0) logn = steps >= 20 ? steps / 20 : 1; double t0 = now_s(), last_tr = 0; int ntr_acc = 0; double val_bits = 0; int done_steps = 0;
    printf("  lr %.2e, %d thread%s, baseline (context-free %s model) %.3f bits/byte on validation\n", lr, nth, nth > 1 ? "s" : "", use_tok ? "token" : "byte", uni);
    if (readout > 0) printf("  readout: sampled softmax over the batch targets + %ld sampled likely tokens (of %d) per step; validation always uses all %d\n", readout, Vv, Vv);
    fflush(stdout);
    Gpu GP; if (dev_mode) { if (gpu_setup(&GP, &N, B, T, dev_mode == 2) < 0) return 2; printf("  device: %s (%s)\n", gk_name(), dev_mode == 2 ? "hybrid: CPU threads run the oscillator scan, GPU runs the readout" : "gpu: scan and readout on the GPU, Adam on the CPU"); } else printf("  device: cpu\n");
    int *starts = malloc(sizeof(int) * B); double nll_th[64]; double best_val = 1e30, last_val = 0; int bad_evals = 0, have_best = 0;
    char ckp[1300]; snprintf(ckp, sizeof ckp, "%sc", outp); long step0 = 0;
    if (resume) { int sv = steps; double el = 0;
        if (ckpt_load(ckp, hruf, k, Vv, Mm, Hh, NP, dn, vocab, N.P, Am, Av, &step0, &sv, &best_val, &el, &bad_evals, &have_best)) { t0 = now_s() - el; done_steps = (int)step0; ckpt = 1; printf("  %sresumed%s from %s at step %ld of %d\n", GRN, RST, ckp, step0, steps); if (sv != steps) printf("  note: the checkpoint was started with %d total steps; using the %d you gave now\n", sv, steps); }
        else printf("  no checkpoint at %s; starting fresh\n", ckp); }
    if (ckpt) { signal(SIGINT, on_tr_sig); signal(SIGTERM, on_tr_sig); printf("  checkpoint: %s every %ld steps, %.1f MB (weights + optimizer state; Ctrl-C saves one first)\n", ckp, ckpt_every, NP * 12 / 1e6); fflush(stdout); }
    int *cand = NULL, *cmap = NULL; float *logq = NULL; double *ucum = NULL;
    if (readout > 0) { cand = malloc(sizeof(int) * Vv); cmap = malloc(sizeof(int) * Vv); logq = malloc(sizeof(float) * Vv); ucum = malloc(sizeof(double) * Vv); for (int v = 0; v < Vv; v++) cmap[v] = -1; double acc = 0; for (int v = 0; v < Vv; v++) { acc += (cnt[v] + 1) / (ctot + Vv); ucum[v] = acc; } }
    for (int step = (int)step0; step < steps; step++) {
        if (TR_STOP) { printf("\n  %sinterrupted%s at step %d\n", YEL, RST, step); break; }
        double el = now_s() - t0, prog = (double)step / steps; if (minutes > 0 && el / (minutes * 60) > prog) prog = el / (minutes * 60); if (prog >= 1.0) break;
        refresh_q(&N, &L, &q); memset(G, 0, (size_t)ngb * NP * 4); for (int b = 0; b < B; b++) starts[b] = (int)(urand() * (ntr - T - 2)); for (int i = 0; i < nth; i++) nll_th[i] = 0;
        int ncand = 0;
        if (readout > 0) {
            for (int b = 0; b < B; b++) for (int t = 1; t <= T; t++) { int y = tok[starts[b] + t]; if (cmap[y] < 0) { cmap[y] = ncand; cand[ncand++] = y; } }
            for (long s = 0; s < readout; s++) { double r = urand() * ucum[Vv - 1]; int lo = 0, hi = Vv - 1; while (lo < hi) { int mid = (lo + hi) / 2; if (ucum[mid] >= r) hi = mid; else lo = mid + 1; } if (cmap[lo] < 0) { cmap[lo] = ncand; cand[ncand++] = lo; } }
            for (int c2 = 0; c2 < ncand; c2++) { double p = (cnt[cand[c2]] + 1) / (ctot + Vv); double e = (double)readout * p; logq[c2] = (float)log((e > 1.0 ? 1.0 : e) + 1e-6); }
            for (int i = 0; i < nth; i++) { S[i].cand = cand; S[i].cmap = cmap; S[i].logq = logq; S[i].nc = ncand; } }
        double nll = 0;
        if (dev_mode) nll = gpu_step(&GP, &N, &L, &q, tok, starts, G);
        else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int tid = 0; tid < nth; tid++) { for (int b = tid; b < B; b += nth) nll_th[tid] += seq_pass(&N, &L, &q, tok + starts[b], T, G + (size_t)tid * NP, 1.0f / (T * B), &S[tid]); }
        for (int i = 0; i < nth; i++) nll += nll_th[i]; for (int i = 1; i < nth; i++) { float *gi = G + (size_t)i * NP; for (long j = 0; j < NP; j++) G[j] += gi[j]; }
        }
        if (hruf) { const float *sc = N.P + L.sc; for (int d = 0; d < N.D; d++) { double ds = 0; for (int v = 0; v < Vv; v++) ds += G[L.Bw + (size_t)v * N.D + d] * q.Et[(size_t)v * N.D + d]; G[L.sc + d] = (float)ds; } for (int v = 0; v < Vv; v++) for (int d = 0; d < N.D; d++) G[L.Bw + (size_t)v * N.D + d] *= sc[d]; }
        for (int m = 0; m < Mm; m++) { float da = G[L.rho + m], db = G[L.th + m], sg = 1.0f / (1 + expf(-N.P[L.rho + m])), r = RMAX * sg, c = cosf(N.P[L.th + m]), s = sinf(N.P[L.th + m]);
            G[L.rho + m] = (da * c + db * s) * r * (1 - sg); G[L.th + m] = (-da * s + db * c) * r; }
        double gn = 0; for (long j = 0; j < NP; j++) gn += (double)G[j] * G[j]; gn = sqrt(gn); float cl = gn > 0.5 ? (float)(0.5 / gn) : 1.0f;
        double sched = fmin(1.0, (step + 1) / 30.0) * (0.1 + 0.9 * 0.5 * (1 + cos(3.14159265 * prog))); float lrt = (float)(lr * sched), bc1 = 1 - powf(0.9f, step + 1), bc2 = 1 - powf(0.98f, step + 1);
        for (int gi = 0; gi < ng; gi++) for (long j = grp[gi].o; j < grp[gi].o + grp[gi].n; j++) { float gg = G[j] * cl; Am[j] = 0.9f * Am[j] + 0.1f * gg; Av[j] = 0.98f * Av[j] + 0.02f * gg * gg; N.P[j] -= lrt * grp[gi].m * (Am[j] / bc1) / (sqrtf(Av[j] / bc2) + 1e-8f); }
        for (long j = 0; j < NP; j++) if (!isfinite(N.P[j])) { fprintf(stderr, "training diverged at step %d (non-finite weight). Try a smaller --lr.\n", step); return 3; }
        if (readout > 0) { for (int c2 = 0; c2 < ncand; c2++) cmap[cand[c2]] = -1; for (int i = 0; i < nth; i++) { S[i].nc = 0; S[i].cand = NULL; S[i].cmap = NULL; S[i].logq = NULL; } }
        last_tr += nll / (T * B); ntr_acc++; done_steps = step + 1;
        if (ckpt && (step + 1) % ckpt_every == 0) { if (ckpt_save(ckp, hruf, k, Vv, Mm, Hh, NP, step + 1, steps, best_val, now_s() - t0, bad_evals, have_best, dn, vocab, N.P, Am, Av) == 0) printf("  %scheckpoint%s saved at step %d -> %s\n", GRY, RST, step + 1, ckp); }
        if (step == 0) printf("  first step took %.2f s\n", now_s() - t0);
        if ((step + 1) % logn == 0 || step == steps - 1) {
            refresh_q(&N, &L, &q); double vs = 0; for (long w = 0; w < nval; w++) vs += seq_pass(&N, &L, &q, tok + ntr + w * (T + 1), T, NULL, 0, &S[0]); val_bits = vs / vbytes / log(2.0); last_val = val_bits;
            int improved = val_bits < best_val; if (improved) { best_val = val_bits; have_best = 1; bad_evals = 0; if (export_model(outp, &N, &L, vocab) < 0) return 1; } else bad_evals++;
            { double fr = (double)(step + 1) / steps; if (minutes > 0 && (now_s() - t0) / (minutes * 60) > fr) fr = (now_s() - t0) / (minutes * 60); char et[16]; fmt_time((now_s() - t0) * (1.0 / (fr > 0.001 ? fr : 0.001) - 1.0), et);
              printf("  step %5d/%d ", step + 1, steps); bar(fr, 16); printf(" %3.0f%%  train %.3f  val %s%.3f%s %s%s%s  grad %.2f  %.0fs, eta %s\n", fr * 100, last_tr / ntr_acc / log(2.0) / ((double)dn / nt), improved ? GRN : GRY, val_bits, RST, improved ? GRN : GRY, improved ? (UI_UTF8 ? "\xe2\x96\xbc best" : "* best") : "", RST, gn, now_s() - t0, et); }
            fflush(stdout); last_tr = 0; ntr_acc = 0;
            if (patience > 0 && bad_evals >= patience) { printf("  %sstopping%s validation has not improved for %d evaluations (best %.3f). More steps would only memorise the training text.\n", YEL, RST, bad_evals, best_val); break; } }
    }
    refresh_q(&N, &L, &q); double vs = 0; for (long w = 0; w < nval; w++) vs += seq_pass(&N, &L, &q, tok + ntr + w * (T + 1), T, NULL, 0, &S[0]); val_bits = vs / vbytes / log(2.0); last_val = val_bits;
    if (ckpt) { if (ckpt_save(ckp, hruf, k, Vv, Mm, Hh, NP, done_steps, steps, best_val < 1e29 ? best_val : val_bits, now_s() - t0, bad_evals, have_best, dn, vocab, N.P, Am, Av) == 0) printf("  %scheckpoint%s saved at step %d -> %s (continue with --resume)\n", GRY, RST, done_steps, ckp); }
    if (val_bits < best_val || !have_best) { best_val = val_bits; if (export_model(outp, &N, &L, vocab) < 0) return 1; }
    FILE *ff = fopen(outp, "rb"); long sz = 0; if (ff) { fseek(ff, 0, SEEK_END); sz = ftell(ff); fclose(ff); } double secs = now_s() - t0;
    /* verify the file with the same engine `run` uses */
    load_model(outp); float *lg = malloc(4 * V); double ve = 0; for (long w = 0; w < nval; w++) { model_reset(); const int *xw = tok + ntr + w * (T + 1); for (int t = 0; t < T; t++) { model_step(xw[t], lg); int y = xw[t + 1]; float mx = lg[0]; for (int v = 1; v < V; v++) if (lg[v] > mx) mx = lg[v]; double s = 0; for (int v = 0; v < V; v++) s += exp(lg[v] - mx); ve += log(s) - (lg[y] - mx); } }
    ve = ve / vbytes / log(2.0);
    int tok_ok = 1; if (use_tok) { int *ids2 = malloc(sizeof(int) * (rh + 8)); int k2 = model_encode((const char *)rawhead, ids2, (int)rh + 4); rawhead[rh] = 0; int lim = (int)(k2 * 0.9); for (int i = 0; i < lim && i < nt; i++) if (ids2[i] != tok[i]) { tok_ok = 0; break; } free(ids2); }
    printf("\n%s%sdone%s %d steps in %.0f s -> %s%s%s (%ld bytes)\n  validation bits/byte: %sbest %.3f%s (saved file; re-read by the run engine: %.3f), last step %.3f, context-free baseline %.3f\n", GRN, BOLD, RST, done_steps, secs, BOLD, outp, RST, sz, GRN, best_val, RST, ve, last_val, uni);
    if (use_tok) printf("  tokenizer check: the run engine's encoder %s%s%s the trainer's token ids\n", tok_ok ? GRN : RED, tok_ok ? "reproduces" : "DOES NOT match", RST);
    if (last_val > best_val * 1.05) printf("  note: the last step was worse than the best (%.3f vs %.3f) - overfitting; the saved file is the best checkpoint\n", last_val, best_val);
    if (best_val > uni) printf("  %sWARNING%s the model is worse than the context-free baseline on held-out text - it has learned nothing that generalises. Use more data.\n", YEL, RST);
    char rp[1300]; snprintf(rp, sizeof rp, "%s.train.json", outp); FILE *rf = fopen(rp, "w");
    if (rf) { fprintf(rf, "{\"model\":\"%s\",\"format\":\"%s\",\"parameters\":%ld,\"vocabulary\":%d,\"tokenizer\":%s,\"readout_sampled\":%ld,\"steps\":%d,\"batch\":%d,\"window\":%d,\"lr\":%g,\"seconds\":%.1f,\"dataset_bytes\":%ld,\"tokens\":%ld,\"val_bits_per_byte_best_saved\":%.4f,\"val_bits_per_byte_file_reread\":%.4f,\"val_bits_per_byte_last\":%.4f,\"baseline_bits_per_byte\":%.4f}\n", name, fmt, best, Vv, use_tok ? "true" : "false", readout, done_steps, B, T, lr, secs, dn, nt, best_val, ve, last_val, uni); fclose(rf); }
    return 0;
}

/* ------------------------------------------------------------------ client: talk to an OpenAI-style HTTP endpoint (plain http only) */
static char *http_post(const char *host, int port, const char *path, const char *key, const char *body, int *status) {
    struct addrinfo hints, *res = NULL; memset(&hints, 0, sizeof hints); hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM; char ps[16]; snprintf(ps, sizeof ps, "%d", port);
    if (getaddrinfo(host, ps, &hints, &res) != 0 || !res) { fprintf(stderr, "cannot resolve %s\n", host); return NULL; }
    int s = -1; for (struct addrinfo *r = res; r; r = r->ai_next) { s = socket(r->ai_family, r->ai_socktype, r->ai_protocol); if (s < 0) continue; if (connect(s, r->ai_addr, r->ai_addrlen) == 0) break; close(s); s = -1; } freeaddrinfo(res);
    if (s < 0) { fprintf(stderr, "cannot connect to %s:%d (is the server running?)\n", host, port); return NULL; }
    struct timeval tv = {300, 0}; setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); size_t bl = strlen(body), cap = bl + 1024; char *req = malloc(cap);
    int n = snprintf(req, cap, "POST %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\nAccept: application/json\r\n", path, host, port);
    if (key && *key) n += snprintf(req + n, cap - n, "Authorization: Bearer %s\r\n", key); n += snprintf(req + n, cap - n, "Content-Length: %zu\r\nConnection: close\r\n\r\n", bl); memcpy(req + n, body, bl); n += bl;
    for (int off = 0; off < n;) { ssize_t w = write(s, req + off, n - off); if (w <= 0) { fprintf(stderr, "send failed\n"); close(s); free(req); return NULL; } off += w; } free(req);
    size_t rc = 1 << 16, have = 0; char *buf = malloc(rc); for (;;) { if (have + 4096 > rc) { if (rc > (64u << 20)) break; rc *= 2; buf = realloc(buf, rc); } ssize_t r = read(s, buf + have, rc - have - 1); if (r <= 0) break; have += r; } close(s); buf[have] = 0;
    char *he = strstr(buf, "\r\n\r\n"); if (!he || strncmp(buf, "HTTP/", 5)) { fprintf(stderr, "not an HTTP response%s\n", have ? "" : " (empty reply)"); free(buf); return NULL; }
    *status = atoi(buf + 9); char *b = he + 4; *he = 0; int chunked = strcasestr(buf, "transfer-encoding: chunked") != NULL;
    if (!chunked) { char *o = strdup(b); free(buf); return o; }
    char *o = malloc(have + 1), *w = o; while (*b) { char *e; long cl = strtol(b, &e, 16); if (cl <= 0) break; b = strstr(e, "\r\n"); if (!b) break; b += 2; memcpy(w, b, cl); w += cl; b += cl + 2; } *w = 0; free(buf); return o;
}
static int truthy(const char *s) { return !strcmp(s, "true") || !strcmp(s, "1") || !strcmp(s, "yes") || !strcmp(s, "on"); }
/* ------------------------------------------------------------------ ctrain: chunked training (hrbf, CPU)
 * All weights live in a state file on disk (NAME.hrbfs). The oscillator bank (embedding-sized) stays in RAM; the resolver, which is most of the parameters, is split into chunks of hidden units.
 * One chunk at a time is loaded with its optimizer state and trained; the other chunks are not held in RAM - each step streams them from the file (read-only, quantised on the fly) to compute the logits.
 * Then the chunk is saved and the next one is loaded, round after round. Resident memory is about the --ram budget; the cost is reading the whole model from disk every step (use a large --batch to amortise it).
 */
#include <fcntl.h>
typedef struct {
    int fd, V, M, D, H, k, hb, nb, B, T, N, Bcur; long n_o, pc_max; off_t off_o, off_blk;
    Net no; Lay Lo; Q qo; float *Po, *Mo, *Vo, *Go;
    float *Pa, *Ma, *Va, *Ga, *Aq1, *Aq2, *raw, *dq1, *dq2, *Z, *dZ, *Lg, *pre_a, *h_a, *tp, *th; int *xb; int abs_; int64_t cnt[1024]; int64_t hdr[32];
} CT;
static void io_r(int fd, void *buf, size_t n, off_t off) { char *p = buf; while (n) { ssize_t r = pread(fd, p, n, off); if (r <= 0) { fprintf(stderr, "read error on the state file (%s)\n", r ? strerror(errno) : "unexpected end of file"); exit(3); } p += r; n -= r; off += r; } }
static void io_w(int fd, const void *buf, size_t n, off_t off) { const char *p = buf; while (n) { ssize_t r = pwrite(fd, p, n, off); if (r <= 0) { fprintf(stderr, "write error on the state file (%s) - disk full?\n", strerror(errno)); exit(3); } p += r; n -= r; off += r; } }
static int bsz_of(const CT *c, int b) { int r = c->H - b * c->hb; return r < c->hb ? r : c->hb; }
static long pc_of(const CT *c, int b) { long s = bsz_of(c, b); return (long)c->D * s + s + s * c->V; }
static off_t blk_off(const CT *c, int b) { return c->off_blk + (off_t)b * 12 * ((long)c->D * c->hb + c->hb + (long)c->hb * c->V); }
static float dotf(const float *a, const float *b, int n) { float s0 = 0, s1 = 0, s2 = 0, s3 = 0; int i = 0; for (; i + 4 <= n; i += 4) { s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1]; s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3]; } for (; i < n; i++) s0 += a[i] * b[i]; return (s0 + s1) + (s2 + s3); }
static void ct_hdr_write(CT *c, const uint8_t *vocab) { uint8_t buf[4096]; memset(buf, 0, sizeof buf); memcpy(buf, "HRCS", 4); memcpy(buf + 8, c->hdr, sizeof c->hdr); if (vocab) memcpy(buf + 512, vocab, c->V); memcpy(buf + 1024, c->cnt, sizeof(int64_t) * (c->nb + 1)); io_w(c->fd, buf, 4096, 0); }
static void ct_osc_write(CT *c) { io_w(c->fd, c->Po, 4 * c->n_o, c->off_o); io_w(c->fd, c->Mo, 4 * c->n_o, c->off_o + 4 * c->n_o); io_w(c->fd, c->Vo, 4 * c->n_o, c->off_o + 8 * c->n_o); }
static void ct_refresh_osc(CT *c) { osc_ab(&c->no, &c->Lo, c->qo.a, c->qo.b); bfp_q(c->Po + c->Lo.Bw, c->V, c->D, 1, c->k, c->qo.Bq, NULL, NULL); }
static void ct_load_active(CT *c, int b) { long pc = pc_of(c, b); c->abs_ = bsz_of(c, b); io_r(c->fd, c->Pa, 4 * pc, blk_off(c, b)); io_r(c->fd, c->Ma, 4 * pc, blk_off(c, b) + 4 * pc); io_r(c->fd, c->Va, 4 * pc, blk_off(c, b) + 8 * pc); }
static void ct_save_active(CT *c, int b) { long pc = pc_of(c, b); io_w(c->fd, c->Pa, 4 * pc, blk_off(c, b)); io_w(c->fd, c->Ma, 4 * pc, blk_off(c, b) + 4 * pc); io_w(c->fd, c->Va, 4 * pc, blk_off(c, b) + 8 * pc); }
static void ct_requant_active(CT *c) { int bs = c->abs_; bfp_q(c->Pa, c->D, bs, 0, c->k, c->Aq1, NULL, NULL); bfp_q(c->Pa + (long)c->D * bs + bs, bs, c->V, 0, c->k, c->Aq2, NULL, NULL); }
static void blk_fwd(const CT *c, const float *w1, const float *b1, const float *w2, int bs, float *pre, float *h, float *Lg) {
    const int D = c->D, V = c->V, N = c->N;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int n = 0; n < N; n++) { float *p = pre + (size_t)n * bs, *hh = h + (size_t)n * bs; memcpy(p, b1, 4 * bs); gemv_f_blk(p, c->Z + (size_t)n * D, w1, D, bs, bs); for (int j = 0; j < bs; j++) hh[j] = gelu_(p[j]); gemv_f_blk(Lg + (size_t)n * V, hh, w2, bs, V, V); }
}
static void ct_logits(CT *c, int active) {                       /* logits for the current batch; frozen chunks are streamed from the file */
    const int D = c->D, V = c->V; const float *b2 = c->Po + c->Lo.b2; for (int n = 0; n < c->N; n++) memcpy(c->Lg + (size_t)n * V, b2, 4 * V);
    for (int b = 0; b < c->nb; b++) { int bs = bsz_of(c, b);
        if (b == active) blk_fwd(c, c->Aq1, c->Pa + (long)D * bs, c->Aq2, bs, c->pre_a, c->h_a, c->Lg);
        else { io_r(c->fd, c->raw, 4 * pc_of(c, b), blk_off(c, b)); bfp_q(c->raw, D, bs, 0, c->k, c->dq1, NULL, NULL); bfp_q(c->raw + (long)D * bs + bs, bs, V, 0, c->k, c->dq2, NULL, NULL); blk_fwd(c, c->dq1, c->raw + (long)D * bs, c->dq2, bs, c->tp, c->th, c->Lg); } }
}
static double ct_loss(CT *c, float scale, int want_dl) {
    const int V = c->V, T = c->T; double nll = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : nll) schedule(static)
#endif
    for (int n = 0; n < c->N; n++) { float *row = c->Lg + (size_t)n * V; int y = c->xb[(n / T) * (T + 1) + (n % T) + 1]; float mx = row[0]; for (int v = 1; v < V; v++) if (row[v] > mx) mx = row[v]; float ly = row[y] - mx;
        float s = 0; for (int v = 0; v < V; v++) { row[v] = expf(row[v] - mx); s += row[v]; } nll += log((double)s) - ly; if (want_dl) { float inv = scale / s; for (int v = 0; v < V; v++) row[v] *= inv; row[y] -= scale; } }
    return nll;
}
static void ct_back_hidden(CT *c) {
    const int D = c->D, V = c->V, N = c->N, bs = c->abs_; long pc = (long)D * bs + bs + (long)bs * V; memset(c->Ga, 0, 4 * pc); float *gW1 = c->Ga, *gb1 = c->Ga + (long)D * bs, *gW2 = gb1 + bs, *dpre = c->tp;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int n = 0; n < N; n++) for (int j = 0; j < bs; j++) dpre[(size_t)n * bs + j] = dotf(c->Lg + (size_t)n * V, c->Aq2 + (size_t)j * V, V) * gelu_d(c->pre_a[(size_t)n * bs + j]);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < bs; j++) { float *row = gW2 + (size_t)j * V, s1 = 0; for (int n = 0; n < N; n++) { float s = c->h_a[(size_t)n * bs + j]; const float *dl = c->Lg + (size_t)n * V; for (int v = 0; v < V; v++) row[v] += s * dl[v]; s1 += dpre[(size_t)n * bs + j]; } gb1[j] = s1; }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < D; i++) { float *row = gW1 + (size_t)i * bs; for (int n = 0; n < N; n++) { float s = c->Z[(size_t)n * D + i]; const float *dp = dpre + (size_t)n * bs; for (int j = 0; j < bs; j++) row[j] += s * dp[j]; } }
}
static void ct_back_osc(CT *c) {                                  /* needs dL/dZ: a second pass that streams every chunk again */
    const int D = c->D, V = c->V, N = c->N; memset(c->dZ, 0, 4 * (size_t)N * D); memset(c->Go, 0, 4 * c->n_o);
    float *gb2 = c->Go + c->Lo.b2; for (int n = 0; n < N; n++) for (int v = 0; v < V; v++) gb2[v] += c->Lg[(size_t)n * V + v];
    for (int b = 0; b < c->nb; b++) { int bs = bsz_of(c, b); io_r(c->fd, c->raw, 4 * pc_of(c, b), blk_off(c, b)); bfp_q(c->raw, D, bs, 0, c->k, c->dq1, NULL, NULL); bfp_q(c->raw + (long)D * bs + bs, bs, V, 0, c->k, c->dq2, NULL, NULL); const float *b1 = c->raw + (long)D * bs;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int n = 0; n < N; n++) { float *pre = c->tp + (size_t)n * bs, *dp = c->th + (size_t)n * bs; memcpy(pre, b1, 4 * bs); gemv_f_blk(pre, c->Z + (size_t)n * D, c->dq1, D, bs, bs);
            for (int j = 0; j < bs; j++) dp[j] = dotf(c->Lg + (size_t)n * V, c->dq2 + (size_t)j * V, V) * gelu_d(pre[j]); float *dz = c->dZ + (size_t)n * D; for (int i = 0; i < D; i++) dz[i] += dotf(dp, c->dq1 + (size_t)i * bs, bs); } }
    host_scan_bwd(&c->no, &c->Lo, &c->qo, c->xb, c->Bcur, c->T, c->Z, c->dZ, c->Go);
}
/* forward (+ backward when active >= -1 and train): fills Ga (hidden chunk) or Go (oscillator+head, raw da/db) and returns the summed nll in nats */
static double ct_grads(CT *c, int active, int train) {
    c->N = c->Bcur * c->T; host_scan_fwd(&c->no, &c->qo, c->xb, c->Bcur, c->T, c->Z); ct_logits(c, active); double nll = ct_loss(c, 1.0f / c->N, train);
    if (train) { if (active >= 0) ct_back_hidden(c); else ct_back_osc(c); } return nll;
}
static void ct_alloc(CT *c, int B, int T) {
    c->B = B; c->T = T; int N = B * T, D = c->D, V = c->V, bm = c->hb; c->pc_max = (long)D * bm + bm + (long)bm * V; size_t pcm = c->pc_max;
    c->Pa = malloc(4 * pcm); c->Ma = malloc(4 * pcm); c->Va = malloc(4 * pcm); c->Ga = malloc(4 * pcm); c->Aq1 = malloc(4L * D * bm); c->Aq2 = malloc(4L * bm * V); c->raw = malloc(4 * pcm); c->dq1 = malloc(4L * D * bm); c->dq2 = malloc(4L * bm * V);
    c->Z = malloc(4L * N * D); c->dZ = malloc(4L * N * D); c->Lg = malloc(4L * N * V); c->pre_a = malloc(4L * N * bm); c->h_a = malloc(4L * N * bm); c->tp = malloc(4L * N * bm); c->th = malloc(4L * N * bm); c->xb = malloc(4L * B * (T + 1));
    c->n_o = (long)V * D + 2L * c->M + V; c->Po = malloc(4 * c->n_o); c->Mo = malloc(4 * c->n_o); c->Vo = malloc(4 * c->n_o); c->Go = malloc(4 * c->n_o); c->Lo.Bw = 0; c->Lo.rho = (long)V * D; c->Lo.th = (long)V * D + c->M; c->Lo.b2 = (long)V * D + 2L * c->M; c->Lo.total = c->n_o;
    memset(&c->no, 0, sizeof c->no); c->no.M = c->M; c->no.D = D; c->no.V = V; c->no.k = c->k; c->no.P = c->Po; c->qo.Bq = malloc(4L * V * D); c->qo.a = malloc(4 * c->M); c->qo.b = malloc(4 * c->M);
    c->off_o = 4096; c->off_blk = c->off_o + 12 * c->n_o;
}
static long ct_ram_bytes(int V, int M, int D, int B, int T, int bs) { long n_o = (long)V * D + 2L * M + V, N = (long)B * T; return n_o * 20 + 4L * V * D + N * (2L * D + V) * 4 + (long)bs * 28 * ((long)D + 1 + V) + N * 16L * bs; }
static void pack_q(const int8_t *q, size_t cnt, int k, uint8_t *out) { if (k > 4) { memcpy(out, q, cnt); return; } memset(out, 0, (cnt + 1) / 2); for (size_t j = 0; j < cnt; j++) { int u = q[j] + 8; out[j >> 1] |= (j & 1) ? (u << 4) : u; } }
/* write NAME.hrbf by streaming the chunks out of the state file; exact same layout that `train` writes */
static int ct_export(CT *c, const char *path, const uint8_t *vocab) {
    const int V = c->V, M = c->M, D = c->D, H = c->H, k = c->k; char tmp[1300]; snprintf(tmp, sizeof tmp, "%s.tmp", path); int fd = open(tmp, O_CREAT | O_TRUNC | O_RDWR, 0644); if (fd < 0) { perror(tmp); return -1; }
    #define CNTQ(n) ((size_t)(k <= 4 ? ((n) + 1) / 2 : (n)))
    off_t o = 0, oHead = 0, oVoc = 32, oA = 32 + V, oB = oA + 4L * M, oB1 = oB + 4L * M, oB2 = oB1 + 4L * H, oBwE = oB2 + 4L * V, oBwQ = oBwE + (off_t)V * (D / 32), oW1E = oBwQ + CNTQ((size_t)V * D), oW1Q = oW1E + (off_t)(D / 32) * H, oW2E = oW1Q + CNTQ((size_t)D * H), oW2Q = oW2E + (off_t)(H / 32) * V, oEnd = oW2Q + CNTQ((size_t)H * V); (void)o; (void)oHead;
    uint32_t hd[8] = {0x46425248u, 1, (uint32_t)M, (uint32_t)H, (uint32_t)V, (uint32_t)k, 32, 0}; io_w(fd, hd, 32, 0); if (ftruncate(fd, oEnd)) { perror("ftruncate"); return -1; }       /* "HRBF" little-endian */
    io_w(fd, vocab, V, oVoc); io_w(fd, c->qo.a, 4 * M, oA); io_w(fd, c->qo.b, 4 * M, oB); io_w(fd, c->Po + c->Lo.b2, 4 * V, oB2);
    { float *b1all = malloc(4L * H); for (int b = 0; b < c->nb; b++) { int bs = bsz_of(c, b); io_r(c->fd, b1all + (long)b * c->hb, 4 * bs, blk_off(c, b) + 4L * D * bs); } io_w(fd, b1all, 4L * H, oB1); free(b1all); }
    { int8_t *qq = malloc((size_t)V * D); int8_t *ex = malloc((size_t)V * (D / 32)); uint8_t *pk = malloc((size_t)V * D); bfp_q(c->Po + c->Lo.Bw, V, D, 1, k, NULL, ex, qq); io_w(fd, ex, (size_t)V * (D / 32), oBwE); pack_q(qq, (size_t)V * D, k, pk); io_w(fd, pk, CNTQ((size_t)V * D), oBwQ); free(qq); free(ex); free(pk); }
    for (int b = 0; b < c->nb; b++) { int bs = bsz_of(c, b), j0 = b * c->hb; long pc = pc_of(c, b); io_r(c->fd, c->raw, 4 * pc, blk_off(c, b));
        int8_t *qq = malloc((size_t)D * bs), *ex = malloc((size_t)(D / 32) * bs); bfp_q(c->raw, D, bs, 0, k, NULL, ex, qq);
        for (int rb = 0; rb < D / 32; rb++) io_w(fd, ex + (size_t)rb * bs, bs, oW1E + (off_t)rb * H + j0);
        { uint8_t *row = malloc(bs); for (int i = 0; i < D; i++) { if (k > 4) io_w(fd, qq + (size_t)i * bs, bs, oW1Q + (off_t)i * H + j0); else { pack_q(qq + (size_t)i * bs, bs, k, row); io_w(fd, row, bs / 2, oW1Q + ((off_t)i * H + j0) / 2); } } free(row); }
        free(qq); free(ex);
        int8_t *q2 = malloc((size_t)bs * V), *e2 = malloc((size_t)(bs / 32) * V); bfp_q(c->raw + (long)D * bs + bs, bs, V, 0, k, NULL, e2, q2); io_w(fd, e2, (size_t)(bs / 32) * V, oW2E + (off_t)(j0 / 32) * V);
        { uint8_t *pk = malloc(CNTQ((size_t)bs * V)); pack_q(q2, (size_t)bs * V, k, pk); io_w(fd, pk, CNTQ((size_t)bs * V), oW2Q + (k > 4 ? (off_t)j0 * V : ((off_t)j0 * V) / 2)); free(pk); } free(q2); free(e2); }
    if (close(fd)) { perror("close"); return -1; } if (rename(tmp, path)) { perror("rename"); return -1; } (void)vocab; return 0;
}
static void ct_make_store(CT *c, const uint8_t *vocab) {          /* random init written chunk by chunk, so the model never has to fit in RAM */
    const int V = c->V, M = c->M, D = c->D, H = c->H;
    for (long i = 0; i < (long)V * D; i++) c->Po[c->Lo.Bw + i] = 0.3f * gauss(); for (int m = 0; m < M; m++) { float r = 1.0f - powf(10.0f, -3.0f + 2.5f * urand()); if (r > 0.9985f) r = 0.9985f; c->Po[c->Lo.rho + m] = logf((r / RMAX) / (1 - r / RMAX)); c->Po[c->Lo.th + m] = 3.14159265f * urand(); }
    for (int v = 0; v < V; v++) c->Po[c->Lo.b2 + v] = 0; memset(c->Mo, 0, 4 * c->n_o); memset(c->Vo, 0, 4 * c->n_o); ct_osc_write(c);
    for (int b = 0; b < c->nb; b++) { int bs = bsz_of(c, b); long pc = pc_of(c, b); float *w1 = c->Pa, *b1 = w1 + (long)D * bs, *w2 = b1 + bs; for (long i = 0; i < (long)D * bs; i++) w1[i] = gauss() / sqrtf((float)D); for (int j = 0; j < bs; j++) b1[j] = 0; for (long i = 0; i < (long)bs * V; i++) w2[i] = 0.5f * gauss() / sqrtf((float)H);
        memset(c->Ma, 0, 4 * pc); memset(c->Va, 0, 4 * pc); io_w(c->fd, c->Pa, 4 * pc, blk_off(c, b)); io_w(c->fd, c->Ma, 4 * pc, blk_off(c, b) + 4 * pc); io_w(c->fd, c->Va, 4 * pc, blk_off(c, b) + 8 * pc); }
    memset(c->cnt, 0, sizeof c->cnt); memset(c->hdr, 0, sizeof c->hdr); c->hdr[0] = 1; c->hdr[1] = V; c->hdr[2] = M; c->hdr[3] = H; c->hdr[4] = c->k; c->hdr[5] = c->hb; ct_hdr_write(c, vocab);
}
/* gradient self-test: chunk-streamed gradients against the ordinary in-RAM backprop on a random model */
static int ct_selftest(void) {
    CT c; memset(&c, 0, sizeof c); c.V = 24; c.M = 16; c.D = 32; c.H = 128; c.k = 6; c.hb = 32; c.nb = c.H / c.hb; const int B = 5, T = 12; ct_alloc(&c, B, T); c.Bcur = B;
    char path[] = "/tmp/hrwi_ct_selftest.XXXXXX"; c.fd = mkstemp(path); if (c.fd < 0) { perror("mkstemp"); return 0; } unlink(path); uint8_t vocab[256]; for (int i = 0; i < 256; i++) vocab[i] = i;
    ct_make_store(&c, vocab); ct_refresh_osc(&c);
    Net N; memset(&N, 0, sizeof N); N.k = c.k; N.V = c.V; N.M = c.M; N.D = c.D; N.H = c.H; N.F = 4 * c.M; Lay L = make_lay(0, c.V, c.M, c.H); N.P = calloc(L.total, 4);
    memcpy(N.P + L.Bw, c.Po, 4L * c.V * c.D); memcpy(N.P + L.rho, c.Po + c.Lo.rho, 8L * c.M); memcpy(N.P + L.b2, c.Po + c.Lo.b2, 4L * c.V);
    for (int b = 0; b < c.nb; b++) { int bs = bsz_of(&c, b), j0 = b * c.hb; ct_load_active(&c, b); for (int i = 0; i < c.D; i++) for (int j = 0; j < bs; j++) N.P[L.W1 + (long)i * c.H + j0 + j] = c.Pa[(long)i * bs + j]; memcpy(N.P + L.b1 + j0, c.Pa + (long)c.D * bs, 4L * bs); memcpy(N.P + L.W2 + (long)j0 * c.V, c.Pa + (long)c.D * bs + bs, 4L * bs * c.V); }
    Q q; q.Bq = malloc(4L * c.V * c.D); q.W1q = malloc(4L * c.D * c.H); q.W2q = malloc(4L * c.H * c.V); q.a = malloc(4 * c.M); q.b = malloc(4 * c.M); q.Et = q.Rt = NULL; q.wR = 1; refresh_q(&N, &L, &q);
    int *tok = malloc(4 * 800), starts[B]; for (int i = 0; i < 800; i++) tok[i] = (int)(urand() * c.V) % c.V; for (int b = 0; b < B; b++) { starts[b] = (int)(urand() * (800 - T - 2)); memcpy(c.xb + (long)b * (T + 1), tok + starts[b], 4 * (T + 1)); }
    float *Gc = calloc(L.total, 4); Th S; th_alloc(&S, &N, T); double nllc = 0; for (int b = 0; b < B; b++) nllc += seq_pass(&N, &L, &q, tok + starts[b], T, Gc, 1.0f / (T * B), &S);
    int ok = 1; double nll = ct_grads(&c, -1, 1); double e0 = rel_err(c.Go + c.Lo.Bw, Gc + L.Bw, (long)c.V * c.D), e1 = rel_err(c.Go + c.Lo.rho, Gc + L.rho, 2L * c.M), e2 = rel_err(c.Go + c.Lo.b2, Gc + L.b2, c.V), el = fabs(nll - nllc) / fabs(nllc);
    printf("  oscillator + head phase : embedding %.1e, rho/theta %.1e, output bias %.1e, loss %.1e\n", e0, e1, e2, el); if (!(e0 < 2e-3 && e1 < 2e-3 && e2 < 2e-3 && el < 1e-4)) ok = 0;
    for (int b = 0; b < c.nb; b++) { int bs = bsz_of(&c, b), j0 = b * c.hb; ct_load_active(&c, b); ct_requant_active(&c); double nl = ct_grads(&c, b, 1);
        float *w1 = malloc(4L * c.D * bs), *w1c = malloc(4L * c.D * bs); for (int i = 0; i < c.D; i++) for (int j = 0; j < bs; j++) { w1[(long)i * bs + j] = c.Ga[(long)i * bs + j]; w1c[(long)i * bs + j] = Gc[L.W1 + (long)i * c.H + j0 + j]; }
        double a = rel_err(w1, w1c, (long)c.D * bs), bb = rel_err(c.Ga + (long)c.D * bs, Gc + L.b1 + j0, bs), cc = rel_err(c.Ga + (long)c.D * bs + bs, Gc + L.W2 + (long)j0 * c.V, (long)bs * c.V); free(w1); free(w1c);
        printf("  hidden chunk %d (units %3d..%3d): W1 %.1e, b1 %.1e, W2 %.1e, loss %.1e\n", b, j0, j0 + bs - 1, a, bb, cc, fabs(nl - nllc) / fabs(nllc)); if (!(a < 2e-3 && bb < 2e-3 && cc < 2e-3)) ok = 0; }
    close(c.fd); return ok;
}

static double ct_eval(CT *c, const int *tok, long ntr, long nval, int T, double *vbytes_out) {
    double nll = 0; long done = 0; (void)vbytes_out;
    while (done < nval) { int bb = (int)((nval - done) < c->B ? (nval - done) : c->B); c->Bcur = bb;
        for (int b = 0; b < bb; b++) memcpy(c->xb + (long)b * (T + 1), tok + ntr + (done + b) * (T + 1), 4L * (T + 1));
        c->N = bb * T; host_scan_fwd(&c->no, &c->qo, c->xb, bb, T, c->Z); ct_logits(c, -2); nll += ct_loss(c, 0, 0); done += bb; }
    return nll / ((double)nval * T) / log(2.0);
}
static void ct_sync_hdr(CT *c, long gstep, int phase, long pstep, long total, long dn) { c->hdr[6] = gstep; c->hdr[7] = phase; c->hdr[8] = pstep; c->hdr[9] = total; c->hdr[10] = (int64_t)rs; c->hdr[11] = dn; }
static int cmd_ctrain(int argc, char **argv) {
    const char *pos[5] = {0}; int np = 0, B = 8, T = 64, nth = 0, resume = 0; long steps = 3000, ram_mb = 512, phase_steps = 100, ckpt_every = 0; double lr = -1; const char *outdir = "."; unsigned long long seed = 1;
    for (int i = 0; i < argc; i++) { const char *a = argv[i];
        if (!strcmp(a, "--selftest")) { printf("%sctrain self-test%s: streamed chunk gradients vs the ordinary in-RAM backprop\n", BOLD, RST); int ok = ct_selftest(); printf(ok ? "  %sPASSED%s\n" : "  %sFAILED%s\n", ok ? GRN : RED, RST); return ok ? 0 : 3; }
        else if (!strcmp(a, "--steps") && i + 1 < argc) steps = parse_count(argv[++i]); else if (!strcmp(a, "--batch") && i + 1 < argc) B = atoi(argv[++i]); else if (!strcmp(a, "--seq") && i + 1 < argc) T = atoi(argv[++i]); else if (!strcmp(a, "--lr") && i + 1 < argc) lr = atof(argv[++i]);
        else if (!strcmp(a, "--ram") && i + 1 < argc) ram_mb = parse_count(argv[++i]); else if (!strcmp(a, "--phase-steps") && i + 1 < argc) phase_steps = parse_count(argv[++i]); else if (!strcmp(a, "--every") && i + 1 < argc) ckpt_every = parse_count(argv[++i]);
        else if ((!strcmp(a, "--threads") || !strcmp(a, "--max-threads")) && i + 1 < argc) nth = atoi(argv[++i]); else if (!strcmp(a, "--out") && i + 1 < argc) outdir = argv[++i]; else if (!strcmp(a, "--seed") && i + 1 < argc) seed = atoll(argv[++i]);
        else if (!strcmp(a, "--resume")) { resume = 1; if (i + 1 < argc && (!strcmp(argv[i + 1], "yes") || !strcmp(argv[i + 1], "no"))) resume = !strcmp(argv[++i], "yes"); }
        else if (a[0] != '-' && np < 5) pos[np++] = a; else die("unknown argument %s", a); }
    if (np < 4) die("usage: hrwi-cli ctrain MODELNAME hrbf:BITS PARAMETERS DATASET [STEPCOUNT] [--ram MB] [--phase-steps N] [--every N] [--resume] [--batch B] [--seq T] [--lr X] [--threads MAX] [--out DIR] [--seed S]\n       hrwi-cli ctrain --selftest%s", "");
    const char *name = pos[0], *fmt = pos[1]; long target = parse_count(pos[2]); const char *dataset = pos[3]; if (np > 4) steps = parse_count(pos[4]);
    if (strncmp(fmt, "hrbf", 4) || (fmt[4] && fmt[4] != ':')) die("ctrain trains the hrbf format only (got %s). Use hrbf:BITS, e.g. hrbf:6", fmt);
    int k = fmt[4] ? atoi(fmt + 5) : 8; if (k < 2 || k > 8) die("BFP bits must be 2..8 (got %s)", fmt);
    if (target < 10000) die("PARAMETERS must be at least 10k (got %s)", pos[2]); if (steps < 1 || T < 8 || T > 4096 || B < 1 || B > 512 || ram_mb < 16 || phase_steps < 1) die("bad --steps/--seq/--batch/--ram/--phase-steps%s", "");
    long dn; uint8_t *raw = slurp(dataset, &dn); if (!raw) die("cannot read dataset %s", dataset); if (dn > 256L << 20) dn = 256L << 20; if (dn < 4096) die("dataset %s is too small (need at least 4096 bytes)", dataset);
    uint8_t vocab[256]; int map[256], Vv = 0, used[256] = {0}; for (long i = 0; i < dn; i++) used[raw[i]] = 1; for (int i = 0; i < 256; i++) { map[i] = -1; if (used[i]) { map[i] = Vv; vocab[Vv++] = i; } }
    int *tok = malloc(sizeof(int) * dn); for (long i = 0; i < dn; i++) tok[i] = map[raw[i]]; free(raw);
    long nvt = dn / 25, want_v = 64L * (T + 1); if (nvt < want_v) nvt = want_v < dn / 5 ? want_v : dn / 5; long ntr = dn - nvt; if (nvt < 2L * (T + 1) || ntr < 2L * (T + 2)) die("dataset too small for this --seq (use a longer file or a smaller --seq)%s", "");
    int Mm = 16; long best = 0; for (int m = 16; m <= 4096; m += 16) { long D = 2L * m, H = 2 * D, p = (long)Vv * D + 2L * m + H + Vv + D * H + H * Vv; if (p >= target || m == 4096) { long pp = 0; if (m > 16) { long D0 = 2L * (m - 16), H0 = 2 * D0; pp = (long)Vv * D0 + 2L * (m - 16) + H0 + Vv + D0 * H0 + H0 * Vv; } if (pp && labs(pp - target) < labs(p - target)) { m -= 16; p = pp; } Mm = m; best = p; break; } }
    CT c; memset(&c, 0, sizeof c); c.V = Vv; c.M = Mm; c.D = 2 * Mm; c.H = 4 * Mm; c.k = k;
    long budget = ram_mb << 20; int hb = 32; if (ct_ram_bytes(Vv, Mm, c.D, B, T, 32) > budget) { fprintf(stderr, "--ram %ld MB is too small: even a 32-unit chunk needs about %.0f MB with this model (V=%d, M=%d) and batch %d x window %d. Raise --ram or lower --batch/--seq.\n", ram_mb, ct_ram_bytes(Vv, Mm, c.D, B, T, 32) / 1048576.0, Vv, Mm, B, T); return 2; }
    while (hb + 32 <= c.H && ct_ram_bytes(Vv, Mm, c.D, B, T, hb + 32) <= budget) hb += 32; c.hb = hb; c.nb = (c.H + hb - 1) / hb; if (c.nb + 1 > 380) die("too many chunks: raise --ram%s", "");
    if (lr < 0) lr = 2e-3 * fmin(1.0, sqrt(1.5e6 / (double)best)); 
#ifdef _OPENMP
    if (nth <= 0) nth = omp_get_max_threads(); if (nth > 16) nth = 16; omp_set_num_threads(nth);
#else
    nth = 1;
#endif
    ct_alloc(&c, B, T); c.Bcur = B; double stored = (double)c.off_blk + (double)c.nb * 12.0 * ((double)c.D * hb + hb + (double)hb * Vv);
    printf("%s%s%s  %shrbf v1 chunked%s  V=%d M=%d H=%d  %s%ld parameters%s, BFP-%d\n", BOLD, name, RST, CYN, RST, Vv, Mm, c.H, BOLD, best, RST, k);
    printf("  %d chunk%s of up to %d hidden units; resident memory about %.0f MB of the %ld MB budget (oscillator bank + one chunk + activations)\n", c.nb, c.nb > 1 ? "s" : "", hb, ct_ram_bytes(Vv, Mm, c.D, B, T, hb) / 1048576.0, ram_mb);
    printf("  state file on disk %.0f MB (weights + Adam moments); every step reads the other chunks from it. %d steps per phase, %ld steps, lr %.2e, %d thread%s\n", stored / 1048576.0, (int)phase_steps, steps, lr, nth, nth > 1 ? "s" : "");
    printf("  data %ld bytes (%ld train / %ld validation), batch %d x window %d\n", dn, ntr, nvt, B, T);
    char sp[1300], outp[1300]; snprintf(sp, sizeof sp, "%s/%s.hrbfs", outdir, name); snprintf(outp, sizeof outp, "%s/%s.hrbf", outdir, name);
    long gstep = 0, pstep = 0; int phase = 0; rs ^= seed * 0x9E3779B97F4A7C15ULL; for (int i = 0; i < 10; i++) urand();
    int exists = access(sp, F_OK) == 0;
    if (resume && exists) { c.fd = open(sp, O_RDWR); if (c.fd < 0) { perror(sp); return 2; } uint8_t hb4[4096]; io_r(c.fd, hb4, 4096, 0); if (memcmp(hb4, "HRCS", 4)) die("%s is not a ctrain state file", sp); memcpy(c.hdr, hb4 + 8, sizeof c.hdr); memcpy(c.cnt, hb4 + 1024, 8L * (c.nb + 1));
        if (c.hdr[1] != Vv || c.hdr[2] != Mm || c.hdr[3] != c.H || c.hdr[4] != k || c.hdr[5] != hb || c.hdr[11] != dn) die("the state file %s was made with other settings (vocab/params/bits/--ram/dataset differ); use the same arguments or delete it", sp);
        io_r(c.fd, c.Po, 4 * c.n_o, c.off_o); io_r(c.fd, c.Mo, 4 * c.n_o, c.off_o + 4 * c.n_o); io_r(c.fd, c.Vo, 4 * c.n_o, c.off_o + 8 * c.n_o); gstep = c.hdr[6]; phase = (int)c.hdr[7]; pstep = c.hdr[8]; rs = (uint64_t)c.hdr[10]; printf("  %sresumed%s from %s at step %ld of %ld (phase %d)\n", GRN, RST, sp, gstep, steps, phase); }
    else { if (resume) printf("  no state file at %s; starting fresh\n", sp); c.fd = open(sp, O_CREAT | O_TRUNC | O_RDWR, 0644); if (c.fd < 0) { perror(sp); return 2; } ct_make_store(&c, vocab); }
    ct_refresh_osc(&c); if (phase > 0) { ct_load_active(&c, phase - 1); ct_requant_active(&c); }
    signal(SIGINT, on_tr_sig); signal(SIGTERM, on_tr_sig);
    long nval = nvt / (T + 1); if (nval > 100) nval = 100; double *cn = calloc(Vv, sizeof(double)), ctot = 0; for (long i = 0; i < ntr; i++) { cn[tok[i]]++; ctot++; } double uni = 0; for (long w = 0; w < nval; w++) for (int t = 1; t <= T; t++) uni += -log2((cn[tok[ntr + w * (T + 1) + t]] + 1) / (ctot + Vv)); uni /= (double)nval * T;
    printf("  baseline (context-free byte model) %.3f bits/byte; epochs about %.1f\n", uni, (double)steps * B * T / ntr); fflush(stdout);
    double t0 = now_s(), last_tr = 0; int acc_n = 0; long logn = steps >= 20 ? steps / 20 : 1;
    #define CT_CKPT() do { if (phase > 0) ct_save_active(&c, phase - 1); ct_osc_write(&c); ct_sync_hdr(&c, gstep, phase, pstep, steps, dn); ct_hdr_write(&c, vocab); } while (0)
    while (gstep < steps) {
        if (TR_STOP) { CT_CKPT(); printf("\n  %sinterrupted%s at step %ld; state saved to %s (continue with --resume)\n", YEL, RST, gstep, sp); return 0; }
        for (int b = 0; b < B; b++) { long st = (long)(urand() * (ntr - T - 2)); memcpy(c.xb + (long)b * (T + 1), tok + st, 4L * (T + 1)); }
        double prog = (double)gstep / steps, sched = fmin(1.0, (gstep + 1) / 30.0) * (0.1 + 0.9 * 0.5 * (1 + cos(3.14159265 * prog))); float lrt = (float)(lr * sched);
        c.Bcur = B; double nll;
        if (phase == 0) { nll = ct_grads(&c, -1, 1); const int M = c.M; float *G = c.Go;
            for (int m = 0; m < M; m++) { float da = G[c.Lo.rho + m], db = G[c.Lo.th + m], sg = 1.0f / (1 + expf(-c.Po[c.Lo.rho + m])), r = RMAX * sg, cs = cosf(c.Po[c.Lo.th + m]), sn = sinf(c.Po[c.Lo.th + m]); G[c.Lo.rho + m] = (da * cs + db * sn) * r * (1 - sg); G[c.Lo.th + m] = (-da * sn + db * cs) * r; }
            double gn = 0; for (long j = 0; j < c.n_o; j++) gn += (double)G[j] * G[j]; gn = sqrt(gn); float cl = gn > 0.5 ? (float)(0.5 / gn) : 1.0f; long t = ++c.cnt[0]; float bc1 = 1 - powf(0.9f, (float)t), bc2 = 1 - powf(0.98f, (float)t);
            for (long j = 0; j < c.n_o; j++) { float mult = j < c.Lo.rho ? 3.0f : j < c.Lo.b2 ? 0.2f : 0.3f, gg = G[j] * cl; c.Mo[j] = 0.9f * c.Mo[j] + 0.1f * gg; c.Vo[j] = 0.98f * c.Vo[j] + 0.02f * gg * gg; c.Po[j] -= lrt * mult * (c.Mo[j] / bc1) / (sqrtf(c.Vo[j] / bc2) + 1e-8f); }
            ct_refresh_osc(&c); }
        else { int b = phase - 1; nll = ct_grads(&c, b, 1); int bs = c.abs_; long pc = pc_of(&c, b), nw1 = (long)c.D * bs + bs; double gn = 0; for (long j = 0; j < pc; j++) gn += (double)c.Ga[j] * c.Ga[j]; gn = sqrt(gn); float cl = gn > 0.5 ? (float)(0.5 / gn) : 1.0f; long t = ++c.cnt[phase]; float bc1 = 1 - powf(0.9f, (float)t), bc2 = 1 - powf(0.98f, (float)t);
            for (long j = 0; j < pc; j++) { float mult = j < nw1 ? 0.2f : 0.3f, gg = c.Ga[j] * cl; c.Ma[j] = 0.9f * c.Ma[j] + 0.1f * gg; c.Va[j] = 0.98f * c.Va[j] + 0.02f * gg * gg; c.Pa[j] -= lrt * mult * (c.Ma[j] / bc1) / (sqrtf(c.Va[j] / bc2) + 1e-8f); }
            ct_requant_active(&c); }
        if (!isfinite(nll)) { fprintf(stderr, "training diverged at step %ld (non-finite loss). Try a smaller --lr.\n", gstep); return 3; }
        last_tr += nll / ((double)c.N); acc_n++; gstep++; pstep++;
        if (pstep >= phase_steps || gstep >= steps) { if (phase > 0) ct_save_active(&c, phase - 1); ct_osc_write(&c); int nph = (phase + 1) % (c.nb + 1); pstep = 0; ct_sync_hdr(&c, gstep, nph, 0, steps, dn); ct_hdr_write(&c, vocab); phase = nph; if (phase > 0 && gstep < steps) { ct_load_active(&c, phase - 1); ct_requant_active(&c); } }
        else if (ckpt_every > 0 && gstep % ckpt_every == 0) CT_CKPT();
        if (gstep % logn == 0 || gstep == steps) { double el = now_s() - t0; printf("  step %6ld/%ld  phase %d/%d  train %.3f bits/byte  %.2f steps/s\n", gstep, steps, phase, c.nb, last_tr / acc_n / log(2.0), (double)acc_n / (el > 1e-9 ? el : 1e-9)); fflush(stdout); last_tr = 0; acc_n = 0; t0 = now_s(); }
    }
    CT_CKPT(); ct_refresh_osc(&c); if (phase > 0) { ct_load_active(&c, phase - 1); }
    double val = ct_eval(&c, tok, ntr, nval, T, NULL); printf("  validation (streamed from the state file): %.3f bits/byte, baseline %.3f\n", val, uni);
    printf("  exporting %s ...\n", outp); if (ct_export(&c, outp, vocab)) die("export failed%s", ""); struct stat st; stat(outp, &st);
    { load_model(outp); float *lg = malloc(4 * Vv); double ve = 0; for (long w = 0; w < nval; w++) { model_reset(); const int *xw = tok + ntr + w * (T + 1); for (int t2 = 0; t2 < T; t2++) { model_step(xw[t2], lg); int y = xw[t2 + 1]; float mx = lg[0]; for (int v = 1; v < Vv; v++) if (lg[v] > mx) mx = lg[v]; double s = 0; for (int v = 0; v < Vv; v++) s += exp(lg[v] - mx); ve += log(s) - (lg[y] - mx); } } ve = ve / ((double)nval * T) / log(2.0);
      printf("  exported file re-read by the run engine: %.3f bits/byte (%s the streamed %.3f)\n", ve, fabs(ve - val) < 0.002 ? "matches" : "DIFFERS from", val); free(lg); }
    printf("\n%s%sdone%s %ld steps -> %s%s%s (%ld bytes); training state kept in %s\n", GRN, BOLD, RST, steps, BOLD, outp, RST, (long)st.st_size, sp);
    printf("  check it with the run engine: hrwi-cli measure %s ... or hrwi-cli run %s\n", outp, outp);
    if (val > uni) printf("  %sWARNING%s the model is worse than the context-free baseline on held-out text - train longer or use more data.\n", YEL, RST);
    close(c.fd); return 0;
}


/* hrwi-cli tokenize FILE [--vocab N | --model FILE] : token count of a corpus and how long it took */
static int cmd_tokenize(int argc, char **argv) {
    const char *file = NULL, *model = NULL; int vocab_n = 2048;
    for (int i = 0; i < argc; i++) { const char *a = argv[i];
        if (!strcmp(a, "--vocab") && i + 1 < argc) vocab_n = (int)parse_count(argv[++i]); else if (!strcmp(a, "--model") && i + 1 < argc) model = argv[++i]; else if (a[0] != '-' && !file) file = a; else die("unknown argument %s", a); }
    if (!file) die("usage: hrwi-cli tokenize FILE [--vocab N | --model MODEL]\n  FILE      the corpus\n  --vocab N learn a byte chunker with N tokens (256 bytes + N-256 learned byte-pair pieces, default 2048); any file type works\n  --model M use the pieces stored in a .hrbf v2 / .hruf model (a model without pieces is byte-level)%s", "");
    long dn; double t0 = now_s(); uint8_t *raw = slurp(file, &dn); if (!raw) die("cannot read %s", file); double t_read = now_s() - t0;
    if (dn < 1) die("%s is empty", file);
    double t_learn = 0; int np = 0; const char *how;
    if (model) { load_model(model); np = HTOK || INFO.fmt == 3 ? NP : 0; tr_np = np; tr_pc = pc; tr_pl = pl; how = np ? "pieces from the model" : "model is byte-level (no pieces)"; }
    else { if (vocab_n < 257 || vocab_n > 65536) die("--vocab must be between 257 and 65536 (got %s)", "?"); double tl0 = now_s(); np = learn_pieces(raw, dn, vocab_n - 256); t_learn = now_s() - tl0; how = "learned from this file"; }
    int *ids = malloc(sizeof(int) * (size_t)dn), *tl = malloc(sizeof(int) * (size_t)dn); double te0 = now_s(); long nt = encode_tok(raw, dn, ids, tl); double t_enc = now_s() - te0;
    { long o2 = 0; int ok = 1; for (long i = 0; i < nt && ok; i++) { int id = ids[i]; if (id < 256) ok = o2 < dn && raw[o2] == id, o2++; else { int c = id - 256, l = np ? (model ? pl[c] : tr_pl[c]) : 0; const uint8_t *pp = model ? pc[c] : tr_pc[c]; ok = o2 + l <= dn && !memcmp(raw + o2, pp, l); o2 += l; } }
      if (!ok || o2 != dn) die("internal: tokens do not decode back to the input bytes%s", ""); }                                   /* decode = concatenate pieces */
    long sing = 0, mx = 0; for (long i = 0; i < nt; i++) { if (ids[i] < 256) sing++; if (tl[i] > mx) mx = tl[i]; }
    double mb = dn / 1048576.0; head("tokenize");
    printf("  %s%s%s  %.2f MB (%ld bytes)\n", BOLD, file, RST, mb, dn);
    printf("  tokenizer   %d pieces + 256 bytes = vocabulary %d (%s)\n", np, 256 + np, how);
    printf("  lossless    decoding the %ld tokens gives back all %ld input bytes exactly\n", nt, dn);
    printf("  %s%ld tokens%s   %.2f bytes per token, longest token %ld bytes, %.1f%% of tokens are single bytes\n", BOLD, nt, RST, (double)dn / nt, mx, 100.0 * sing / nt);
    printf("  byte-level would be %ld tokens, so this is %.2fx fewer\n", dn, (double)dn / nt);
    if (!model) printf("  learning    %.3f s\n", t_learn);
    printf("  tokenizing  %s%.3f s%s   %.1f MB/s, %.2f M tokens/s   (reading the file %.3f s)\n", BOLD, t_enc, RST, mb / (t_enc > 1e-9 ? t_enc : 1e-9), nt / 1e6 / (t_enc > 1e-9 ? t_enc : 1e-9), t_read);
    free(ids); free(tl); free(raw); return 0;
}

/* ================================================================== qlora: data readers (.jsonl, .csv, .parquet only)
 * Every reader ends in the same place: a list of examples { ctx, resp }. ctx is everything the model is given (already formatted "U: ..\nB:"), resp is what it must learn to write.
 */
typedef struct { char *ctx, *resp; int all; } Ex;            /* all = plain text: train on every token */
typedef struct { Ex *v; long n, cap; } ExList;
static void ex_add(ExList *L, char *ctx, char *resp, int all) { if (L->n == L->cap) { L->cap = L->cap ? L->cap * 2 : 1024; L->v = realloc(L->v, sizeof(Ex) * L->cap); } L->v[L->n].ctx = ctx; L->v[L->n].resp = resp; L->v[L->n].all = all; L->n++; }
static int QL_KEEPNL = 0; static const char *QL_PCOL = NULL, *QL_RCOL = NULL, *QL_TCOL = NULL; static const char *QL_PU = "U:", *QL_PB = "B:";
static char *ql_clean(const char *s) {                       /* trim; newlines become spaces unless --newlines keep; the chat stops a reply at a newline */
    while (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t') s++; size_t n = strlen(s); while (n && (s[n - 1] == ' ' || s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == '\t')) n--; char *o = malloc(n + 1), *w = o;
    for (size_t i = 0; i < n; i++) { char c = s[i]; if (c == '\r') continue; if (c == '\n' && !QL_KEEPNL) { if (w > o && w[-1] != ' ') *w++ = ' '; continue; } if (c == '\t') c = ' '; *w++ = c; } *w = 0; return o;
}
/* ---- field lookup shared by csv / parquet / json objects --------------------------------------------------------------------- */
typedef const char *(*FieldFn)(void *ctx, const char *name);
static const char *PKEYS[] = {"prompt", "instruction", "question", "query", "user", "human", "input", NULL};
static const char *RKEYS[] = {"response", "output", "answer", "completion", "assistant", "bot", "gpt", "reply", NULL};
static const char *TKEYS[] = {"text", "content", "body", NULL};
static const char *first_field(FieldFn f, void *c, const char **keys, const char *override, const char **which) {
    if (override) { char *s = strdup(override), *p = s; while (p) { char *cm = strchr(p, ','); if (cm) *cm = 0; const char *v = f(c, p); if (v && *v) { if (which) *which = override; free(s); return v; } p = cm ? cm + 1 : NULL; } free(s); return NULL; }
    for (int i = 0; keys[i]; i++) { const char *v = f(c, keys[i]); if (v) { if (which) *which = keys[i]; if (*v) return v; } } return NULL;
}
static int row_example(ExList *L, FieldFn f, void *c) {      /* one table row / json object with plain string fields -> example; returns 0 if the row has no usable fields */
    const char *r = first_field(f, c, RKEYS, QL_RCOL, NULL), *pw = NULL, *p = first_field(f, c, PKEYS, QL_PCOL, &pw);
    if (r && p) { char *pp, *rr = ql_clean(r); const char *ins = f(c, "instruction"), *inp = f(c, "input");
        if (!QL_PCOL && ins && *ins && inp && *inp && pw && !strcmp(pw, "instruction")) { size_t n = strlen(ins) + strlen(inp) + 2; char *both = malloc(n); snprintf(both, n, "%s\n%s", ins, inp); pp = ql_clean(both); free(both); } else pp = ql_clean(p);
        if (!*pp || !*rr) { free(pp); free(rr); return 0; } size_t n = strlen(QL_PU) + strlen(pp) + strlen(QL_PB) + 8, m = strlen(rr) + 8; char *ctx = malloc(n), *rs = malloc(m); snprintf(ctx, n, "%s %s\n%s", QL_PU, pp, QL_PB); snprintf(rs, m, " %s\n\n", rr); free(pp); free(rr); ex_add(L, ctx, rs, 0); return 1; }
    const char *t = first_field(f, c, TKEYS, QL_TCOL, NULL); if (t && !r) { char *tt = ql_clean(t); size_t m = strlen(tt) + 4; char *rs = malloc(m); snprintf(rs, m, "%s\n\n", tt); free(tt); ex_add(L, strdup(""), rs, 1); return 1; }
    return 0;
}
/* ---- csv ---------------------------------------------------------------------------------------------------------------------- */
typedef struct { int nc; char **names; long nr; char **cell; } Table;      /* cell[row * nc + col]; NULL = null */
typedef struct { const Table *t; long row; } TRow;
static const char *table_field(void *c, const char *name) { TRow *r = c; for (int i = 0; i < r->t->nc; i++) if (!strcasecmp(r->t->names[i], name)) return r->t->cell[r->row * r->t->nc + i] ? r->t->cell[r->row * r->t->nc + i] : (const char *)""; return NULL; }
static int load_csv(const char *path, Table *T) {
    long n; uint8_t *b = slurp(path, &n); if (!b) return -1; if (n >= 3 && b[0] == 0xEF && b[1] == 0xBB && b[2] == 0xBF) { b += 3; n -= 3; }
    int delim = ','; { long i = 0; int q = 0, cm = 0, sc = 0, tb = 0; for (; i < n && b[i] != '\n'; i++) { if (b[i] == '"') q = !q; else if (!q) { cm += b[i] == ','; sc += b[i] == ';'; tb += b[i] == '\t'; } } if (tb > cm && tb >= sc) delim = '\t'; else if (sc > cm) delim = ';'; }
    long cap = 1 << 16, used = 0; char **cells = malloc(sizeof(char *) * cap); int nc = 0, col = 0; long rows = 0; char *f = malloc(n + 2); size_t fl = 0; int inq = 0, started = 0, wasq = 0;
    #define PUSH(s) do { if (used == cap) { cap *= 2; cells = realloc(cells, sizeof(char *) * cap); } cells[used++] = (s); } while (0)
    for (long i = 0; i <= n; i++) { int ch = i < n ? b[i] : -1;
        if (inq) { if (ch == '"') { if (i + 1 < n && b[i + 1] == '"') { f[fl++] = '"'; i++; } else inq = 0; } else if (ch >= 0) f[fl++] = ch; else inq = 0; continue; }
        if (ch == '"' && fl == 0) { inq = 1; started = 1; wasq = 1; continue; }
        if (ch == delim || ch == '\n' || ch == -1) { if (ch == -1 && !started && fl == 0 && col == 0) break; if (fl && f[fl - 1] == '\r' && ch != delim) fl--; f[fl] = 0; PUSH(strdup(f)); col++; fl = 0; started = 0; wasq = 0;
            if (ch != delim) { if (rows == 0) nc = col; else if (col != nc) { while (col < nc) { PUSH(NULL); col++; } if (col > nc) { used -= (col - nc); } } rows++; col = 0; } continue; }
        f[fl++] = ch; started = 1; } (void)wasq;
    if (rows < 1 || nc < 1) { free(f); return -2; } T->nc = nc; T->nr = rows - 1; T->names = malloc(sizeof(char *) * nc); for (int i = 0; i < nc; i++) T->names[i] = cells[i]; T->cell = cells + nc; free(f); return 0;
}
/* ---- json ---------------------------------------------------------------------------------------------------------------------- */
typedef struct J { int t; char *s; struct J **k; char **key; int n; } J;            /* t: 0 other, 1 string, 2 array, 3 object */
static void j_ws(const char **p) { while (**p == ' ' || **p == '\t' || **p == '\n' || **p == '\r') (*p)++; }
static void j_free(J *j) { if (!j) return; free(j->s); for (int i = 0; i < j->n; i++) { j_free(j->k[i]); if (j->key) free(j->key[i]); } free(j->k); free(j->key); free(j); }
static void u8put(char **w, unsigned c) { if (c < 0x80) *(*w)++ = c; else if (c < 0x800) { *(*w)++ = 0xC0 | c >> 6; *(*w)++ = 0x80 | (c & 63); } else if (c < 0x10000) { *(*w)++ = 0xE0 | c >> 12; *(*w)++ = 0x80 | ((c >> 6) & 63); *(*w)++ = 0x80 | (c & 63); } else { *(*w)++ = 0xF0 | c >> 18; *(*w)++ = 0x80 | ((c >> 12) & 63); *(*w)++ = 0x80 | ((c >> 6) & 63); *(*w)++ = 0x80 | (c & 63); } }
static char *j_str(const char **pp) {                        /* *pp at the opening quote */
    const char *p = *pp + 1, *q = p; while (*q && *q != '"') { if (*q == '\\' && q[1]) q++; q++; } char *o = malloc((q - p) + 8), *w = o;
    while (p < q) { if (*p != '\\') { *w++ = *p++; continue; } p++; char c = *p++; switch (c) { case 'n': *w++ = '\n'; break; case 't': *w++ = '\t'; break; case 'r': *w++ = '\r'; break; case 'b': *w++ = '\b'; break; case 'f': *w++ = '\f'; break;
        case 'u': { unsigned u = 0; for (int i = 0; i < 4 && p < q; i++, p++) u = u * 16 + (isdigit((unsigned char)*p) ? *p - '0' : (tolower((unsigned char)*p) - 'a' + 10)); if (u >= 0xD800 && u < 0xDC00 && p + 5 < q + 1 && p[0] == '\\' && p[1] == 'u') { unsigned lo = 0; const char *r = p + 2; for (int i = 0; i < 4; i++, r++) lo = lo * 16 + (isdigit((unsigned char)*r) ? *r - '0' : (tolower((unsigned char)*r) - 'a' + 10)); if (lo >= 0xDC00 && lo < 0xE000) { u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00); p = r; } } u8put(&w, u); break; }
        default: *w++ = c; } }
    *w = 0; *pp = *q ? q + 1 : q; return o;
}
static J *j_parse(const char **pp, int depth) {
    j_ws(pp); J *j = calloc(1, sizeof *j); if (depth > 64) { return j; }
    if (**pp == '"') { j->t = 1; j->s = j_str(pp); return j; }
    if (**pp == '[' || **pp == '{') { int obj = **pp == '{'; j->t = obj ? 3 : 2; (*pp)++; int cap = 0;
        for (;;) { j_ws(pp); if (**pp == ']' || **pp == '}') { (*pp)++; break; } if (!**pp) break; char *key = NULL; if (obj) { if (**pp != '"') break; key = j_str(pp); j_ws(pp); if (**pp != ':') { free(key); break; } (*pp)++; }
            J *c = j_parse(pp, depth + 1); if (j->n == cap) { cap = cap ? cap * 2 : 8; j->k = realloc(j->k, sizeof(J *) * cap); if (obj) j->key = realloc(j->key, sizeof(char *) * cap); } j->k[j->n] = c; if (obj) j->key[j->n] = key; j->n++; j_ws(pp); if (**pp == ',') (*pp)++; }
        return j; }
    while (**pp && **pp != ',' && **pp != ']' && **pp != '}' && **pp != '\n') (*pp)++; return j;
}
static const char *j_get(const J *o, const char *key) { if (!o || o->t != 3) return NULL; for (int i = 0; i < o->n; i++) if (o->key[i] && !strcasecmp(o->key[i], key) && o->k[i]->t == 1) return o->k[i]->s; return NULL; }
static const char *json_field(void *c, const char *name) { return j_get((const J *)c, name); }
static const J *j_arr(const J *o, const char *key) { if (!o || o->t != 3) return NULL; for (int i = 0; i < o->n; i++) if (o->key[i] && !strcasecmp(o->key[i], key) && o->k[i]->t == 2) return o->k[i]; return NULL; }
static int json_chat(ExList *L, const J *o) {                /* {"messages":[{"role":"user","content":".."},{"role":"assistant",...}]}, also "conversations" with from/value */
    const J *m = j_arr(o, "messages"); if (!m) m = j_arr(o, "conversations"); if (!m) m = j_arr(o, "conversation"); if (!m) return 0; size_t cap = 4096, hl = 0; char *hist = malloc(cap); hist[0] = 0; int made = 0; const char *sys = NULL;
    for (int i = 0; i < m->n; i++) { const J *t = m->k[i]; const char *role = j_get(t, "role"); if (!role) role = j_get(t, "from"); const char *txt = j_get(t, "content"); if (!txt) txt = j_get(t, "value"); if (!txt) txt = j_get(t, "text"); if (!role || !txt) continue;
        int isbot = !strcasecmp(role, "assistant") || !strcasecmp(role, "gpt") || !strcasecmp(role, "bot") || !strcasecmp(role, "model"); int issys = !strcasecmp(role, "system"); char *c = ql_clean(txt);
        if (issys) { sys = txt; free(c); continue; }
        if (isbot) { size_t n = hl + strlen(QL_PB) + 8 + (sys ? strlen(sys) + 4 : 0), rn = strlen(c) + 8; char *ctx = malloc(n), *rs = malloc(rn); char *sc = sys ? ql_clean(sys) : NULL; snprintf(ctx, n, "%s%s%s%s", sc ? sc : "", sc ? "\n\n" : "", hist, QL_PB); free(sc); snprintf(rs, rn, " %s\n\n", c); if (*c && hl) { ex_add(L, ctx, rs, 0); made++; } else { free(ctx); free(rs); }
            size_t add = strlen(QL_PB) + strlen(c) + 8; if (hl + add > cap) { cap = (hl + add) * 2; hist = realloc(hist, cap); } hl += snprintf(hist + hl, cap - hl, "%s %s\n\n", QL_PB, c); }
        else { size_t add = strlen(QL_PU) + strlen(c) + 8; if (hl + add > cap) { cap = (hl + add) * 2; hist = realloc(hist, cap); } hl += snprintf(hist + hl, cap - hl, "%s %s\n", QL_PU, c); }
        free(c); }
    free(hist); return made;
}
/* ---- parquet (flat string columns; PLAIN and dictionary encodings; none / snappy compression) --------------------------------- */
typedef struct { const uint8_t *p, *e; int bad; } TB;
static uint64_t tb_var(TB *t) { uint64_t v = 0; int s = 0; while (t->p < t->e) { uint8_t b = *t->p++; v |= (uint64_t)(b & 127) << s; if (!(b & 128)) return v; s += 7; if (s > 63) break; } t->bad = 1; return 0; }
static int64_t tb_zz(TB *t) { uint64_t v = tb_var(t); return (int64_t)(v >> 1) ^ -(int64_t)(v & 1); }
static int tb_field(TB *t, int *last, int *type) { if (t->p >= t->e) { t->bad = 1; return 0; } uint8_t b = *t->p++; if (!b) return 0; int d = b >> 4; *type = b & 15; if (d) *last += d; else *last = (int)tb_zz(t); return 1; }
static void tb_skip(TB *t, int type);
static void tb_skip_struct(TB *t) { int last = 0, ty; while (!t->bad && tb_field(t, &last, &ty)) tb_skip(t, ty); }
static void tb_skip(TB *t, int type) {
    if (t->bad) return; switch (type) { case 1: case 2: break; case 3: t->p++; break; case 4: case 5: case 6: tb_var(t); break; case 7: t->p += 8; break;
        case 8: { uint64_t n = tb_var(t); if (n > (uint64_t)(t->e - t->p)) { t->bad = 1; return; } t->p += n; break; }
        case 9: case 10: { if (t->p >= t->e) { t->bad = 1; return; } uint8_t h = *t->p++; uint64_t n = h >> 4; int et = h & 15; if (n == 15) n = tb_var(t); for (uint64_t i = 0; i < n && !t->bad; i++) { if (et == 1 || et == 2) t->p++; else tb_skip(t, et); } break; }
        case 11: { uint64_t n = tb_var(t); if (n) { if (t->p >= t->e) { t->bad = 1; return; } uint8_t kv = *t->p++; for (uint64_t i = 0; i < n && !t->bad; i++) { tb_skip(t, kv >> 4); tb_skip(t, kv & 15); } } break; }
        case 12: tb_skip_struct(t); break; default: t->bad = 1; }
    if (t->p > t->e) t->bad = 1;
}
static uint64_t tb_list(TB *t, int *et) { if (t->p >= t->e) { t->bad = 1; return 0; } uint8_t h = *t->p++; uint64_t n = h >> 4; *et = h & 15; if (n == 15) n = tb_var(t); return n; }
static char *tb_str(TB *t) { uint64_t n = tb_var(t); if (n > (uint64_t)(t->e - t->p)) { t->bad = 1; return strdup(""); } char *s = malloc(n + 1); memcpy(s, t->p, n); s[n] = 0; t->p += n; return s; }
typedef struct { int type, rep, nchild; char *name; } PqCol;
typedef struct { int codec; int64_t nvals, dpo, dicto, tcs; } PqChunk;
static int snappy_unc(const uint8_t *s, size_t n, uint8_t *out, size_t outn) {
    const uint8_t *e = s + n; uint64_t len = 0; int sh = 0; while (s < e) { uint8_t b = *s++; len |= (uint64_t)(b & 127) << sh; if (!(b & 128)) break; sh += 7; } if (len != outn) return -1; size_t o = 0;
    while (s < e && o < outn) { uint8_t tag = *s++; int ty = tag & 3;
        if (ty == 0) { size_t l = (tag >> 2) + 1; if (l > 60) { int nb = (int)l - 60; if (s + nb > e) return -1; l = 0; for (int i = 0; i < nb; i++) l |= (size_t)s[i] << (8 * i); l++; s += nb; } if (s + l > e || o + l > outn) return -1; memcpy(out + o, s, l); s += l; o += l; }
        else { size_t l, off; if (ty == 1) { if (s >= e) return -1; l = 4 + ((tag >> 2) & 7); off = ((size_t)(tag >> 5) << 8) | *s++; } else if (ty == 2) { if (s + 2 > e) return -1; l = 1 + (tag >> 2); off = s[0] | ((size_t)s[1] << 8); s += 2; } else { if (s + 4 > e) return -1; l = 1 + (tag >> 2); off = s[0] | ((size_t)s[1] << 8) | ((size_t)s[2] << 16) | ((size_t)s[3] << 24); s += 4; }
            if (!off || off > o || o + l > outn) return -1; for (size_t i = 0; i < l; i++) { out[o] = out[o - off]; o++; } } }
    return o == outn ? 0 : -1;
}
static int pq_hybrid(const uint8_t *p, const uint8_t *e, int bw, int64_t n, uint32_t *out) {     /* RLE / bit-packed hybrid */
    int64_t k = 0; while (k < n) { TB t = {p, e, 0}; uint64_t h = tb_var(&t); if (t.bad) return -1; p = t.p;
        if (h & 1) { int64_t cnt = (int64_t)(h >> 1) * 8; size_t nb = (size_t)(h >> 1) * bw; if (p + nb > e) return -1; for (int64_t i = 0; i < cnt && k < n; i++) { uint32_t v = 0; for (int b = 0; b < bw; b++) { int64_t bit = i * bw + b; v |= (uint32_t)((p[bit >> 3] >> (bit & 7)) & 1) << b; } out[k++] = v; } p += nb; }
        else { int64_t cnt = (int64_t)(h >> 1); int vb = (bw + 7) / 8; if (p + vb > e) return -1; uint32_t v = 0; for (int i = 0; i < vb; i++) v |= (uint32_t)p[i] << (8 * i); p += vb; for (int64_t i = 0; i < cnt && k < n; i++) out[k++] = v; } }
    return 0;
}
static char **pq_plain(const uint8_t *p, const uint8_t *e, int64_t n) { char **o = calloc(n ? n : 1, sizeof(char *)); for (int64_t i = 0; i < n; i++) { if (p + 4 > e) { o[i] = strdup(""); continue; } uint32_t l = p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); p += 4; if (l > (uint32_t)(e - p)) l = (uint32_t)(e - p); o[i] = malloc(l + 1); memcpy(o[i], p, l); o[i][l] = 0; p += l; } return o; }
static int load_parquet(const char *path, Table *T, char *err, size_t errn) {
    long n; uint8_t *f = slurp(path, &n); if (!f) { snprintf(err, errn, "cannot read the file"); return -1; }
    if (n < 12 || memcmp(f, "PAR1", 4) || memcmp(f + n - 4, "PAR1", 4)) { snprintf(err, errn, "not a parquet file (missing PAR1 markers)"); return -1; }
    uint32_t fl = f[n - 8] | (f[n - 7] << 8) | (f[n - 6] << 16) | ((uint32_t)f[n - 5] << 24); if ((long)fl + 8 > n) { snprintf(err, errn, "corrupt footer length"); return -1; }
    TB t = {f + n - 8 - fl, f + n - 8, 0}; PqCol cols[256]; int ncol = 0, ls = 0, ty; PqChunk *chunks = NULL; int nrg = 0, ncc = 0;                   /* chunks[rg * ncc + c] */
    while (!t.bad && tb_field(&t, &ls, &ty)) {
        if (ls == 2 && ty == 9) { int et; uint64_t ne = tb_list(&t, &et); for (uint64_t i = 0; i < ne && !t.bad; i++) { PqCol c = {-1, 0, 0, NULL}; int l2 = 0, t2; while (!t.bad && tb_field(&t, &l2, &t2)) { if (l2 == 1) c.type = (int)tb_zz(&t); else if (l2 == 3) c.rep = (int)tb_zz(&t); else if (l2 == 4) c.name = tb_str(&t); else if (l2 == 5) c.nchild = (int)tb_zz(&t); else tb_skip(&t, t2); } if (i < 256) cols[ncol++] = c; } }
        else if (ls == 4 && ty == 9) { int et; uint64_t nr = tb_list(&t, &et); nrg = (int)nr; for (uint64_t g = 0; g < nr && !t.bad; g++) { int l2 = 0, t2; int cc = 0; while (!t.bad && tb_field(&t, &l2, &t2)) { if (l2 == 1 && t2 == 9) { int e2; uint64_t nc2 = tb_list(&t, &e2); if (g == 0) { ncc = (int)nc2; chunks = calloc((size_t)nr * nc2, sizeof(PqChunk)); } cc = 0;
                    for (uint64_t c = 0; c < nc2 && !t.bad; c++) { PqChunk *ck = &chunks[g * ncc + c]; int l3 = 0, t3; while (!t.bad && tb_field(&t, &l3, &t3)) { if (l3 == 3 && t3 == 12) { int l4 = 0, t4; while (!t.bad && tb_field(&t, &l4, &t4)) { if (l4 == 4) ck->codec = (int)tb_zz(&t); else if (l4 == 5) ck->nvals = tb_zz(&t); else if (l4 == 7) ck->tcs = tb_zz(&t); else if (l4 == 9) ck->dpo = tb_zz(&t); else if (l4 == 11) ck->dicto = tb_zz(&t); else tb_skip(&t, t4); } } else tb_skip(&t, t3); } cc++; } } else tb_skip(&t, t2); } } }
        else tb_skip(&t, ty); }
    if (t.bad || ncol < 2 || !chunks) { snprintf(err, errn, "cannot read the parquet footer (unsupported or corrupt file)"); return -1; }
    int nleaf = ncol - 1; if (ncc != nleaf) { snprintf(err, errn, "nested columns (lists / structs) are not supported: only flat tables with string columns can be read. Flatten the file first"); return -1; }
    for (int c = 1; c < ncol; c++) if (cols[c].nchild || cols[c].rep == 2) { snprintf(err, errn, "column %s is nested or repeated; only flat columns are supported", cols[c].name); return -1; }
    char ***colv = calloc(nleaf, sizeof(char **)); long *colN = calloc(nleaf, sizeof(long)); long *colC = calloc(nleaf, sizeof(long));
    for (int g = 0; g < nrg; g++) for (int c = 0; c < nleaf; c++) { PqChunk *ck = &chunks[g * ncc + c]; PqCol *pc_ = &cols[c + 1]; if (pc_->type != 6) continue;                    /* only BYTE_ARRAY columns are kept */
        if (ck->codec != 0 && ck->codec != 1) { snprintf(err, errn, "column %s uses compression codec %d; only uncompressed and snappy are supported (re-save the file with compression='snappy' or none)", pc_->name, ck->codec); return -1; }
        int64_t pos = ck->dicto > 0 ? ck->dicto : ck->dpo, end = pos + ck->tcs; if (end > n) end = n; int64_t got = 0; char **dict = NULL; int64_t ndict = 0;
        while (got < ck->nvals && pos < end) { TB h = {f + pos, f + n, 0}; int l1 = 0, t1; int ptype = -1; int64_t usz = 0, csz = 0, nv = 0, nnull = 0, dlen = 0, rlen = 0; int enc = 0, comp2 = 1;
            while (!h.bad && tb_field(&h, &l1, &t1)) { if (l1 == 1) ptype = (int)tb_zz(&h); else if (l1 == 2) usz = tb_zz(&h); else if (l1 == 3) csz = tb_zz(&h);
                else if ((l1 == 5 || l1 == 7) && t1 == 12) { int l2 = 0, t2; while (!h.bad && tb_field(&h, &l2, &t2)) { if (l2 == 1) nv = tb_zz(&h); else if (l2 == 2) enc = (int)tb_zz(&h); else tb_skip(&h, t2); } }
                else if (l1 == 8 && t1 == 12) { int l2 = 0, t2; while (!h.bad && tb_field(&h, &l2, &t2)) { if (l2 == 1) nv = tb_zz(&h); else if (l2 == 2) nnull = tb_zz(&h); else if (l2 == 4) enc = (int)tb_zz(&h); else if (l2 == 5) dlen = tb_zz(&h); else if (l2 == 6) rlen = tb_zz(&h); else if (l2 == 7) comp2 = (t2 == 1); else tb_skip(&h, t2); } }
                else tb_skip(&h, t1); }
            if (h.bad || csz < 0 || usz < 0) { snprintf(err, errn, "corrupt page header in column %s", pc_->name); return -1; } const uint8_t *body = h.p; if (body + csz > f + n) { snprintf(err, errn, "page runs past the end of the file"); return -1; } pos = (body - f) + csz;
            if (ptype == 1) continue;                                                                                         /* index page */
            uint8_t *raw = NULL; const uint8_t *vp, *ve, *lv = NULL; size_t lvl = 0; const uint8_t *defp = NULL; size_t defn = 0;
            if (ptype == 3) { defn = dlen; lvl = rlen + dlen; if ((int64_t)lvl > csz) { snprintf(err, errn, "corrupt v2 page"); return -1; } defp = body + rlen; const uint8_t *vs = body + lvl; size_t vn = csz - lvl;
                if (ck->codec == 1 && comp2) { raw = malloc(usz - lvl + 1); if (snappy_unc(vs, vn, raw, usz - lvl)) { snprintf(err, errn, "snappy decompression failed in column %s", pc_->name); return -1; } vp = raw; ve = raw + (usz - lvl); } else { vp = vs; ve = vs + vn; } }
            else { if (ck->codec == 1) { raw = malloc(usz + 1); if (snappy_unc(body, csz, raw, usz)) { snprintf(err, errn, "snappy decompression failed in column %s", pc_->name); return -1; } vp = raw; ve = raw + usz; } else { vp = body; ve = body + csz; } }
            if (ptype == 2) { dict = pq_plain(vp, ve, nv); ndict = nv; free(raw); continue; }
            if (ptype != 0 && ptype != 3) { free(raw); continue; }
            uint32_t *def = NULL; int64_t nonnull = nv;
            if (pc_->rep == 1) { def = malloc(sizeof(uint32_t) * (nv + 8)); if (ptype == 0) { if (vp + 4 > ve) { snprintf(err, errn, "corrupt page"); return -1; } uint32_t dl = vp[0] | (vp[1] << 8) | (vp[2] << 16) | ((uint32_t)vp[3] << 24); lv = vp + 4; if (lv + dl > ve) { snprintf(err, errn, "corrupt page"); return -1; } if (pq_hybrid(lv, lv + dl, 1, nv, def)) { snprintf(err, errn, "corrupt definition levels"); return -1; } vp = lv + dl; }
                else { if (pq_hybrid(defp, defp + defn, 1, nv, def)) { snprintf(err, errn, "corrupt definition levels"); return -1; } } nonnull = 0; for (int64_t i = 0; i < nv; i++) nonnull += def[i] == 1; (void)nnull; }
            char **vals;
            if (enc == 0) vals = pq_plain(vp, ve, nonnull);
            else if (enc == 2 || enc == 8) { if (vp >= ve) { snprintf(err, errn, "empty dictionary page data"); return -1; } int bw = *vp++; uint32_t *ix = malloc(sizeof(uint32_t) * (nonnull + 8)); if (pq_hybrid(vp, ve, bw, nonnull, ix)) { snprintf(err, errn, "corrupt dictionary indices"); return -1; } vals = calloc(nonnull ? nonnull : 1, sizeof(char *)); for (int64_t i = 0; i < nonnull; i++) vals[i] = strdup(ix[i] < (uint64_t)ndict && dict ? dict[ix[i]] : ""); free(ix); }
            else { snprintf(err, errn, "column %s uses value encoding %d; only PLAIN and dictionary encodings are supported", pc_->name, enc); return -1; }
            if (colN[c] + nv > colC[c]) { colC[c] = (colN[c] + nv) * 2 + 16; colv[c] = realloc(colv[c], sizeof(char *) * colC[c]); } int64_t vi = 0; for (int64_t i = 0; i < nv; i++) colv[c][colN[c]++] = (!def || def[i] == 1) ? vals[vi++] : NULL;
            free(vals); free(def); free(raw); got += nv; }
        for (int64_t i = 0; i < ndict; i++) free(dict ? dict[i] : NULL); free(dict); }
    long nrow = -1; int nk = 0; for (int c = 0; c < nleaf; c++) if (cols[c + 1].type == 6) { nk++; if (nrow < 0 || colN[c] < nrow) nrow = colN[c]; }
    if (!nk) { snprintf(err, errn, "the file has no string columns"); return -1; }
    T->nc = nk; T->nr = nrow; T->names = malloc(sizeof(char *) * nk); T->cell = malloc(sizeof(char *) * nk * (nrow ? nrow : 1)); int o = 0; for (int c = 0; c < nleaf; c++) if (cols[c + 1].type == 6) { T->names[o] = cols[c + 1].name; for (long r = 0; r < nrow; r++) T->cell[r * nk + o] = colv[c][r]; o++; }
    return 0;
}
static int table_examples(ExList *L, const Table *T) { long ok = 0; for (long r = 0; r < T->nr; r++) { TRow tr = {T, r}; ok += row_example(L, table_field, &tr); } return (int)ok; }
static const char *ql_ext(const char *path) { const char *d = strrchr(path, '.'); const char *s = strrchr(path, '/'); return d && (!s || d > s) ? d : ""; }
static int ql_kind(const char *path) { const char *e = ql_ext(path); if (!strcasecmp(e, ".jsonl")) return 1; if (!strcasecmp(e, ".csv")) return 2; if (!strcasecmp(e, ".parquet")) return 3; return 0; }
static void ql_load_data(const char *path, ExList *L) {
    int kind = ql_kind(path); if (!kind) dief("qlora only reads .jsonl, .csv and .parquet files (got \"%s\"). Convert your data first", path);
    if (kind == 1) { long n; uint8_t *b = slurp(path, &n); if (!b) dief("cannot read %s", path); long bad = 0, line = 0; const char *p = (const char *)b, *end = p + n;
        while (p < end) { const char *nl = memchr(p, '\n', end - p); size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p); char *ln = malloc(ll + 1); memcpy(ln, p, ll); ln[ll] = 0; p += ll + (nl ? 1 : 0); line++; const char *q = ln; j_ws(&q); if (!*q) { free(ln); continue; }
            if (*q != '{') { bad++; free(ln); continue; } J *o = j_parse(&q, 0); int made = json_chat(L, o); if (!made) made = row_example(L, json_field, o); if (!made) bad++; j_free(o); free(ln); }
        free(b); if (bad) fprintf(stderr, "  %snote%s %ld of %ld lines were skipped (not a JSON object, or no prompt/response fields; use --prompt-col / --response-col to name them)\n", YEL, RST, bad, line); return; }
    Table T; memset(&T, 0, sizeof T); if (kind == 2) { int r = load_csv(path, &T); if (r == -1) dief("cannot read %s", path); if (r < 0) dief("%s: the csv has no rows or no header", path); }
    else { char err[400]; if (load_parquet(path, &T, err, sizeof err)) dief("%s: %s", path, err); }
    long ok = table_examples(L, &T); if (!ok) { fprintf(stderr, "  columns found:"); for (int i = 0; i < T.nc; i++) fprintf(stderr, " %s", T.names[i]); fprintf(stderr, "\n"); dief("no usable rows: name the columns with --prompt-col and --response-col (or --text-col for plain text)%s", ""); }
    if (ok < T.nr) fprintf(stderr, "  %snote%s %ld of %ld rows were skipped (empty prompt or response)\n", YEL, RST, T.nr - ok, T.nr);
}

/* ================================================================== qlora: fine-tune a quantized .hrbf with low-rank adapters
 * The base weights stay frozen in their BFP grid. For the resolver matrices W1 [D x H] and W2 [H x V] a low-rank update  s * A * B  (A: in x r, B: r x out, B starts at 0) is trained,
 * together with the two bias vectors. The forward pass always uses the *quantised merged* weights  bfp(W + s A B)  (straight-through gradient), so what is trained and validated is
 * exactly what gets exported: at the end the update is merged into W, re-quantised to the base file's BFP bits and written as a normal .hrbf (no extra runtime needed).
 * Loss is taken on the response tokens only. */
#ifndef _OPENMP
#define omp_get_thread_num() 0
#endif
static uint32_t rd32q(const uint8_t *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
static inline int ql_unpack(const uint8_t *p, size_t i, int k) { if (k > 4) return (int8_t)p[i]; uint8_t by = p[i >> 1]; return (int)((i & 1) ? (by >> 4) : (by & 15)) - 8; }
static int ql_load_base(const char *path, Net *N, Lay *L, uint8_t *vocab, char *err, size_t en) {
    long n; uint8_t *b = slurp(path, &n); if (!b) { snprintf(err, en, "cannot read %s", path); return -1; }
    if (n < 32 || memcmp(b, "HRBF", 4)) { snprintf(err, en, "%s is not an .hrbf file (qlora fine-tunes .hrbf models; .hruf is not supported)", path); return -1; }
    uint32_t ver = rd32q(b + 4), M = rd32q(b + 8), H = rd32q(b + 12), V = rd32q(b + 16), k = rd32q(b + 20), blk = rd32q(b + 24), np = rd32q(b + 28);
    if (ver < 1 || ver > 4 || blk != 32 || k < 2 || k > 8 || M < 16 || M % 16 || V < 2 || V > 70000 || H % 32 || ((ver == 1 || ver == 3) && V > 256)) { snprintf(err, en, "unsupported .hrbf header (version %u)", ver); return -1; }
    int sel = 0; size_t pos = 32; if (ver >= 3) { if (n < 36) { snprintf(err, en, "truncated"); return -1; } sel = (int)rd32q(b + 32); pos = 36; if (sel < 1 || sel > 2) { snprintf(err, en, "bad select flag"); return -1; } }
    memset(vocab, 0, 256); tr_np = 0;
    if (ver == 2 || ver == 4) { if (np + 256 != V) { snprintf(err, en, "corrupt piece count"); return -1; } tr_pc = malloc(sizeof *tr_pc * (np + 1)); tr_pl = malloc(sizeof(int) * (np + 1)); for (uint32_t i = 0; i < np; i++) { if (pos >= (size_t)n) { snprintf(err, en, "truncated"); return -1; } int l = b[pos++]; if (pos + l > (size_t)n) { snprintf(err, en, "truncated"); return -1; } tr_pl[i] = l; tr_pc[i] = malloc(l + 1); memcpy(tr_pc[i], b + pos, l); pos += l; } tr_np = (int)np; for (int i = 0; i < 256; i++) vocab[i] = i; }
    else { memcpy(vocab, b + pos, V); pos += V; }
    int D = 2 * M; size_t nBe = (size_t)V * (D / 32), nBq = k <= 4 ? ((size_t)V * D + 1) / 2 : (size_t)V * D, nW1e = (size_t)(D / 32) * H, nW1q = k <= 4 ? ((size_t)D * H + 1) / 2 : (size_t)D * H, nW2e = (size_t)(H / 32) * V, nW2q = k <= 4 ? ((size_t)H * V + 1) / 2 : (size_t)H * V;
    size_t need = pos + 4 * (2 * (size_t)M + H + V) + (sel ? 8 * (size_t)V * M : 0) + nBe + nBq + nW1e + nW1q + nW2e + nW2q; if (need > (size_t)n) { snprintf(err, en, "the file is shorter than its header says (truncated?)"); return -1; }
    N->hruf = 0; N->k = k; N->V = V; N->M = M; N->D = D; N->H = H; N->F = 4 * M; SEL_MODE = sel; *L = make_lay(0, V, M, H); N->P = calloc(L->total, 4); float *P = N->P;
    float *a = malloc(4 * M), *bb = malloc(4 * M); memcpy(a, b + pos, 4 * M); pos += 4 * M; memcpy(bb, b + pos, 4 * M); pos += 4 * M; memcpy(P + L->b1, b + pos, 4 * H); pos += 4 * H; memcpy(P + L->b2, b + pos, 4 * V); pos += 4 * V;
    for (uint32_t m = 0; m < M; m++) { double r = hypot(a[m], bb[m]); double u = r / RMAX; if (u < 1e-6) u = 1e-6; if (u > 1 - 1e-6) u = 1 - 1e-6; P[L->rho + m] = (float)log(u / (1 - u)); P[L->th + m] = (float)atan2(bb[m], a[m]); } free(a); free(bb);
    if (sel) { float *ta = malloc(8 * (size_t)V * M), *tb = ta + (size_t)V * M; memcpy(ta, b + pos, 8 * (size_t)V * M); pos += 8 * (size_t)V * M;       /* per-token tables -> offsets Dt (and Dr) from the base oscillator */
        for (uint32_t v = 0; v < V; v++) for (uint32_t m = 0; m < M; m++) { float x = ta[(size_t)v * M + m], y = tb[(size_t)v * M + m]; P[L->Dt + (size_t)v * M + m] = atan2f(y, x) - P[L->th + m];
            if (L->Dr) { double u = hypot(x, y) / RMAX; if (u < 1e-6) u = 1e-6; if (u > 1 - 1e-6) u = 1 - 1e-6; P[L->Dr + (size_t)v * M + m] = (float)log(u / (1 - u)) - P[L->rho + m]; } } free(ta); }
    const int8_t *ex = (const int8_t *)(b + pos); const uint8_t *q = b + pos + nBe; for (int i = 0; i < (int)V; i++) for (int j = 0; j < D; j++) P[L->Bw + (size_t)i * D + j] = ql_unpack(q, (size_t)i * D + j, k) * ldexpf(1.0f, ex[(size_t)i * (D / 32) + j / 32]); pos += nBe + nBq;
    ex = (const int8_t *)(b + pos); q = b + pos + nW1e; for (int i = 0; i < D; i++) for (uint32_t j = 0; j < H; j++) P[L->W1 + (size_t)i * H + j] = ql_unpack(q, (size_t)i * H + j, k) * ldexpf(1.0f, ex[(size_t)(i / 32) * H + j]); pos += nW1e + nW1q;
    ex = (const int8_t *)(b + pos); q = b + pos + nW2e; for (uint32_t i = 0; i < H; i++) for (uint32_t j = 0; j < V; j++) P[L->W2 + (size_t)i * V + j] = ql_unpack(q, (size_t)i * V + j, k) * ldexpf(1.0f, ex[(size_t)(i / 32) * V + j]);
    free(b); return 0;
}
static void ql_merge(const float *W, const float *A, const float *B, int in, int out, int r, float s, float *tmp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < in; i++) { float *row = tmp + (size_t)i * out; memcpy(row, W + (size_t)i * out, 4 * (size_t)out); for (int rr = 0; rr < r; rr++) { float a = s * A[(size_t)i * r + rr]; const float *br = B + (size_t)rr * out; for (int j = 0; j < out; j++) row[j] += a * br[j]; } }
}
static void ql_project(const float *G, const float *A, const float *B, int in, int out, int r, float s, float *gA, float *gB) {       /* d/dA = s G B^T, d/dB = s A^T G */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < in; i++) for (int rr = 0; rr < r; rr++) gA[(size_t)i * r + rr] = s * dotf(G + (size_t)i * out, B + (size_t)rr * out, out);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int rr = 0; rr < r; rr++) { float *o = gB + (size_t)rr * out; memset(o, 0, 4 * (size_t)out); for (int i = 0; i < in; i++) { float a = s * A[(size_t)i * r + rr]; const float *g = G + (size_t)i * out; for (int j = 0; j < out; j++) o[j] += a * g[j]; } }
}
typedef struct { Th S; float *G; } QThr;
static double ql_batch(const Net *N, const Lay *L, const Q *q, QThr *th, int nth, const int *tok, const uint8_t *mk, const long *st, int nb, int T, float scale, int grad) {
    double nll = 0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nth) reduction(+ : nll) schedule(dynamic, 1)
#endif
    for (int w = 0; w < nb; w++) { int tid = omp_get_thread_num(); th[tid].S.lm = mk + st[w] + 1; nll += seq_pass(N, L, q, tok + st[w], T, grad ? th[tid].G : NULL, scale, &th[tid].S); }
    return nll;
}
typedef struct { float *p, *g, *m, *v; long n; } QP;
static void ql_adam(QP *ps, int np, float lr, long t, float clip) {
    double gn = 0; for (int i = 0; i < np; i++) for (long j = 0; j < ps[i].n; j++) gn += (double)ps[i].g[j] * ps[i].g[j]; gn = sqrt(gn); float cl = gn > clip ? (float)(clip / gn) : 1.0f; float bc1 = 1 - powf(0.9f, (float)t), bc2 = 1 - powf(0.999f, (float)t);
    for (int i = 0; i < np; i++) { QP *q = &ps[i];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long j = 0; j < q->n; j++) { float g = q->g[j] * cl; q->m[j] = 0.9f * q->m[j] + 0.1f * g; q->v[j] = 0.999f * q->v[j] + 0.001f * g * g; q->p[j] -= lr * (q->m[j] / bc1) / (sqrtf(q->v[j] / bc2) + 1e-8f); } }
}
static int cmd_qlora(int argc, char **argv) {
    const char *pos[4] = {0}; int np_ = 0, rank = 8, B = 8, T = 192, nth = 0, force = 0; long steps = 300, every = 0; float alpha = -1, lr = 1e-3f; const char *out = NULL; const char *device = "cpu"; unsigned long long seed = 1;
    for (int i = 0; i < argc; i++) { const char *a = argv[i];
        if (!strcmp(a, "--rank") && i + 1 < argc) rank = atoi(argv[++i]); else if (!strcmp(a, "--alpha") && i + 1 < argc) alpha = atof(argv[++i]); else if (!strcmp(a, "--steps") && i + 1 < argc) steps = parse_count(argv[++i]); else if (!strcmp(a, "--batch") && i + 1 < argc) B = atoi(argv[++i]);
        else if (!strcmp(a, "--seq") && i + 1 < argc) T = atoi(argv[++i]); else if (!strcmp(a, "--lr") && i + 1 < argc) lr = atof(argv[++i]); else if (!strcmp(a, "--out") && i + 1 < argc) out = argv[++i]; else if (!strcmp(a, "--seed") && i + 1 < argc) seed = atoll(argv[++i]);
        else if ((!strcmp(a, "--threads") || !strcmp(a, "--max-threads")) && i + 1 < argc) nth = atoi(argv[++i]); else if (!strcmp(a, "--every") && i + 1 < argc) every = parse_count(argv[++i]); else if (!strcmp(a, "--force")) force = 1; else if (!strcmp(a, "--device") && i + 1 < argc) device = argv[++i];
        else if (!strcmp(a, "--prompt-col") && i + 1 < argc) QL_PCOL = argv[++i]; else if (!strcmp(a, "--response-col") && i + 1 < argc) QL_RCOL = argv[++i]; else if (!strcmp(a, "--text-col") && i + 1 < argc) QL_TCOL = argv[++i];
        else if (!strcmp(a, "--newlines") && i + 1 < argc) { i++; QL_KEEPNL = !strcmp(argv[i], "keep"); } else if (a[0] != '-' && np_ < 4) pos[np_++] = a; else dief("unknown argument %s", a); }
    if (np_ < 2) dief("usage: hrwi-cli qlora BASE.hrbf DATA.(jsonl|csv|parquet) [STEPS] [--out NEW.hrbf] [--rank 8] [--alpha 16] [--lr 1e-3] [--batch 8] [--seq 192] [--every N] [--threads MAX] [--device cpu|gpu|hybrid|auto]\n       [--prompt-col NAME[,NAME2]] [--response-col NAME] [--text-col NAME] [--newlines keep|space]\n  Fine-tunes a base model into a chat model with low-rank adapters on a frozen BFP base; writes a normal .hrbf.%s", "");
    const char *base = pos[0], *data = pos[1]; if (np_ > 2) steps = parse_count(pos[2]); if (steps < 1 || rank < 1 || rank > 256 || B < 1 || B > 256 || T < 16 || T > 4096 || lr <= 0) dief("bad --steps/--rank/--batch/--seq/--lr%s", ""); if (alpha < 0) alpha = 2.0f * rank; const float sc = alpha / rank;
    if (!ql_kind(data)) dief("qlora only reads .jsonl, .csv and .parquet files (got \"%s\"). Convert your data first", data);
    Net N; Lay L; uint8_t vocab[256]; char err[300]; if (ql_load_base(base, &N, &L, vocab, err, sizeof err)) dief("%s", err); if (SEL_MODE) sel_tables(&N, &L);
    int dev_mode = !strcmp(device, "gpu") ? 1 : !strcmp(device, "hybrid") ? 2 : !strcmp(device, "auto") ? 2 : 0; int explicit_dev = strcmp(device, "auto") && dev_mode; if (!dev_mode && strcmp(device, "cpu")) dief("--device must be cpu, gpu, hybrid or auto (got \"%s\")", device);
    const int V = N.V, D = N.D, H = N.H, k = N.k; long nparam = L.total; head("qlora");
    printf("  base %s%s%s  hrbf BFP-%d, M=%d, %ld parameters, vocabulary %d%s\n", BOLD, base, RST, k, N.M, nparam, V, tr_np ? " (with pieces)" : " (bytes)");
    if (nparam > 40000000 && !force) { fprintf(stderr, "  this model has %.0fM parameters; qlora runs on the CPU and needs a full dense gradient, so it is slow above ~30M. Add --force to run anyway.\n", nparam / 1e6); return 2; }
    int byte2id[256]; for (int i = 0; i < 256; i++) byte2id[i] = -1; if (!tr_np) for (int i = 0; i < V; i++) byte2id[vocab[i]] = i; int fallback = byte2id[' '] >= 0 ? byte2id[' '] : 0;
    ExList ex = {0}; double t0 = now_s(); ql_load_data(data, &ex); if (ex.n < 2) dief("found %ld usable example(s); need at least 2", ex.n);
    int *tok = NULL; uint8_t *mk = NULL; long nt = 0, capt = 0; long *est = malloc(sizeof(long) * ex.n); long toolong = 0, minimg = 0;
    for (long e = 0; e < ex.n; e++) { for (int part = 0; part < 2; part++) { const char *s = part ? ex.v[e].resp : ex.v[e].ctx; long sl = strlen(s); if (!sl) { if (!part) est[e] = nt; continue; } int *ids = malloc(sizeof(int) * (sl + 1)); long m;
            if (tr_np) { int *tl = malloc(sizeof(int) * (sl + 1)); m = encode_tok((const uint8_t *)s, sl, ids, tl); free(tl); } else { for (long i = 0; i < sl; i++) { int id = byte2id[(uint8_t)s[i]]; ids[i] = id < 0 ? fallback : id; } m = sl; }
            if (nt + m > capt) { capt = (nt + m) * 2 + 4096; tok = realloc(tok, sizeof(int) * capt); mk = realloc(mk, capt); } if (!part) est[e] = nt; memcpy(tok + nt, ids, sizeof(int) * m); memset(mk + nt, part || ex.v[e].all ? 1 : 0, m); nt += m; free(ids); }
        if (e + 1 < ex.n) { } }
    long *eend = malloc(sizeof(long) * ex.n); for (long e = 0; e < ex.n; e++) eend[e] = e + 1 < ex.n ? est[e + 1] : nt; for (long e = 0; e < ex.n; e++) if (eend[e] - est[e] > T + 1) toolong++; (void)minimg;
    if (T + 2 > nt) T = (int)(nt - 2); long *pm = malloc(sizeof(long) * (nt + 1)); pm[0] = 0; for (long i = 0; i < nt; i++) pm[i + 1] = pm[i] + mk[i];
    long mtot = pm[nt]; printf("  data %s%s%s  %ld examples, %ld tokens (%.0f%% are response tokens), read in %.2f s\n", BOLD, data, RST, ex.n, nt, 100.0 * mtot / nt, now_s() - t0);
    if (toolong) printf("  %snote%s %ld of %ld examples are longer than the window (%d tokens): their ends are not trained. Raise --seq.\n", YEL, RST, toolong, ex.n, T + 1);
    long nv = ex.n >= 20 ? ex.n / 20 : (ex.n >= 4 ? 1 : 0); long *trs = malloc(sizeof(long) * ex.n), *vas = malloc(sizeof(long) * ex.n); long ntr = 0, nva = 0;
    for (long e = 0; e < ex.n; e++) { long s = est[e]; if (s + T + 1 > nt) s = nt - T - 1; if (pm[s + T + 1] - pm[s + 1] < 1) continue; int isv = nv && ((e * nv) / ex.n != ((e + 1) * nv) / ex.n); if (isv) vas[nva++] = s; else trs[ntr++] = s; }
    if (ntr < 1) dief("no trainable windows (no response tokens fit in --seq %d)", T); if (!nva) printf("  %snote%s too little data for a validation split; the final adapter is the last step\n", YEL, RST);
    if (nth <= 0) {
#ifdef _OPENMP
        nth = omp_get_max_threads();
#else
        nth = 1;
#endif
    } if (nth > 16) nth = 16;
#ifdef _OPENMP
    omp_set_num_threads(nth);
#else
    nth = 1;
#endif
    rs ^= seed * 0x9E3779B97F4A7C15ULL; for (int i = 0; i < 10; i++) urand();
    Q q; q.Bq = malloc(4L * V * D); q.W1q = malloc(4L * D * H); q.W2q = malloc(4L * H * V); q.a = malloc(4 * N.M); q.b = malloc(4 * N.M); q.Et = q.Rt = NULL; q.wR = 1; osc_ab(&N, &L, q.a, q.b); bfp_q(N.P + L.Bw, V, D, 1, k, q.Bq, NULL, NULL);
    float *tmp1 = malloc(4L * D * H), *tmp2 = malloc(4L * H * V); float *A1 = malloc(4L * D * rank), *B1 = calloc((size_t)rank * H, 4), *A2 = malloc(4L * H * rank), *B2 = calloc((size_t)rank * V, 4);
    for (long i = 0; i < (long)D * rank; i++) A1[i] = gauss() / sqrtf((float)D); for (long i = 0; i < (long)H * rank; i++) A2[i] = gauss() / sqrtf((float)H);
    float *W1 = N.P + L.W1, *W2 = N.P + L.W2, *b1 = N.P + L.b1, *b2 = N.P + L.b2; long nA1 = (long)D * rank, nB1 = (long)rank * H, nA2 = (long)H * rank, nB2 = (long)rank * V;
    float *gA1 = calloc(nA1, 4), *gB1 = calloc(nB1, 4), *gA2 = calloc(nA2, 4), *gB2 = calloc(nB2, 4), *gb1 = calloc(H, 4), *gb2 = calloc(V, 4);
    QP ps[6]; long sizes[6] = {nA1, nB1, nA2, nB2, H, V}; float *pp[6] = {A1, B1, A2, B2, b1, b2}, *gg[6] = {gA1, gB1, gA2, gB2, gb1, gb2}; for (int i = 0; i < 6; i++) { ps[i].p = pp[i]; ps[i].g = gg[i]; ps[i].n = sizes[i]; ps[i].m = calloc(sizes[i], 4); ps[i].v = calloc(sizes[i], 4); }
    float *best[6]; for (int i = 0; i < 6; i++) { best[i] = malloc(4 * sizes[i]); memcpy(best[i], pp[i], 4 * sizes[i]); }
    QThr *th = calloc(nth, sizeof(QThr)); for (int i = 0; i < nth; i++) { th_alloc(&th[i].S, &N, T); th[i].G = calloc(L.total, 4); }
    Gpu GP; memset(&GP, 0, sizeof GP);
    if (dev_mode) { char gm[600] = ""; int bad = gk_open(gm, sizeof gm);
        if (!bad && !gpu_check(0)) { snprintf(gm, sizeof gm, "GPU self-check failed: GPU gradients do not match the CPU path (run hrwi-cli gpucheck)"); bad = 1; }
        if (!bad && gpu_setup(&GP, &N, B, T, dev_mode == 2) < 0) { snprintf(gm, sizeof gm, "not enough GPU memory"); bad = 1; }
        if (bad) { if (explicit_dev) dief("--device %s: %s", device, gm); printf("  (auto: no usable GPU - %s; using the CPU)\n", gm); dev_mode = 0; }
        else { GPU_FWDONLY = 1; GPU_LM = mk; printf("  device: %s on %s (training steps on the GPU; validation on the CPU)\n", dev_mode == 2 ? "hybrid" : "gpu", gk_name()); } }
    printf("  adapters: rank %d, alpha %.0f on W1 and W2 (+ biases) = %ld trainable parameters (%.2f%% of the model); %d thread%s, about %.0f MB of RAM\n", rank, alpha, nA1 + nB1 + nA2 + nB2 + H + V, 100.0 * (nA1 + nB1 + nA2 + nB2 + H + V) / nparam, nth, nth > 1 ? "s" : "", (4.0 * (nparam * (2 + nth) + 2.0 * D * H + 2.0 * H * V)) / 1048576.0);
    #define QL_SYNC() do { ql_merge(W1, A1, B1, D, H, rank, sc, tmp1); bfp_q(tmp1, D, H, 0, k, q.W1q, NULL, NULL); ql_merge(W2, A2, B2, H, V, rank, sc, tmp2); bfp_q(tmp2, H, V, 0, k, q.W2q, NULL, NULL); } while (0)
    #define QL_VAL(starts, cnt, outbits, outn) do { double nl_ = 0; long mn_ = 0; for (long o_ = 0; o_ < (cnt); o_ += 32) { int nb_ = (int)(((cnt) - o_) < 32 ? ((cnt) - o_) : 32); for (int w_ = 0; w_ < nb_; w_++) mn_ += pm[(starts)[o_ + w_] + T + 1] - pm[(starts)[o_ + w_] + 1]; nl_ += ql_batch(&N, &L, &q, th, nth, tok, mk, (starts) + o_, nb_, T, 1.0f, 0); } (outn) = mn_; (outbits) = mn_ ? nl_ / mn_ / log(2.0) : 0; } while (0)
    double v0 = 0, vbest = 1e30, vlast = 0; long vn = 0; QL_SYNC(); if (nva) { QL_VAL(vas, nva, v0, vn); vbest = v0; printf("  before fine-tuning: validation %.3f bits per response token (%ld tokens in %ld windows)\n", v0, vn, nva); }
    if (every <= 0) every = steps >= 100 ? steps / 10 : 10; double ts = now_s(); long bestat = 0; double trl = 0; int trn = 0;
    for (long step = 0; step < steps; step++) {
        if (TR_STOP) { printf("\n  %sinterrupted%s at step %ld: exporting the best adapter so far\n", YEL, RST, step); break; }
        long sts[256]; long mt = 0; for (int b = 0; b < B; b++) { sts[b] = trs[(long)(urand() * ntr) % ntr]; mt += pm[sts[b] + T + 1] - pm[sts[b] + 1]; } float scale = 1.0f / (float)(mt ? mt : 1);
        for (int i = 0; i < nth; i++) memset(th[i].G, 0, 4 * L.total); double nll;
        if (dev_mode) { int sti[256]; for (int b = 0; b < B; b++) sti[b] = (int)sts[b]; GPU_SCALE = scale; nll = gpu_step(&GP, &N, &L, &q, tok, sti, th[0].G); } else nll = ql_batch(&N, &L, &q, th, nth, tok, mk, sts, B, T, scale, 1);
        float *G0 = th[0].G; for (int i = 1; i < nth; i++) { const float *Gi = th[i].G; for (long j = 0; j < (long)D * H; j++) G0[L.W1 + j] += Gi[L.W1 + j]; for (long j = 0; j < (long)H * V; j++) G0[L.W2 + j] += Gi[L.W2 + j]; for (int j = 0; j < H; j++) G0[L.b1 + j] += Gi[L.b1 + j]; for (int j = 0; j < V; j++) G0[L.b2 + j] += Gi[L.b2 + j]; }
        ql_project(G0 + L.W1, A1, B1, D, H, rank, sc, gA1, gB1); ql_project(G0 + L.W2, A2, B2, H, V, rank, sc, gA2, gB2); memcpy(gb1, G0 + L.b1, 4 * H); memcpy(gb2, G0 + L.b2, 4 * V);
        double prog = (double)step / steps, wu = fmin(1.0, (step + 1) / fmax(5.0, 0.05 * steps)); float lrt = (float)(lr * wu * (0.1 + 0.9 * 0.5 * (1 + cos(3.14159265 * prog)))); ql_adam(ps, 6, lrt, step + 1, 1.0f); QL_SYNC();
        if (!isfinite(nll)) { fprintf(stderr, "  diverged at step %ld (non-finite loss): lower --lr\n", step); return 3; } trl += nll / (mt ? mt : 1) / log(2.0); trn++;
        if ((step + 1) % every == 0 || step + 1 == steps) { char vs[64] = ""; if (nva) { QL_VAL(vas, nva, vlast, vn); if (vlast < vbest) { vbest = vlast; bestat = step + 1; for (int i = 0; i < 6; i++) memcpy(best[i], pp[i], 4 * sizes[i]); } snprintf(vs, sizeof vs, "  val %.3f%s", vlast, bestat == step + 1 ? " *" : ""); }
            else { bestat = step + 1; for (int i = 0; i < 6; i++) memcpy(best[i], pp[i], 4 * sizes[i]); }
            printf("  step %5ld/%ld  train %.3f bits/token%s   %.2f steps/s\n", step + 1, steps, trl / trn, vs, (double)(step + 1) / (now_s() - ts)); fflush(stdout); trl = 0; trn = 0; } }
    if (!bestat) { for (int i = 0; i < 6; i++) memcpy(best[i], pp[i], 4 * sizes[i]); } else for (int i = 0; i < 6; i++) memcpy(pp[i], best[i], 4 * sizes[i]);
    QL_SYNC(); double vfin = 0; long vfn = 0; if (nva) { QL_VAL(vas, nva, vfin, vfn); } long nchk = nva < 20 ? nva : 20; double vchk = 0; long vcn = 0; if (nchk) { QL_VAL(vas, nchk, vchk, vcn); }
    char outp[1300]; if (out) snprintf(outp, sizeof outp, "%s", out); else { snprintf(outp, sizeof outp, "%s", base); char *d = strrchr(outp, '.'); if (d) *d = 0; strncat(outp, "-chat.hrbf", sizeof outp - strlen(outp) - 1); }
    memcpy(W1, tmp1, 4L * D * H); memcpy(W2, tmp2, 4L * H * V); printf("  exporting merged model to %s ...\n", outp); if (export_model(outp, &N, &L, vocab) < 0) dief("export failed%s", ""); struct stat sb; stat(outp, &sb);
    if (nchk) { load_model(outp); float *lg = malloc(4 * (size_t)V); double en = 0; long ec = 0; for (long w = 0; w < nchk; w++) { model_reset(); const int *x = tok + vas[w]; for (int t = 0; t < T; t++) { model_step(x[t], lg); if (!mk[vas[w] + t + 1]) continue; int y = x[t + 1]; float mx = lg[0]; for (int v = 1; v < V; v++) if (lg[v] > mx) mx = lg[v]; double s = 0; for (int v = 0; v < V; v++) s += exp(lg[v] - mx); en += log(s) - (lg[y] - mx); ec++; } }
        double eb = ec ? en / ec / log(2.0) : 0; printf("  exported file re-read by the run engine: %.3f bits per response token (%s the trainer's %.3f on the same %ld windows)\n", eb, fabs(eb - vchk) < 0.01 ? "matches" : "DIFFERS from", vchk, nchk); free(lg); }
    printf("\n%s%sdone%s %s%s%s (%ld bytes)", GRN, BOLD, RST, BOLD, outp, RST, (long)sb.st_size); if (nva) printf("   validation %.3f -> %.3f bits per response token%s", v0, vfin, vfin < v0 ? "" : "  (not better: check the data, or try a lower --lr / more --steps)"); printf("\n  try it: hrwi-cli run %s\n", outp);
    return 0;
}


/* hrwi-cli selcheck: finite-difference test of the token-rotation gradients (--select) */
static int cmd_selcheck(void) {
    int bad = 0; for (int mode = 1; mode <= 2; mode++) { SEL_MODE = mode; free(SEL_TA); free(SEL_TB); SEL_TA = SEL_TB = NULL;
        Net N; memset(&N, 0, sizeof N); N.k = 8; N.V = 12; N.M = 16; N.D = 32; N.H = 64; N.F = 64; const int T = 14; Lay L = make_lay(0, N.V, N.M, N.H); N.P = calloc(L.total, 4);
        for (long i = 0; i < (long)N.V * N.D; i++) N.P[L.Bw + i] = 0.3f * gauss(); for (int m = 0; m < N.M; m++) { N.P[L.rho + m] = 1.5f + 0.3f * gauss(); N.P[L.th + m] = 3.0f * urand(); }
        for (long i = 0; i < (long)N.D * N.H; i++) N.P[L.W1 + i] = gauss() / sqrtf((float)N.D); for (long i = 0; i < (long)N.H * N.V; i++) N.P[L.W2 + i] = 0.5f * gauss() / sqrtf((float)N.H);
        for (long i = 0; i < (long)N.V * N.M; i++) { N.P[L.Dt + i] = 0.3f * gauss(); if (L.Dr) N.P[L.Dr + i] = 0.3f * gauss(); }
        Q q; q.Bq = malloc(4L * N.V * N.D); q.W1q = malloc(4L * N.D * N.H); q.W2q = malloc(4L * N.H * N.V); q.a = malloc(4 * N.M); q.b = malloc(4 * N.M); q.Et = q.Rt = NULL; q.wR = 1;
        int x[T + 1]; for (int i = 0; i <= T; i++) x[i] = (int)(urand() * N.V) % N.V; Th S; th_alloc(&S, &N, T); float *g = calloc(L.total, 4);
        refresh_q(&N, &L, &q); seq_pass(&N, &L, &q, x, T, g, 1.0f, &S);
        double worst = 0; const char *nm[2] = {"theta", "decay"};
        for (int which = 0; which < (L.Dr ? 2 : 1); which++) for (int trial = 0; trial < 8; trial++) { long idx = (which ? L.Dr : L.Dt) + (long)x[1 + trial % T] * N.M + (trial * 5) % N.M; float sv = N.P[idx]; double eps = 1e-3;
            N.P[idx] = sv + eps; refresh_q(&N, &L, &q); double lp = seq_pass(&N, &L, &q, x, T, NULL, 1.0f, &S); N.P[idx] = sv - eps; refresh_q(&N, &L, &q); double lm = seq_pass(&N, &L, &q, x, T, NULL, 1.0f, &S); N.P[idx] = sv; double fd = (lp - lm) / (2 * eps), an = g[idx];
            double err = fabs(fd - an) / (fmax(fabs(fd), fabs(an)) + 5e-3); if (err > worst) worst = err; (void)nm; if (getenv("SELV")) printf("    %s idx %ld  analytic %.5f  numeric %.5f\n", nm[which], idx, an, fd); }
        printf("  --select %s: worst relative error between analytic and finite-difference gradients %.1e %s\n", mode == 1 ? "theta" : "both", worst, worst < 3e-2 ? "OK" : "BAD"); if (worst >= 3e-2) bad = 1; }
    SEL_MODE = 0; return bad;
}

/* ------------------------------------------------------------------ mcp: Model Context Protocol server over stdio (newline-delimited JSON-RPC 2.0) */
static int mcp_id(const char *line, char *o, size_t cap) {                /* raw value of the top-level "id" (number or string), copied as it is */
    const char *p = strstr(line, "\"id\""); if (!p) return 0; p += 4; while (*p == ' ' || *p == ':' || *p == '\t') p++; size_t n = 0;
    if (*p == '"') { o[n++] = *p++; while (*p && n + 3 < cap) { if (*p == '\\' && p[1]) { o[n++] = *p++; } else if (*p == '"') break; o[n++] = *p++; } o[n++] = '"'; }
    else while ((isdigit((unsigned char)*p) || *p == '-') && n + 2 < cap) o[n++] = *p++;
    o[n] = 0; return n > 0;
}
static void mcp_send(const char *s) { fputs(s, stdout); fputc('\n', stdout); fflush(stdout); }
static int cmd_mcp(int argc, char **argv) {
    argc = tools_strip(argc, argv); if (TOOLS_MASK) { TOOLS_NOTTY_OK = -1; }
    const char *path = NULL; Gen g = {0.5f, 20, 160, 0};
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "-t") && i + 1 < argc) g.temp = atof(argv[++i]); else if (!strcmp(argv[i], "-k") && i + 1 < argc) g.topk = atoi(argv[++i]); else if (!strcmp(argv[i], "-n") && i + 1 < argc) g.maxn = atoi(argv[++i]);
        else if (argv[i][0] != '-' && !path) path = argv[i]; else dief("usage: hrwi-cli mcp MODEL [-t T] [-k K] [-n N] [--tools yes:[...]]  (speaks MCP over stdin/stdout)");
    }
    if (!path) dief("usage: hrwi-cli mcp MODEL [-t T] [-k K] [-n N] [--tools yes:[...]]  (speaks MCP over stdin/stdout)");
    load_model(path); if (g.maxn > 1000) g.maxn = 1000;
    fprintf(stderr, "hrwi-cli mcp: serving %s (%ld parameters) on stdin/stdout\n", INFO.name, INFO.p_total);
    char *line = NULL; size_t cap = 0; ssize_t len; char *resp = malloc(60000), *esc = malloc(30000), *out = malloc(9000), *prompt = malloc(9100), method[128], id[256], nm[400];
    while ((len = getline(&line, &cap, stdin)) > 0) {
        if (len < 3 || line[0] == '\n') continue;
        if (!strchr(line, '{')) { mcp_send("{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32700,\"message\":\"parse error\"}}"); continue; }
        int has_id = mcp_id(line, id, sizeof id); if (!json_str(line, "method", 0, method, sizeof method)) continue;      /* a response from the client: nothing to do */
        if (!strcmp(method, "initialize")) {
            char ver[64] = "2024-11-05"; json_str(line, "protocolVersion", 0, ver, sizeof ver); char ev[128]; jesc(ver, ev, sizeof ev);
            snprintf(resp, 60000, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"protocolVersion\":\"%s\",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"hrwi-cli\",\"version\":\"1.0\"},\"instructions\":\"A small HRWI language model. Use the generate tool to continue or answer a prompt; it is small, so keep prompts short.\"}}", has_id ? id : "null", ev); mcp_send(resp); }
        else if (!strcmp(method, "ping")) { if (has_id) { snprintf(resp, 60000, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{}}", id); mcp_send(resp); } }
        else if (!strcmp(method, "tools/list")) {
            snprintf(resp, 60000, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"tools\":["
                "{\"name\":\"generate\",\"description\":\"Ask the HRWI model for a reply (chat style, \\\"U: ..\\\\nB:\\\") or, with raw=true, a plain text continuation.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"prompt\":{\"type\":\"string\",\"description\":\"the text to answer or continue\"},\"max_tokens\":{\"type\":\"integer\",\"description\":\"most new tokens (default %d, at most 1000)\"},\"temperature\":{\"type\":\"number\",\"description\":\"sampling temperature (default %.2f)\"},\"top_k\":{\"type\":\"integer\",\"description\":\"sample from the K likeliest tokens (default %d)\"},\"raw\":{\"type\":\"boolean\",\"description\":\"plain continuation instead of a chat reply\"}},\"required\":[\"prompt\"]}},"
                "{\"name\":\"model_info\",\"description\":\"Name, format, parameter count and size of the loaded model.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}]}}", has_id ? id : "null", g.maxn, g.temp, g.topk); mcp_send(resp); }
        else if (!strcmp(method, "tools/call")) {
            char tool[64] = ""; json_str(line, "name", 0, tool, sizeof tool); int err = 0;
            if (!strcmp(tool, "model_info")) { jesc(INFO.name, nm, sizeof nm); snprintf(out, 9000, "%s [%s], %ld parameters, %.2f bits per weight, %ld bytes, vocabulary %d", INFO.name, INFO.format, INFO.p_total, INFO.bits_per_weight, (long)INFO.file_bytes, V); }
            else if (!strcmp(tool, "generate")) {
                if (!json_str(line, "prompt", 0, prompt, 9000)) { snprintf(out, 9000, "missing required argument: prompt"); err = 1; }
                else { Gen gg = g; double v; if (json_num(line, "max_tokens", &v) && v > 0) gg.maxn = v > 1000 ? 1000 : (int)v; if (json_num(line, "temperature", &v)) gg.temp = (float)v; if (json_num(line, "top_k", &v) && v >= 1) gg.topk = (int)v;
                    if (strstr(line, "\"raw\":true") || strstr(line, "\"raw\": true")) gg.raw = 1; int nt = 0; gen_reply(prompt, out, 8192, &gg, &nt); memmove(out, ltrim(out), strlen(ltrim(out)) + 1); } }
            else { snprintf(out, 9000, "unknown tool: %s", tool); err = 1; }
            jesc(out, esc, 30000); snprintf(resp, 60000, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"%s\"}],\"isError\":%s}}", has_id ? id : "null", esc, err ? "true" : "false"); mcp_send(resp); }
        else if (has_id) { snprintf(resp, 60000, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"error\":{\"code\":-32601,\"message\":\"method not found\"}}", id); mcp_send(resp); }
    }
    free(line); free(resp); free(esc); free(out); free(prompt); return 0;
}
/* ------------------------------------------------------------------ squish: join two .hrbf models into one (oscillator channels and hidden units appended, block-diagonal, outputs summed) */
typedef struct { Net N; Lay L; uint8_t vocab[256]; int np; uint8_t **pc; int *pl; int map_len; int *map; } SqM;
static int sq_load(const char *path, SqM *m) {
    char err[300]; memset(m, 0, sizeof *m); SEL_MODE = 0; tr_np = 0; tr_pc = NULL; tr_pl = NULL;
    if (ql_load_base(path, &m->N, &m->L, m->vocab, err, sizeof err)) dief("%s", err);
    if (SEL_MODE) dief("%s is a --select model; squish only joins plain .hrbf models", path);
    m->np = tr_np; m->pc = tr_pc; m->pl = tr_pl; return 0;
}
static const uint8_t *sq_tok(const SqM *m, int id, int *len, uint8_t *tmp) { if (m->np) { if (id < 256) { tmp[0] = (uint8_t)id; *len = 1; return tmp; } *len = m->pl[id - 256]; return m->pc[id - 256]; } tmp[0] = m->vocab[id]; *len = 1; return tmp; }
static int cmd_squish(int argc, char **argv) {
    const char *pa = NULL, *pb = NULL, *out = "squished.hrbf";
    for (int i = 0; i < argc; i++) { if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i]; else if (argv[i][0] != '-' && !pa) pa = argv[i]; else if (argv[i][0] != '-' && !pb) pb = argv[i]; else dief("unknown argument %s", argv[i]); }
    if (!pa || !pb) dief("usage: hrwi-cli squish A.hrbf B.hrbf [--out C.hrbf]   (the model with the larger vocabulary sets the vocabulary; on a tie, A does)");
    SqM *X = calloc(2, sizeof(SqM)); sq_load(pa, &X[0]); sq_load(pb, &X[1]);
    int w = X[1].N.V > X[0].N.V ? 1 : 0; SqM *W = &X[w]; int Vw = W->N.V;
    /* token string -> winner id */
    size_t hs = 1; while (hs < (size_t)Vw * 2 + 2) hs <<= 1; int *tab = malloc(4 * hs); for (size_t i = 0; i < hs; i++) tab[i] = -1;
    for (int i = 0; i < Vw; i++) { uint8_t t[1]; int l; const uint8_t *p = sq_tok(W, i, &l, t); size_t h = hash_b(p, l) & (hs - 1); while (tab[h] >= 0) h = (h + 1) & (hs - 1); tab[h] = i; }
    int dropped[2] = {0, 0};
    for (int q = 0; q < 2; q++) { SqM *m = &X[q]; m->map = malloc(4 * m->N.V); m->map_len = m->N.V;
        for (int i = 0; i < m->N.V; i++) { if (m == W) { m->map[i] = i; continue; } uint8_t t[1]; int l; const uint8_t *p = sq_tok(m, i, &l, t); int found = -1; size_t h = hash_b(p, l) & (hs - 1);
            while (tab[h] >= 0) { int c = tab[h]; uint8_t t2[1]; int l2; const uint8_t *p2 = sq_tok(W, c, &l2, t2); if (l2 == l && !memcmp(p, p2, l)) { found = c; break; } h = (h + 1) & (hs - 1); }
            m->map[i] = found; if (found < 0) dropped[q]++; } }
    int M1 = X[0].N.M, M2 = X[1].N.M, H1 = X[0].N.H, H2 = X[1].N.H, M = M1 + M2, H = H1 + H2, D = 2 * M, k = X[0].N.k > X[1].N.k ? X[0].N.k : X[1].N.k;
    Net J; memset(&J, 0, sizeof J); J.hruf = 0; J.k = k; J.V = Vw; J.M = M; J.D = D; J.H = H; J.F = 4 * M; Lay L = make_lay(0, Vw, M, H); J.P = calloc(L.total, 4); float *P = J.P;
    int Mo[2] = {0, M1}, Ho[2] = {0, H1};
    for (int q = 0; q < 2; q++) { SqM *m = &X[q]; const float *Q = m->N.P; const Lay *l = &m->L; int Mq = m->N.M, Dq = m->N.D, Hq = m->N.H, Vq = m->N.V, mo = Mo[q], ho = Ho[q];
        for (int j = 0; j < Mq; j++) { P[L.rho + mo + j] = Q[l->rho + j]; P[L.th + mo + j] = Q[l->th + j]; }
        for (int x = 0; x < Vq; x++) { int wv = m->map[x]; if (wv < 0) continue; for (int j = 0; j < Mq; j++) { P[L.Bw + (size_t)wv * D + mo + j] = Q[l->Bw + (size_t)x * Dq + j]; P[L.Bw + (size_t)wv * D + M + mo + j] = Q[l->Bw + (size_t)x * Dq + Mq + j]; } P[L.b2 + wv] += Q[l->b2 + x]; }
        for (int i = 0; i < Dq; i++) { int ji = i < Mq ? mo + i : M + mo + (i - Mq); memcpy(P + L.W1 + (size_t)ji * H + ho, Q + l->W1 + (size_t)i * Hq, 4 * (size_t)Hq); }
        for (int h = 0; h < Hq; h++) { P[L.b1 + ho + h] = Q[l->b1 + h]; for (int x = 0; x < Vq; x++) { int wv = m->map[x]; if (wv >= 0) P[L.W2 + (size_t)(ho + h) * Vw + wv] = Q[l->W2 + (size_t)h * Vq + x]; } } }
    tr_np = W->np; tr_pc = W->pc; tr_pl = W->pl; SEL_MODE = 0; long bytes = export_model(out, &J, &L, W->vocab); if (bytes < 0) return 1;
    long p1 = (long)X[0].N.D * X[0].N.H * 2, p2 = (long)X[1].N.D * X[1].N.H * 2; (void)p1; (void)p2;
    printf("  squished %s (M=%d, H=%d, V=%d) + %s (M=%d, H=%d, V=%d)\n", pa, M1, H1, X[0].N.V, pb, M2, H2, X[1].N.V);
    printf("  vocabulary from %s (%d tokens); tokens the other model had that the winner lacks: %d (dropped); tokens it lacks: %d\n", w ? pb : pa, Vw, dropped[1 - w], Vw - (X[1 - w].N.V - dropped[1 - w]));
    printf("  result: M=%d  H=%d  V=%d  BFP-%d  ->  %s (%ld bytes)\n  outputs are the SUM of both models' scores, so expect a blend until you fine-tune it (qlora)\n", M, H, Vw, k, out, bytes); return 0;
}
static int cmd_client(int argc, char **argv) {
    const char *host = "127.0.0.1", *key = NULL, *msg = NULL, *once = NULL, *path = "/v1/chat/completions", *model = NULL, *system = NULL; int port = 0, loop = -1, raw = 0;
    for (int i = 0; i < argc; i++) { const char *a = argv[i];
        if (!strcmp(a, "--host") && i + 1 < argc) host = argv[++i]; else if (!strcmp(a, "--key") && i + 1 < argc) key = argv[++i]; else if (!strcmp(a, "--message") && i + 1 < argc) msg = argv[++i];
        else if (!strcmp(a, "--once") && i + 1 < argc) once = argv[++i]; else if (!strcmp(a, "--loop") && i + 1 < argc) loop = truthy(argv[++i]); else if (!strcmp(a, "--path") && i + 1 < argc) path = argv[++i];
        else if (!strcmp(a, "--model") && i + 1 < argc) model = argv[++i]; else if (!strcmp(a, "--system") && i + 1 < argc) system = argv[++i]; else if (!strcmp(a, "--raw")) raw = 1;
        else if (a[0] != '-' && !port && atoi(a) > 0) port = atoi(a); else die("unknown argument %s", a); }
    if (port <= 0 || port > 65535) die("usage: hrwi-cli client PORT [--host ADDR] [--key KEY] [--message JSON] [--loop true|false] [--once TEXT] [--model NAME] [--system TEXT] [--path /v1/chat/completions] [--raw]%s", "");
    if (!strncmp(host, "https://", 8)) die("this client speaks plain http only (no TLS): %s", host); if (!strncmp(host, "http://", 7)) host += 7;
    if (loop < 0) loop = !(msg || once); if (!loop && !msg && !once) die("nothing to send: give --once TEXT, --message JSON or --loop true%s", "");
    static char hist[64][4096]; static int hrole[64]; int nh = 0; static char body[300000], esc[12000], reply[8192]; int rc = 0;
    for (int round = 0;; round++) {
        char line[4096]; const char *text = NULL;
        if (round == 0 && msg) {
            if (strstr(msg, "\"messages\"") || strstr(msg, "\"prompt\"")) snprintf(body, sizeof body, "%s", msg); else if (strstr(msg, "\"content\"")) snprintf(body, sizeof body, "{\"messages\":[%s]}", msg); else die("--message must be a JSON object containing \"messages\" (or a single message with \"content\")%s", "");
        } else {
            if (round == 0 && once) text = once; else { if (!loop) break; if (isatty(0)) { fputs("you> ", stderr); fflush(stderr); } if (!fgets(line, sizeof line, stdin)) break; line[strcspn(line, "\r\n")] = 0; if (!line[0]) continue; if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) break; if (!strcmp(line, "/reset")) { nh = 0; continue; } text = line; }
            if (nh >= 60) { memmove(hist[0], hist[2], sizeof hist[0] * (nh - 2)); memmove(hrole, hrole + 2, sizeof(int) * (nh - 2)); nh -= 2; } snprintf(hist[nh], sizeof hist[0], "%s", text); hrole[nh++] = 1;
            size_t n = 0; n += snprintf(body + n, sizeof body - n, "{"); if (model) { jesc(model, esc, sizeof esc); n += snprintf(body + n, sizeof body - n, "\"model\":\"%s\",", esc); } n += snprintf(body + n, sizeof body - n, "\"messages\":[");
            if (system) { jesc(system, esc, sizeof esc); n += snprintf(body + n, sizeof body - n, "{\"role\":\"system\",\"content\":\"%s\"},", esc); }
            for (int i = 0; i < nh; i++) { jesc(hist[i], esc, sizeof esc); n += snprintf(body + n, sizeof body - n, "%s{\"role\":\"%s\",\"content\":\"%s\"}", i ? "," : "", hrole[i] ? "user" : "assistant", esc); if (n > sizeof body - 20000) break; } snprintf(body + n, sizeof body - n, "]}");
        }
        int st = 0; char *resp = http_post(host, port, path, key, body, &st); if (!resp) return 1;
        if (st != 200) { fprintf(stderr, "HTTP %d: %s\n", st, resp); free(resp); rc = 1; if (!loop) break; if (nh) nh--; continue; }
        if (raw) puts(resp);
        else if (json_str(resp, "content", 0, reply, sizeof reply) || json_str(resp, "text", 0, reply, sizeof reply)) puts(reply); else puts(resp);
        if (!raw && !text) { /* --message one-shot: nothing to keep */ } else if (json_str(resp, "content", 0, reply, sizeof reply) || json_str(resp, "text", 0, reply, sizeof reply)) { snprintf(hist[nh], sizeof hist[0], "%s", reply); hrole[nh++] = 0; }
        free(resp); fflush(stdout); if (round == 0 && msg && !loop) break; if (!loop) break;
    }
    return rc;
}

/* ------------------------------------------------------------------ main */
static int dispatch(int argc, char **argv) {          /* argv[0] = program, argv[1] = command: the one path used by the command line and by the interactive shell */
    if (argc < 2 || !strcmp(argv[1], "help") || !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")) { print_help(); return argc < 2 ? 1 : 0; }
    if (!strcmp(argv[1], "run")) return cmd_run(argc - 2, argv + 2);
    if (!strcmp(argv[1], "list")) return cmd_list(argc - 2, argv + 2, argv[0]);
    if (!strcmp(argv[1], "server")) return cmd_server(argc - 2, argv + 2);
    if (!strcmp(argv[1], "measure")) return cmd_measure(argc - 2, argv + 2);
    if (!strcmp(argv[1], "gpucheck")) return cmd_gpucheck();
    if (!strcmp(argv[1], "web")) return cmd_web(argc - 2, argv + 2);
    if (!strcmp(argv[1], "train")) return cmd_train(argc - 2, argv + 2);
    if (!strcmp(argv[1], "qlora")) return cmd_qlora(argc - 2, argv + 2);
    if (!strcmp(argv[1], "selcheck")) return cmd_selcheck();
    if (!strcmp(argv[1], "tool")) return cmd_tool(argc - 2, argv + 2);
    if (!strcmp(argv[1], "tokenize")) return cmd_tokenize(argc - 2, argv + 2);
    if (!strcmp(argv[1], "ctrain")) return cmd_ctrain(argc - 2, argv + 2);
    if (!strcmp(argv[1], "client")) return cmd_client(argc - 2, argv + 2);
    if (!strcmp(argv[1], "mcp")) return cmd_mcp(argc - 2, argv + 2);
    if (!strcmp(argv[1], "squish")) return cmd_squish(argc - 2, argv + 2);
    return cmd_run(argc - 1, argv + 1);                    /* old style: hrwi-cli MODEL [options] */
}
/* ------------------------------------------------------------------ interactive shell: `hrwi-cli` with no command */
static void banner(void) {
    static const char *g[5][4] = {
        {"\xe2\x96\x88    \xe2\x96\x88", "\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88 ", "\xe2\x96\x88    \xe2\x96\x88", "\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88"},
        {"\xe2\x96\x88    \xe2\x96\x88", "\xe2\x96\x88    \xe2\x96\x88", "\xe2\x96\x88    \xe2\x96\x88", "  \xe2\x96\x88\xe2\x96\x88  "},
        {"\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88", "\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88 ", "\xe2\x96\x88 \xe2\x96\x88\xe2\x96\x88 \xe2\x96\x88", "  \xe2\x96\x88\xe2\x96\x88  "},
        {"\xe2\x96\x88    \xe2\x96\x88", "\xe2\x96\x88   \xe2\x96\x88 ", "\xe2\x96\x88\xe2\x96\x88  \xe2\x96\x88\xe2\x96\x88", "  \xe2\x96\x88\xe2\x96\x88  "},
        {"\xe2\x96\x88    \xe2\x96\x88", "\xe2\x96\x88    \xe2\x96\x88", "\xe2\x96\x88    \xe2\x96\x88", "\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88"}};
    static const char *a[5][4] = {{"#    #", "##### ", "#    #", "######"}, {"#    #", "#    #", "#    #", "  ##  "}, {"######", "##### ", "# ## #", "  ##  "}, {"#    #", "#   # ", "##  ##", "  ##  "}, {"#    #", "#    #", "#    #", "######"}};
    static const char *col[5] = {"\033[38;5;51m", "\033[38;5;45m", "\033[38;5;39m", "\033[38;5;33m", "\033[38;5;27m"};
    printf("\n"); for (int r = 0; r < 5; r++) { printf("  %s", sty(col[r])); for (int l = 0; l < 4; l++) printf("%s%s", UI_UTF8 ? g[r][l] : a[r][l], l < 3 ? "   " : ""); printf("%s\n", RST); }
    printf("\n  %sWelcome to HRWI!%s Type %s`help`%s for commands.\n\n", BOLD, RST, CYN, RST);
}
static int split_line(char *s, char **out, int max) {      /* shell-like words: 'single', "double" quotes and backslash */
    int n = 0; char *w = s;
    while (*s) { while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++; if (!*s) break; if (n >= max - 1) break; out[n++] = w; char q = 0;
        while (*s && (q || !(*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r'))) { if (q) { if (*s == q) { q = 0; s++; } else *w++ = *s++; } else if (*s == '\'' || *s == '"') q = *s++; else if (*s == '\\' && s[1]) { s++; *w++ = *s++; } else *w++ = *s++; }
        if (*s) s++; *w++ = 0; }
    out[n] = NULL; return n;
}
static int shell_loop(const char *prog) {
    banner(); signal(SIGINT, SIG_IGN); char line[8192]; int last = 0;
    for (;;) {
        printf("%s%s>%s ", sty("\033[1m"), last ? sty("\033[38;5;203m") : sty("\033[38;5;51m"), RST); fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) { printf("\n"); break; }
        char *w[128]; int n = split_line(line, w + 1, 126); if (n == 0) continue; w[0] = (char *)prog; int off = (n > 1 && !strcmp(w[1], "hrwi-cli")) ? 1 : 0; n -= off; char **av = w + off; av[0] = (char *)prog;
        if (!strcmp(av[1], "exit") || !strcmp(av[1], "quit") || !strcmp(av[1], "q")) break;
        if (!strcmp(av[1], "clear")) { printf("\033[2J\033[H"); continue; }
        if (!strcmp(av[1], "cd")) { const char *d = n > 1 ? av[2] : getenv("HOME"); if (!d || chdir(d)) printf("  cannot cd to %s\n", d ? d : "(no HOME)"); else { char cw[1024]; if (getcwd(cw, sizeof cw)) printf("  %s%s%s\n", GRY, cw, RST); } continue; }
        if (!strcmp(av[1], "pwd")) { char cw[1024]; if (getcwd(cw, sizeof cw)) printf("  %s\n", cw); continue; }
        fflush(stdout); fflush(stderr); pid_t pid = fork();
        if (pid < 0) { perror("fork"); continue; }
        if (pid == 0) { signal(SIGINT, SIG_DFL); int rc = dispatch(n + 1, av); fflush(stdout); fflush(stderr); _exit(rc); }       /* each command runs in its own process: a failure or exit() in it never closes the shell */
        int st = 0; waitpid(pid, &st, 0); last = WIFEXITED(st) ? WEXITSTATUS(st) != 0 : 1; if (WIFSIGNALED(st)) printf("\n  %sstopped (signal %d)%s\n", YEL, WTERMSIG(st), RST);
    }
    return 0;
}
int main(int argc, char **argv) {
    ui_init(&argc, argv);
    if (argc < 2 && isatty(0)) return shell_loop(argv[0]);
    return dispatch(argc, argv);
}
