/* suite_rec.c: which files does a test look at?  Preloaded into a test process (LD_PRELOAD, so its children and the C++ libraries are seen too), it writes one line for
 * every new (kind, path) into the file named by SUITE_REC or given to suite_rec_start(): R read, W written, S asked for (stat, access), D listed, N asked for and not there.
 * Left out: the system's own folders, installed packages, and what begins with a part of SUITE_REC_SKIP (a:b:c; the Python's own folders). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pthread.h>
#define NEXT(name) static __typeof__(name) *next; if (!next) next = (__typeof__(name) *)dlsym(RTLD_NEXT, #name)
extern int __xstat(int, const char *, struct stat *), __xstat64(int, const char *, struct stat64 *), __lxstat(int, const char *, struct stat *), __lxstat64(int, const char *, struct stat64 *);
extern int __fxstatat(int, int, const char *, struct stat *, int), __fxstatat64(int, int, const char *, struct stat64 *, int);
extern int __open_2(const char *, int), __open64_2(const char *, int), __openat_2(int, const char *, int), __openat64_2(int, const char *, int);
static int logfd = -1;
static char skip[4096];
static int system_file(const char *p) {
    static const char *no[] = {"/proc/", "/sys/", "/dev/", "/usr/", "/lib/", "/lib64/", "/etc/", "/bin/", "/run/", "/var/", 0};
    for (int i = 0; no[i]; i++) if (!strncmp(p, no[i], strlen(no[i]))) return 1;
    if (strstr(p, "/site-packages/")) return 1;
    for (const char *s = skip; *s;) { const char *e = strchrnul(s, ':'); if (e > s && !strncmp(p, s, e - s) && p[e - s] == '/') return 1; s = *e ? e + 1 : e; }
    return 0;
}
static __thread int busy, quiet;
static uint64_t seen[1 << 17];
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static int real_open(const char *p, int f, mode_t m) { static int (*o)(const char *, int, ...); if (!o) o = (int (*)(const char *, int, ...))dlsym(RTLD_NEXT, "open64"); return o(p, f, m); }
void suite_rec_start(const char *path) {
    if (logfd >= 0) close(logfd);
    memset(seen, 0, sizeof seen);
    int fd = real_open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd >= 0 && fd < 200) { int up = fcntl(fd, F_DUPFD_CLOEXEC, 200); if (up >= 0) { close(fd); fd = up; } }
    logfd = fd;
}
void suite_rec_quiet(int on) { quiet += on ? 1 : -1; }          /* a listing by the import machinery or by pytest's own collecting is no question of the test */
__attribute__((constructor)) static void begin(void) { const char *k = getenv("SUITE_REC_SKIP"), *p = getenv("SUITE_REC"); if (k) snprintf(skip, sizeof skip, "%s", k); if (p && *p) suite_rec_start(p); }
static void note(char kind, int dirfd, const char *path) {
    if (logfd < 0 || busy || !path || !*path) return;
    if (quiet && kind != 'R' && kind != 'W') return;
    busy = 1;
    int e = errno; char buf[8300], dir[4100]; int n;
    if (path[0] == '/') n = snprintf(buf + 2, 8200, "%s", path);
    else {
        dir[0] = 0;
        if (dirfd == AT_FDCWD) { if (!getcwd(dir, sizeof dir)) dir[0] = 0; }
        else { char l[64]; snprintf(l, sizeof l, "/proc/self/fd/%d", dirfd); ssize_t k = readlink(l, dir, sizeof dir - 1); dir[k > 0 ? k : 0] = 0; }
        n = snprintf(buf + 2, 8200, "%s/%s", dir, path);
    }
    if (n > 0 && n < 8190 && buf[2] == '/' && !system_file(buf + 2)) {
        uint64_t h = 1469598103934665603ULL ^ (unsigned char)kind; h *= 1099511628211ULL;
        for (char *c = buf + 2; *c; c++) { h ^= (unsigned char)*c; h *= 1099511628211ULL; }
        if (!h) h = 1;
        int new_ = 0;
        pthread_mutex_lock(&mu);
        for (unsigned i = h & 0x1ffff, k = 0; k < 64; i = (i + 1) & 0x1ffff, k++) { if (seen[i] == h) break; if (!seen[i]) { seen[i] = h; new_ = 1; break; } if (k == 63) new_ = 1; }
        pthread_mutex_unlock(&mu);
        if (new_) { buf[0] = kind; buf[1] = '\t'; buf[n + 2] = '\n'; ssize_t w = write(logfd, buf, n + 3); (void)w; }
    }
    errno = e; busy = 0;
}
#define OPENED(fd, flags, dirfd, p) note((fd) < 0 ? 'N' : ((flags) & O_DIRECTORY) ? 'S' : ((flags) & (O_WRONLY | O_RDWR | O_CREAT)) ? 'W' : 'R', dirfd, p)
#define MODE mode_t m = 0; if (flags & (O_CREAT | O_TMPFILE)) { va_list a; va_start(a, flags); m = va_arg(a, mode_t); va_end(a); }
int open(const char *p, int flags, ...) { MODE NEXT(open); int r = next(p, flags, m); OPENED(r, flags, AT_FDCWD, p); return r; }
int open64(const char *p, int flags, ...) { MODE NEXT(open64); int r = next(p, flags, m); OPENED(r, flags, AT_FDCWD, p); return r; }
int openat(int d, const char *p, int flags, ...) { MODE NEXT(openat); int r = next(d, p, flags, m); OPENED(r, flags, d, p); return r; }
int openat64(int d, const char *p, int flags, ...) { MODE NEXT(openat64); int r = next(d, p, flags, m); OPENED(r, flags, d, p); return r; }
FILE *fopen(const char *p, const char *mode) { NEXT(fopen); FILE *r = next(p, mode); note(!r ? 'N' : strpbrk(mode, "wa+") ? 'W' : 'R', AT_FDCWD, p); return r; }
FILE *fopen64(const char *p, const char *mode) { NEXT(fopen64); FILE *r = next(p, mode); note(!r ? 'N' : strpbrk(mode, "wa+") ? 'W' : 'R', AT_FDCWD, p); return r; }
DIR *opendir(const char *p) { NEXT(opendir); DIR *r = next(p); note(r ? 'D' : 'N', AT_FDCWD, p); return r; }
int stat(const char *p, struct stat *s) { NEXT(stat); int r = next(p, s); note(r ? 'N' : 'S', AT_FDCWD, p); return r; }
int stat64(const char *p, struct stat64 *s) { NEXT(stat64); int r = next(p, s); note(r ? 'N' : 'S', AT_FDCWD, p); return r; }
int lstat(const char *p, struct stat *s) { NEXT(lstat); int r = next(p, s); note(r ? 'N' : 'S', AT_FDCWD, p); return r; }
int lstat64(const char *p, struct stat64 *s) { NEXT(lstat64); int r = next(p, s); note(r ? 'N' : 'S', AT_FDCWD, p); return r; }
int fstatat(int d, const char *p, struct stat *s, int f) { NEXT(fstatat); int r = next(d, p, s, f); note(r ? 'N' : 'S', d, p); return r; }
int fstatat64(int d, const char *p, struct stat64 *s, int f) { NEXT(fstatat64); int r = next(d, p, s, f); note(r ? 'N' : 'S', d, p); return r; }
int statx(int d, const char *restrict p, int f, unsigned mask, struct statx *restrict s) { NEXT(statx); int r = next(d, p, f, mask, s); note(r ? 'N' : 'S', d, p); return r; }
int access(const char *p, int m) { NEXT(access); int r = next(p, m); note(r ? 'N' : 'S', AT_FDCWD, p); return r; }
int faccessat(int d, const char *p, int m, int f) { NEXT(faccessat); int r = next(d, p, m, f); note(r ? 'N' : 'S', d, p); return r; }
/* the same questions as programs built against an older libc ask them (conda's python) */
int __xstat(int v, const char *p, struct stat *s) { NEXT(__xstat); int r = next(v, p, s); note(r ? 'N' : 'S', AT_FDCWD, p); return r; }
int __xstat64(int v, const char *p, struct stat64 *s) { NEXT(__xstat64); int r = next(v, p, s); note(r ? 'N' : 'S', AT_FDCWD, p); return r; }
int __lxstat(int v, const char *p, struct stat *s) { NEXT(__lxstat); int r = next(v, p, s); note(r ? 'N' : 'S', AT_FDCWD, p); return r; }
int __lxstat64(int v, const char *p, struct stat64 *s) { NEXT(__lxstat64); int r = next(v, p, s); note(r ? 'N' : 'S', AT_FDCWD, p); return r; }
int __fxstatat(int v, int d, const char *p, struct stat *s, int f) { NEXT(__fxstatat); int r = next(v, d, p, s, f); note(r ? 'N' : 'S', d, p); return r; }
int __fxstatat64(int v, int d, const char *p, struct stat64 *s, int f) { NEXT(__fxstatat64); int r = next(v, d, p, s, f); note(r ? 'N' : 'S', d, p); return r; }
int __open64_2(const char *p, int flags) { NEXT(__open64_2); int r = next(p, flags); OPENED(r, flags, AT_FDCWD, p); return r; }
int __open_2(const char *p, int flags) { NEXT(__open_2); int r = next(p, flags); OPENED(r, flags, AT_FDCWD, p); return r; }
int __openat64_2(int d, const char *p, int flags) { NEXT(__openat64_2); int r = next(d, p, flags); OPENED(r, flags, d, p); return r; }
int __openat_2(int d, const char *p, int flags) { NEXT(__openat_2); int r = next(d, p, flags); OPENED(r, flags, d, p); return r; }
