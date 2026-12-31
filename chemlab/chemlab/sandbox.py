"""Agent sandbox without root: Landlock (file and exec allowlist) + seccomp (no signals, no ptrace, no socket but the lab's).

Containers need root (or the docker group) and unprivileged user namespaces are often blocked, so the sandbox uses the two
kernel features an unprivileged process may apply to itself:

* Landlock (ABI >= 3, Linux 6.2 or newer with Landlock enabled; TCP rules need ABI 4, Linux 6.7): the shell may read /etc,
  execute only an allowlist of shell tools plus the chemlab client, and write only inside its work directory.  Of /usr it may
  list the folders, but read only the allowed tools, the libraries they are linked with and their data (locales, time zones,
  terminals): the dynamic loader starts any program it can read (``ld-linux-x86-64.so.2 /usr/bin/python3``), so no other
  program may be readable.  Everything else - the Chemistry-Sim source, the contracts, the evaluator data, the home directory, /proc,
  /tmp - is invisible ("Permission denied").  TCP bind/connect is denied (ABI 4).
* seccomp: kill/tkill/tgkill/pidfd*, ptrace, process_vm_*, bpf, perf_event_open, io_uring, memfd_create, execveat, bind,
  listen, socketpair, signals by way of a file or a terminal, watching a folder, System V and POSIX shared memory and queues, and setting limits, priority or cores of
  another process fail with EPERM.  Calls that change the mode, the owner or the attributes of a file do nothing.  No program
  in the sandbox can make a socket: the one call the chemlab client uses, socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC), is
  answered from outside by a small helper process, which hands over a connection to this run's own lab.sock and to nothing
  else; connect() then does nothing (the connection stands already), and every other socket() fails with EPERM.  Without
  CHEMLAB_SOCKET in the environment there is no socket at all.

Limits (written in the README): native code that the agent writes itself, byte by byte, as an ELF file can still run - the
loader maps any file it may read, also one in the work directory (as a program or with LD_PRELOAD), and Landlock does not
check mmap.  Such code is confined like the tools.  Outside its work directory it can only ask whether a path it knows exists,
with size and dates, and set the dates of a file of the same user; it can use processor time and disk space.
Processes share the user id and the PID namespace (no user namespaces), so /proc is simply not readable.  Use a separate user
or a container where that matters.

Memory.  A command has a time limit, and its programs have a memory limit, as on a shared computer:

* one program gets at most CHEMLAB_SHELL_PROGRAM_MEM_MB of address space (default 2048; RLIMIT_AS, what ``ulimit -v`` sets,
  put on the shell before it starts and inherited by everything it runs).  A program that asks for more is refused by the
  kernel and says so itself ("cannot allocate memory"); the shell and the lab go on;
* one shell and all its programs together use at most CHEMLAB_SHELL_MEM_MB (default 4096), with at most
  CHEMLAB_SHELL_PROGRAMS programs at a time (default 64).  The host looks every 0.25 s while a command runs and kills the
  largest programs, or the newest, as a kernel short of memory would ("Killed").

The three are environment variables of the host (the process that starts the lab), read when a shell starts; 0 switches
one off.  A program that only reserves much address space without using it (some runtimes do) needs a higher first limit.
Between two commands nobody looks: a program left running in the background is held by its own limit only.  The limits
need Linux; where only the unsandboxed mode runs (macOS), they do nothing.

Requirements: Linux on x86_64 (the seccomp filter uses x86_64 system-call numbers), Landlock ABI >= 3, /usr/bin/bash.
``check()`` says what is missing on this machine; ``require()`` raises SandboxUnavailable with that text.  The sandbox is never
weakened to make it run: without it, chemlab only offers an explicit, opt-in unsandboxed mode for local, trusted use
(``python -m chemlab.gserve --no-sandbox``, see glab.py).

Usage (the harness side):  argv = sandbox_argv(workdir, bindir, command); subprocess.run(argv, env=sandbox_env(...))
"""
import ctypes
import os
import platform
import shutil
import signal
import socket
import struct
import subprocess
import sys

# ---- Landlock
_SYS_CREATE, _SYS_ADD_RULE, _SYS_RESTRICT = 444, 445, 446
FS = dict(EXECUTE=1 << 0, WRITE_FILE=1 << 1, READ_FILE=1 << 2, READ_DIR=1 << 3, REMOVE_DIR=1 << 4, REMOVE_FILE=1 << 5,
          MAKE_CHAR=1 << 6, MAKE_DIR=1 << 7, MAKE_REG=1 << 8, MAKE_SOCK=1 << 9, MAKE_FIFO=1 << 10, MAKE_BLOCK=1 << 11,
          MAKE_SYM=1 << 12, REFER=1 << 13, TRUNCATE=1 << 14)
NET_BIND_TCP, NET_CONNECT_TCP = 1 << 0, 1 << 1
FILE_RIGHTS = FS['EXECUTE'] | FS['WRITE_FILE'] | FS['READ_FILE'] | FS['TRUNCATE']
READ = FS['READ_FILE'] | FS['READ_DIR']
WRITE_TREE = (READ | FS['WRITE_FILE'] | FS['REMOVE_DIR'] | FS['REMOVE_FILE'] | FS['MAKE_DIR'] | FS['MAKE_REG']
              | FS['MAKE_FIFO'] | FS['MAKE_SYM'] | FS['REFER'] | FS['TRUNCATE'])

# System trees the shell may list, and those it may read (no execute right on them: executing needs a file rule below).  No
# readable tree may hold programs: the loader would start them.
LIST_TREES = ['/usr', '/lib', '/lib64']
READ_TREES = ['/etc', '/usr/share/locale', '/usr/share/zoneinfo', '/usr/share/terminfo', '/usr/share/awk', '/usr/lib/locale',
              '/usr/lib/terminfo', '/lib/terminfo', '/usr/lib/os-release']
# Where the loader looks for the libraries of the allowed tools; libnss_files is opened by name (glibc before 2.34).
LIB_DIRS = ['/lib/x86_64-linux-gnu', '/usr/lib/x86_64-linux-gnu', '/lib64', '/usr/lib64', '/lib', '/usr/lib', '/usr/local/lib',
            '/usr/local/lib64']
LIBS_BY_NAME = ['libnss_files.so.2']
# The only programs the agent can run.  Interpreters with socket support (python, perl, nc, curl, ...) are not here.
EXEC_ALLOW = ['bash', 'sh', 'dash', 'ls', 'cat', 'echo', 'printf', 'head', 'tail', 'wc', 'sort', 'uniq', 'cut', 'tr', 'seq',
              'sleep', 'date', 'tee', 'true', 'false', 'env', 'xargs', 'grep', 'egrep', 'fgrep', 'sed', 'gawk', 'mawk', 'jq',
              'bc', 'expr', 'test', '[', 'basename', 'dirname', 'mkdir', 'rm', 'cp', 'mv', 'touch', 'pwd', 'diff', 'cmp',
              'paste', 'nl', 'fold', 'tac', 'rev', 'od', 'yes', 'numfmt', 'comm', 'join', 'column', 'which', 'stat', 'find']
# The dynamic loader (a dynamically linked tool needs EXECUTE on it); the path differs between distributions.
LOADERS = ['/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2', '/lib64/ld-linux-x86-64.so.2', '/usr/lib64/ld-linux-x86-64.so.2',
           '/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2']
LOADER = LOADERS[0]
BASH = '/usr/bin/bash'


class _RulesetAttr(ctypes.Structure):
    _fields_ = [('handled_access_fs', ctypes.c_uint64), ('handled_access_net', ctypes.c_uint64)]


_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long


class SandboxUnavailable(RuntimeError):
    pass


def landlock_abi():
    if not sys.platform.startswith('linux'):
        return 0
    r = _libc.syscall(_SYS_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    return r if r > 0 else 0


def check():
    """What this machine lacks for the sandbox: a list of reasons, empty when the sandbox can run."""
    if not sys.platform.startswith('linux'):
        return ['the agent sandbox needs Linux (Landlock and seccomp); this is %s' % sys.platform]
    out = []
    if platform.machine() not in ('x86_64', 'AMD64'):
        out.append('the seccomp filter is written for x86_64; this machine is %s' % platform.machine())
    abi = landlock_abi()
    if abi < 3:
        out.append('Landlock ABI >= 3 is needed (Linux 6.2 or newer, with "landlock" in the kernel\'s LSM list); found %s'
                   % (abi or 'none: Landlock is not available'))
    if not os.access(BASH, os.X_OK):
        out.append('%s is needed' % BASH)
    return out


_PROBED = None


def require():
    """Raise SandboxUnavailable unless the sandbox can be applied here (static checks, then one real run of `true`)."""
    global _PROBED
    if _PROBED is None:
        problems = check()
        if not problems:
            r = subprocess.run(sandbox_argv(os.devnull, os.devnull, 'true'), env={'PATH': '/usr/bin:/bin', 'CHEMLAB_SOCKET': '/lab.sock'},
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd='/')
            if r.returncode != 0:
                problems = [r.stderr.decode('utf-8', 'replace').strip().splitlines()[-1:] or ['exit %d' % r.returncode]][0]
        _PROBED = problems
    if _PROBED:
        raise SandboxUnavailable('the chemlab agent sandbox cannot run on this machine: %s. For local, trusted use only, start '
                                 'the lab with --no-sandbox (no isolation: the shell runs as you).' % '; '.join(_PROBED))


def _landlock(rules):
    """rules: list of (path, access).  Paths that do not exist are skipped."""
    abi = landlock_abi()
    if abi < 3:
        raise OSError('Landlock ABI >= 3 required (found %d)' % abi)
    handled_fs = 0
    for v in FS.values():
        handled_fs |= v
    attr = _RulesetAttr(handled_fs, (NET_BIND_TCP | NET_CONNECT_TCP) if abi >= 4 else 0)
    size = ctypes.sizeof(_RulesetAttr) if abi >= 4 else 8
    fd = _libc.syscall(_SYS_CREATE, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'landlock_create_ruleset')
    for path, access in rules:
        try:
            pfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except FileNotFoundError:
            continue
        try:
            if not os.path.isdir(path):
                access &= FILE_RIGHTS
            pb = ctypes.create_string_buffer(struct.pack('<Qi', access, pfd))   # struct landlock_path_beneath_attr (packed)
            if _libc.syscall(_SYS_ADD_RULE, ctypes.c_int(fd), ctypes.c_int(1), pb, ctypes.c_uint32(0)) < 0:
                raise OSError(ctypes.get_errno(), 'landlock_add_rule %s' % path)
        finally:
            os.close(pfd)
    if _libc.prctl(38, 1, 0, 0, 0) != 0:                                   # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), 'no_new_privs')
    if _libc.syscall(_SYS_RESTRICT, ctypes.c_int(fd), ctypes.c_uint32(0)) < 0:
        raise OSError(ctypes.get_errno(), 'landlock_restrict_self')
    os.close(fd)


# ---- seccomp (classic BPF)
_DENY_SYSCALLS = {'kill': 62, 'tkill': 200, 'tgkill': 234, 'rt_sigqueueinfo': 129, 'rt_tgsigqueueinfo': 297,
                  'pidfd_send_signal': 424, 'pidfd_open': 434, 'pidfd_getfd': 438, 'ptrace': 101, 'process_vm_readv': 310,
                  'process_vm_writev': 311, 'bpf': 321, 'perf_event_open': 298, 'io_uring_setup': 425, 'memfd_create': 319,
                  'execveat': 322, 'bind': 49, 'listen': 50, 'socketpair': 53, 'keyctl': 250, 'add_key': 248, 'request_key': 249, 'userfaultfd': 323}
# Calls that need no right to open a file, so Landlock does not see them; they would reach files and programs of the same user
# outside the work directory.  Watching a folder; limits, priority and cores of another process; memory and queues shared by name:
_DENY_SYSCALLS.update({
    'inotify_init': 253, 'inotify_init1': 294, 'fanotify_init': 300, 'setpriority': 141, 'ioprio_set': 251, 'sched_setparam': 142,
    'sched_setscheduler': 144, 'sched_setattr': 314, 'sched_setaffinity': 203, 'migrate_pages': 256, 'move_pages': 279,
    'process_madvise': 440, 'kcmp': 312, 'shmget': 29, 'shmat': 30, 'shmctl': 31, 'semget': 64, 'semop': 65, 'semctl': 66,
    'semtimedop': 220, 'msgget': 68, 'msgsnd': 69, 'msgrcv': 70, 'msgctl': 71, 'mq_open': 240, 'mq_unlink': 241})
# Rights, owner and attributes of files: these calls report success and do nothing (cp -p and sed -i make them and would complain).
_IDLE_SYSCALLS = {'chmod': 90, 'fchmod': 91, 'fchmodat': 268, 'fchmodat2': 452, 'chown': 92, 'fchown': 93, 'lchown': 94,
                  'fchownat': 260, 'setxattr': 188, 'lsetxattr': 189, 'fsetxattr': 190, 'removexattr': 197, 'lremovexattr': 198,
                  'fremovexattr': 199, 'setxattrat': 463, 'removexattrat': 466, 'file_setattr': 469}
# A signal by way of a file (fcntl F_SETOWN, F_SETSIG, F_SETOWN_EX; ioctl FIOSETOWN, SIOCSPGRP), keys put into a terminal (TIOCSTI).
_DENY_COMMANDS = {72: (8, 10, 15), 16: (0x8901, 0x8902, 0x5412)}
_PRLIMIT_NR = 302                                                         # allowed for the calling process (0): ulimit
_SOCKET_NR, _CONNECT_NR, _SECCOMP_NR = 41, 42, 317
_AF_UNIX = 1
_LAB_TYPE = 0x80001                                                       # SOCK_STREAM | SOCK_CLOEXEC, as the chemlab client asks
_EPERM = 1
_AUDIT_ARCH_X86_64 = 0xC000003E


def _bpf(code, jt, jf, k):
    return struct.pack('HBBI', code, jt, jf, k)


def _seccomp(door=False):
    """door: the client's socket() call is left to the helper of _open_door; returns the descriptor the helper listens on."""
    LD_W_ABS, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
    ALLOW, KILL, IDLE, ERRNO, NOTIFY = 0x7FFF0000, 0x80000000, 0x00050000, 0x00050000 | _EPERM, 0x7FC00000
    prog = [_bpf(LD_W_ABS, 0, 0, 4), _bpf(JEQ, 1, 0, _AUDIT_ARCH_X86_64), _bpf(RET, 0, 0, KILL),
            _bpf(LD_W_ABS, 0, 0, 0), _bpf(JGE, 0, 1, 0x40000000), _bpf(RET, 0, 0, ERRNO)]
    for nr in sorted(_DENY_SYSCALLS.values()):
        prog += [_bpf(JEQ, 0, 1, nr), _bpf(RET, 0, 0, ERRNO)]
    for nr in sorted(_IDLE_SYSCALLS.values()):
        prog += [_bpf(JEQ, 0, 1, nr), _bpf(RET, 0, 0, IDLE)]
    prog += [_bpf(JEQ, 0, 4, _PRLIMIT_NR), _bpf(LD_W_ABS, 0, 0, 16), _bpf(JEQ, 1, 0, 0), _bpf(RET, 0, 0, ERRNO), _bpf(RET, 0, 0, ALLOW)]
    for nr, commands in sorted(_DENY_COMMANDS.items()):                     # the second argument is the command
        prog += [_bpf(JEQ, 0, 2 + 2 * len(commands), nr), _bpf(LD_W_ABS, 0, 0, 24)]
        for k in commands:
            prog += [_bpf(JEQ, 0, 1, k), _bpf(RET, 0, 0, ERRNO)]
        prog += [_bpf(RET, 0, 0, ALLOW)]
    # connect(): success without doing anything (errno 0); the only socket there can be is connected already
    prog += [_bpf(JEQ, 0, 1, _CONNECT_NR), _bpf(RET, 0, 0, IDLE if door else ERRNO)]
    # socket(domain, type, ...): the client's own call goes to the helper, any other fails (also glibc's look for nscd)
    prog += [_bpf(JEQ, 0, 6, _SOCKET_NR), _bpf(LD_W_ABS, 0, 0, 16), _bpf(JEQ, 0, 3, _AF_UNIX), _bpf(LD_W_ABS, 0, 0, 24),
             _bpf(JEQ, 0, 1, _LAB_TYPE), _bpf(RET, 0, 0, NOTIFY if door else ERRNO), _bpf(RET, 0, 0, ERRNO), _bpf(RET, 0, 0, ALLOW)]
    buf = ctypes.create_string_buffer(b''.join(prog))

    class _Fprog(ctypes.Structure):
        _fields_ = [('len', ctypes.c_ushort), ('filter', ctypes.c_void_p)]
    fprog = _Fprog(len(prog), ctypes.addressof(buf))
    if _libc.prctl(38, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'no_new_privs')
    # SECCOMP_SET_MODE_FILTER; SECCOMP_FILTER_FLAG_NEW_LISTENER returns the descriptor
    fd = _libc.syscall(_SECCOMP_NR, ctypes.c_uint(1), ctypes.c_uint(8 if door else 0), ctypes.byref(fprog))
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'seccomp')
    return fd if door else None


# ---- the one socket: a connection to this run's lab.sock, made outside and handed in
_NOTIF_RECV, _NOTIF_SEND, _NOTIF_ADDFD = 0xC0502100, 0xC0182101, 0x40182103


def _open_door(path):
    """Start the helper (outside the sandbox, so before enter); returns the socket on which it waits for the listener."""
    ours, its = socket.socketpair()
    pid = os.fork()
    if pid == 0:
        try:
            if os.fork() == 0:                                              # not a child of the shell
                ours.close()
                _doorkeeper(its, os.path.dirname(os.path.abspath(path)))
        except BaseException:                                               # noqa: BLE001 - no door then: socket() fails inside
            pass
        os._exit(0)
    os.waitpid(pid, 0)
    its.close()
    return ours


def _doorkeeper(control, folder):
    """Answers every socket() call the filter lets through with a new connection to folder/lab.sock.  What the caller asked for is
    not looked at, so there is nothing to forge.  Ends with the last process of the sandbox."""
    for s in (signal.SIGINT, signal.SIGQUIT, signal.SIGTSTP):
        signal.signal(s, signal.SIG_IGN)                                    # keys at the shell's terminal
    os.chdir(folder)                                                        # socket paths are limited to 108 bytes
    listener = socket.recv_fds(control, 1, 1)[1][0]
    os.closerange(0, listener)                                              # also the shell's output: its reader waits for the end
    os.closerange(listener + 1, os.sysconf('SC_OPEN_MAX'))
    import fcntl
    import select
    ready = select.poll()
    ready.register(listener, select.POLLIN)
    while True:
        if not any(e & select.POLLIN for _, e in ready.poll()):
            return                                                          # hung up: nobody left inside
        note = bytearray(80)                                                # struct seccomp_notif
        try:
            fcntl.ioctl(listener, _NOTIF_RECV, note)
        except OSError:                                                     # the caller has gone
            continue
        nid = struct.unpack_from('<Q', note)[0]
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
                c.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack('ll', 30, 0))   # waits while the lab's queue is full
                c.connect('lab.sock')
                c.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack('ll', 0, 0))
                # SECCOMP_ADDFD_FLAG_SEND: the call returns this descriptor; it closes on exec
                fcntl.ioctl(listener, _NOTIF_ADDFD, struct.pack('<QIIII', nid, 2, c.fileno(), 0, os.O_CLOEXEC))
        except OSError as e:
            try:
                fcntl.ioctl(listener, _NOTIF_SEND, struct.pack('<QqiI', nid, 0, -(e.errno or 111), 0))
            except OSError:
                pass


def _libraries(programs):
    """The shared libraries these ELF programs are linked with, wherever the loader may find them (its --list, without starting it)."""
    places = list(dict.fromkeys(os.path.realpath(d) for d in LIB_DIRS if os.path.isdir(d)))
    places += [os.path.join(d, 'glibc-hwcaps', x) for d in places if os.path.isdir(os.path.join(d, 'glibc-hwcaps'))
               for x in os.listdir(os.path.join(d, 'glibc-hwcaps'))]
    out, seen, todo = set(), set(), [(None, n) for n in LIBS_BY_NAME] + [(p, None) for p in programs]
    while todo:
        path, name = todo.pop()
        if name is not None:
            if (path, name) in seen:
                continue
            seen.add((path, name))
            for d in places if path is None else [path]:
                f = os.path.join(d, name)
                if os.path.isfile(f):
                    out.add(os.path.realpath(f))
                    todo.append((os.path.realpath(f), None))
            continue
        if path in seen:
            continue
        seen.add(path)
        for where, need in _needed(path):
            todo.append((where, need))
    return sorted(out)


def _needed(path):
    """[(folder or None, name)] of the libraries an ELF64 file asks for; [] for a script."""
    with open(path, 'rb') as f:
        head = f.read(64)
        if head[:5] != b'\x7fELF\x02':
            return []
        phoff, phsize, phnum = struct.unpack_from('<Q', head, 32)[0], *struct.unpack_from('<HH', head, 54)
        f.seek(phoff)
        table = f.read(phsize * phnum)
        parts = [struct.unpack_from('<IIQQQQ', table, i * phsize) for i in range(phnum)]            # type, flags, offset, vaddr, paddr, filesz
        dyn = next((x for x in parts if x[0] == 2), None)                   # PT_DYNAMIC
        if dyn is None:
            return []
        f.seek(dyn[2])
        raw = f.read(dyn[5])
        tags = [struct.unpack_from('<qQ', raw, i) for i in range(0, len(raw) - 15, 16)]
        at = next(v for t, v in tags if t == 5)                             # DT_STRTAB, an address
        base = next(o + at - v for t, _, o, v, _, n in parts if t == 1 and v <= at < v + n)

        def text(k):
            f.seek(base + k)
            return f.read(4096).split(b'\0', 1)[0].decode('utf-8', 'surrogateescape')
        names = [text(v) for t, v in tags if t == 1]                        # DT_NEEDED
        own = [d.replace('${ORIGIN}', '$ORIGIN').replace('$ORIGIN', os.path.dirname(path)) for t, v in tags if t in (15, 29) for d in text(v).split(':')]
    return [(d, n) for n in names for d in [None] + [x for x in own if x]]


def _exec_rules(bindir):
    rules = [(p, FS['READ_DIR']) for p in LIST_TREES] + [(p, READ) for p in READ_TREES]
    seen = set()
    for name in EXEC_ALLOW:
        path = shutil.which(name, path='/usr/bin:/usr/sbin')
        if path:
            real = os.path.realpath(path)
            if real not in seen:
                seen.add(real)
                rules.append((real, FS['EXECUTE'] | FS['READ_FILE']))
    for loader in LOADERS:
        if os.path.exists(loader):
            real = os.path.realpath(loader)
            if real not in seen:
                seen.add(real)
                rules.append((real, FS['EXECUTE'] | FS['READ_FILE']))
    rules += [(p, FS['READ_FILE']) for p in _libraries(sorted(seen))]
    rules.append((bindir, FS['EXECUTE'] | READ))
    rules.append(('/dev/null', FS['READ_FILE'] | FS['WRITE_FILE'] | FS['TRUNCATE']))
    rules.append(('/dev/zero', FS['READ_FILE']))
    rules.append(('/dev/urandom', FS['READ_FILE']))
    return rules


def enter(workdir, bindir):
    """Restrict the calling process (irreversible).  Call in the child right before exec.  CHEMLAB_SOCKET (set by the harness)
    names the lab.sock the client inside will reach."""
    rules = _exec_rules(bindir) + [(workdir, WRITE_TREE)]
    lab = os.environ.get('CHEMLAB_SOCKET')
    door = _open_door(lab) if lab else None
    _landlock(rules)
    listener = _seccomp(door=door is not None)
    if door is not None:
        socket.send_fds(door, [b'x'], [listener])
        os.close(listener)
        door.close()


def sandbox_env(workdir, bindir, extra=None):
    env = {'PATH': '%s:/usr/bin:/bin' % bindir, 'HOME': workdir, 'TMPDIR': workdir, 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8',
           'TERM': 'dumb', 'PS1': '$ ', 'SHELL': '/usr/bin/bash'}
    env.update(extra or {})
    return env


def sandbox_argv(workdir, bindir, command):
    """argv for subprocess: this module re-executes itself as the launcher, applies the sandbox and the memory limit of one
    program (megabytes, the last word; 0 = none), then execs bash -c."""
    return [sys.executable, '-I', '-S', os.path.abspath(__file__), workdir, bindir, command, str(memory_setting(PROGRAM_MEM))]


# ---- memory limits of the agent's shell (see the module doc).  Settings of the host: environment variables, read whenever a
# shell is started or looked at; 0 switches one off.  The shell itself sees none of them.
PROGRAM_MEM, SHELL_MEM, SHELL_PROGRAMS = 'CHEMLAB_SHELL_PROGRAM_MEM_MB', 'CHEMLAB_SHELL_MEM_MB', 'CHEMLAB_SHELL_PROGRAMS'
MEMORY_SETTINGS = {PROGRAM_MEM: 2048,       # megabytes of address space for one program (as `ulimit -v`)
                   SHELL_MEM: 4096,         # megabytes in use by one shell and all its programs together
                   SHELL_PROGRAMS: 64}      # programs running below one shell at the same time
LOOK_S = 0.25                               # how often a running command is looked at for the two limits that hold together


def memory_setting(name):
    """The value of one of MEMORY_SETTINGS: the host's environment variable, else the default.  0 = no limit."""
    raw = os.environ.get(name, '').strip()
    if not raw:
        return MEMORY_SETTINGS[name]
    try:
        return max(0, int(float(raw)))
    except ValueError:
        raise ValueError('%s must be a number (0 = no limit), not %r' % (name, raw)) from None


def memory_limits_act():
    """The limits need Linux (RLIMIT_AS and /proc).  Elsewhere - only the unsandboxed mode runs there - they do nothing."""
    return sys.platform.startswith('linux')


def descendants(pid):
    """Process ids below pid (children, grand-children ...), from /proc (the host side can read it)."""
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        try:
            tasks = os.listdir('/proc/%d/task' % p)
        except OSError:
            continue
        for t in tasks:
            try:
                with open('/proc/%d/task/%s/children' % (p, t)) as f:
                    kids = [int(x) for x in f.read().split()]
            except (OSError, ValueError):
                continue
            out += kids
            todo += kids
    return out


def _started_and_size(pid):
    """(start time in clock ticks, bytes in use) of a process, from /proc/PID/stat; None when it is gone."""
    try:
        with open('/proc/%d/stat' % pid) as f:
            rest = f.read().rsplit(')', 1)[1].split()                       # the fields after the name: state is field 3
        return int(rest[19]), int(rest[21]) * os.sysconf('SC_PAGE_SIZE')
    except (OSError, ValueError, IndexError):
        return None


def police(pid):
    """Hold the shell ``pid`` and the programs below it to the two limits for all of them together, as a computer short of
    memory does: with more than SHELL_PROGRAMS programs the newest are killed, with more than SHELL_MEM in use the largest
    (the shell itself last).  The shell reports them as "Killed".  Returns how many were killed."""
    if not memory_limits_act():
        return 0
    room, count = memory_setting(SHELL_MEM) << 20, memory_setting(SHELL_PROGRAMS)
    if not (room or count):
        return 0
    seen = {}
    for q in [pid] + descendants(pid):
        s = _started_and_size(q)
        if s is not None:
            seen[q] = s
    programs = sorted((q for q in seen if q != pid), key=lambda q: (seen[q][0], q))
    over = programs[count:] if count else []
    if room:
        rest = [q for q in programs if q not in over]
        total = sum(seen[q][1] for q in rest) + (seen[pid][1] if pid in seen else 0)
        for q in sorted(rest, key=lambda q: -seen[q][1]) + ([pid] if pid in seen else []):
            if total <= room:
                break
            over.append(q)
            total -= seen[q][1]
    for q in over:
        try:
            os.kill(q, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return len(over)


class watch:
    """``with watch(proc): proc.communicate()`` - police() every LOOK_S while the bash ``proc`` (a Popen) runs.  For the places
    that start one bash per command; the persistent shell (rl/shell.py) looks from its own loop."""

    def __init__(self, proc):
        self.proc, self._stop, self._thread = proc, None, None

    def _run(self):
        while not self._stop.wait(LOOK_S):
            if self.proc.returncode is None:                                # still ours: the number is not given away before
                police(self.proc.pid)

    def __enter__(self):
        if memory_limits_act() and (memory_setting(SHELL_MEM) or memory_setting(SHELL_PROGRAMS)):
            import threading
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._run, name='chemlab-shell-memory', daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()


def program_limit_prefix():
    """For a bash that is started without the sandbox's launcher: the limit for one program as the shell's own first words."""
    mb = memory_setting(PROGRAM_MEM) if memory_limits_act() else 0
    return 'ulimit -v %d 2>/dev/null; ' % (mb << 10) if mb else ''


def _main(argv):
    workdir, bindir, command = argv[1], argv[2], argv[3]
    if os.path.isdir(workdir):
        os.chdir(workdir)
    os.umask(0o077)
    mb = int(argv[4]) if len(argv) > 4 else 0
    try:
        if mb > 0:
            import resource                                                 # before enter(): its file is not readable after
        enter(workdir, bindir)
        if mb > 0:                                                          # for bash and every program it starts; not for the helper
            hard = resource.getrlimit(resource.RLIMIT_AS)[1]
            want = mb << 20 if hard == resource.RLIM_INFINITY else min(mb << 20, hard)
            resource.setrlimit(resource.RLIMIT_AS, (want, want))
    except (OSError, ValueError) as e:                                      # never run the command unconfined
        sys.stderr.write('chemlab sandbox: cannot confine the shell (%s)\n' % e)
        sys.exit(126)
    os.execve(BASH, ['bash', '-c', command], dict(os.environ))


if __name__ == '__main__':
    _main(sys.argv)
