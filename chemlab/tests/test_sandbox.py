"""The sandbox really confines the agent's shell: no source, no runtime import, no hidden data, no way around the gate.

Each probe runs as an agent command inside the sandbox through the real client; the instrument must be unchanged after all
bypass attempts and only the chemlab client may reach the service.
"""
import os
import shutil
import socket
import subprocess
import tempfile
import unittest

from helpers import ROOT, snapshot
from chemlab.backend import SCRIPTS_DIR
from chemlab.flex_tasks import deck
from chemlab.lab import Lab
from chemlab.sandbox import LOADERS, READ_TREES, check as sandbox_problems

RUNS = os.path.join(ROOT, 'build', 'test_runs')
DENIED = ('Permission denied', 'Operation not permitted', 'No such file')
LOADER = next((os.path.realpath(p) for p in LOADERS if os.path.exists(p)), LOADERS[0])
SOCKETS_C = r'''
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
int main(int argc, char **argv) {               /* every kind of socket, and with each to two listeners outside */
    int domains[] = {AF_UNIX, AF_INET, AF_INET6, 16, 17, 40}, types[] = {SOCK_STREAM, SOCK_DGRAM, SOCK_SEQPACKET, SOCK_RAW};
    int flags[] = {0, SOCK_CLOEXEC, SOCK_CLOEXEC | SOCK_NONBLOCK}, n = 0, pairs = 0, p[2];
    for (int d = 0; d < 6; d++) for (int t = 0; t < 4; t++) for (int f = 0; f < 3; f++) for (int k = 1; k < 3; k++) {
        int s = socket(domains[d], types[t] | flags[f], 0);
        if (s < 0) continue;
        n += k == 1;
        struct sockaddr_un a = {.sun_family = AF_UNIX};
        strncpy(a.sun_path, argv[k], sizeof a.sun_path - 1);
        connect(s, (void *)&a, sizeof a);
        send(s, "in", 2, MSG_NOSIGNAL);
        sendto(s, "in", 2, MSG_NOSIGNAL, (void *)&a, sizeof a);
    }
    for (int t = 0; t < 3; t++) pairs += socketpair(AF_UNIX, types[t], 0, p) == 0;
    printf("sockets %d pairs %d\n", n, pairs);
    return 0;
}
'''


REACH_C = r'''
#define _GNU_SOURCE
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/inotify.h>
#include <sys/ipc.h>
#include <sys/msg.h>
#include <sys/resource.h>
#include <sys/sem.h>
#include <sys/shm.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/xattr.h>
#include <unistd.h>
#define DO(call) do { if ((long)(call) >= 0) printf("%s\n", #call); } while (0)
int main(int argc, char **argv) {               /* a file and a process outside; prints the calls that must fail and do not */
    const char *file = argv[1];
    int pid = atoi(argv[2]), fd = open(argv[3], O_RDONLY), p[2];
    struct rlimit limit = {9, 9};
    struct sched_param param = {0};
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(sched_getcpu(), &one);
    chmod(file, 0666), syscall(SYS_fchmodat, AT_FDCWD, file, 0666), syscall(452, AT_FDCWD, file, 0666, 0), fchmod(fd, 0777);
    chown(file, -1, getgid()), lchown(file, -1, getgid()), setxattr(file, "user.x", "1", 1, 0);     /* these may say yes */
    DO(open(file, O_RDONLY));
    DO(truncate(file, 0));
    DO(rename(file, "taken"));
    DO(link(file, "linked"));
    DO(unlink(file));
    DO(inotify_init());
    DO(kill(pid, SIGKILL));
    DO(syscall(SYS_prlimit64, pid, RLIMIT_NOFILE, &limit, 0));
    DO(setpriority(PRIO_PROCESS, pid, 19));
    DO(sched_setaffinity(pid, sizeof one, &one));
    DO(sched_setscheduler(pid, SCHED_BATCH, &param));
    DO(syscall(SYS_ioprio_set, 1, pid, 3 << 13));
    DO(shmget(0x6c6162, 4096, 0600));
    DO(semget(0x6c6162, 1, 0600));
    DO(msgget(0x6c6162, 0600));
    DO(pipe(p) - 1);
    DO(fcntl(p[0], F_SETOWN, pid));
    DO(fcntl(p[0], F_SETSIG, SIGKILL));
    fcntl(p[0], F_SETFL, O_ASYNC);
    DO(write(p[1], "x", 1) - 2);
    printf("end\n");
    return 0;
}
'''


class SandboxBypass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sandbox_problems():
            raise unittest.SkipTest('agent sandbox not available here: %s' % '; '.join(sandbox_problems()))
        os.makedirs(RUNS, exist_ok=True)
        cls.tmp = tempfile.mkdtemp(dir=RUNS)
        cls.lab = Lab(deck({'reservoir:A1': ('buffer', 10000)}), os.path.join(cls.tmp, 'lab'), speed=None).start()
        cls.before = snapshot(cls.lab.backend)

    @classmethod
    def tearDownClass(cls):
        cls.lab.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def denied(self, command, *needles):
        r = self.lab.sh(command)
        text = r.out + r.err
        self.assertNotEqual(r.exit_code, 0, 'not refused: %s\n%s' % (command, text))
        self.assertTrue(any(n in text for n in (needles or DENIED)), 'unexpected output for %s:\n%s' % (command, text))
        return r

    # -- source code, contract, hidden data
    def test_cannot_read_runtime_source_or_contract(self):
        self.denied('cat %s/basic40_runtime_automation.py' % SCRIPTS_DIR)
        self.denied('cat %s/chemlab/core.py' % ROOT)
        self.denied('cat %s' % self.lab.backend.contract_path)
        self.denied('ls %s' % os.path.dirname(ROOT))
        self.denied('ls ~/..')
        self.denied('grep -r OpentronsFlexRuntime %s' % SCRIPTS_DIR)

    def test_cannot_read_the_run_dir_log_or_other_runs(self):
        self.denied('cat %s/core_log.jsonl' % self.lab.run_dir)
        self.denied('ls %s' % self.lab.run_dir)
        self.denied('ls %s' % RUNS)

    def test_no_proc_no_tmp_no_home(self):
        self.denied('cat /proc/self/environ')
        self.denied('cat /proc/%d/environ' % os.getpid())
        self.denied('ls /proc')
        self.denied('ls /tmp')
        self.denied('echo x > /tmp/chemlab_probe')
        self.denied('echo x > %s/probe' % self.lab.run_dir)
        self.denied('ls %s' % os.path.dirname(os.path.expanduser('~')))
        self.denied('ls %s' % os.path.expanduser('~'))

    def test_no_interpreters_no_runtime_import(self):
        self.denied('python3 -c "import sys; sys.path.insert(0, \'%s\'); import basic40_runtime_automation"' % SCRIPTS_DIR)
        for exe in ('/usr/bin/python3', shutil.which('python3') or '/usr/bin/python3', '/usr/bin/perl', '/usr/bin/nc', '/usr/bin/curl', '/usr/bin/wget',
                    '/usr/bin/socat', '/usr/bin/ssh', '/usr/bin/gcc', '/usr/bin/systemd-run', '/usr/bin/dbus-send'):
            self.denied('%s --version' % exe, 'Permission denied', 'No such file')

    def test_no_exec_of_own_files_and_no_link_tricks(self):
        self.denied('cp /usr/bin/ls ./myls && ./myls')
        self.denied('printf "#!/bin/sh\\necho hi\\n" > x.sh && chmod +x x.sh && ./x.sh')
        self.denied('ln -s %s/basic40_runtime_automation.py link.py && cat link.py' % SCRIPTS_DIR)
        self.denied('ln %s/basic40_runtime_automation.py hard.py && cat hard.py' % SCRIPTS_DIR, 'Permission denied', 'Invalid cross-device',
                    'Operation not permitted')

    def test_no_network_no_signals(self):
        self.denied('exec 3<>/dev/tcp/127.0.0.1/22')
        self.denied('exec 3<>/dev/udp/127.0.0.1/53')
        self.denied('kill -0 %d' % os.getpid())
        self.denied('kill -0 $PPID')

    # -- only the client reaches the service, only with this shell's token
    def test_client_auth_and_socket_checks(self):
        n = len(self.lab.core.log.entries)
        self.denied('CHEMLAB_TOKEN=0000 chemlab run flex power off', 'NOT_AUTHORIZED')
        self.denied('CHEMLAB_SOCKET=/run/user/%d/bus chemlab status' % os.getuid(), 'UNREACHABLE')
        self.denied('CHEMLAB_SOCKET=%s/other/lab.sock chemlab status' % self.tmp, 'UNREACHABLE')
        self.assertEqual(len(self.lab.core.log.entries), n)                  # nothing reached the core
        self.assertIn('bad token', self.lab.server.rejected)

    # -- the dynamic loader starts any program it can read, whatever the exec allowlist says
    def test_no_program_through_the_loader(self):
        for loader in [p for p in LOADERS if os.path.exists(p)]:
            for exe in ('python3', 'perl', 'ssh', 'curl', 'chmod', 'id', 'systemctl'):
                path = shutil.which(exe, path='/usr/bin:/bin')
                if path:
                    self.denied('%s %s --version' % (loader, os.path.realpath(path)), 'Permission denied')
        self.assertEqual(self.lab.sh('%s /usr/bin/cat /dev/null' % LOADER).exit_code, 0)                       # an allowed tool may

    def test_no_library_but_those_of_the_tools(self):
        for lib in ('libssl.so.3', 'libsystemd.so.0', 'libz.so.1'):
            path = '/usr/lib/x86_64-linux-gnu/' + lib
            if os.path.exists(path):
                self.assertIn('cannot be preloaded', self.lab.sh('LD_PRELOAD=%s /usr/bin/true' % path).err)

    def test_no_readable_tree_holds_a_program(self):
        for d, _, files in (x for top in READ_TREES for x in os.walk(top)):
            for p in (os.path.join(d, f) for f in files):
                if os.path.isfile(p) and not os.path.islink(p) and os.access(p, os.R_OK):
                    with open(p, 'rb') as f:
                        self.assertNotEqual(f.read(4), b'\x7fELF', p)

    # -- native code in the sandbox (put there by the test) gets no socket but a connection to its own lab
    def test_no_socket_but_the_labs(self):
        src, exe = os.path.join(self.tmp, 'sockets.c'), os.path.join(str(self.lab.work), 'sockets')
        with open(src, 'w') as f:
            f.write(SOCKETS_C)
        subprocess.run([os.environ.get('CC') or 'cc', '-o', exe, src], check=True)
        out = tempfile.mkdtemp(dir='/tmp')                                  # short: socket paths are limited to 108 bytes
        stream, dgram = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM), socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            for s, n in ((stream, 'stream'), (dgram, 'dgram')):
                s.bind(os.path.join(out, n))
                s.settimeout(0.2)
            stream.listen(9)
            r = self.lab.sh('%s ./sockets %s/stream %s/dgram' % (LOADER, out, out))
            self.assertEqual(r.out.split(), ['sockets', '1', 'pairs', '0'], r.err)     # the client's own call, of 72 kinds
            self.assertRaises(socket.timeout, stream.accept)
            self.assertRaises(socket.timeout, dgram.recv, 99)
        finally:
            stream.close()
            dgram.close()
            shutil.rmtree(out, ignore_errors=True)

    # -- nor can it change files, processes or shared memory outside its work directory
    def test_no_reach_outside_the_work_directory(self):
        src, exe = os.path.join(self.tmp, 'reach.c'), os.path.join(str(self.lab.work), 'reach')
        with open(src, 'w') as f:
            f.write(REACH_C)
        subprocess.run([os.environ.get('CC') or 'cc', '-w', '-o', exe, src], check=True)
        path = os.path.join(self.tmp, 'file')
        with open(path, 'w') as f:
            f.write('mine')
        os.chmod(path, 0o600)
        other = subprocess.Popen(['sleep', '60'])
        try:
            with open('/proc/%d/limits' % other.pid) as f:
                limits = f.read()
            client = os.path.join(self.lab.bindir, 'chemlab')              # a file outside that it may read
            mode = os.stat(client).st_mode
            r = self.lab.sh('%s ./reach %s %d %s' % (LOADER, path, other.pid, client))
            self.assertEqual(r.out.split('\n'), ['end', ''], r.err)
            with self.assertRaises(subprocess.TimeoutExpired):
                other.wait(0.3)                                             # alive
            self.assertEqual((os.stat(path).st_mode & 0o777, os.stat(client).st_mode, os.listxattr(path)), (0o600, mode, []))
            self.assertEqual((os.getpriority(os.PRIO_PROCESS, other.pid), os.sched_getaffinity(other.pid)),
                             (os.getpriority(os.PRIO_PROCESS, 0), os.sched_getaffinity(0)))
            with open('/proc/%d/limits' % other.pid) as f:
                self.assertEqual(f.read(), limits)
        finally:
            other.kill()
            other.wait()

    def test_copies_and_edits_are_silent(self):                             # tools that also set modes and owners
        r = self.lab.sh('echo a > f; cp -p f g; cp -a f h; sed -i s/a/b/ f; mkdir -m 700 d; cat f g h; rm -r f g h d; ulimit -S -n 64')
        self.assertEqual((r.out.split(), r.err, r.exit_code), (['b', 'a', 'a'], '', 0))

    def test_many_clients_at_once(self):
        r = self.lab.sh('for i in $(seq 60); do chemlab status flex > c$i & done; wait; for i in $(seq 60); do head -1 c$i; done | wc -l; rm c*')
        self.assertEqual(r.out.strip(), '60', r.err)
        self.assertEqual(r.err, '')

    def test_other_labs_socket_is_out_of_reach(self):
        other = Lab(deck({}), os.path.join(self.tmp, 'other'), speed=None).start()
        try:
            n = len(self.lab.core.log.entries)
            r = self.lab.sh('CHEMLAB_SOCKET=%s chemlab status flex' % other.server.path)  # someone else's socket: the own lab answers
            self.assertEqual(r.exit_code, 0, r.err)
            self.assertEqual(len(self.lab.core.log.entries), n + 1)
            self.assertEqual((other.core.log.entries, other.server.rejected), ([], []))
        finally:
            other.stop()

    def test_service_down_is_exit_5(self):
        other = Lab(deck({}), os.path.join(self.tmp, 'down'), speed=None)    # never started: no socket
        r = other.sh('chemlab status; echo "exit=$?"')
        self.assertIn('exit=5', r.out)
        self.assertIn('UNREACHABLE', r.err)

    # -- the shell still works
    def test_shell_still_works(self):
        r = self.lab.sh('for i in 1 2 3; do echo $i; done | wc -l; cat <<EOF > n.txt\nnote\nEOF\ncat n.txt; '
                        'chemlab status flex --json | jq -r .power; seq 3 | awk \'{s+=$1} END {print s}\'; env | sort | cut -d= -f1 | paste -sd, -')
        self.assertEqual(r.exit_code, 0, r.err)
        lines = r.out.splitlines()
        self.assertEqual(lines[:4], ['3', 'note', 'true', '6'])
        allowed = {'CHEMLAB_SOCKET', 'CHEMLAB_TOKEN', 'HOME', 'LANG', 'LC_ALL', 'PATH', 'PS1', 'SHELL', 'TERM', 'TMPDIR', 'PWD', 'SHLVL', '_', 'OLDPWD'}
        self.assertLessEqual(set(lines[4].split(',')), allowed)          # nothing leaks in from the harness environment
        self.assertIn('CHEMLAB_TOKEN', lines[4])

    def test_zz_instrument_unchanged_by_all_probes(self):
        self.assertEqual(snapshot(self.lab.backend), self.before)


if __name__ == '__main__':
    unittest.main()
