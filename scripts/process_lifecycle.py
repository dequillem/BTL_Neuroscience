"""Deterministic subprocess execution with complete process-tree cleanup.

Windows starts each child suspended (CREATE_SUSPENDED), assigns it to a Job
Object configured with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, and only then
resumes the suspended primary thread. This prevents descendants from being
spawned before job assignment. On timeout, KeyboardInterrupt, or any failure
path, the complete job tree is terminated, the direct child is reaped, and all
owned handles are closed. Only the Python standard library is used.

No participant paths or identifiers are logged by this module.
"""
from __future__ import annotations

import ctypes
import os
import signal
import subprocess
from pathlib import Path
from typing import Mapping, Sequence


class ProcessTimeoutError(RuntimeError):
    """Raised after a process tree has been terminated for exceeding timeout."""

    def __init__(self, timeout: float, stdout: str = "", stderr: str = "") -> None:
        super().__init__(f"Process exceeded timeout of {timeout:g} seconds.")
        self.timeout = timeout
        self.stdout = stdout
        self.stderr = stderr


def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


if os.name == "nt":
    from ctypes import wintypes

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _CREATE_SUSPENDED = 0x00000004
    _TH32CS_SNAPTHREAD = 0x00000004
    _THREAD_SUSPEND_RESUME = 0x0002
    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _THREADENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", wintypes.LONG),
            ("tpDeltaPri", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [
        wintypes.HANDLE,
        wintypes.HANDLE,
    ]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [
        wintypes.HANDLE,
        wintypes.UINT,
    ]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.OpenProcess.argtypes = [
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    ]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.CreateToolhelp32Snapshot.argtypes = [
        wintypes.DWORD,
        wintypes.DWORD,
    ]
    _kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _kernel32.Thread32First.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_THREADENTRY32),
    ]
    _kernel32.Thread32First.restype = wintypes.BOOL
    _kernel32.Thread32Next.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_THREADENTRY32),
    ]
    _kernel32.Thread32Next.restype = wintypes.BOOL
    _kernel32.OpenThread.argtypes = [
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    ]
    _kernel32.OpenThread.restype = wintypes.HANDLE
    _kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    _kernel32.ResumeThread.restype = wintypes.DWORD

    class _WindowsJob:
        """Own a Job Object that kills all assigned processes on close."""

        def __init__(self) -> None:
            self.handle = None
            self.assigned = False
            handle = _kernel32.CreateJobObjectW(None, None)
            if not handle:
                return
            information = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            information.BasicLimitInformation.LimitFlags = (
                _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            )
            ok = _kernel32.SetInformationJobObject(
                handle,
                _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                ctypes.byref(information),
                ctypes.sizeof(information),
            )
            if not ok:
                _kernel32.CloseHandle(handle)
                return
            self.handle = handle

        def assign(self, pid: int) -> bool:
            if not self.handle:
                return False
            process_handle = _kernel32.OpenProcess(
                _PROCESS_SET_QUOTA
                | _PROCESS_TERMINATE
                | _PROCESS_QUERY_LIMITED_INFORMATION,
                False,
                int(pid),
            )
            if not process_handle:
                return False
            try:
                ok = _kernel32.AssignProcessToJobObject(
                    self.handle, process_handle
                )
                self.assigned = bool(ok)
                return self.assigned
            finally:
                _kernel32.CloseHandle(process_handle)

        def terminate(self, exit_code: int = 1) -> bool:
            if not self.handle or not self.assigned:
                return False
            return bool(_kernel32.TerminateJobObject(self.handle, exit_code))

        def close(self) -> None:
            if self.handle:
                _kernel32.CloseHandle(self.handle)
            self.handle = None
            self.assigned = False

    def _windows_resume_process(pid: int) -> bool:
        """Resume every suspended thread belonging to a newly created child."""
        snapshot = _kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
        if not snapshot or snapshot == _INVALID_HANDLE_VALUE:
            return False
        try:
            entry = _THREADENTRY32()
            entry.dwSize = ctypes.sizeof(_THREADENTRY32)
            ok = _kernel32.Thread32First(snapshot, ctypes.byref(entry))
            resumed_any = False
            while ok:
                if int(entry.th32OwnerProcessID) == int(pid):
                    thread_handle = _kernel32.OpenThread(
                        _THREAD_SUSPEND_RESUME,
                        False,
                        int(entry.th32ThreadID),
                    )
                    if not thread_handle:
                        return False
                    try:
                        previous_suspend_count = _kernel32.ResumeThread(
                            thread_handle
                        )
                    finally:
                        _kernel32.CloseHandle(thread_handle)
                    if previous_suspend_count in (0, 0xFFFFFFFF):
                        return False
                    resumed_any = True
                ok = _kernel32.Thread32Next(
                    snapshot, ctypes.byref(entry)
                )
            return resumed_any
        finally:
            _kernel32.CloseHandle(snapshot)


def _windows_taskkill_tree(pid: int) -> None:
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    taskkill = Path(system_root) / "System32" / "taskkill.exe"
    executable = str(taskkill) if taskkill.is_file() else "taskkill"
    try:
        subprocess.run(
            [executable, "/PID", str(pid), "/T", "/F"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def _terminate_tree(process: subprocess.Popen, job: object | None) -> None:
    terminated = False
    if job is not None:
        terminated = bool(job.terminate(2))
    if not terminated:
        if os.name == "nt":
            _windows_taskkill_tree(process.pid)
        else:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError, PermissionError):
                pass
    if process.poll() is None:
        try:
            process.kill()
        except OSError:
            pass


def _close_process_streams(process: subprocess.Popen) -> None:
    for stream in (process.stdout, process.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _abort_created_process(
    process: subprocess.Popen,
    job: object | None,
) -> None:
    """Terminate, reap, and close handles for an unassigned/aborted child."""
    try:
        if job is not None and getattr(job, "assigned", False):
            _terminate_tree(process, job)
        elif process.poll() is None:
            # The child is still suspended and has never run user code, so
            # terminating the direct process is sufficient and cannot orphan
            # descendants.
            try:
                process.kill()
            except OSError:
                pass
        _reap_process(process)
    finally:
        if job is not None:
            # Closing an unassigned job releases its handle. If assignment
            # succeeded, KILL_ON_JOB_CLOSE also removes any surviving tree.
            job.close()
        _close_process_streams(process)


def _reap_process(
    process: subprocess.Popen,
    timeout: float = 10.0,
) -> tuple[str, str]:
    stdout = ""
    stderr = ""
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            pass
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.wait()
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
    except (OSError, ValueError):
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                pass
            process.wait()
    if process.poll() is None:
        try:
            process.kill()
        except OSError:
            pass
    process.wait()
    return _as_text(stdout), _as_text(stderr)


def run_process_tree(
    command: Sequence[str],
    *,
    cwd: str | os.PathLike[str],
    timeout: float,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess:
    """Run a command, killing and reaping its whole tree on timeout/abort."""
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("timeout must be a positive number of seconds.")

    if os.name == "nt":
        job = _WindowsJob()
        if not job.handle:
            raise RuntimeError("Windows Job Object initialization failed.")
    else:
        job = None

    popen_kwargs = {
        "cwd": str(cwd),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "errors": "replace",
        "env": None if env is None else dict(env),
    }
    if os.name == "nt":
        # Start suspended so the child cannot run or spawn descendants until
        # it has been assigned to the kill-on-close Job Object.
        popen_kwargs["creationflags"] = _CREATE_SUSPENDED
    else:
        popen_kwargs["start_new_session"] = True
    try:
        process = subprocess.Popen(list(command), **popen_kwargs)
    except BaseException:
        if job is not None:
            job.close()
        raise

    stdout = ""
    stderr = ""
    try:
        if os.name == "nt":
            try:
                assigned = job.assign(process.pid)
            except BaseException:
                _abort_created_process(process, job)
                raise
            if not assigned:
                _abort_created_process(process, job)
                raise RuntimeError(
                    "Windows Job Object assignment failed; "
                    "suspended child terminated."
                )
            try:
                resumed = _windows_resume_process(process.pid)
            except BaseException:
                _abort_created_process(process, job)
                raise
            if not resumed:
                _abort_created_process(process, job)
                raise RuntimeError(
                    "Windows suspended process resume failed; "
                    "process tree terminated."
                )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            partial_stdout = _as_text(exc.stdout)
            partial_stderr = _as_text(exc.stderr)
            _terminate_tree(process, job)
            final_stdout, final_stderr = _reap_process(process)
            raise ProcessTimeoutError(
                timeout,
                partial_stdout + final_stdout,
                partial_stderr + final_stderr,
            ) from exc
        except BaseException:
            _terminate_tree(process, job)
            _reap_process(process)
            raise
    finally:
        if process.poll() is None:
            _terminate_tree(process, job)
            _reap_process(process)
        if job is not None:
            # KILL_ON_JOB_CLOSE also removes any lingering descendants.
            job.close()
        _close_process_streams(process)

    return subprocess.CompletedProcess(
        list(command),
        process.returncode,
        _as_text(stdout),
        _as_text(stderr),
    )
