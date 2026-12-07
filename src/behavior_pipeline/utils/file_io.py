"""Publish complete files and serialize updates to shared workspace files."""

from contextlib import contextmanager
import errno
import hashlib
import os
from pathlib import Path
import shutil
import stat
import tempfile
import threading
import time
import uuid

_locks = {}
_locks_guard = threading.Lock()

_POSIX_ACCESS_ACL = "system.posix_acl_access"


@contextmanager
def locked_path(path: Path, *, timeout: float | None = None):
    path = path.resolve()
    lock_path = path.with_name(path.name + ".lock")
    with _locks_guard:
        lock = _locks.setdefault(lock_path, threading.Lock())
    if not lock.acquire(timeout=-1 if timeout is None else timeout):
        raise BlockingIOError(f"Another process is updating {path}.")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix" and not lock_path.exists():
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
            except FileExistsError:
                pass
            else:
                os.close(fd)
                preserve_access(lock_path, path)
        with lock_path.open("a+b") as handle:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                def acquire():
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                def acquire():
                    fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

            deadline = time.monotonic() + timeout if timeout is not None else None
            while True:
                try:
                    acquire()
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if deadline is not None and time.monotonic() >= deadline:
                        raise BlockingIOError(f"Another process is updating {path}.") from exc
                    time.sleep(0.05)
            yield
    finally:
        lock.release()


def preserve_access(source: Path, destination: Path) -> None:
    """Keep the group, mode and access ACL on POSIX mounts that support them."""
    if os.name == "nt":
        return
    if not destination.exists():
        parent_mode = destination.parent.stat().st_mode
        if parent_mode & stat.S_ISGID and parent_mode & stat.S_IWGRP:
            source.chmod(stat.S_IMODE(source.stat().st_mode) | stat.S_IRGRP | stat.S_IWGRP)
        return
    current = destination.stat()
    if source.stat().st_gid != current.st_gid:
        os.chown(source, -1, current.st_gid)
    mode = stat.S_IMODE(current.st_mode)
    if stat.S_IMODE(source.stat().st_mode) != mode:
        source.chmod(mode)
    if hasattr(os, "getxattr"):
        try:
            acl = os.getxattr(destination, _POSIX_ACCESS_ACL)
        except OSError as exc:
            if exc.errno in (errno.ENOTSUP, errno.ENOSYS):
                return
            if exc.errno != errno.ENODATA:
                raise
            try:
                os.removexattr(source, _POSIX_ACCESS_ACL)
            except OSError as remove_error:
                if remove_error.errno not in (errno.ENODATA, errno.ENOTSUP, errno.ENOSYS):
                    raise
        else:
            os.setxattr(source, _POSIX_ACCESS_ACL, acl)


def _preserve_windows_access(source: Path, destination: Path) -> None:
    """Set the old file's DACL on the candidate before replacing the file."""
    import ctypes
    from ctypes import wintypes

    dacl_information = 0x4
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    get_security = advapi.GetFileSecurityW
    get_security.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID,
                             wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    get_security.restype = wintypes.BOOL

    def native_path(path: Path) -> str:
        value = str(path.absolute())
        if value.startswith("\\\\?\\"):
            return value
        if value.startswith("\\\\"):
            return "\\\\?\\UNC\\" + value[2:]
        return "\\\\?\\" + value

    def descriptor(path: Path):
        size = wintypes.DWORD()
        get_security(native_path(path), dacl_information, None, 0, ctypes.byref(size))
        if not size.value:
            raise ctypes.WinError(ctypes.get_last_error())
        data = ctypes.create_string_buffer(size.value)
        if not get_security(native_path(path), dacl_information, data, size, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        return data

    try:
        current = descriptor(destination)
    except OSError as exc:
        if exc.winerror in (1, 50):  # ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED
            return
        raise
    if current.raw == descriptor(source).raw:
        return

    get_control = advapi.GetSecurityDescriptorControl
    get_control.argtypes = [wintypes.LPVOID, ctypes.POINTER(wintypes.WORD),
                            ctypes.POINTER(wintypes.DWORD)]
    get_control.restype = wintypes.BOOL
    control, revision = wintypes.WORD(), wintypes.DWORD()
    if not get_control(current, ctypes.byref(control), ctypes.byref(revision)):
        raise ctypes.WinError(ctypes.get_last_error())

    get_dacl = advapi.GetSecurityDescriptorDacl
    get_dacl.argtypes = [wintypes.LPVOID, ctypes.POINTER(wintypes.BOOL),
                         ctypes.POINTER(wintypes.LPVOID), ctypes.POINTER(wintypes.BOOL)]
    get_dacl.restype = wintypes.BOOL
    present, dacl, defaulted = wintypes.BOOL(), wintypes.LPVOID(), wintypes.BOOL()
    if not get_dacl(current, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(defaulted)):
        raise ctypes.WinError(ctypes.get_last_error())

    set_security = advapi.SetNamedSecurityInfoW
    set_security.argtypes = [wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD] + [wintypes.LPVOID] * 4
    set_security.restype = wintypes.DWORD
    se_file_object = 1
    se_dacl_protected = 0x1000
    protected_dacl_information = 0x80000000
    unprotected_dacl_information = 0x20000000
    inheritance = (protected_dacl_information if control.value & se_dacl_protected
                   else unprotected_dacl_information)
    error = set_security(native_path(source), se_file_object, dacl_information | inheritance,
                         None, None, dacl, None)
    if error:
        raise ctypes.WinError(error)


def replace_preserving_access(source: Path, destination: Path) -> None:
    """Replace a complete file while preserving the previous access settings."""
    if os.name == "nt" and destination.is_file() and not destination.is_symlink():
        _preserve_windows_access(source, destination)
    else:
        preserve_access(source, destination)
    source.replace(destination)


@contextmanager
def atomic_destination(path: Path):
    """Yield a sibling temporary path, then replace the destination on success."""
    staged = path.with_name(f".{uuid.uuid4().hex}{path.suffix}")
    fd = os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    os.close(fd)
    try:
        yield staged
        replace_preserving_access(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def publish_copy(source: Path, destination: Path) -> None:
    """Copy contents without requiring metadata operations on a new file."""
    with atomic_destination(destination) as staged:
        shutil.copyfile(source, staged)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def publish_files(files: dict[Path, Path], directory: Path, *, remove=()) -> None:
    """Prepare a set of replacements before publishing and restore on failure."""
    directory.mkdir(parents=True, exist_ok=True)
    with locked_path(directory / ".publication"):
        staging = Path(tempfile.mkdtemp(prefix=".publish-", dir=directory))
        previous = staging / "previous"
        previous.mkdir()
        backups = {}
        candidates = {}
        published = []
        recovery_needed = False
        try:
            for index, (source, target) in enumerate(files.items()):
                target.parent.mkdir(parents=True, exist_ok=True)
                name = f"{index}-{target.name}"
                candidate = staging / name
                candidates[target] = candidate
                shutil.copyfile(source, candidate)
                preserve_access(candidate, target)
                if target.exists():
                    backup = previous / name
                    shutil.copyfile(target, backup)
                    preserve_access(backup, target)
                    backups[target] = backup
            for index, target in enumerate(remove):
                if target not in candidates and target.is_file():
                    backup = previous / f"removed-{index}-{target.name}"
                    shutil.copyfile(target, backup)
                    preserve_access(backup, target)
                    backups[target] = backup
                    target.unlink()
                    published.append(target)
            for target in files.values():
                replace_preserving_access(candidates[target], target)
                published.append(target)
        except OSError as exc:
            for target in reversed(published):
                try:
                    if target in backups:
                        replace_preserving_access(backups[target], target)
                    else:
                        target.unlink()
                except OSError:
                    recovery_needed = True
            if recovery_needed:
                raise OSError(f"{exc}. Previous files are recoverable at {staging}.") from exc
            raise
        finally:
            if not recovery_needed:
                shutil.rmtree(staging)


def probe_publication(directory: Path) -> None:
    """Test sibling file creation and replacement in the intended directory."""
    directory.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=".bp-write-", dir=directory)
    os.close(fd)
    target = Path(filename)
    try:
        with atomic_destination(target) as staged:
            staged.write_bytes(b"write probe")
    finally:
        target.unlink(missing_ok=True)
