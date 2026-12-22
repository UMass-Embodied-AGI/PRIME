"""Linux Landlock filesystem boundary and seccomp network denial for analysis."""
import ctypes
import errno
import os
import resource


def restrict(read_paths, write_path):
    libc = ctypes.CDLL(None,use_errno=True)
    # Landlock is required: do not fall back to an unrestricted process.
    abi = libc.syscall(444,0,0,1)
    if abi < 1:
        raise RuntimeError('Kernel does not support required Landlock isolation')
    access = (1<<13)-1
    if abi >= 2: access |= 1<<13  # REFER
    if abi >= 3: access |= 1<<14  # TRUNCATE
    class Ruleset(ctypes.Structure):
        _fields_=[('handled_access_fs',ctypes.c_uint64)]
    class PathRule(ctypes.Structure):
        _pack_=1
        _fields_=[('allowed_access',ctypes.c_uint64),('parent_fd',ctypes.c_int32)]
    attr=Ruleset(access)
    fd=libc.syscall(444,ctypes.byref(attr),ctypes.sizeof(attr),0)
    if fd<0: raise OSError(ctypes.get_errno(),'landlock_create_ruleset')
    try:
        for path, allowed in [(p,1|4|8) for p in read_paths]+[(write_path,access)]:
            # Some conda Python builds omit O_PATH even on Linux; the Linux
            # open(2) value is stable and still opens a path-only descriptor.
            pfd=os.open(path,getattr(os,'O_PATH',0o10000000)|os.O_CLOEXEC)
            try:
                rule=PathRule(allowed,pfd)
                if libc.syscall(445,fd,1,ctypes.byref(rule),0)<0:
                    raise OSError(ctypes.get_errno(),f'landlock_add_rule: {path}')
            finally: os.close(pfd)
        if libc.prctl(38,1,0,0,0)!=0 or libc.syscall(446,fd,0)<0:
            raise OSError(ctypes.get_errno(),'landlock_restrict_self')
    finally: os.close(fd)
    # x86_64 only: deny network sockets including Unix sockets; reject other arches.
    import platform
    if platform.machine()!='x86_64': raise RuntimeError('Unsupported seccomp architecture')
    class Filter(ctypes.Structure):
        _fields_=[('code',ctypes.c_ushort),('jt',ctypes.c_ubyte),('jf',ctypes.c_ubyte),('k',ctypes.c_uint32)]
    class Program(ctypes.Structure):
        _fields_=[('len',ctypes.c_ushort),('filter',ctypes.POINTER(Filter))]
    # Check architecture to prevent alternate-ABI syscall bypass.
    ins=[Filter(0x20,0,0,4),Filter(0x15,1,0,0xc000003e),Filter(0x06,0,0,0x80000000),Filter(0x20,0,0,0)]
    for syscall in [41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,57,58,62,101,109,112,200,234,310,311]:
        ins += [Filter(0x15,0,1,syscall),Filter(0x06,0,0,0x50000|errno.EPERM)]
    # glibc retries pthread creation with clone only when clone3 is unavailable.
    # Keep clone3 denied, but report ENOSYS so numerical-library threads can use
    # the flag-checked clone path below; process creation remains prohibited.
    ins += [Filter(0x15,0,1,435),Filter(0x06,0,0,0x50000|errno.ENOSYS)]
    # Ordinary numerical-library threads are allowed, independent processes are not.
    ins += [Filter(0x15,0,4,56),Filter(0x20,0,0,16),Filter(0x45,1,0,0x10000),
            Filter(0x06,0,0,0x50000|errno.EPERM),Filter(0x06,0,0,0x7fff0000)]
    # Block x32 syscalls.
    ins += [Filter(0x45,0,1,0x40000000),Filter(0x06,0,0,0x50000|errno.EPERM),Filter(0x06,0,0,0x7fff0000)]
    array=(Filter*len(ins))(*ins)
    program=Program(len(ins),array)
    if libc.prctl(22,2,ctypes.byref(program))!=0:
        raise OSError(ctypes.get_errno(),'seccomp')
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(32*1024**2,32*1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE,(128,128))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
