"""Windows counters without additional packages; no model imports."""
import ctypes
from ctypes import wintypes as w
import time

GIB=1024**3
kernel=ctypes.WinDLL('kernel32',use_last_error=True)
psapi=ctypes.WinDLL('psapi',use_last_error=True)

class ProcessEntry(ctypes.Structure):
    _fields_=[('dwSize',w.DWORD),('cntUsage',w.DWORD),('th32ProcessID',w.DWORD),
              ('th32DefaultHeapID',ctypes.c_size_t),('th32ModuleID',w.DWORD),('cntThreads',w.DWORD),
              ('th32ParentProcessID',w.DWORD),('pcPriClassBase',w.LONG),('dwFlags',w.DWORD),('szExeFile',w.WCHAR*260)]

class Memory(ctypes.Structure):
    _fields_=[('cb',w.DWORD),('PageFaultCount',w.DWORD)]+[(x,ctypes.c_size_t) for x in
        ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
         'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]

class Performance(ctypes.Structure):
    _fields_=[('cb',w.DWORD)]+[(x,ctypes.c_size_t) for x in ('CommitTotal','CommitLimit','CommitPeak',
        'PhysicalTotal','PhysicalAvailable','SystemCache','KernelTotal','KernelPaged','KernelNonpaged','PageSize')]+[
        ('HandleCount',w.DWORD),('ProcessCount',w.DWORD),('ThreadCount',w.DWORD)]

kernel.CreateToolhelp32Snapshot.argtypes=[w.DWORD,w.DWORD];kernel.CreateToolhelp32Snapshot.restype=w.HANDLE
kernel.Process32FirstW.argtypes=[w.HANDLE,ctypes.POINTER(ProcessEntry)]
kernel.Process32NextW.argtypes=[w.HANDLE,ctypes.POINTER(ProcessEntry)]
kernel.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];kernel.OpenProcess.restype=w.HANDLE
kernel.CloseHandle.argtypes=[w.HANDLE]
psapi.GetProcessMemoryInfo.argtypes=[w.HANDLE,ctypes.POINTER(Memory),w.DWORD]
psapi.GetPerformanceInfo.argtypes=[ctypes.POINTER(Performance),w.DWORD]

def processes():
    handle=kernel.CreateToolhelp32Snapshot(2,0)
    result={}
    try:
        entry=ProcessEntry();entry.dwSize=ctypes.sizeof(entry)
        ok=kernel.Process32FirstW(handle,ctypes.byref(entry))
        while ok:
            result[int(entry.th32ProcessID)]={'parent':int(entry.th32ParentProcessID),'exe':entry.szExeFile}
            ok=kernel.Process32NextW(handle,ctypes.byref(entry))
    finally:kernel.CloseHandle(handle)
    return result

def descendants(root,table=None):
    table=processes() if table is None else table
    ids={root}
    while True:
        enlarged=ids|{pid for pid,info in table.items() if info['parent'] in ids}
        if enlarged==ids:return ids
        ids=enlarged

def memory(pid):
    handle=kernel.OpenProcess(0x0400|0x0010,False,pid)
    if not handle:return None
    try:
        info=Memory();info.cb=ctypes.sizeof(info)
        if not psapi.GetProcessMemoryInfo(handle,ctypes.byref(info),info.cb):return None
        return {'pid':pid,'rss':int(info.WorkingSetSize),'private_commit':int(info.PagefileUsage),
                'peak_rss':int(info.PeakWorkingSetSize),'peak_private_commit':int(info.PeakPagefileUsage),
                'page_fault_count':int(info.PageFaultCount)}
    finally:kernel.CloseHandle(handle)

def system():
    info=Performance();info.cb=ctypes.sizeof(info)
    if not psapi.GetPerformanceInfo(ctypes.byref(info),info.cb):raise ctypes.WinError()
    return {'physical_total':int(info.PhysicalTotal*info.PageSize),
            'physical_available':int(info.PhysicalAvailable*info.PageSize),
            'commit_total':int(info.CommitTotal*info.PageSize),'commit_limit':int(info.CommitLimit*info.PageSize)}

def sample_tree(root):
    ids=descendants(root)
    details=[m for p in ids if (m:=memory(p)) is not None]
    return {'timestamp':time.time(),'root_pid':root,'process_count':len(details),
            'rss_sum':sum(m['rss'] for m in details),'private_commit_sum':sum(m['private_commit'] for m in details),
            'system':system(),'processes':details}

def terminate_owned_tree(root):
    # Only descendants of the benchmark process supplied by our own controller.
    ids=descendants(root)
    for pid in sorted(ids-{root})+[root]:
        handle=kernel.OpenProcess(0x0001,False,pid)
        if handle:
            kernel.TerminateProcess.argtypes=[w.HANDLE,w.UINT]
            kernel.TerminateProcess(handle,86);kernel.CloseHandle(handle)
    return sorted(ids)

if __name__=='__main__':
    import json,os
    print(json.dumps(sample_tree(os.getpid())))
