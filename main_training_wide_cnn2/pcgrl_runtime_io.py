"""Bounded standard-library runtime support. No learner imports at top level."""
from datetime import datetime,timezone
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
sys.dont_write_bytecode=True
sys.path.append(str(WORK/'hardware_benchmark'))
from resources import memory,system,processes,terminate_owned_tree,GIB

IO_RETRIES=0
def now():return datetime.now(timezone.utc).isoformat()
def unique():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:10]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write_json(p,data,exclusive=False):
    global IO_RETRIES
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)
    for attempt in range(21):
        try:
            with p.open('x' if exclusive else 'w',encoding='utf-8') as f:
                f.write(text);f.flush()
                if exclusive:os.fsync(f.fileno())
            return
        except PermissionError:
            if attempt==20:raise
            IO_RETRIES+=1;time.sleep(.005)
def append_json(p,data):
    with Path(p).open('a',encoding='utf-8') as f:f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
def contained(path,base):
    path=Path(path).resolve();base=Path(base).resolve()
    path.relative_to(base)
    return path
def guard():
    s=system()
    if s['physical_available']<.75*GIB:raise RuntimeError('RESOURCE_GUARD: physical RAM available <0.75 GiB')
    if s['commit_limit']-s['commit_total']<2*GIB:raise RuntimeError('RESOURCE_GUARD: Windows commit headroom <2 GiB')
    return s

class TrainingLock:
    """One training learner across all campaigns. OS releases lock after exit."""
    def __init__(self, filename='.training.lock'):
        self.filename=filename
    def __enter__(self):
        path=ROOT/self.filename
        self.file=os.fdopen(os.open(path,os.O_CREAT|os.O_RDWR), 'r+b')
        if os.fstat(self.file.fileno()).st_size==0:self.file.write(b'\0');self.file.flush()
        self.file.seek(0)
        try:msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            self.file.close();raise RuntimeError('TRAINING_LOCK_BUSY: another learner owns the global lock')
        self.file.seek(1);self.file.write(json.dumps({'pid':os.getpid(),'time':now()}).encode());self.file.truncate();self.file.flush()
        return self
    def __exit__(self,*exc):
        self.file.seek(0);msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1);self.file.close()

def request_stop(control,reason='user request'):
    control=Path(control);control.mkdir(parents=True,exist_ok=True)
    p=control/f'STOP_{unique()}.json'
    write_json(p,{'requested_utc':now(),'reason':reason},exclusive=True)
    return str(p.resolve())
def stop_tokens(controls):
    return sorted(str(p.resolve()) for d in controls for p in Path(d).glob('STOP_*.json'))

class Telemetry:
    """Streaming telemetry and O(1) latest/peak state; no history list."""
    def __init__(self,folder,interval=2):
        self.folder=Path(folder);self.interval=interval;self.stop=threading.Event()
        self.lock=threading.Lock();self.latest={};self.samples=0;self.peak_rss=0;self.peak_private=0
        self.thread=threading.Thread(target=self._loop,daemon=True)
    def start(self):self.thread.start();return self
    def _loop(self):
        while not self.stop.is_set():
            try:
                row={'utc':now(),'pid':os.getpid(),'process_memory':memory(os.getpid()),'system':system(),
                     'cpu_temperature':'unavailable: no installed hardware sensor API; GPU temperature queried separately'}
                try:
                    raw=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,memory.free,utilization.gpu,power.draw',
                        '--format=csv,noheader,nounits'],text=True,timeout=3,
                        creationflags=subprocess.CREATE_NO_WINDOW).strip()
                    row['gpu_raw']=raw
                    vals=[float(x.strip()) for x in raw.split(',')]
                    row['gpu']={'temperature_c':vals[0],'used_mib':vals[1],'free_mib':vals[2],'utilization_pct':vals[3],'power_w':vals[4]}
                    if vals[0]>=85:row['temperature_warning']='GPU temperature >=85C; diagnostic warning only'
                except Exception as e:row['gpu_query_error']=repr(e)
                append_json(self.folder/'resources.jsonl',row)
                with self.lock:
                    self.latest=row;self.samples+=1
                    self.peak_rss=max(self.peak_rss,row['process_memory']['rss'])
                    self.peak_private=max(self.peak_private,row['process_memory']['private_commit'])
            except Exception as e:
                with self.lock:self.latest={'telemetry_error':repr(e)}
            self.stop.wait(self.interval)
    def summary(self):
        with self.lock:return {'samples':self.samples,'latest':self.latest,'sampled_peak_rss':self.peak_rss,
            'sampled_peak_private_commit':self.peak_private,'retained_history_rows':0}
    def close(self):self.stop.set();self.thread.join(timeout=5)
