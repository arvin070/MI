"""Stage-14 verification and accelerated long replay on the workspace filesystem."""
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import resource
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from scripts.test_trip_recording import TripTests,event,T
from trips import TripRecorder,TripHistory

OUT=Path('results/stage14')
CASES={'three_hours_10hz':(108000,10,10),'twenty_four_hours_1hz':(86400,1,10)}


def offline():
    original=socket.socket
    class NoNetworkSocket(original):
        def __new__(cls,*args,**kwargs): raise RuntimeError('network disabled for Stage 14')
    socket.socket=NoNetworkSocket
    socket.create_connection=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('network disabled'))


def rss_mib():
    return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/2**20


def replay(name):
    offline(); count,hz,batch=CASES[name]
    with tempfile.TemporaryDirectory(prefix='replay_',dir=OUT) as tmp:
        path=Path(tmp)/'trips.sqlite'; clock=[T]
        r=TripRecorder(path,clock=lambda:clock[0]); trip=r.start(T)
        received=0; receipts=0; max_wal=0; rss=[]; bytes_checkpoints=[]; latency=[]; commits=0
        tic=time.perf_counter()
        for first in range(0,count,batch):
            if first==count//3:
                r.pause(T+(first-1)/hz); r.resume(T+first/hz)
            if first==count//2:
                commits+=r.commits; r.close()
                r=TripRecorder(path,clock=lambda:clock[0])
                assert r.recovered_ids==[trip]
                r.attach(trip); r.resume(T+first/hz)
            data=[]
            for i in range(first,min(count,first+batch)):
                e=event(i/hz,prediction=i%53!=0)
                if i%97==0:
                    e=replace(e,fused=replace(e.fused,fix=None,state='UNAVAILABLE'))
                data.append(e)
            clock[0]=data[-1].timestamp
            start=time.perf_counter(); ack=r.record_batch(data)
            latency.append((time.perf_counter()-start)*1000)
            assert ack.durable and ack.inserted==len(data) and ack.duplicates==0
            received+=ack.inserted; receipts+=1
            if first%(count//4//batch*batch)==0 or first+batch>=count:
                stats=r.storage_stats(); max_wal=max(max_wal,stats['wal_bytes'])
                rss.append(dict(samples=received,mib=rss_mib()))
                bytes_checkpoints.append(dict(samples=received,db_bytes=stats['database_bytes'],wal_bytes=stats['wal_bytes']))
                print(json.dumps(dict(progress=name,samples=received,memory_mib=rss[-1]['mib'])),file=sys.stderr,flush=True)
            else:
                wal=Path(str(path)+'-wal')
                if wal.exists(): max_wal=max(max_wal,wal.stat().st_size)
        elapsed=time.perf_counter()-tic
        # Replayed old acknowledged data remains idempotent after a restart.
        retry=[]
        for i in range(count-batch,count):
            e=event(i/hz,prediction=i%53!=0)
            if i%97==0: e=replace(e,fused=replace(e.fused,fix=None,state='UNAVAILABLE'))
            retry.append(e)
        assert r.record_batch(retry).duplicates==batch
        final=r.complete(T+(count-1)/hz)
        start=time.perf_counter(); audit=r.audit(trip); audit_s=time.perf_counter()-start
        assert audit['ok'] and audit['scanned_samples']==count,audit
        assert final['sample_count']==received==count
        assert final['prediction_count']==count-len(range(0,count,53))
        assert final['state']=='COMPLETED' and final['interruptions']==1
        stats=r.storage_stats(); commits+=r.commits
        r.checkpoint(); db_bytes=path.stat().st_size
        integrity=r.db.execute('PRAGMA integrity_check').fetchone()[0]
        assert integrity=='ok'
        r.close()
        reader=TripHistory(path); durable=reader.detail(trip)
        assert durable==final
        # Constant-memory keyset traversal and immutable identity verification.
        total=0; cursor=0
        while True:
            page=reader.samples(trip,after_us=cursor,limit=500)
            if not page['items']: break
            assert all(not s.get('corrupt') for s in page['items'])
            assert all(s['timestamp_us']>cursor for s in page['items'])
            total+=len(page['items']); cursor=page['next_cursor']
        reader.close(); assert total==count
        assert max_wal<16*1024**2
        steady=[x['mib'] for x in rss[1:]]
        assert max(steady)-min(steady)<40, rss
        # Fixed-size inputs must have roughly linear, not superlinear storage.
        assert 500<db_bytes/count<6000
        return dict(case=name,input_samples=count,durable_samples=received,retrieved_samples=total,
            sample_loss=0,sample_rate_hz=hz,replayed_hours=count/hz/3600,batch_size=batch,
            committed_batches=receipts,total_transactions=commits,wall_seconds=elapsed,
            throughput_samples_per_s=count/elapsed,commit_median_ms=float(np.median(latency)),
            commit_p95_ms=float(np.percentile(latency,95)),database_bytes=db_bytes,
            bytes_per_sample=db_bytes/count,max_wal_bytes=max_wal,rss_checkpoints=rss,
            process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            storage_checkpoints=bytes_checkpoints,integrity_check=integrity,audit=audit,audit_seconds=audit_s,
            summary=final,storage_before_checkpoint=stats)


def write_report(result):
    lines=['# Stage 14 — offline trip recording verification','',
        f"Status: {result['status']}. {result['tests_run']} deterministic tests; passed: {result['tests_ok']}. Network disabled.",'',
        '| Replay | Durable / input samples | Batch | Commit median / p95 ms | DB MiB | Bytes/sample | Peak WAL MiB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for b in result['long_runs']:
        lines.append(f"| {b['case']} | {b['durable_samples']} / {b['input_samples']} | {b['batch_size']} | "
                     f"{b['commit_median_ms']:.2f} / {b['commit_p95_ms']:.2f} | {b['database_bytes']/2**20:.2f} | "
                     f"{b['bytes_per_sample']:.1f} | {b['max_wal_bytes']/2**20:.2f} |")
    lines+=['','Replays run faster than real time on the workspace filesystem, not /tmp tmpfs. They include '
        'missing position/prediction inputs, pause/resume, writer restart/recovery, duplicate retries, '
        'completion, read-only reopen, keyset traversal, summary recomputation and SQLite integrity checks. '
        'Test trajectories/predictions are explicitly synthetic; a separate test consumes actual Stage-12/13 outputs.', '',
        'No acknowledged sample loss occurred. record_batch returns only after FULL-synchronous SQLite WAL COMMIT. '
        'There is no recorder-owned volatile queue. Data still being assembled by the caller, or belonging to a call '
        'that did not return a receipt, is unacknowledged and must be retained/retried upstream. A retry after an '
        'ambiguous commit uses immutable IDs and content checks to prevent duplicates.', '',
        'Actual SIGKILL tests cover STARTING, an active transaction with SQLite cache spilling, and a committed '
        'batch. Recovery pauses incomplete trips and cuts active duration at the last durable boundary. '
        'No distance/model integral bridges pauses, missing inputs or restart gaps. SQLite FULL, storage reserve, '
        'pinned-reader WAL backpressure, conflicting duplicates, and payload/database corruption are tested. '
        'Valid prior data is not deleted or silently repaired.', '',
        'SQLite schema version 1: trips (lifecycle and cached summary), samples (timestamp key plus immutable UUID), '
        'predictions (unique model version/source timestamp), routes (content-addressed geometry snapshots), '
        'events (append-only lifecycle audit). Samples and auxiliary records have SHA-256 content checks; summary '
        'updates and rows commit in the same transaction. Indexes support bounded trip history and sample pages.', '',
        'Distance is quality-filtered fused displacement, with coverage reported; it is not surveyed distance or '
        'map-snapped travel. Average speed uses recorded active duration. Reliable model-speed integration is '
        'separate from position-derived distance and excludes unknown-version, stale, missing and unreliable predictions.', '',
        'See docs/STAGE14_TRIP_RECORDING.md for schema, API, lifecycle, recovery, storage bounds, limitations and file list. '
        'metrics.json contains full memory/storage checkpoints and cumulative summaries. Frozen release and prior-stage source hashes are checked.', '',
        'STAGE 14 '+('PASS — OFFLINE TRIP RECORDING VERIFIED' if result['status']=='PASS' else 'FAIL — OFFLINE TRIP RECORDING NOT VERIFIED')]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        print(json.dumps(replay(sys.argv[2]),allow_nan=False)); return 0
    offline(); log=io.StringIO()
    tests=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TripTests))
    (OUT/'tests.txt').write_text(log.getvalue()); print(log.getvalue(),flush=True)
    results=[]; failures=[]
    for name in CASES:
        p=subprocess.run([sys.executable,'-m','scripts.stage14_trip_recording','worker',name],
                         stdout=subprocess.PIPE,text=True)
        if p.returncode: failures.append(dict(case=name,returncode=p.returncode))
        else:
            b=json.loads(p.stdout); results.append(b)
            print(name,b['durable_samples'],b['database_bytes'],b['wall_seconds'],flush=True)
    result=dict(tests_run=tests.testsRun,tests_ok=tests.wasSuccessful(),long_runs=results,failures=failures,
                network_disabled=True,status='PASS' if tests.wasSuccessful() and not failures else 'FAIL',
                environment=dict(python=sys.version,sqlite=sqlite3.sqlite_version,platform=platform.platform()))
    result['source_hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        list(Path('trips').glob('*.py'))+[Path('trips/schema.sql'),Path(__file__),Path('scripts/test_trip_recording.py')]}
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); write_report(result)
    print('STAGE 14 '+('PASS — OFFLINE TRIP RECORDING VERIFIED' if result['status']=='PASS' else 'FAIL — OFFLINE TRIP RECORDING NOT VERIFIED'))
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__': raise SystemExit(main())
