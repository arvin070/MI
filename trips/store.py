"""SQLite WAL recorder and bounded offline history, with durable batch receipts.

One writer owns a lifetime advisory lock. Readers use read-only SQLite handles.
No accepted sample exists solely in a Python buffer: record_batch acknowledges
only after FULL-synchronous COMMIT. The caller retains any unacknowledged input.
"""
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import itertools
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

from trips.records import (TripState,TripError,StorageFailure,CorruptRecord,SampleConflict,
    BatchReceipt,utc_us,normalize,encode,digest,decode_checked,stable_id,empty_summary,
    advance_summary,public_summary)


class TripHistory:
    """Bounded keyset pages. No cursor/transaction is held between UI calls."""
    def __init__(self,path):
        self.path=Path(path).resolve()
        try:
            self.db=sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True,timeout=.25)
            self.db.row_factory=sqlite3.Row
            if self.db.execute('PRAGMA user_version').fetchone()[0]!=1:
                raise StorageFailure('unsupported trip database version')
        except sqlite3.Error as e: raise StorageFailure(f'history open failed: {e}') from e

    def close(self): self.db.close()

    def _trip(self,trip_id):
        row=self.db.execute('SELECT * FROM trips WHERE trip_id=?',(trip_id,)).fetchone()
        if row is None: raise TripError('unknown trip ID')
        s=decode_checked(row['summary_json'],row['summary_sha256'])
        return row,s

    def detail(self,trip_id):
        try:
            row,s=self._trip(trip_id)
            return public_summary(row,s)
        except sqlite3.Error as e: raise StorageFailure(f'history read failed: {e}') from e

    def history(self,limit=50,before=None):
        if not 1<=limit<=500: raise ValueError('history page limit must be 1..500')
        sql='SELECT * FROM trips'; args=[]
        if before is not None:
            sql+=' WHERE (started_at_us,trip_id)<(?,?)'; args+=list(before)
        rows=self.db.execute(sql+' ORDER BY started_at_us DESC,trip_id DESC LIMIT ?',args+[limit]).fetchall()
        items=[]
        for row in rows:
            try: items.append(public_summary(row,decode_checked(row['summary_json'],row['summary_sha256'])))
            except (CorruptRecord,KeyError,TypeError) as e:
                items.append(dict(trip_id=row['trip_id'],error=str(e),corrupt=True))
        return dict(items=items,next_cursor=(rows[-1]['started_at_us'],rows[-1]['trip_id']) if rows else None)

    def samples(self,trip_id,after_us=0,limit=200):
        if not 1<=limit<=1000: raise ValueError('sample page limit must be 1..1000')
        rows=self.db.execute('''SELECT s.*,p.payload_json AS prediction_json,p.sha256 AS prediction_sha
            FROM samples s LEFT JOIN predictions p ON p.trip_id=s.trip_id AND p.prediction_id=s.prediction_id
            WHERE s.trip_id=? AND s.timestamp_us>? ORDER BY s.timestamp_us LIMIT ?''',
            (trip_id,after_us,limit)).fetchall()
        items=[]
        for row in rows:
            entry=dict(sample_id=row['sample_id'],timestamp_us=row['timestamp_us'],
                       segment=row['segment'],received_at_us=row['received_at_us'])
            try:
                payload=decode_checked(row['payload_json'],row['sha256'])
                if payload['timestamp_us']!=row['timestamp_us'] or row['sample_id']!=stable_id(trip_id,'sample',row['timestamp_us']):
                    raise CorruptRecord('sample identity or timestamp mismatch')
                entry['payload']=payload
                entry['prediction']=(decode_checked(row['prediction_json'],row['prediction_sha'])
                                     if row['prediction_json'] is not None else None)
            except (CorruptRecord,KeyError,TypeError) as e:
                entry.update(error=str(e),corrupt=True)
            items.append(entry)
        return dict(items=items,next_cursor=rows[-1]['timestamp_us'] if rows else None)

    def route(self,trip_id,route_id):
        r=self.db.execute('SELECT * FROM routes WHERE trip_id=? AND route_id=?',(trip_id,route_id)).fetchone()
        return None if r is None else decode_checked(r['payload_json'],r['sha256'])

    def events(self,trip_id,limit=100,before=None):
        if not 1<=limit<=500: raise ValueError('event page limit must be 1..500')
        sql='SELECT * FROM events WHERE trip_id=?'; args=[trip_id]
        if before is not None:
            sql+=' AND (timestamp_us,event_id)<(?,?)'; args+=list(before)
        rows=self.db.execute(sql+' ORDER BY timestamp_us DESC,event_id DESC LIMIT ?',args+[limit]).fetchall()
        items=[]
        for r in rows:
            try: details=decode_checked(r['payload_json'],r['sha256'])
            except CorruptRecord as e: details={'error':str(e),'corrupt':True}
            items.append(dict(event_id=r['event_id'],timestamp_us=r['timestamp_us'],kind=r['kind'],details=details))
        return dict(items=items,next_cursor=(rows[-1]['timestamp_us'],rows[-1]['event_id']) if rows else None)

    def audit(self,trip_id):
        """Streaming integrity and aggregate recomputation; never deletes/repairs."""
        row,s=self._trip(trip_id); expected=empty_summary(); errors=[]; n_errors=0; scanned=0
        def problem(message):
            nonlocal n_errors
            n_errors+=1
            if len(errors)<50: errors.append(message)
        cursor=self.db.execute('''SELECT s.*,p.payload_json AS pred_json,p.sha256 AS pred_sha,
               p.first_sample_us FROM samples s LEFT JOIN predictions p
               ON p.trip_id=s.trip_id AND p.prediction_id=s.prediction_id
               WHERE s.trip_id=? ORDER BY s.timestamp_us''',(trip_id,))
        while True:
            rows=cursor.fetchmany(256)
            if not rows: break
            for r in rows:
                scanned+=1
                try:
                    p=decode_checked(r['payload_json'],r['sha256'])
                    if p['timestamp_us']!=r['timestamp_us'] or r['sample_id']!=stable_id(trip_id,'sample',r['timestamp_us']):
                        raise CorruptRecord('sample identity mismatch')
                    pred=None
                    if r['pred_json'] is not None:
                        decoded=decode_checked(r['pred_json'],r['pred_sha'])
                        if r['first_sample_us']==r['timestamp_us']: pred=decoded
                    advance_summary(expected,p,pred,r['segment'])
                except (CorruptRecord,TypeError,ValueError,KeyError) as e:
                    problem(f"sample {r['timestamp_us']}: {e}")
                    expected['last_position']=None; expected['last_prediction']=None
        active_start=None; active_segment=None; duration=0; final_state=None
        for table in ('routes','predictions','events'):
            columns='kind,payload_json,sha256' if table=='events' else 'payload_json,sha256'
            ordering=' ORDER BY rowid' if table=='events' else ''
            cursor=self.db.execute(f'SELECT {columns} FROM {table} WHERE trip_id=?'+ordering,(trip_id,))
            while True:
                rows=cursor.fetchmany(256)
                if not rows: break
                for r in rows:
                    try:
                        data=decode_checked(r['payload_json'],r['sha256'])
                        if table=='events':
                            final_state='PAUSED' if r['kind']=='RECOVERED_PAUSED' else r['kind']
                            end=data.get('recording_ended_us')
                            if end is not None:
                                if active_start is None or end<active_start or data['segment']!=active_segment:
                                    raise CorruptRecord('invalid active recording interval')
                                duration+=end-active_start; active_start=None
                            start=data.get('recording_started_us')
                            if start is not None:
                                if active_start is not None: raise CorruptRecord('overlapping recording intervals')
                                active_start=start; active_segment=data['segment']
                    except (CorruptRecord,KeyError,TypeError) as e: problem(f'{table}: {e}')
        if active_start is not None:
            if row['state']!='RECORDING' or row['boundary_us']<active_start:
                problem('unclosed recording interval disagrees with trip state')
            else: duration+=row['boundary_us']-active_start
        expected['active_duration_us']=duration
        if final_state!=row['state']: problem('lifecycle events disagree with trip state')
        keys=('active_duration_us','sample_count','valid_position_count','distance_m','distance_covered_us',
              'prediction_count','prediction_state_counts','model_distance_m','model_covered_us',
              'prediction_sigma_sum','prediction_sigma_count','model_speed_sum','model_speed_count')
        for key in keys:
            a,b=expected[key],s[key]
            equal=abs(a-b)<=max(1e-6,abs(b)*1e-10) if isinstance(a,float) else a==b
            if not equal: problem('summary differs from immutable records: '+key)
        return dict(ok=n_errors==0,scanned_samples=scanned,error_count=n_errors,errors=errors)


class TripRecorder(TripHistory):
    MAX_BATCH=500
    def __init__(self,path,*,clock=time.time,min_free_bytes=8*1024**2,max_wal_bytes=16*1024**2):
        self.path=Path(path).resolve(); self.path.parent.mkdir(parents=True,exist_ok=True)
        self.clock=clock; self.min_free_bytes=min_free_bytes; self.max_wal_bytes=max_wal_bytes
        self.trip_id=None; self.last_error=None; self.recovered_ids=[]; self.commits=0
        self._route_cache=None; self._fault_hook=None; self.db=None
        self.max_transaction_bytes=4*1024**2
        self._lock=open(str(self.path)+'.writer.lock','a+b')
        try:
            fcntl.flock(self._lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e:
            self._lock.close(); raise StorageFailure('another recorder owns this database') from e
        try:
            self.db=sqlite3.connect(self.path,timeout=.25,isolation_level=None)
            self.db.row_factory=sqlite3.Row
            self.db.execute('PRAGMA foreign_keys=ON')
            version=self.db.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0,1): raise StorageFailure('unsupported schema version; database left intact')
            if version==0 and self.db.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0]:
                raise StorageFailure('unrecognised database; refusing to initialise over existing data')
            if self.db.execute('PRAGMA quick_check').fetchone()[0]!='ok':
                raise StorageFailure('database integrity check failed; no destructive repair attempted')
            if self.db.execute('PRAGMA journal_mode=WAL').fetchone()[0]!='wal':
                raise StorageFailure('SQLite WAL is required')
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.execute('PRAGMA wal_autocheckpoint=256')
            self.db.execute('PRAGMA cache_size=-4096')
            if version==0:
                self.db.executescript(Path(__file__).with_name('schema.sql').read_text())
                fd=os.open(self.path.parent,os.O_RDONLY)
                try: os.fsync(fd)
                finally: os.close(fd)
            self._recover()
        except Exception as e:
            if self.db is not None: self.db.close()
            self._lock.close()
            if isinstance(e,sqlite3.Error): raise StorageFailure(f'database open failed: {e}') from e
            raise

    @property
    def state(self):
        return TripState.IDLE if self.trip_id is None else TripState(self._trip(self.trip_id)[0]['state'])

    def attach(self,trip_id):
        self._trip(trip_id); self.trip_id=trip_id
        return self.detail(trip_id)

    def _space(self):
        stat=os.statvfs(self.path.parent)
        if stat.f_bavail*stat.f_frsize<self.min_free_bytes:
            raise StorageFailure('storage reserve exhausted; batch not acknowledged')
        wal=Path(str(self.path)+'-wal')
        if wal.exists() and wal.stat().st_size>self.max_wal_bytes:
            self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            if wal.exists() and wal.stat().st_size>self.max_wal_bytes:
                raise StorageFailure('WAL bounded by a long-running reader; release reader and retry')

    @contextmanager
    def _transaction(self):
        try:
            self._space()
            self.db.execute('BEGIN IMMEDIATE')
            yield
            self.db.execute('COMMIT'); self.commits+=1; self.last_error=None
        except BaseException as e:
            if self.db.in_transaction:
                try: self.db.execute('ROLLBACK')
                except sqlite3.Error: pass
            self.last_error=str(e)
            if isinstance(e,(sqlite3.Error,OSError)):
                code=getattr(e,'sqlite_errorname',type(e).__name__)
                raise StorageFailure(f'{code}: transaction not acknowledged: {e}') from e
            raise

    def _event(self,trip_id,kind,details,at=None):
        payload=encode(details)
        self.db.execute('INSERT INTO events VALUES (?,?,?,?,?,?)',
            (str(uuid.uuid4()),trip_id,utc_us(self.clock()) if at is None else at,kind,payload,digest(payload)))

    def _save(self,row,summary,*,state=None,boundary=None,segment=None,end=None):
        payload=encode(summary)
        self.db.execute('''UPDATE trips SET state=?,boundary_us=?,segment=?,ended_at_us=?,
            revision=revision+1,summary_json=?,summary_sha256=? WHERE trip_id=?''',
            (state or row['state'],row['boundary_us'] if boundary is None else boundary,
             row['segment'] if segment is None else segment,end if end is not None else row['ended_at_us'],
             payload,digest(payload),row['trip_id']))

    def _recover(self):
        active=self.db.execute("SELECT trip_id FROM trips WHERE state IN ('STARTING','RECORDING')").fetchall()
        if not active: return
        with self._transaction():
            for item in active:
                row,s=self._trip(item['trip_id'])
                s['interruptions']+=1; s['last_position']=None; s['last_prediction']=None
                self._save(row,s,state='PAUSED')
                self._event(row['trip_id'],'RECOVERED_PAUSED',dict(previous_state=row['state'],
                    last_durable_timestamp_us=s['last_sample_us'],active_time_truncated_at_us=row['boundary_us'],
                    segment=row['segment'],recording_ended_us=row['boundary_us'] if row['state']=='RECORDING' else None))
                self.recovered_ids.append(row['trip_id'])

    def start(self,timestamp):
        t=utc_us(timestamp); trip_id=str(uuid.uuid4()); s=encode(empty_summary())
        with self._transaction():
            if self.db.execute("SELECT 1 FROM trips WHERE state IN ('STARTING','RECORDING')").fetchone():
                raise TripError('pause or finish the existing recording before starting another')
            self.db.execute('''INSERT INTO trips(trip_id,created_at_us,started_at_us,state,boundary_us,summary_json,summary_sha256)
                VALUES(?,?,?,'STARTING',?,?,?)''',(trip_id,utc_us(self.clock()),t,t,s,digest(s)))
            self._event(trip_id,'STARTING',{'started_at_us':t},t)
        self.trip_id=trip_id
        if self._fault_hook is not None: self._fault_hook('after_starting')
        with self._transaction():
            row,s=self._trip(trip_id); self._save(row,s,state='RECORDING')
            self._event(trip_id,'RECORDING',{'segment':0,'recording_started_us':t},t)
        return trip_id

    def _transition(self,state,timestamp,reason=None):
        if self.trip_id is None: raise TripError('no attached trip')
        t=utc_us(timestamp)
        with self._transaction():
            row,s=self._trip(self.trip_id)
            allowed={'PAUSED':('RECORDING',),'RECORDING':('PAUSED',),
                     'COMPLETED':('RECORDING','PAUSED'),'FAILED':('STARTING','RECORDING','PAUSED')}
            if row['state']==state and t==row['boundary_us']:
                return self.detail(self.trip_id)
            if row['state'] not in allowed[state]: raise TripError('invalid lifecycle transition')
            if t<row['boundary_us']: raise TripError('lifecycle timestamp goes backwards')
            if row['state']=='RECORDING': s['active_duration_us']+=t-row['boundary_us']
            s['last_position']=None; s['last_prediction']=None
            segment=row['segment']+(1 if state=='RECORDING' else 0)
            self._save(row,s,state=state,boundary=t,segment=segment,end=t if state in ('COMPLETED','FAILED') else None)
            self._event(self.trip_id,state,dict(reason=reason,segment=segment,
                recording_started_us=t if state=='RECORDING' else None,
                recording_ended_us=t if row['state']=='RECORDING' else None),t)
        return self.detail(self.trip_id)

    def pause(self,timestamp): return self._transition('PAUSED',timestamp)
    def resume(self,timestamp): return self._transition('RECORDING',timestamp)
    def complete(self,timestamp): return self._transition('COMPLETED',timestamp)
    def fail(self,timestamp,reason): return self._transition('FAILED',timestamp,str(reason))

    def _route_payload(self,route):
        if route is None: return None
        if self._route_cache is not None and self._route_cache[0] is route:
            return self._route_cache[1]
        payload=encode(asdict(route))
        if len(payload)>1024**2: raise ValueError('route snapshot exceeds 1 MiB')
        result=(payload,digest(payload)); self._route_cache=(route,result)
        return result

    def record_batch(self,events):
        """Commit <=500 final timestamp snapshots atomically; retry is idempotent.

        A returned receipt means COMMIT succeeded. There is no internal volatile
        queue. Application batching is unacknowledged until this call returns.
        """
        items=list(itertools.islice(iter(events),self.MAX_BATCH+1))
        if not items or len(items)>self.MAX_BATCH: raise ValueError('batch size must be 1..500')
        if self.trip_id is None: raise TripError('no attached trip')
        ids=[]; duplicates=0; inserted=0
        with self._transaction():
            row,s=self._trip(self.trip_id)
            if row['state']!='RECORDING': raise TripError('samples require RECORDING state')
            # Do not extend distance/model aggregation through an unreadable tail.
            if s['last_sample_us'] is not None:
                last=self.db.execute('SELECT payload_json,sha256 FROM samples WHERE trip_id=? AND timestamp_us=?',
                                     (self.trip_id,s['last_sample_us'])).fetchone()
                if last is None: raise CorruptRecord('summary references a missing tail sample')
                decode_checked(last['payload_json'],last['sha256'])
            boundary=row['boundary_us']; received=utc_us(self.clock()); batch_bytes=0
            for item in items:
                payload,pred,route=normalize(item); t=payload['timestamp_us']
                sample_id=stable_id(self.trip_id,'sample',t); ids.append(sample_id)
                route_record=None
                try: route_record=self._route_payload(route)
                except (TypeError,ValueError,AttributeError): payload['issues'].append('invalid_route_snapshot')
                if route_record is not None: payload['route_id']=stable_id(self.trip_id,'route',route_record[1])
                pred_record=None
                if pred is not None:
                    pp=encode(pred)
                    if len(pp)>128*1024: raise ValueError('prediction snapshot exceeds 128 KiB')
                    ph=digest(pp); key=pred['model_version'] or ''
                    pid=stable_id(self.trip_id,'prediction',key+':'+str(pred['timestamp_us']))
                    payload['prediction_id']=pid; payload['prediction_sha256']=ph
                    pred_record=(pid,pp,ph,key)
                text=encode(payload); sha=digest(text)
                if len(text)>128*1024: raise ValueError('sample snapshot exceeds 128 KiB')
                prior=self.db.execute('SELECT sha256,payload_json FROM samples WHERE trip_id=? AND timestamp_us=?',
                                      (self.trip_id,t)).fetchone()
                if prior is not None:
                    decode_checked(prior['payload_json'],prior['sha256'])
                    if prior['sha256']!=sha: raise SampleConflict('same timestamp has different immutable content')
                    duplicates+=1; continue
                if t<boundary or (s['last_sample_us'] is not None and t<=s['last_sample_us']):
                    raise TripError('new samples must follow the last durable sample/lifecycle boundary')
                batch_bytes+=len(text)+256
                if route_record is not None:
                    rp,rh=route_record
                    existing=self.db.execute('SELECT payload_json,sha256 FROM routes WHERE trip_id=? AND route_id=?',
                                             (self.trip_id,payload['route_id'])).fetchone()
                    if existing is None:
                        batch_bytes+=len(rp)
                        if batch_bytes>self.max_transaction_bytes: raise ValueError('transaction byte budget exceeded; split batch')
                        self.db.execute('INSERT INTO routes VALUES(?,?,?,?)',(self.trip_id,payload['route_id'],rp,rh))
                    else: decode_checked(existing['payload_json'],existing['sha256'])
                new_pred=None
                if pred_record is not None:
                    pid,pp,ph,key=pred_record
                    existing=self.db.execute('SELECT payload_json,sha256 FROM predictions WHERE trip_id=? AND prediction_id=?',
                                             (self.trip_id,pid)).fetchone()
                    if existing is None:
                        batch_bytes+=len(pp)
                        if batch_bytes>self.max_transaction_bytes: raise ValueError('transaction byte budget exceeded; split batch')
                        self.db.execute('INSERT INTO predictions VALUES(?,?,?,?,?,?,?)',
                            (self.trip_id,pid,pred['timestamp_us'],key,t,pp,ph))
                        new_pred=pred
                    else:
                        decode_checked(existing['payload_json'],existing['sha256'])
                        if existing['sha256']!=ph: raise SampleConflict('model output changed for an immutable prediction identity')
                if batch_bytes>self.max_transaction_bytes: raise ValueError('transaction byte budget exceeded; split batch')
                self.db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?)',
                    (self.trip_id,t,sample_id,row['segment'],received,payload['route_id'],payload['prediction_id'],text,sha))
                advance_summary(s,payload,new_pred,row['segment'])
                s['active_duration_us']+=t-boundary; boundary=t; inserted+=1
                if self._fault_hook is not None: self._fault_hook('after_sample_insert')
            if inserted:
                self._save(row,s,boundary=boundary)
            if self._fault_hook is not None: self._fault_hook('before_commit')
        return BatchReceipt(self.trip_id,inserted,duplicates,tuple(ids))

    def checkpoint(self):
        try: return tuple(self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone())
        except sqlite3.Error as e: raise StorageFailure(f'checkpoint failed: {e}') from e

    def storage_stats(self):
        return dict(database_bytes=self.path.stat().st_size,
                    wal_bytes=Path(str(self.path)+'-wal').stat().st_size if Path(str(self.path)+'-wal').exists() else 0,
                    page_count=self.db.execute('PRAGMA page_count').fetchone()[0],
                    freelist_pages=self.db.execute('PRAGMA freelist_count').fetchone()[0],
                    commits_this_process=self.commits,max_batch=self.MAX_BATCH,last_error=self.last_error)

    def close(self):
        # Closing does not implicitly complete/pause a trip or change timestamps.
        # A RECORDING trip will recover PAUSED on the next writer open.
        if self.db is not None:
            self.db.close(); self.db=None
        if not self._lock.closed: self._lock.close()
