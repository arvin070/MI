"""Stage-14 deterministic lifecycle, durability, corruption and integration tests."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from deploy.pipeline import PipelineOutput
from fusion import FusionOutput,FusionState,PositionFusion
from maps.location import LocationFix,FixSource,EARTH_R
from navigation import OfflineNavigator
from scripts.test_offline_navigation import fixture,coord
from trips import TripRecorder,TripHistory,TripInput,TripState,TripError,StorageFailure,CorruptRecord,SampleConflict

T=1700000000.


def event(i,*,prediction=True,extra='',timestamp=None):
    t=T+i if timestamp is None else timestamp
    # Explicit deterministic test track: 5m per second, never a production fallback.
    f=LocationFix(52.,-1+np.degrees(5*i/(EARTH_R*np.cos(np.radians(52.)))),t,
                  accuracy_m=2,speed_mps=5,heading_deg=90,source=FixSource.FUSED)
    fused=FusionOutput(t,FusionState.FUSED,f,np.eye(2)*4,5,90,10,0,(extra,) if extra else ())
    pred=PipelineOutput(t,int(i*10),5.,1.,'RELIABLE','RELIABLE','RELIABLE') if prediction else None
    return TripInput(t,fused,raw_position=replace(f,source=FixSource.GNSS),prediction=pred,
                     model_version='G2_OFFLINE_V1' if prediction else None)


def crash_worker(path,phase):
    r=TripRecorder(path,clock=lambda:T+100)
    if phase=='starting':
        r._fault_hook=lambda where: os.kill(os.getpid(),signal.SIGKILL) if where=='after_starting' else None
        r.start(T); return
    trip=r.history()['items'][0]['trip_id']; r.attach(trip); r.resume(T+5)
    r.db.execute('PRAGMA cache_size=-16')
    if phase=='during':
        count=0
        def hook(where):
            nonlocal count
            if where=='after_sample_insert':
                count+=1
                if count==31: os.kill(os.getpid(),signal.SIGKILL)
        r._fault_hook=hook
        r.record_batch([event(i,extra='x'*32000) for i in range(5,45)])
    elif phase=='after':
        receipt=r.record_batch([event(i) for i in range(5,45)])
        print(json.dumps(dict(inserted=receipt.inserted,ids=receipt.sample_ids)),flush=True)
        os.kill(os.getpid(),signal.SIGKILL)


class TripTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.path=Path(self.temp.name)/'trips.sqlite'
        self.rec=TripRecorder(self.path,clock=lambda:T+100)
    def tearDown(self):
        self.rec.close(); self.temp.cleanup()

    def test_start_pause_resume_complete_metrics_and_history(self):
        self.assertEqual(self.rec.state,TripState.IDLE)
        trip=self.rec.start(T)
        self.rec.record_batch([event(i) for i in range(6)])
        self.rec.pause(T+5)
        with self.assertRaises(TripError): self.rec.record_batch([event(6)])
        self.rec.resume(T+10); self.rec.record_batch([event(i) for i in range(10,16)])
        d=self.rec.complete(T+15)
        self.assertEqual(d['sample_count'],12)
        self.assertEqual(d['active_duration_s'],10)
        self.assertEqual(d['elapsed_duration_s'],15)
        self.assertAlmostEqual(d['distance_m'],50,delta=.001)
        self.assertAlmostEqual(d['average_speed_mps'],5,delta=.001)
        self.assertEqual(d['model_distance_m'],50)
        self.assertEqual(d['model_coverage_s'],10)
        self.assertEqual(d['model_mean_sigma'],1)
        self.assertTrue(self.rec.audit(trip)['ok'])
        self.assertEqual(self.rec.complete(T+15),d) # lifecycle retry is idempotent
        with self.assertRaises(TripError): self.rec.resume(T+16)
        h=TripHistory(self.path)
        self.assertEqual(h.detail(trip),d); self.assertEqual(h.history()['items'][0]['trip_id'],trip)
        first=h.samples(trip,limit=5); second=h.samples(trip,after_us=first['next_cursor'],limit=20)
        self.assertEqual(len(first['items'])+len(second['items']),12)
        self.assertEqual(first['items'][0]['prediction']['model_version'],'G2_OFFLINE_V1')
        h.close()

    def test_duplicates_conflicts_and_atomic_batch(self):
        trip=self.rec.start(T); original=[event(i) for i in range(5)]
        one=self.rec.record_batch(original); two=self.rec.record_batch(original)
        self.assertEqual(one.sample_ids,two.sample_ids); self.assertEqual(two.duplicates,5)
        modified=replace(event(4),prediction=replace(event(4).prediction,speed_mps=8))
        with self.assertRaises(SampleConflict): self.rec.record_batch([event(5),modified])
        self.assertEqual(self.rec.detail(trip)['sample_count'],5)
        with self.assertRaises(TripError): self.rec.record_batch([event(7),event(6)])
        self.assertEqual(self.rec.detail(trip)['sample_count'],5)
        with self.assertRaises(ValueError): self.rec.record_batch(event(i) for i in range(501))
        self.assertTrue(self.rec.audit(trip)['ok'])

    def test_unavailable_invalid_positions_and_predictions_keep_samples(self):
        trip=self.rec.start(T)
        bad=event(1); bad=replace(bad,fused=replace(bad.fused,fix=replace(bad.fused.fix,latitude=float('nan'))))
        missing=TripInput(T+2)
        invalid_model=replace(event(3),prediction=replace(event(3).prediction,speed_mps=float('nan'),state='INVALID'))
        self.rec.record_batch([event(0),bad,missing,invalid_model,event(4)])
        d=self.rec.detail(trip); self.assertEqual(d['sample_count'],5); self.assertEqual(d['valid_position_count'],3)
        self.assertAlmostEqual(d['distance_m'],5,delta=.001)
        self.assertEqual(d['model_coverage_s'],1) # no integration across missing/invalid model data
        rows=self.rec.samples(trip)['items']
        self.assertIsNone(rows[1]['payload']['fusion']['fix']['latitude'])
        self.assertIsNone(rows[2]['payload']['fusion']); self.assertIsNone(rows[2]['prediction'])
        self.assertIsNone(rows[3]['prediction']['speed_mps'])
        self.assertTrue(self.rec.audit(trip)['ok'])

    def test_prediction_deduplication_versions_and_gap_coverage(self):
        trip=self.rec.start(T)
        same=event(0).prediction
        inputs=[replace(event(i/10),prediction=same) for i in range(10)]
        self.rec.record_batch(inputs)
        self.assertEqual(self.rec.detail(trip)['prediction_count'],1)
        self.rec.record_batch([event(1),replace(event(2),model_version='OTHER_MODEL')])
        d=self.rec.detail(trip)
        self.assertEqual(d['prediction_count'],3); self.assertEqual(d['model_coverage_s'],1)
        self.assertEqual(d['model_distance_m'],5)
        self.assertTrue(self.rec.audit(trip)['ok'])

    def test_recovery_pauses_preserves_id_and_does_not_bridge_crash(self):
        trip=self.rec.start(T); self.rec.record_batch([event(i) for i in range(5)])
        self.rec.close(); self.rec=TripRecorder(self.path,clock=lambda:T+10)
        self.assertEqual(self.rec.recovered_ids,[trip])
        d=self.rec.attach(trip); self.assertEqual(d['state'],'PAUSED'); self.assertEqual(d['active_duration_s'],4)
        self.rec.resume(T+10); self.rec.record_batch([event(10),event(11)])
        d=self.rec.complete(T+11)
        self.assertEqual(d['interruptions'],1); self.assertEqual(d['active_duration_s'],5)
        self.assertAlmostEqual(d['distance_m'],25,delta=.001)
        self.assertTrue(self.rec.audit(trip)['ok'])

    def test_real_process_kill_during_transaction_and_after_ack(self):
        trip=self.rec.start(T); self.rec.record_batch([event(i) for i in range(5)]); self.rec.pause(T+4)
        self.rec.close()
        for phase,count in [('during',5),('after',45)]:
            p=subprocess.run([sys.executable,'-m','scripts.test_trip_recording','worker',str(self.path),phase],
                             capture_output=True,text=True)
            self.assertEqual(p.returncode,-signal.SIGKILL,p.stderr)
            self.rec=TripRecorder(self.path,clock=lambda:T+100)
            d=self.rec.attach(trip)
            self.assertEqual(d['sample_count'],count); self.assertEqual(d['state'],'PAUSED')
            self.assertTrue(self.rec.audit(trip)['ok'])
            if phase=='after':
                ack=json.loads(p.stdout); self.assertEqual(ack['inserted'],40)
                self.rec.resume(T+44)
                receipt=self.rec.record_batch([event(i) for i in range(5,45)])
                self.assertEqual(receipt.duplicates,40); self.assertEqual(receipt.sample_ids,tuple(ack['ids']))
            self.rec.close()

    def test_crash_while_starting(self):
        self.rec.close()
        p=subprocess.run([sys.executable,'-m','scripts.test_trip_recording','worker',str(self.path),'starting'],capture_output=True)
        self.assertEqual(p.returncode,-signal.SIGKILL)
        self.rec=TripRecorder(self.path,clock=lambda:T+10)
        self.assertEqual(len(self.rec.recovered_ids),1)
        trip=self.rec.recovered_ids[0]; self.assertEqual(self.rec.attach(trip)['state'],'PAUSED')
        self.rec.fail(T+10,'startup interrupted')
        self.assertEqual(self.rec.detail(trip)['sample_count'],0)

    def test_sqlite_full_rollback_and_retry(self):
        trip=self.rec.start(T); self.rec.record_batch([event(0)])
        pages=self.rec.db.execute('PRAGMA page_count').fetchone()[0]
        self.rec.db.execute(f'PRAGMA max_page_count={pages+2}')
        batch=[event(i,extra='large'*12000) for i in range(1,11)]
        with self.assertRaises(StorageFailure) as error: self.rec.record_batch(batch)
        self.assertIn('SQLITE_FULL',str(error.exception))
        self.assertEqual(self.rec.detail(trip)['sample_count'],1)
        self.assertEqual(self.rec.state,TripState.RECORDING)
        self.rec.db.execute('PRAGMA max_page_count=100000')
        self.assertEqual(self.rec.record_batch(batch).inserted,10)
        self.assertTrue(self.rec.audit(trip)['ok'])

    def test_storage_reserve_and_second_writer(self):
        trip=self.rec.start(T); self.rec.record_batch([event(0)])
        with self.assertRaises(StorageFailure): TripRecorder(self.path)
        self.rec.min_free_bytes=2**70
        with self.assertRaises(StorageFailure): self.rec.record_batch([event(1)])
        self.assertEqual(self.rec.detail(trip)['sample_count'],1)
        self.rec.min_free_bytes=0
        self.assertEqual(self.rec.record_batch([event(1)]).inserted,1)

    def test_corrupt_row_isolated_without_deletion(self):
        trip=self.rec.start(T); self.rec.record_batch([event(i) for i in range(4)])
        with self.assertRaises(sqlite3.IntegrityError):
            self.rec.db.execute('UPDATE samples SET payload_json=?',('{}',))
        self.rec.db.execute('DROP TRIGGER immutable_samples_update')
        self.rec.db.execute('UPDATE samples SET payload_json=? WHERE timestamp_us=?',('{}',int((T+1)*1e6)))
        page=self.rec.samples(trip)['items']; self.assertTrue(page[1]['corrupt'])
        self.assertNotIn('corrupt',page[0]); self.assertNotIn('corrupt',page[2])
        self.assertFalse(self.rec.audit(trip)['ok'])
        self.assertEqual(self.rec.detail(trip)['sample_count'],4)
        self.rec.record_batch([event(4)]) # a corrupt old row does not erase valid data
        self.assertEqual(self.rec.detail(trip)['sample_count'],5)

    def test_corrupt_database_is_not_recreated(self):
        self.rec.close(); corrupt=Path(self.temp.name)/'corrupt.sqlite'; original=b'not a sqlite database'*100
        corrupt.write_bytes(original)
        with self.assertRaises(StorageFailure): TripRecorder(corrupt)
        self.assertEqual(corrupt.read_bytes(),original)

    def test_summary_corruption_and_immutable_identity(self):
        trip=self.rec.start(T)
        with self.assertRaises(sqlite3.IntegrityError):
            self.rec.db.execute('UPDATE trips SET started_at_us=1')
        self.rec.db.execute("UPDATE trips SET summary_json='{}'")
        with self.assertRaises(CorruptRecord): self.rec.detail(trip)
        self.assertTrue(self.rec.history()['items'][0]['corrupt'])
        with self.assertRaises(CorruptRecord): self.rec.record_batch([event(0)])

    def test_real_fusion_navigation_route_snapshot_and_model(self):
        fusion=PositionFusion(); nav=OfflineNavigator(fixture()); trip=self.rec.start(T)
        events=[]
        for i in range(5):
            raw=LocationFix(*coord(20+i*5,0),T+i,accuracy_m=2,speed_mps=5,heading_deg=90,source=FixSource.GNSS)
            fused=fusion.push_gnss(raw)
            n=nav.start(coord(180,0),fused) if i==0 else nav.update(fused,raw_gnss=raw)
            events.append(TripInput(T+i,fused,n,raw,event(i).prediction,'G2_OFFLINE_V1'))
        self.rec.record_batch(events)
        self.assertEqual(self.rec.db.execute('SELECT count(*) FROM routes').fetchone()[0],1)
        rows=self.rec.samples(trip)['items']
        route_id=rows[0]['payload']['route_id']; route=self.rec.route(trip,route_id)
        self.assertGreater(route['distance_m'],150)
        self.assertEqual(rows[-1]['payload']['navigation']['state'],'ACTIVE')
        self.assertEqual(rows[-1]['payload']['raw_position']['source'],'gnss')
        self.assertTrue(self.rec.audit(trip)['ok'])

    def test_failure_lifecycle_and_history_pagination(self):
        first=self.rec.start(T); self.rec.record_batch([event(0)]); self.rec.fail(T+1,'operator cancelled')
        second=self.rec.start(T+2); self.rec.complete(T+3)
        page=self.rec.history(limit=1); self.assertEqual(page['items'][0]['trip_id'],second)
        page=self.rec.history(limit=1,before=page['next_cursor']); self.assertEqual(page['items'][0]['trip_id'],first)
        self.assertEqual(self.rec.detail(first)['state'],'FAILED')
        self.assertEqual(self.rec.detail(first)['sample_count'],1)

    def test_pinned_reader_wal_backpressure_is_recoverable(self):
        trip=self.rec.start(T); self.rec.record_batch([event(0)]); self.rec.checkpoint()
        self.rec.max_wal_bytes=128*1024
        reader=sqlite3.connect(self.path,isolation_level=None)
        reader.execute('BEGIN'); reader.execute('SELECT count(*) FROM samples').fetchone()
        failed=None; accepted=1
        try:
            for i in range(1,100):
                try:
                    self.rec.record_batch([event(i,extra='x'*8000)]); accepted+=1
                except StorageFailure as e:
                    self.assertIn('WAL',str(e)); failed=i; break
            self.assertIsNotNone(failed)
            self.assertEqual(self.rec.detail(trip)['sample_count'],accepted)
            self.assertLess(self.rec.storage_stats()['wal_bytes'],512*1024)
        finally:
            reader.execute('ROLLBACK'); reader.close()
        self.assertEqual(self.rec.record_batch([event(failed,extra='x'*8000)]).inserted,1)
        self.assertTrue(self.rec.audit(trip)['ok'])

    def test_transaction_byte_budget_and_model_conflict(self):
        trip=self.rec.start(T); self.rec.record_batch([event(0)])
        self.rec.max_transaction_bytes=2000
        with self.assertRaises(ValueError): self.rec.record_batch([event(1,extra='x'*5000)])
        self.assertEqual(self.rec.detail(trip)['sample_count'],1)
        self.rec.max_transaction_bytes=4*1024**2
        conflicting=replace(event(1),prediction=replace(event(0).prediction,speed_mps=9))
        with self.assertRaises(SampleConflict): self.rec.record_batch([conflicting])
        self.assertEqual(self.rec.detail(trip)['sample_count'],1)

    def test_frozen_previous_stages(self):
        for name,sha in json.loads(Path('results/stage14/baseline_hashes.json').read_text()).items():
            self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(),sha,name)
        manifest=next(Path('results').glob('stage10*/G2_OFFLINE_V1.sha256'))
        for line in manifest.read_text().splitlines():
            sha,name=line.split(maxsplit=1); p=Path(name)
            if not p.exists(): p=manifest.parent/name
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),sha,name)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker': crash_worker(sys.argv[2],sys.argv[3])
    else: unittest.main(verbosity=2)
