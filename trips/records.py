"""Snapshots of Stage-12/13 and frozen-model output, without invented values."""
from dataclasses import dataclass, asdict, is_dataclass
from enum import Enum
import hashlib
import json
import math
import uuid


class TripState(str, Enum):
    IDLE='IDLE'
    STARTING='STARTING'
    RECORDING='RECORDING'
    PAUSED='PAUSED'
    COMPLETED='COMPLETED'
    FAILED='FAILED'


class TripError(RuntimeError):
    pass


class StorageFailure(TripError):
    """No durability acknowledgement was issued; caller retains/retries the batch."""


class CorruptRecord(TripError):
    pass


class SampleConflict(TripError):
    pass


@dataclass(frozen=True)
class TripInput:
    timestamp: float
    fused: object | None = None
    navigation: object | None = None
    raw_position: object | None = None
    prediction: object | None = None
    model_version: str | None = None


@dataclass(frozen=True)
class BatchReceipt:
    trip_id: str
    inserted: int
    duplicates: int
    sample_ids: tuple
    durable: bool = True


def utc_us(t):
    if not isinstance(t, (int,float)) or not math.isfinite(t) or not 0 < t < 1e11:
        raise ValueError('finite positive UTC seconds required')
    return int(round(t*1_000_000))


def clean(value):
    """JSON-only representation; nonfinite measurements become explicit nulls."""
    if isinstance(value,Enum): return value.value
    if value is None or isinstance(value,(str,bool,int)): return value
    if isinstance(value,float): return value if math.isfinite(value) else None
    if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean(v) for v in value]
    if hasattr(value,'tolist'): return clean(value.tolist())
    if is_dataclass(value): return clean(asdict(value))
    raise ValueError(f'unsupported record value {type(value).__name__}')


def encode(value):
    return json.dumps(clean(value),sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(payload):
    return hashlib.sha256(payload.encode()).hexdigest()


def decode_checked(payload,sha):
    if digest(payload) != sha: raise CorruptRecord('record checksum mismatch')
    try: return json.loads(payload)
    except (ValueError,TypeError) as e: raise CorruptRecord('invalid record JSON') from e


def stable_id(trip_id,kind,key):
    return str(uuid.uuid5(uuid.UUID(trip_id),kind+':'+str(key)))


def snapshot_fix(fix):
    if fix is None: return None
    return clean({k:getattr(fix,k,None) for k in
        ('latitude','longitude','timestamp','altitude_m','speed_mps','heading_deg','accuracy_m','source')})


def normalize(event):
    """A bad subsystem does not discard good samples from another subsystem."""
    t=utc_us(event.timestamp); issues=[]; fused=event.fused
    fusion=None; position_ok=False
    if fused is not None:
        try:
            fix=fused.fix
            fusion=clean(dict(state=fused.state, timestamp=fused.timestamp, fix=snapshot_fix(fix),
                             covariance_en=fused.covariance_en,radius95_m=fused.radius95_m,
                             body_heading_deg=fused.heading_deg,heading_sigma_deg=fused.heading_sigma_deg,
                             gnss_age_s=fused.gnss_age_s,correction_m=fused.correction_m,reasons=fused.reasons))
            position_ok=(fix is not None and fix.is_valid and
                         utc_us(fix.timestamp)==t and utc_us(fused.timestamp)==t and
                         str(getattr(fused.state,'value',fused.state))!='UNAVAILABLE')
            if not position_ok: issues.append('fused_position_invalid_unavailable_or_unsynchronised')
        except (AttributeError,TypeError,ValueError,OverflowError):
            fusion=None; issues.append('invalid_fusion_output')
    else: issues.append('fused_position_unavailable')
    raw=event.raw_position
    nav=event.navigation
    if raw is None and nav is not None: raw=getattr(nav,'raw_gnss',None)
    raw_data=None
    if raw is not None:
        try:
            raw_data=snapshot_fix(raw)
            if not raw.is_valid: issues.append('invalid_raw_position')
        except (AttributeError,ValueError,TypeError): issues.append('invalid_raw_position'); raw_data=None
    navigation=None; route=None
    if nav is not None:
        try:
            navigation=clean({k:getattr(nav,k) for k in
                ('state','route_revision','distance_along_m','remaining_m','travelled_m',
                 'remaining_time_s','maneuver_distance_m','message')})
            navigation['next_maneuver']=clean(nav.next_maneuver)
            navigation['position_timestamp']=None if nav.fused is None else clean(nav.fused.timestamp)
            if nav.fused is None or utc_us(nav.fused.timestamp)!=t:
                issues.append('navigation_not_current')
            route=nav.route
            if nav.match is not None:
                navigation['matched_position']=clean(nav.match.position)
                navigation['match_reason']=nav.match.reason
        except (AttributeError,ValueError,TypeError):
            navigation=None; route=None; issues.append('invalid_navigation_output')
    pred=event.prediction
    if pred is None and nav is not None: pred=getattr(nav,'prediction',None)
    prediction=None
    if pred is not None:
        try:
            stamp=utc_us(pred.t)
            if pred.state not in ('RELIABLE','DEGRADED','UNRELIABLE','INVALID'):
                raise ValueError('unknown prediction reliability state')
            prediction=clean(dict(timestamp_us=stamp,model_version=event.model_version,
                speed_mps=pred.speed_mps,sigma=pred.sigma,state=pred.state,
                gate_state=pred.gate_state,stream_state=pred.stream_state,
                flags=pred.flags,reasons=pred.reasons,anomaly=pred.anomaly,gyro_anomaly=pred.gyro_anomaly))
            if event.model_version is None: issues.append('prediction_version_unknown')
            elif not isinstance(event.model_version,str) or not 0<len(event.model_version)<=128:
                raise ValueError('invalid model version')
            if not 0<=t-stamp<=2_000_000: issues.append('prediction_not_current')
            if prediction['speed_mps'] is None or prediction['sigma'] is None:
                issues.append('prediction_nonfinite')
        except (AttributeError,ValueError,TypeError,OverflowError):
            issues.append('invalid_prediction_output'); prediction=None
    else: issues.append('prediction_unavailable')
    payload=dict(timestamp_us=t,fusion=fusion,position_valid=bool(position_ok),raw_position=raw_data,
                 navigation=navigation,prediction_id=None,route_id=None,issues=issues)
    return payload,prediction,route


def empty_summary():
    return dict(sample_count=0,valid_position_count=0,active_duration_us=0,
                distance_m=0.,distance_covered_us=0,distance_rejected_intervals=0,
                prediction_count=0,prediction_state_counts={},model_distance_m=0.,
                model_covered_us=0,prediction_sigma_sum=0.,prediction_sigma_count=0,
                model_speed_sum=0.,model_speed_count=0,interruptions=0,last_sample_us=None,
                last_position=None,last_prediction=None,last_navigation=None)


def advance_summary(s,p,pred,segment):
    t=p['timestamp_us']; s['sample_count']+=1; s['last_sample_us']=t
    if p['position_valid']: s['valid_position_count']+=1
    f=p['fusion']; usable=False
    if p['position_valid'] and f is not None:
        r=f['radius95_m']
        usable=(f['state']!='DEGRADED' and r is not None and 0<r<=50 and
                f['correction_m'] is not None and 0<=f['correction_m']<=10)
    prev=s['last_position']
    current=None
    if usable:
        fix=f['fix']; current=dict(t=t,lat=fix['latitude'],lon=fix['longitude'],segment=segment)
        if prev is not None and prev['segment']==segment:
            dt=t-prev['t']
            if 0<dt<=5_000_000:
                # Reuse the existing geographic distance primitive; never snap
                # the recorded fused trajectory to the navigation road geometry.
                from maps.location import haversine_m
                d=haversine_m(prev['lat'],prev['lon'],current['lat'],current['lon'])
                if d/(dt/1e6)<=90:
                    s['distance_m']+=d; s['distance_covered_us']+=dt
                else: s['distance_rejected_intervals']+=1
            else: s['distance_rejected_intervals']+=1
    elif prev is not None: s['distance_rejected_intervals']+=1
    s['last_position']=current
    if p['navigation'] is not None and 'navigation_not_current' not in p['issues']:
        s['last_navigation']=p['navigation']
    if pred is not None:
        s['prediction_count']+=1
        state=pred['state']; counts=s['prediction_state_counts']; counts[state]=counts.get(state,0)+1
        speed,sigma=pred['speed_mps'],pred['sigma']
        valid=(isinstance(speed,(int,float)) and 0<=speed<=150 and
               isinstance(sigma,(int,float)) and 0<sigma<=50)
        if sigma is not None and isinstance(sigma,(int,float)) and sigma>0:
            s['prediction_sigma_sum']+=sigma; s['prediction_sigma_count']+=1
        if speed is not None and isinstance(speed,(int,float)) and 0<=speed<=150:
            s['model_speed_sum']+=speed; s['model_speed_count']+=1
        reliable=(valid and state=='RELIABLE' and pred['model_version'] is not None and
                  0<=t-pred['timestamp_us']<=2_000_000)
        previous=s['last_prediction']; current=None
        if reliable:
            current=dict(t=pred['timestamp_us'],speed=speed,version=pred['model_version'],segment=segment)
            if previous is not None and previous['segment']==segment and previous['version']==current['version']:
                dt=current['t']-previous['t']
                if 0<dt<=2_000_000:
                    s['model_distance_m']+=(current['speed']+previous['speed'])*.5*dt/1e6
                    s['model_covered_us']+=dt
        s['last_prediction']=current
    elif p['prediction_id'] is None:
        s['last_prediction']=None


def public_summary(row,s):
    active=s['active_duration_us']/1e6
    return dict(trip_id=row['trip_id'],state=row['state'],created_at_us=row['created_at_us'],
                started_at_us=row['started_at_us'],ended_at_us=row['ended_at_us'],revision=row['revision'],
                last_durable_timestamp_us=s['last_sample_us'],sample_count=s['sample_count'],
                valid_position_count=s['valid_position_count'],distance_m=s['distance_m'],
                active_duration_s=active,elapsed_duration_s=(row['ended_at_us']-row['started_at_us'])/1e6 if row['ended_at_us'] else None,
                average_speed_mps=s['distance_m']/active if active>0 and s['distance_covered_us']>0 else None,
                position_coverage_s=s['distance_covered_us']/1e6,
                distance_rejected_intervals=s['distance_rejected_intervals'],interruptions=s['interruptions'],
                prediction_count=s['prediction_count'],prediction_state_counts=s['prediction_state_counts'],
                model_distance_m=s['model_distance_m'],model_coverage_s=s['model_covered_us']/1e6,
                model_mean_speed_mps=s['model_speed_sum']/s['model_speed_count'] if s['model_speed_count'] else None,
                model_mean_sigma=s['prediction_sigma_sum']/s['prediction_sigma_count'] if s['prediction_sigma_count'] else None,
                navigation=s['last_navigation'])
