/* Native live mode. No fixture fetches, replay timers or route-derived positions. */
window.LiveConsole = (() => {
  'use strict';
  let live=true, poll=null, frame=null, state={}, lastJson='', lastDelivery=0, hooks;
  let previous=null, target=null, shown=null, received=0, heading=null;
  let track=[];
  const el=id=>document.getElementById(id);
  const text=(id,value)=>{ el(id).textContent=value == null ? '—' : String(value); };
  const number=(value,d=1)=>Number.isFinite(value)?value.toFixed(d):'—';
  const valid=p=>p && Number.isFinite(p.latitude) && Number.isFinite(p.longitude);
  const delta=(a,b)=>(b-a+540)%360-180;
  function boot(callbacks) {
    hooks=callbacks;
    const controls=document.createElement('div');
    controls.className='live-controls';
    controls.innerHTML='<button id="modeLive">Live</button><button id="modeReplay">Replay</button><button id="liveStart">Start navigation</button><button id="liveStop">Stop</button>';
    document.querySelector('main').prepend(controls);
    const panel=document.createElement('section');
    panel.id='nativeLive';
    panel.innerHTML=`
      <div class="card"><div class="hd"><h2>Live navigation</h2><span id="liveState" class="chip">STOPPED</span></div>
      <div class="bd"><p id="liveMessage">Start navigation while the phone is stationary for calibration.</p>
      <div class="row"><span>Speed</span><b id="liveSpeed">—</b></div>
      <div class="row"><span>Heading</span><b id="liveHeading">—</b></div>
      <div class="row"><span>Position · raw estimate</span><span id="livePosition">—</span></div>
      <div class="row"><span>95% uncertainty</span><span id="liveRadius">—</span></div>
      <div class="row"><span>GNSS</span><span id="liveGnss">—</span></div>
      <div class="row"><span>Road match</span><span id="liveMatch">—</span></div>
      <div class="row"><span>Calibration</span><span id="liveCalibration">—</span></div>
      <div class="row"><span>Inference gate</span><span id="liveGate">—</span></div>
      <div id="liveHealth" class="note warn"></div></div></div>
      <div class="card"><div class="hd"><h2>Offline roads</h2><select id="liveCamera" aria-label="Map orientation"><option value="north">North up</option><option value="heading">Heading up</option></select></div>
      <canvas id="nativeMap" style="width:100%;height:340px;display:block"></canvas>
      <div class="bd"><span id="liveMapNote">No position</span><p>Filled marker: display position. Hollow circle: raw estimate.</p></div></div>
      <div class="card"><div class="hd"><h2>Destination</h2><span id="liveNavState" class="chip">IDLE</span></div>
      <div class="bd"><form id="liveDestination"><input id="destLat" type="number" step="any" min="-90" max="90" placeholder="Latitude" aria-label="Destination latitude" required>
      <input id="destLon" type="number" step="any" min="-180" max="180" placeholder="Longitude" aria-label="Destination longitude" required><button>Route offline</button></form>
      <p id="liveGuidance">Choose a destination after acquiring a position.</p><p id="liveRemaining"></p></div></div>`;
    document.querySelector('main').append(panel);
    el('modeLive').onclick=()=>switchMode(true);
    el('modeReplay').onclick=()=>switchMode(false);
    el('liveStart').onclick=()=>{ if(!live) switchMode(true); window.OfflineDrive.start(); };
    el('liveStop').onclick=()=>window.OfflineDrive.stop();
    el('liveDestination').onsubmit=e=>{
      e.preventDefault();
      const lat=Number(el('destLat').value),lon=Number(el('destLon').value);
      window.OfflineDrive.destination(lat,lon);
    };
    document.addEventListener('visibilitychange',()=>{
      if(document.hidden) pause(); else if(live) resume();
    });
    addEventListener('pagehide',pause);
    addEventListener('pageshow',()=>{if(live) resume();});
    switchMode(true);
  }
  function switchMode(next) {
    pause(); live=next;
    document.body.classList.toggle('live-mode',live);
    el('nativeLive').hidden=!live;
    el('liveStart').hidden=!live; el('liveStop').hidden=!live;
    hooks.pauseReplay();
    if(live) { text('screenTitle','Live drive'); text('modelVer','G2_OFFLINE_V1 · LIVE'); lastJson=''; resume(); }
    else { window.OfflineDrive.stop(); hooks.replay(); }
  }
  function pause() { clearInterval(poll); poll=null; cancelAnimationFrame(frame); frame=null; }
  function resume() {
    if(document.hidden || poll!=null) return;
    read(); poll=setInterval(read,200); frame=requestAnimationFrame(draw);
  }
  function read() {
    let raw;
    try {
      raw=window.OfflineDrive.snapshot();
      if(raw===lastJson) {
        if(state.runtime==='RUNNING' && performance.now()-lastDelivery>2500)
          state={runtime:'STALE',message:'Navigation worker has not delivered a recent state.'};
        else return;
      } else {
        lastJson=raw; lastDelivery=performance.now(); state=JSON.parse(raw);
      }
    } catch(e) { state={runtime:'ERROR',message:'Native bridge: '+e.message}; }
    const p=state.position;
    const available=valid(p) && p.quality_state!=='UNAVAILABLE' && state.runtime==='RUNNING';
    if(available) {
      const display=valid(state.matched)?state.matched:p;
      if(!target || target.timestamp!==p.timestamp || target.latitude!==display.latitude || target.longitude!==display.longitude) {
        previous=shown || display;
        target={latitude:display.latitude,longitude:display.longitude,timestamp:p.timestamp};
        received=performance.now();
        // Never invent a heading when fusion reports no course, particularly
        // at rest. A circle then replaces the directional marker.
        heading=Number.isFinite(p.heading)?p.heading:null;
        track.push([p.latitude,p.longitude]); if(track.length>600) track.shift();
      }
    } else { previous=null; target=null; shown=null; heading=null; track=[]; }
    text('liveState',state.runtime);
    text('statusChips','LIVE · '+(state.runtime || 'UNAVAILABLE'));
    text('liveMessage',state.message || state.sensors || 'Waiting for sensors');
    text('liveSpeed',available && p.speed!=null ? number(p.speed*3.6)+' km/h' : '—');
    text('liveHeading',available && p.heading!=null?number(p.heading,0)+'°':'Unknown');
    text('livePosition',available?number(p.latitude,6)+', '+number(p.longitude,6):'—');
    text('liveRadius',available?number(p.uncertainty)+' m':'—');
    text('liveGnss',(state.gnss_provider || 'UNKNOWN')+' · accepted fix age '+number(p?.gnss_age_s)+' s');
    text('liveMatch',state.match_reason || p?.map_match_state || 'Unavailable');
    text('liveCalibration',state.calibration?.valid?'Stationary bias acquired':'Not calibrated · keep phone still at startup');
    text('liveGate',state.prediction?state.prediction.state+' · '+state.prediction.reasons.join(', '):'No current prediction');
    const reasons=Object.values(state.status?.health?.reasons || {});
    text('liveHealth',reasons.concat(['Dropped packets: '+(state.dropped_sensor_packets || 0),
      'Obsolete packets: '+(state.obsolete_sensor_packets || 0)]).join(' · '));
    text('liveNavState',state.navigation?.state || (state.status?.health?.navigation===false?'MAP_UNAVAILABLE':'IDLE'));
    const nav=state.navigation;
    text('liveGuidance',nav?.next_maneuver?
      number(nav.maneuver_distance_m,0)+' m · '+nav.next_maneuver.instruction:
      nav?.message || 'Choose a destination after acquiring a position.');
    text('liveRemaining',nav?.remaining_m!=null?number(nav.remaining_m/1000,2)+' km remaining · '+number(nav.remaining_time_s/60,0)+' min':'');
    text('liveMapNote',!available?'No live position':state.roads?.length?'Local road graph · camera follows live position':'No road coverage here · showing raw estimate');
  }
  function draw(now) {
    if(!live || document.hidden) { frame=null; return; }
    const cv=el('nativeMap'), w=cv.clientWidth,h=cv.clientHeight,dpr=Math.min(devicePixelRatio || 1,3);
    if(cv.width!==Math.round(w*dpr) || cv.height!==Math.round(h*dpr)) { cv.width=Math.round(w*dpr); cv.height=Math.round(h*dpr); }
    const g=cv.getContext('2d'); g.setTransform(dpr,0,0,dpr,0,0); g.clearRect(0,0,w,h);
    g.fillStyle='#0A1014'; g.fillRect(0,0,w,h);
    if(target && previous) {
      const alpha=Math.min(1,Math.max(0,(now-received)/200));
      shown={latitude:previous.latitude+(target.latitude-previous.latitude)*alpha,
        longitude:previous.longitude+delta(previous.longitude,target.longitude)*alpha};
      const camera=el('liveCamera').value==='heading' && heading!=null?heading*Math.PI/180:0;
      const scale=Math.min(w,h)/1000; // fixed 1000 m viewport; route never advances the marker
      const project=p=>{
        const x=delta(shown.longitude,p[1])*Math.PI/180*6371008.8*Math.cos(shown.latitude*Math.PI/180);
        const y=-(p[0]-shown.latitude)*Math.PI/180*6371008.8;
        return [w/2+(x*Math.cos(camera)+y*Math.sin(camera))*scale,
          h/2+(-x*Math.sin(camera)+y*Math.cos(camera))*scale];
      };
      const line=(points,color,width)=>{
        if(!points?.length) return;
        g.beginPath(); points.forEach((p,i)=>{const [x,y]=project(p);i?g.lineTo(x,y):g.moveTo(x,y);});
        g.strokeStyle=color;g.lineWidth=width;g.stroke();
      };
      for(const road of state.roads || []) line(road,'#36515c',2);
      line(state.route?.polyline,'#3DD6F5',4);
      line(track,'#49D17E',1);
      const p=state.position;
      if(valid(p)) {
        const [x,y]=project([p.latitude,p.longitude]);
        if(Number.isFinite(p.uncertainty)) {
          g.beginPath();g.arc(x,y,Math.min(2000,p.uncertainty)*scale,0,Math.PI*2);
          g.fillStyle='rgba(61,214,245,.08)';g.fill();g.strokeStyle='#426774';g.lineWidth=1;g.stroke();
        }
        g.beginPath();g.arc(x,y,6,0,Math.PI*2);g.strokeStyle='#eee';g.stroke();
      }
      g.save();g.translate(w/2,h/2);
      g.fillStyle='#DCE8EC';g.strokeStyle='#0A1014';g.lineWidth=2;
      g.beginPath();
      if(heading!=null) {
        g.rotate(heading*Math.PI/180-camera);
        g.moveTo(0,-13);g.lineTo(9,10);g.lineTo(0,5);g.lineTo(-9,10);g.closePath();
      } else g.arc(0,0,6,0,Math.PI*2);
      g.fill();g.stroke();g.restore();
    }
    frame=requestAnimationFrame(draw);
  }
  return {boot,isLive:()=>live};
})();
