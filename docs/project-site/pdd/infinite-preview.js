import {Scene} from './showcase-camera.js';
import {PartitionedRenderer} from './infinite-chunks.js';
import {InfiniteCamera,axes,blend} from './infinite-camera.js';
import {bindCityInput} from './infinite-input.js';
import {CityMap} from './infinite-map.js';
import {cellAt,cellCenter,intersectVoxel,nearestGround,voxelAt} from './infinite-navigation.js';
import {policy,safeSegment} from './infinite-road-geometry.js';
import {easeHeading,poseAt,stepMotion,inspectAhead} from './infinite-route-motion.js';

const get=id=>document.getElementById(id);
const stage=get('infinite-stage'),pane=get('infinite-pane'),canvas=pane.querySelector('.pdd-gl');
const status=get('infinite-status'),mapPanel=get('infinite-map-panel');
const assets=new URL('./infinite-data/',import.meta.url),urls=new URLSearchParams(location.search);
const rootFor=key=>key==='2x1'?assets:new URL(key+'/',assets);
const bounds=meta=>[meta.origin_xyz,meta.origin_xyz.map((n,i)=>n+meta.full_extent_m[i])];
const clamp=(n,a,b)=>Math.min(b,Math.max(a,n));
const aspect=()=>canvas.clientWidth/Math.max(1,canvas.clientHeight);
const camera=new InfiniteCamera();
const scene=new Scene(pane,camera,redraw,{bindInput:false});
const map=new CityMap(get('infinite-map'),pickMap);
const rawCache=new Map(),manifestCache=new Map(),navigationCache=new Map();
const eyeHeight=1.65;
let frame=0,lastTime=0,spinning=false,loading=false;
let source,scale='s3',active=null,viewVersion=0,layoutVersion=0;
let layout='3x2',worker,nav,navTask,fine,fineRaw,activeRaw,palette,labels;
let chosen=null,pointRole='',start=-1,end=-1,planId=0;
let track=null,progress=0,playing=false,follow=true,playingSpeed=1,walkHeight=eyeHeight;
let rejectedSweeps=0,blockedStops=0,velocity=0,routeMapView=false,requestStarted=0,requestData,routeStats,limit=null,nextCheck=0;
const uiMode=()=>routeMapView?'route':camera.mode;
const measure=(label,start)=>performance.measure('pdd-'+label,{start,end:performance.now()});
let loadStart=0,renderMs=0,navMs=0,finishNavigation;
if(urls.get('embed')==='1')document.documentElement.classList.add('infinite-embedded');
if(matchMedia('(max-width: 560px)').matches)mapPanel.open=false;

function notice(message=''){status.textContent=message;}

function redraw(){
  if(frame)return;
  frame=requestAnimationFrame(now=>{
    frame=0;
    const dt=lastTime?Math.min(.15,(now-lastTime)/1000):0;
    lastTime=now;
    const navigating=camera.mode==='free'&&input.down.size>0;
    let animated=camera.animate(dt,input.dragging());
    if(spinning&&camera.mode==='orbit'){camera.azimuth+=dt*.26;animated=true;}
    if(navigating){moveFree(dt);animated=true;}
    if(track&&camera.mode==='route'&&(playing||velocity>0)){
      advanceRoute(now,dt);
      animated=true;
    }
    scene.draw();
    const state=camera.view(aspect());
    if(mapPanel.open)map.draw({camera:state,selected:chosen,start:point(start),end:point(end),path:track?.points});
    pane.dataset.mode=uiMode();
    pane.dataset.route=JSON.stringify({start,end,status:planState,progress,length:track?.length??0,points:track?.points.length??0,
      selected:chosen,playing,following:follow,velocity,rejectedSweeps,blockedStops});
    if(renderMs===0&&active&&Number(pane.dataset.instances)>0&&(!active.chunks||Number(canvas.dataset.drawQuads)>0)){
      renderMs=performance.now()-loadStart;
      pane.dataset.renderMs=renderMs.toFixed(1);
    }
    if(animated)redraw();
    else lastTime=0;
  });
}

async function readManifest(key){
  if(!manifestCache.has(key)){
    const response=await fetch(new URL('manifest.json',rootFor(key)));
    if(!response.ok)throw new Error('无法读取场景清单。');
    manifestCache.set(key,await response.json());
  }
  return manifestCache.get(key);
}

function readVolume(meta,key){
  const url=new URL(meta.url,rootFor(key)).href;
  if(!rawCache.has(url))rawCache.set(url,(async()=>{
    const response=await fetch(url);
    if(!response.ok||!response.body)throw new Error('无法读取原生体素。');
    const raw=new Uint8Array(await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
    const checksum=[...new Uint8Array(await crypto.subtle.digest('SHA-256',raw))].map(n=>n.toString(16).padStart(2,'0')).join('');
    if(raw.length!==meta.shape.reduce((a,b)=>a*b,1)||checksum!==meta.decoded_sha256)throw new Error('原生体素尺寸或哈希校验失败。');
    return raw;
  })().catch(error=>{rawCache.delete(url);throw error;}));
  return rawCache.get(url);
}

async function drawScale(key,{keepNotice=false}={}){
  const stamp=++viewVersion,meta=source.scales[key],caption=key.toUpperCase()+' · '+layout.replace('x',' × ');
  const startTime=performance.now();
  if(!keepNotice)notice('正在读取场景…');
  if(meta.chunks){
    const renderer=scene.partitionedRenderer??=new PartitionedRenderer(canvas,redraw,error=>notice(error.message));
    if(renderer.modelId!==meta.id||renderer.layout!==layout){renderer.reset(meta,rootFor(layout));renderer.layout=layout;}
    await renderer.prepare(camera.view(aspect()));
    if(stamp!==viewVersion)return;
    scene.renderer=renderer;
    pane.dataset.instances=String(meta.occupied);
    pane.dataset.exposedFaces=String(renderer.totalFaces);
    pane.dataset.surfaceQuads=String(renderer.quadCount);
    activeRaw=null;
  }else{
    const raw=await readVolume(meta,layout);
    if(stamp!==viewVersion)return;
    scene.partitionedRenderer?.release();
    scene.upload({raw,meta},caption,palette,labels,null,new Set(),true);
    activeRaw=raw;
  }
  pane.querySelector('figcaption').textContent=caption;
  active=meta;scale=key;
  pane.dataset.layout=layout;pane.dataset.state=key;
  pane.dataset.loadMs=String(performance.now()-startTime);
  for(const b of document.querySelectorAll('[data-scale]'))b.setAttribute('aria-pressed',String(b.dataset.scale===key));
  get('infinite-details').textContent=meta.full_extent_m.map(n=>Number(n.toFixed(1))).join(' × ')+' m · '+meta.shape.join(' × ')+' 格 · XY 覆盖 '+meta.actual_covered_xy.toLocaleString()+'/'+meta.total_xy.toLocaleString();
  if(!keepNotice)notice();
  updateLayers();
}

function updateLayers(){
  if(!active||camera.mode!=='orbit'){scene.lines=null;redraw();return;}
  const {origin_xyz:o,voxel_size_xyz:s}=active;
  const world=p=>p.map((n,i)=>o[i]+n*s[i]);
  const [nx,ny]=active.shape;
  const gapRuns=active.coverage_gap_runs??(active.id==='s3'&&layout==='2x1'?
    Array.from({length:ny},(_,y)=>[y<ny-8?nx-8:0,nx,y]):[]);
  const gapRects=active.coverage_gap_rectangles??gapRuns.map(([a,b,y])=>[a,b,y,y+1]);
  scene.lines={
    tiles:get('infinite-windows').checked?active.window_offsets_xy.map(([x,y])=>{
      const [a,b,z]=active.window_shape;
      return [[x,y,z],[x+a,y,z],[x+a,y+b,z],[x,y+b,z],[x,y,z]].map(world);
    }):[],
    seams:get('infinite-seams').checked?(active.road_matches??active.direct_road_crossings?.map(([x,y,z])=>
      [[x-.48,y+.5,z+1.15],[x+.48,y+.5,z+1.15]].map(world))??[]):[],
    warnings:get('infinite-seams').checked?(active.road_anomalies??[]):[],
    gaps:get('infinite-gaps').checked?gapRects.map(([a,b,c,d])=>[[a,c,0],[b,c,0],[b,d,0],[a,d,0]].map(world)):[],
  };
  redraw();
}

async function loadCity(key){
  const token=++layoutVersion;
  ++viewVersion;
  loadStart=performance.now();renderMs=0;navMs=0;
  loading=true;
  spinOff();stopPlaying();
  if(document.pointerLockElement===canvas)document.exitPointerLock();
  finishNavigation?.(false);
  worker?.postMessage({cancel:true});
  nav=null;fineRaw=null;navTask=null;active=null;activeRaw=null;
  map.meta=null;map.ctx.clearRect(0,0,map.canvas.width,map.canvas.height);
  pane.dataset.nav='loading';pane.dataset.state='loading';
  delete pane.dataset.renderMs;delete pane.dataset.navMs;delete pane.dataset.picked;
  clearRoute();routeMapView=false;chosen=null;pointRole='';
  notice('正在读取场景…');
  try {
    const incoming=await readManifest(key);
    if(token!==layoutVersion)return;
    source=incoming;layout=key;fine=source.scales.s3;
    camera.setBounds(bounds(fine));
    palette=Object.fromEntries(source.labels.map(item=>[item.id,item.color]));
    labels=new Set(source.labels.map(item=>item.id).filter(Boolean));
    updateMode();
    await drawScale(scale);
    if(token!==layoutVersion)return;
    loadNavigation(key,token);
    if(urls.get('embed')!=='1'||key!=='4x4'){
      const url=new URL(location.href);
      url.searchParams.set('layout',key);history.replaceState(null,'',url);
    }
  }finally{
    if(token===layoutVersion){loading=false;updateMode();}
  }
}

function loadNavigation(key,token){
  const startTime=performance.now();
  navTask=new Promise(resolve=>{finishNavigation=resolve;});
  const fail=error=>{
    if(token===layoutVersion){pane.dataset.nav='error';notice(error.message);finishNavigation(false);}
  };
  const ready=entry=>{
    nav={...entry,top:entry.geometry.top,semantic:entry.geometry.semantic};
    map.setSurface(fine,source.labels,nav.semantic);
    navMs=performance.now()-startTime;
    pane.dataset.nav='ready';pane.dataset.navMs=navMs.toFixed(1);
    pane.dataset.buildMs=JSON.stringify(entry.buildMs);
    updateMode();redraw();finishNavigation(true);
  };
  readVolume(fine,key).then(raw=>{
    if(token!==layoutVersion)return;
    fineRaw=raw;
    if(navigationCache.has(key)){ready(navigationCache.get(key));return;}
    worker??=new Worker(new URL('infinite-navigation-worker.js',import.meta.url),{type:'module'});
    worker.onerror=event=>fail(new Error(event.message||'无法读取城市道路。'));
    worker.onmessage=({data})=>{
      if(data.surface){
        navigationCache.set(data.key,data.surface);
        if(data.key===layout)ready(data.surface);
        return;
      }
      if(data.key!==layout||data.id!==planId)return;
      if(data.error){
        if(!nav)fail(new Error(data.error));
        else{planState='disconnected';updateRoute();notice('无法安全通行。'+data.error);}
        redraw();return;
      }
      applyRoute(data);
    };
    const copy=raw.slice();
    const gapRects=fine.coverage_gap_rectangles??(key==='2x1'?[[456,464,0,248],[0,464,248,256]]:[]);
    const meta={shape:fine.shape,origin_xyz:fine.origin_xyz,voxel_size_xyz:fine.voxel_size_xyz,
      coverage_gap_rectangles:gapRects,coverage_gap_runs:fine.coverage_gap_runs};
    worker.postMessage({id:planId,key,raw:copy,meta},[copy.buffer]);
  }).catch(fail);
}

function point(i,height=0){
  if(!nav||i<0)return null;
  const p=cellCenter(fine,i,nav.top[i]);p[2]+=height;return p;
}

function moveFree(dt){
  const key=code=>Number(input.down.has(code));
  const forward=key('KeyW')-key('KeyS'),side=key('KeyD')-key('KeyA'),vertical=key('KeyE')-key('KeyQ');
  if(!dt||(!forward&&!side&&!vertical))return;
  const walking=get('infinite-free-kind').value==='walk';
  const speed=Number(get('infinite-move-speed').value)*(key('ShiftLeft')||key('ShiftRight')?2.4:1);
  const {forward:f,right:r}=axes(camera.yaw,walking?0:camera.pitch);
  const norm=Math.max(1,Math.hypot(forward,side,vertical));
  const step=dt*speed/norm;
  const vector=f.map((n,i)=>(n*forward+r[i]*side+(i===2&&!walking?vertical:0))*step);
  if(walking)walkHeight=clamp(walkHeight+vertical*dt,.9,1.8);
  const [low,high]=camera.bounds;
  const count=Math.max(1,Math.ceil(Math.hypot(...vector)/.09));
  for(let j=0;j<count;j++){
    const p=camera.eye.map((n,i)=>clamp(n+vector[i]/count,low[i]+.01,i===2?high[2]+camera.radius:high[i]-.01));
    if(walking){
      const old=cellAt(fine,...camera.eye),next=cellAt(fine,...p);
      const [,ny]=fine.shape;
      const diagonal=Math.floor(old/ny)!==Math.floor(next/ny)&&old%ny!==next%ny;
      const canWalk=(a,b)=>Boolean(nav.walk[a]&&nav.walk[b]&&Math.abs(nav.top[a]-nav.top[b])<=1);
      const cross=old-old%ny+next%ny,other=next-next%ny+old%ny;
      if(!canWalk(old,next)||(diagonal&&!([cross,other].some(mid=>canWalk(old,mid)&&canWalk(mid,next)))))break;
      p[2]=point(next,walkHeight)[2];
      if(!safeSegment(nav.geometry,point(old).map((z,k)=>k<2?camera.eye[k]:z),[p[0],p[1],point(next)[2]],true))break;
    }
    if(!voxelAt(fineRaw,fine,p))camera.eye=p;
    else break;
  }
}

function pickModel(event){
  if(!active)return;
  const r=canvas.getBoundingClientRect(),key=active.id,meta=active,snapshot=layoutVersion;
  const ray=camera.ray(2*(event.clientX-r.left)/r.width-1,1-2*(event.clientY-r.top)/r.height,aspect());
  Promise.resolve(activeRaw??((key==='s3'&&fineRaw)||readVolume(meta,layout))).then(raw=>{
    if(snapshot!==layoutVersion||scale!==key||camera.mode!=='orbit')return;
    const hit=intersectVoxel(raw,meta,ray.eye,ray.ray);
    if(!hit){notice('这里没有体素。请双击道路或建筑表面。');return;}
    chosen=hit.point;
    pane.dataset.picked=JSON.stringify(hit);
    camera.focus(hit.point,aspect(),Math.min(18,camera.view(aspect()).distance*.75));
    notice(source.labels[hit.label].name+' · '+hit.point.map(n=>n.toFixed(1)).join(', ')+' m');
    redraw();
  }).catch(error=>notice(error.message));
}

function pickMap(world){
  if(!nav){notice('城市地图正在读取。');return;}
  const i=cellAt(fine,...world);
  if(i<0)return;
  chosen=[...world,point(i)[2]];
  if(uiMode()==='route'){
    chooseRoutePoint(world);
  }else if(camera.mode==='orbit'){
    spinOff();
    camera.focus(chosen,aspect(),Math.min(44,camera.radius*.48));
    notice('观察中心 '+world.map(n=>n.toFixed(1)).join(', ')+' m');
  }else if(get('infinite-free-kind').value==='walk'){
    const cell=nearestGround(fine,nav.walk,world,8);
    if(cell<0)notice('附近没有满足街面通行限制的位置。可切换为自由飞行。');
    else{camera.eye=point(cell,walkHeight);chosen=point(cell);notice('已定位到附近街面。');}
  }else{
    camera.eye=[...world,Math.max(point(i)[2]+.8,camera.eye[2])];notice('已定位自由相机。');
  }
  redraw();
}

let planState='none';
function invalidate(){
  ++planId;
  delete pane.dataset.pendingPlan;
  worker?.postMessage({cancel:true});
}

function clearRoute(){
  invalidate();
  track=null;progress=0;playing=false;velocity=0;limit=null;start=-1;end=-1;follow=true;planState='none';
  delete pane.dataset.routeAudit;
  delete pane.dataset.routeGeometry;
}

function planningView(){
  if(camera.mode==='route'){
    camera.returnToOrbit(18);
    routeMapView=true;
    updateMode();
  }
}

function chooseRoutePoint(world){
  invalidate();
  track=null;progress=0;velocity=0;limit=null;stopPlaying();
  planningView();
  const t=performance.now();
  const cell=nearestGround(fine,nav.walk,world,policy.matchRadius,true);
  measure('match',t);
  if(cell<0){
    planState='obstacle';
    updateRoute();
    notice('起终点附近存在障碍物，或 6 米内没有合规路面。');
    return;
  }
  if(!pointRole)pointRole=start<0?'start':end<0?'end':'start';
  if(pointRole==='start'){start=cell;end=-1;pointRole='end';}
  else{end=cell;pointRole='';}
  if(end<0){planState='selecting';notice('起点已匹配。请选择终点。');}
  else if(start===end){planState='same';pointRole='end';notice('起终点落在同一格，请更换终点。');}
  else dispatchRoute();
  updateRoute();
}

function dispatchRoute(extra={}){
  requestStarted=performance.now();
  requestData=extra;
  planState='computing';
  pane.dataset.pendingPlan=String(planId);
  notice('正在规划，可继续旋转、缩放和平移。');
  worker.postMessage({id:planId,key:layout,start,end,...extra});
}

function publishTrack(result){
  const t=performance.now();
  const {points,arc}=result;
  track={points,arc,length:arc.at(-1)};
  progress=0;velocity=0;limit=null;rejectedSweeps=0;blockedStops=0;follow=true;planState='ready';
  pane.dataset.routeGeometry=JSON.stringify(result);
  updateRoute();
  measure('route-commit',t);
}

function applyRoute(data){
  routeStats={...data.timings,roundTripMs:performance.now()-requestStarted,history:data.history};
  delete pane.dataset.pendingPlan;
  const result=data.path;
  if(result){
    publishTrack(result);
    if(data.history?.safe)notice('推荐路线通过新净空核验，已平滑，可播放。');
    else if(data.history)notice('原推荐路线未通过新净空，已按相同区域安全重规划。');
    else if(requestData.replan)notice('已找到安全绕行。原阻塞点 ('+requestData.blockedAt.slice(0,2).map(n=>n.toFixed(1)).join(', ')+') m，可继续播放。');
    else notice('路线可通行，可以播放。');
  }else{
    planState='disconnected';updateRoute();
    const where=data.history?.firstIssue?.to?.slice(0,2).map(n=>n.toFixed(1)).join(', ');
    notice(where?'原推荐路线在 ('+where+') m 无法安全通行，暂无替代路径。':
      requestData.replan?'绕行失败。已停在阻塞点 ('+requestData.blockedAt.slice(0,2).map(n=>n.toFixed(1)).join(', ')+') m 附近。':
      '道路不连通，无法安全通行。可重新选点或使用自由飞行观察。');
  }
  pane.dataset.routeAudit=JSON.stringify(routeStats);
  redraw();
}

function recommended(){
  const route=fine?.road_tour;
  if(!route?.poses?.length||!nav)return;
  invalidate();pointRole='';
  stopPlaying();track=null;progress=0;velocity=0;limit=null;
  const history=route.poses.map(p=>[p.eye[0],p.eye[1],p.eye[2]-policy.eyeHeight]);
  start=nearestGround(fine,nav.walk,history[0],policy.matchRadius,true);
  end=nearestGround(fine,nav.walk,history.at(-1),policy.matchRadius,true);
  dispatchRoute({history});
  updateRoute();
}

function enterRouteCamera(){
  if(routeMapView){
    const current=camera.view(aspect());
    camera.leaveOrbit('route',current.eye);
    routeMapView=false;
    updateMode();
  }
}

function seek(distance,forceHeading=false,dt=0){
  if(!track)return;
  const p=poseAt(track,distance);
  camera.eye=[p[0],p[1],p[2]+policy.eyeHeight];
  if(follow||forceHeading){
    const before=poseAt(track,Math.max(0,distance-.3)),after=poseAt(track,Math.min(track.length,distance+.8+velocity*.14));
    const target=Math.atan2(after[1]-before[1],after[0]-before[0]);
    if(forceHeading){camera.yaw=target;camera.pitch=-.065;}
    else if(dt)camera.yaw=easeHeading(camera.yaw,target,dt);
  }
  const slider=get('infinite-progress'),value=String(distance/track.length);
  if(slider.value!==value)slider.value=value;
  get('infinite-distance').value=distance.toFixed(1)+' / '+track.length.toFixed(1)+' m';
}

function advanceRoute(now,dt){
  if(playing&&now>=nextCheck&&!limit){
    nextCheck=now+220;
    limit=inspectAhead(nav.geometry,track,progress,velocity);
  }
  const step=stepMotion(nav.geometry,track,progress,velocity,playing,dt,
    Math.min(8,3.2*playingSpeed),limit?.distance);
  progress=step.distance;velocity=step.velocity;
  seek(progress,false,dt);
  if(step.blocked)rejectedSweeps++;
  if(step.blocked||(limit&&velocity<.015&&progress>=limit.distance-.09)){
    blockedStops++;
    const p=step.at??limit?.at??poseAt(track,progress);
    stopPlaying();velocity=0;
    const newStart=nearestGround(fine,nav.walk,camera.eye,.45,true);
    if(newStart>=0&&end>=0&&newStart!==end){
      invalidate();start=newStart;track=null;dispatchRoute({replan:true,blockedAt:p});updateRoute();
    }else{planState='obstacle';notice('前方阻塞，已停止于 '+p.slice(0,2).map(n=>n.toFixed(1)).join(', ')+' m。');}
    return;
  }
  if(progress>=track.length){
    stopPlaying();velocity=0;notice('已到终点。可拖动继续观察。');
  }
}

function stopPlaying(){
  playing=false;
  if(get('infinite-play'))get('infinite-play').textContent=progress>0&&progress<(track?.length??0)?'继续':'播放';
}

function updateRoute(){
  for(const b of document.querySelectorAll('[data-route-point]'))b.setAttribute('aria-pressed',String(pointRole===b.dataset.routePoint));
  for(const id of ['infinite-play','infinite-stop','infinite-forward','infinite-progress'])get(id).disabled=!track||planState==='computing';
  get('infinite-recommended').disabled=!fine?.road_tour?.poses?.length||!nav;
  get('infinite-progress').value=String(track?progress/track.length:0);
  get('infinite-distance').value=track?progress.toFixed(1)+' / '+track.length.toFixed(1)+' m':'0 m';
  stopPlaying();
}

const help={
  orbit:'左键旋转 · 右键或中键平移 · 滚轮缩放 · 双击模型聚焦',
  free:'聚焦画布后，用 WASD 移动、Q/E 升降、Shift 加速。拖动转头，Esc 解除鼠标锁定。',
  route:'用小地图选择起终点。拖动画布可随时转头，播放时也可自由观察。',
};

function updateMode(){
  stage.dataset.mode=uiMode();
  get('infinite-help').textContent=routeMapView?'规划时可左拖旋转、右拖平移、滚轮缩放。':help[camera.mode];
  get('infinite-map-tip').textContent=uiMode()==='route'?'点击地图选择道路':'点击地图定位';
  get('infinite-free-tools').hidden=camera.mode!=='free';
  get('infinite-route-tools').hidden=uiMode()!=='route';
  for(const b of document.querySelectorAll('[data-city-mode]'))b.setAttribute('aria-pressed',String(b.dataset.cityMode===uiMode()));
  updateLayers();
}

function resetFree(){
  const pose=fine.road_tour?.poses?.[0];
  let target=chosen??pose?.eye??camera.center;
  if(get('infinite-free-kind').value==='walk'){
    const cell=nearestGround(fine,nav.walk,target,12);
    if(cell>=0)target=point(cell,walkHeight);
    else{
      get('infinite-free-kind').value='fly';
      target=[target[0],target[1],camera.bounds[1][2]+3];
      notice('附近无可行走街面，已进入自由飞行。');
    }
  }else if(!pose||chosen)target=[target[0],target[1],Math.max(target[2]+1,camera.bounds[1][2]+2)];
  camera.eye=target;
  camera.yaw=pose?Math.atan2(pose.aim[1]-pose.eye[1],pose.aim[0]-pose.eye[0]):Math.PI/2;
  camera.pitch=-.065;
}

async function mode(next){
  if(loading||uiMode()===next)return;
  if(next!=='orbit'&&!nav){
    notice('正在准备 S3 城市导航…');
    const token=layoutVersion;
    if(!await navTask||loading||layoutVersion!==token)return;
  }
  stopPlaying();velocity=0;spinOff();input.clear();
  if(routeMapView&&next==='orbit'){routeMapView=false;updateMode();notice();return;}
  routeMapView=false;
  if(document.pointerLockElement===canvas)document.exitPointerLock();
  if(next==='orbit'){
    const eye=camera.eye;
    const ray=axes(camera.yaw,camera.pitch).forward;
    const hit=fineRaw&&intersectVoxel(fineRaw,fine,eye,ray);
    const distance=hit?Math.max(1,Math.hypot(...hit.point.map((n,i)=>n-eye[i]))):12;
    camera.returnToOrbit(distance);
    notice();
  }else{
    if(scale!=='s3')await drawScale('s3');
    if(camera.mode==='orbit'){
      const eye=camera.view(aspect()).eye;
      camera.leaveOrbit(next,eye);
      if(next==='free')resetFree();
      else if(!track)recommended();
      if(next==='route'&&track)seek(progress,true);
    }else{
      camera.mode=next;
      if(next==='free'&&get('infinite-free-kind').value==='walk'){
        const i=nearestGround(fine,nav.walk,camera.eye,2);
        if(i<0||Math.abs(point(i,walkHeight)[2]-camera.eye[2])>.65)get('infinite-free-kind').value='fly';
      }
    }
    mapPanel.open=true;
    if(next==='route'&&!track)notice('请在小地图选择起点和终点。');
    canvas.focus({preventScroll:true});
  }
  updateMode();
}

function reset(){
  spinOff();stopPlaying();velocity=0;
  if(camera.mode==='orbit'){camera.reset();chosen=null;notice();}
  else if(camera.mode==='free'){resetFree();canvas.focus({preventScroll:true});}
  else if(track){follow=true;progress=0;seek(0,true);updateRoute();notice();}
  redraw();
}

function spinOff(){
  spinning=false;get('infinite-spin').setAttribute('aria-pressed','false');
}

const input=bindCityInput(canvas,{
  camera,draw:redraw,pick:pickModel,reset,spinOff,
  zoom:delta=>{camera.wheel(delta,aspect());redraw();},
  userLook:()=>{if(camera.mode==='route')follow=false;},
  lockChanged:locked=>{
    for(const id of ['infinite-lock-route','infinite-lock-free'])get(id).setAttribute('aria-pressed',String(locked));
    if(locked)notice('鼠标已锁定，Esc 解除。');
    else if(status.textContent.startsWith('鼠标已锁定'))notice();
  },
});

function bindControls(){
  for(const b of document.querySelectorAll('[data-city-mode]'))b.onclick=()=>mode(b.dataset.cityMode).catch(error=>notice(error.message));
  for(const b of document.querySelectorAll('[data-scale]'))b.onclick=async()=>{
    if(loading)return;
    if(camera.mode!=='orbit')await mode('orbit');
    drawScale(b.dataset.scale).catch(error=>notice(error.message));
  };
  get('infinite-layout').onchange=event=>loadCity(event.target.value).catch(error=>notice(error.message));
  for(const id of ['infinite-windows','infinite-gaps','infinite-seams'])get(id).onchange=updateLayers;
  for(const id of ['infinite-orbit','infinite-top'])get(id).onclick=async()=>{
    await mode('orbit');spinOff();
    camera.focusMove=null;camera.velocity=[0,0];camera.zoomTarget=null;
    camera.azimuth=id==='infinite-top'?-Math.PI/2:-.94;
    camera.elevation=id==='infinite-top'?Math.PI/2-.002:.37;
    redraw();
  };
  get('infinite-spin').onclick=async()=>{
    if(spinning){spinOff();return;}
    await mode('orbit');camera.velocity=[0,0];
    if(camera.elevation>1.4)camera.elevation=.37;
    spinning=true;get('infinite-spin').setAttribute('aria-pressed','true');redraw();
  };
  get('infinite-reset').onclick=reset;
  for(const id of ['infinite-fullscreen','infinite-exit-fullscreen'])get(id).onclick=()=>{
    (document.fullscreenElement?document.exitFullscreen():stage.requestFullscreen()).catch(()=>notice('当前浏览器无法进入全屏。'));
  };
  for(const id of ['infinite-lock-free','infinite-lock-route'])get(id).onclick=async()=>{
    if(document.pointerLockElement===canvas){document.exitPointerLock();return;}
    canvas.focus({preventScroll:true});
    try{await canvas.requestPointerLock();}catch{notice('当前浏览器无法锁定鼠标，可拖动转头。');}
  };
  get('infinite-free-kind').onchange=()=>{
    if(get('infinite-free-kind').value==='walk'){
      const cell=nearestGround(fine,nav.walk,camera.eye,8);
      if(cell>=0)camera.eye=point(cell,walkHeight);else resetFree();
    }
    canvas.focus({preventScroll:true});redraw();
  };
  for(const b of document.querySelectorAll('[data-route-point]'))b.onclick=()=>{
    pointRole=b.dataset.routePoint;mapPanel.open=true;
    if(planState==='computing')invalidate();
    track=null;velocity=0;planState='selecting';planningView();updateRoute();
    notice(pointRole==='start'?'请在地图选择道路起点。':'请在地图选择道路终点。');
  };
  get('infinite-recommended').onclick=recommended;
  get('infinite-play').onclick=()=>{
    if(!track)return;
    if(playing){stopPlaying();redraw();return;}
    if(progress>=track.length)progress=0;
    enterRouteCamera();seek(progress,progress===0);playing=true;limit=null;nextCheck=0;
    get('infinite-play').textContent='暂停';
    notice();canvas.focus({preventScroll:true});redraw();
  };
  get('infinite-stop').onclick=()=>{
    stopPlaying();notice('漫游已结束。可在当前位置观察或重新选点。');redraw();
  };
  get('infinite-forward').onclick=()=>{enterRouteCamera();follow=true;seek(progress,true);redraw();};
  get('infinite-route-speed').onchange=event=>{playingSpeed=Number(event.target.value);};
  get('infinite-progress').oninput=event=>{
    if(track){enterRouteCamera();velocity=0;progress=Number(event.target.value)*track.length;seek(progress,follow);redraw();}
  };
  mapPanel.addEventListener('toggle',redraw);
  new ResizeObserver(redraw).observe(stage);
}

get('infinite-layout').value=['2x1','3x2','4x4'].includes(urls.get('layout'))?urls.get('layout'):'3x2';
bindControls();
loadCity(get('infinite-layout').value).catch(error=>notice(error.message));
