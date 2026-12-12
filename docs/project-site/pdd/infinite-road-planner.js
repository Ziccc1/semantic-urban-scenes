import {cellCenter} from './infinite-navigation.js';
import {obstacleClearance,safeSegment} from './infinite-road-geometry.js';

const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
const mix=(a,b,t)=>a.map((n,i)=>n+(b[i]-n)*t);
const yieldWorker=()=>new Promise(resolve=>{
  const {port1,port2}=new MessageChannel();
  port1.onmessage=()=>{port1.close();port2.close();resolve();};
  port2.postMessage(0);
});
const wins=(a,b)=>a[0]<b[0]||(a[0]===b[0]&&a[3]<b[3]);

class MinHeap {
  items=[];
  push(node){
    const h=this.items;
    let i=h.length;h.push(node);
    while(i>0){
      const j=(i-1)>>1;
      if(!wins(node,h[j]))break;
      h[i]=h[j];i=j;
    }
    h[i]=node;
  }
  pop(){
    const h=this.items,best=h[0],tail=h.pop();
    if(!h.length)return best;
    let i=0;
    while(2*i+1<h.length){
      let j=2*i+1;
      if(j+1<h.length&&wins(h[j+1],h[j]))j++;
      if(!wins(h[j],tail))break;
      h[i]=h[j];i=j;
    }
    h[i]=tail;
    return best;
  }
}

export async function searchRoad(g,graph,start,end,cancelled=()=>false){
  const t0=performance.now();
  const same=graph.components[start]>=0&&graph.components[start]===graph.components[end];
  const checkMs=performance.now()-t0;
  if(!same)return {status:'disconnected',checkMs,searchMs:0,expanded:0};
  const [,ny]=g.meta.shape,[sx,sy,sz]=g.meta.voxel_size_xyz;
  const xEnd=Math.floor(end/ny),yEnd=end%ny;
  const offsets=[ny,-ny,1,-1],heap=new MinHeap();
  const heuristic=i=>Math.abs(Math.floor(i/ny)-xEnd)*sx+Math.abs(i%ny-yEnd)*sy;
  const long=heuristic(start)>30,n=g.top.length;
  const sparseCost=long?null:new Map(),sparseVia=long?null:new Map();
  const denseCost=long?new Float64Array(n):null,denseVia=long?new Int32Array(n).fill(-1):null;
  const getCost=i=>long?(denseVia[i]>=0?denseCost[i]:Infinity):(sparseCost.get(i)??Infinity);
  const set=(i,c,j)=>{if(long){denseCost[i]=c;denseVia[i]=j;}else{sparseCost.set(i,c);sparseVia.set(i,j);}};
  const parent=i=>long?denseVia[i]:sparseVia.get(i);
  set(start,0,start);
  heap.push([heuristic(start),start,0,heuristic(start)]);
  let expanded=0;
  while(heap.items.length){
    const [,i,oldCost]=heap.pop();
    if(i===end){
      const path=[i];
      while(path.at(-1)!==start)path.push(parent(path.at(-1)));
      return {status:'ready',path:path.reverse(),checkMs,searchMs:performance.now()-t0-checkMs,expanded};
    }
    if(oldCost!==getCost(i))continue;
    if(++expanded%4096===0){
      await yieldWorker();
      if(cancelled())return {status:'cancelled'};
    }
    const mask=graph.links[i];
    for(let k=0;k<4;k++){
      if(!(mask&(1<<k)))continue;
      const j=i+offsets[k];
      const next=oldCost+Math.hypot(k<2?sx:sy,(g.top[i]-g.top[j])*sz);
      if(next>=getCost(j)-1e-7)continue;
      set(j,next,i);
      const remaining=heuristic(j);
      heap.push([next+remaining,j,next,remaining]);
    }
  }
  return {status:'disconnected',checkMs,searchMs:performance.now()-t0-checkMs,expanded};
}

export function distances(points){
  const arc=[0];
  for(let i=1;i<points.length;i++)arc.push(arc.at(-1)+distance(points[i],points[i-1]));
  return arc;
}

export function atDistance(points,arc,s){
  if(s<=0)return points[0];
  if(s>=arc.at(-1))return points.at(-1);
  let a=0,b=arc.length-1;
  while(b-a>1){const m=(a+b)>>1;if(arc[m]<=s)a=m;else b=m;}
  return mix(points[a],points[b],(s-arc[a])/(arc[b]-arc[a]));
}

function cutCorners(g,points){
  const out=[points[0]];
  let corners=0,fallback=0;
  for(let i=1;i<points.length-1;i++){
    const before=points[i-1],p=points[i],after=points[i+1];
    const a=distance(before,p),b=distance(p,after);
    if(a<1e-6||b<1e-6)continue;
    const dot=p.reduce((sum,v,k)=>sum+(v-before[k])*(after[k]-v),0)/(a*b);
    if(dot>.997){out.push(p);continue;}
    let accepted=false;
    for(const factor of [1,.55,.25]){
      const radius=Math.min(g.config.turnRadius*factor,a*.43,b*.43);
      const begin=mix(p,before,radius/a),end=mix(p,after,radius/b);
      const n=Math.max(3,Math.ceil(2*radius/g.config.sweepStep));
      const curve=Array.from({length:n+1},(_,j)=>{
        const t=j/n;
        return mix(mix(begin,p,t),mix(p,end,t),t);
      });
      // Certify connections as well as the local curve before admitting its segments.
      if(safeSegment(g,out.at(-1),begin)&&safeSegment(g,end,after)&&
         curve.slice(1).every((q,j)=>safeSegment(g,curve[j],q))){
        out.push(...curve);accepted=true;corners++;break;
      }
    }
    if(!accepted){out.push(p);fallback++;}
  }
  out.push(points.at(-1));
  return {points:out,corners,fallback};
}

function* evaluateTrackSteps(g,points){
  let firstIssue=null,minObstacle=1.2,minVehicle=1.2,failures=0;
  const arc=distances(points);
  for(let i=1;i<points.length;i++){
    if((i&31)===0)yield;
    if(safeSegment(g,points[i-1],points[i]))continue;
    firstIssue??={segment:i-1,from:points[i-1],to:points[i],distance:arc[i-1]};
    failures++;
  }
  for(let i=0,s=0;s<=arc.at(-1);i++,s=i*.05){
    if((i&63)===0)yield;
    const p=atDistance(points,arc,s);
    minObstacle=Math.min(minObstacle,obstacleClearance(g,p));
    minVehicle=Math.min(minVehicle,obstacleClearance(g,p,1.2,true));
  }
  return {safe:!firstIssue,failures,firstIssue,length:arc.at(-1),
    nearestObstacleSampleM:minObstacle,nearestVehicleSampleM:minVehicle,
    minGuaranteedAxisClearanceM:firstIssue?null:g.config.bodyRadius+g.config.margin};
}

const finish=steps=>{
  let step=steps.next();
  while(!step.done)step=steps.next();
  return step.value;
};

async function cooperatively(steps,cancelled){
  let start=performance.now();
  for(let step=steps.next();;step=steps.next()){
    if(step.done)return step.value;
    if(performance.now()-start<5)continue;
    await yieldWorker();
    if(cancelled())return null;
    start=performance.now();
  }
}

export const evaluateTrack=(g,points)=>finish(evaluateTrackSteps(g,points));
export const evaluateTrackAsync=(g,points,cancelled)=>cooperatively(evaluateTrackSteps(g,points),cancelled);

function* smoothRoadSteps(g,indices){
  const original=indices.map(i=>cellCenter(g.meta,i,g.top[i]));
  const short=[original[0]];
  for(let i=0;i<original.length-1;){
    let j=Math.min(original.length-1,i+Math.floor(g.config.shortcutLimit/g.meta.voxel_size_xyz[0]));
    while(j>i+1&&!safeSegment(g,original[i],original[j]))j--;
    short.push(original[j]);i=j;
    yield;
  }
  const curved=cutCorners(g,short);
  const accepted=curved.points.slice(1).every((p,i)=>safeSegment(g,curved.points[i],p));
  const points=accepted?curved.points:short;
  const arc=distances(points);
  const uniform=Array.from({length:Math.ceil(arc.at(-1)/g.config.arcStep)+1},(_,i)=>
    atDistance(points,arc,Math.min(arc.at(-1),i*g.config.arcStep)));
  const validation=yield* evaluateTrackSteps(g,points);
  return {points,arc,uniform,raw:original,rawLength:distances(original).at(-1),shortcutNodes:short.length,
    corners:accepted?curved.corners:0,fallback:accepted?curved.fallback:short.length-2,validation};
}

export const smoothRoad=(g,indices)=>finish(smoothRoadSteps(g,indices));
export const smoothRoadAsync=(g,indices,cancelled)=>cooperatively(smoothRoadSteps(g,indices),cancelled);
