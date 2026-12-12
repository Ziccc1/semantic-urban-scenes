import {atDistance} from './infinite-road-planner.js';
import {safeSegment} from './infinite-road-geometry.js';
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));

export const poseAt=(track,s)=>atDistance(track.points,track.arc,s);

function bendAt(track,progress,speed){
  const s0=Math.max(0,progress-.4),s1=Math.min(track.length,progress+.55+speed*.32),
    s2=Math.min(track.length,s1+.85);
  const a=poseAt(track,s0),b=poseAt(track,s1),c=poseAt(track,s2);
  const u=[b[0]-a[0],b[1]-a[1]],v=[c[0]-b[0],c[1]-b[1]];
  if(Math.hypot(...u)<.06||Math.hypot(...v)<.06)return 0;
  return Math.abs(Math.atan2(u[0]*v[1]-u[1]*v[0],u[0]*v[0]+u[1]*v[1]));
}

export function stepMotion(geometry,track,distance,velocity,running,dt,requested,stop=track.length){
  if(!dt)return {distance,velocity,blocked:false};
  const turn=bendAt(track,distance,velocity);
  const speedCap=requested/(1+turn*2.5);
  const brake=running?3.1:4.1;
  const speed=running?Math.min(speedCap,Math.sqrt(2*brake*Math.max(0,stop-distance))):0;
  const next=velocity+clamp(speed-velocity,-brake*dt,2.25*dt);
  const end=Math.min(stop,distance+(velocity+next)*.5*dt);
  // The published geometry is static, but check each live span again. Splitting
  // at certified vertices avoids shortcutting a bend between browser frames.
  let prior=poseAt(track,distance);
  let lo=0,hi=track.arc.length;
  while(lo<hi){const mid=(lo+hi)>>1;if(track.arc[mid]<=distance+1e-8)lo=mid+1;else hi=mid;}
  for(let i=lo;i<track.arc.length&&track.arc[i]<end-1e-8;i++){
    if(!safeSegment(geometry,prior,track.points[i]))return {distance,velocity:0,blocked:true,at:prior};
    prior=track.points[i];
  }
  if(end>distance+1e-8&&!safeSegment(geometry,prior,poseAt(track,end)))return {distance,velocity:0,blocked:true,at:prior};
  return {distance:end,velocity:end>=stop?0:next,blocked:false};
}

export function easeHeading(yaw,target,dt){
  const delta=Math.atan2(Math.sin(target-yaw),Math.cos(target-yaw));
  return yaw+clamp(delta*(1-Math.exp(-6.5*dt)),-3.1*dt,3.1*dt);
}

// Look ahead by the braking horizon and check in arc ranges that never cross
// a corner without visiting its certified vertex.
export function inspectAhead(geometry,track,distance,velocity){
  const horizon=Math.min(track.length,distance+velocity*velocity/(2*3.1)+velocity*.27+.6);
  let s=distance,p=poseAt(track,s);
  let lo=0,hi=track.arc.length;
  while(lo<hi){const m=(lo+hi)>>1;if(track.arc[m]<=s+1e-8)lo=m+1;else hi=m;}
  while(s<horizon-1e-8){
    const next=Math.min(s+.32,horizon,track.arc[lo]??Infinity),q=poseAt(track,next);
    if(!safeSegment(geometry,p,q))return {at:p,distance:Math.max(distance,s-.12)};
    if(next>=track.arc[lo]-1e-8)lo++;
    s=next;p=q;
  }
  return null;
}
