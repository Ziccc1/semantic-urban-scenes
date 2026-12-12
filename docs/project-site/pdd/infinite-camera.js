const clamp=(value,min,max)=>Math.min(max,Math.max(min,value));
const dot=(a,b)=>a.reduce((sum,n,i)=>sum+n*b[i],0);
const offset=(a,b,factor)=>a.map((n,i)=>n+b[i]*factor);
export const blend=(a,b,t)=>a.map((n,i)=>n+(b[i]-n)*t);
const defaultYaw=-.94,defaultElevation=.37;
const radians=(degrees)=>degrees*Math.PI/180;
const fov=radians(50);

export function axes(yaw,pitch){
  const forward=[Math.cos(yaw)*Math.cos(pitch),Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch)];
  const right=[Math.sin(yaw),-Math.cos(yaw),0];
  const up=[-Math.cos(yaw)*Math.sin(pitch),-Math.sin(yaw)*Math.sin(pitch),Math.cos(pitch)];
  return {forward,right,up};
}

export class InfiniteCamera {
  constructor(){
    this.vertical=1;
    this.mode='orbit';
    this.setBounds([[-25.6,-25.6,-2],[25.6,25.6,1]]);
  }
  setBounds(bounds){
    this.bounds=bounds;
    this.radius=Math.hypot(...bounds[1].map((n,i)=>(n-bounds[0][i])/2));
    this.center=blend(...bounds,.5);
    this.mode='orbit';
    this.reset();
  }
  reset(){
    this.target=this.center.slice();
    this.azimuth=defaultYaw;
    this.elevation=defaultElevation;
    this.distance=null;
    this.zoomTarget=null;
    this.focusMove=null;
    this.velocity=[0,0];
  }
  get orbitAxes(){return axes(this.azimuth+Math.PI,-this.elevation);}
  framedDistance(aspect){
    const {forward,right,up}=this.orbitAxes;
    const t=Math.tan(fov/2)*.9;
    let distance=1;
    const [lo,hi]=this.bounds;
    for(const x of [lo[0],hi[0]])for(const y of [lo[1],hi[1]])for(const z of [lo[2],hi[2]]){
      const v=[x,y,z].map((n,i)=>n-this.center[i]);
      distance=Math.max(distance,Math.max(Math.abs(dot(v,right))/(t*aspect),Math.abs(dot(v,up))/t)-dot(v,forward));
    }
    return distance;
  }
  view(aspect){
    const orbit=this.mode==='orbit',distance=this.distance??this.framedDistance(aspect);
    const forward=orbit?this.orbitAxes.forward:axes(this.yaw,this.pitch).forward;
    const eye=orbit?offset(this.target,forward,-distance):this.eye;
    const aim=orbit?this.target:offset(eye,forward,1);
    return {target:aim,eye,forward,distance,azimuth:this.azimuth,elevation:this.elevation,
      perspective:true,street:!orbit,streetPose:{eye,aim},zoom:1,fov,near:.045,
      far:Math.max(120,distance+4*this.radius),clipRadius:this.radius,userMode:this.mode};
  }
  ray(x,y,aspect){
    const {forward,right,up}=this.orbitAxes;
    const tan=Math.tan(fov/2);
    const raw=offset(offset(forward,right,x*tan*aspect),up,y*tan);
    const norm=Math.hypot(...raw);
    return {eye:this.view(aspect).eye,ray:raw.map(n=>n/norm)};
  }
  orbit(dx,dy){
    this.azimuth-=dx*.006;
    this.elevation=clamp(this.elevation+dy*.005,-1.53,Math.PI/2-.002);
  }
  pan(dx,dy,height,aspect){
    const {right,up}=this.orbitAxes;
    const speed=2*(this.distance??this.framedDistance(aspect))*Math.tan(fov/2)/height;
    const next=offset(offset(this.target,right,-dx*speed),up,dy*speed);
    this.target=next.map((n,i)=>clamp(n,this.bounds[0][i]-this.radius*.45,this.bounds[1][i]+this.radius*.45));
  }
  wheel(delta,aspect){
    const start=this.distance??this.framedDistance(aspect);
    this.distance=start;
    this.zoomTarget=clamp((this.zoomTarget??start)*Math.exp(delta*.0015),.85,this.radius*5);
  }
  focus(target,aspect,maxDistance){
    const d=this.view(aspect).distance;
    this.focusMove={from:this.target.slice(),to:target,dist:d,end:Math.min(d,maxDistance),elapsed:0};
    this.zoomTarget=null;
    this.velocity=[0,0];
  }
  animate(dt,dragging){
    if(this.mode!=='orbit')return false;
    let busy=false;
    if(this.focusMove){
      const m=this.focusMove;
      m.elapsed=Math.min(.34,m.elapsed+dt);
      const t=1-(1-m.elapsed/.34)**3;
      this.target=blend(m.from,m.to,t);
      this.distance=m.dist+(m.end-m.dist)*t;
      if(m.elapsed>=.34)this.focusMove=null;
      busy=true;
    }
    if(this.zoomTarget!==null){
      const a=1-Math.exp(-18*dt);
      this.distance+=(this.zoomTarget-this.distance)*a;
      if(Math.abs(this.zoomTarget-this.distance)<.005){this.distance=this.zoomTarget;this.zoomTarget=null;}
      busy=true;
    }
    if(!dragging&&Math.hypot(...this.velocity)>.8){
      this.orbit(this.velocity[0]*dt,this.velocity[1]*dt);
      this.velocity=this.velocity.map(n=>n*Math.exp(-11*dt));
      busy=true;
    }
    return busy;
  }
  look(dx,dy){
    this.yaw-=dx*.0036;
    this.pitch=clamp(this.pitch-dy*.0036,-1.53,1.53);
  }
  leaveOrbit(mode,eye){
    this.yaw=this.azimuth+Math.PI;
    this.pitch=-this.elevation;
    this.mode=mode;
    this.eye=eye;
  }
  returnToOrbit(distance){
    this.azimuth=this.yaw-Math.PI;
    this.elevation=clamp(-this.pitch,-1.53,Math.PI/2-.002);
    this.distance=distance;
    this.target=offset(this.eye,this.orbitAxes.forward,distance);
    this.mode='orbit';
    this.zoomTarget=null;
    this.focusMove=null;
    this.velocity=[0,0];
  }
}
