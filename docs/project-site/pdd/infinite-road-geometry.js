/** Display-only geometry. Distances are in meters and never alter native labels. */
import {cellAt,cellCenter} from './infinite-navigation.js';

export const policy=Object.freeze({
  bodyRadius:.24, margin:.10, eyeHeight:1.65, headroom:1.85, sweepStep:.05,
  maxStepCells:1, matchRadius:6, shortcutLimit:10, arcStep:.08, turnRadius:.42,
});
const ground=label=>label===6||label===7||label===8;
const EPS=1e-7;

export function makeGeometry(raw,meta,config=policy){
  const [nx,ny,nz]=meta.shape,n=nx*ny;
  if(nz>32)throw new Error('Navigation voxel height exceeds the column index.');
  const semantic=new Uint8Array(n),top=new Int8Array(n).fill(-1);
  const terrain=new Uint32Array(n),obstacles=new Uint32Array(n),vehicles=new Uint32Array(n);
  const covered=new Uint8Array(n).fill(1);
  for(const [x0,x1,y0,y1] of meta.coverage_gap_rectangles??[])for(let x=x0;x<x1;x++)covered.fill(0,x*ny+y0,x*ny+y1);
  for(const [x0,x1,y] of meta.coverage_gap_runs??[])for(let x=x0;x<x1;x++)covered[x*ny+y]=0;
  for(let i=0;i<n;i++)for(let z=0;z<nz;z++){
    const label=raw[i*nz+z];
    if(!label)continue;
    top[i]=z;semantic[i]=label;
    if(ground(label))terrain[i]|=1<<z;
    else obstacles[i]|=1<<z;
    if(label===10)vehicles[i]|=1<<z;
  }
  return {meta,config,semantic,top,terrain,obstacles,vehicles,covered};
}

function bitSpan(z0,z1,nz){
  const a=Math.max(0,z0),b=Math.min(nz-1,z1);
  if(a>b)return 0;
  return ((b===31?0xffffffff:2**(b+1)-1) & ~(2**a-1))>>>0;
}

function interval(g,minFoot,maxFoot){
  const [,,oz]=g.meta.origin_xyz,[,,dz]=g.meta.voxel_size_xyz;
  const topZ=maxFoot+g.config.headroom;
  const high=Math.ceil((topZ-oz-EPS)/dz)-1;
  const low=Math.floor((minFoot-oz+EPS)/dz);
  const terrainLow=Math.floor((minFoot-oz+EPS)/dz)+g.config.maxStepCells;
  return [low,terrainLow,high];
}

function visitDisc(g,x,y,r,callback,allowOutside=false){
  const [nx,ny]=g.meta.shape,[ox,oy]=g.meta.origin_xyz,[dx,dy]=g.meta.voxel_size_xyz;
  const x0=Math.floor((x-ox-r)/dx),x1=Math.floor((x-ox+r)/dx);
  const y0=Math.floor((y-oy-r)/dy),y1=Math.floor((y-oy+r)/dy);
  if(!allowOutside&&(x0<0||y0<0||x1>=nx||y1>=ny))return false;
  const rr=r*r;
  for(let u=Math.max(0,x0);u<=Math.min(nx-1,x1);u++){
    const left=ox+u*dx,bx=Math.max(left-x,x-left-dx,0);
    for(let v=Math.max(0,y0);v<=Math.min(ny-1,y1);v++){
      const low=oy+v*dy,by=Math.max(low-y,y-low-dy,0),d2=bx*bx+by*by;
      if(d2<=rr+EPS&&!callback(u*ny+v,d2))return false;
    }
  }
  return true;
}

const groundZ=(g,i)=>g.meta.origin_xyz[2]+(g.top[i]+1)*g.meta.voxel_size_xyz[2];

function body(g,x,y,minFoot,maxFoot,r){
  const nz=g.meta.shape[2];
  const [lo,terrainLo,hi]=interval(g,minFoot,maxFoot);
  if(hi>=nz)return false;
  const blocked=bitSpan(lo,hi,nz),rise=bitSpan(terrainLo,hi,nz);
  return visitDisc(g,x,y,r,i=>g.covered[i]&&!(g.obstacles[i]&blocked)&&!(g.terrain[i]&rise));
}

export function safePoint(g,p,allowWalk=false){
  const i=cellAt(g.meta,...p);
  const label=g.semantic[i],step=g.config.maxStepCells*g.meta.voxel_size_xyz[2];
  if(!g.covered[i]||!(allowWalk?ground(label):label===6)||Math.abs(groundZ(g,i)-p[2])>step+EPS)return false;
  return body(g,...p.slice(0,2),p[2],p[2],g.config.bodyRadius+g.config.margin);
}

// Exact centerline support over each crossed XY cell, plus a conservative
// midpoint cylinder enclosing the entire short subsegment's swept body.
function supported(g,a,b,allowWalk){
  const {shape:[,ny],origin_xyz:[ox,oy],voxel_size_xyz:[dx,dy,dz]}=g.meta;
  const i=cellAt(g.meta,...a),j=cellAt(g.meta,...b);
  if(i<0||j<0)return false;
  const u=Math.floor(i/ny),v=i%ny,w=Math.floor(j/ny),q=j%ny;
  for(let x=Math.min(u,w);x<=Math.max(u,w);x++)for(let y=Math.min(v,q);y<=Math.max(v,q);y++){
    let low=0,high=1;
    for(let k=0;k<2;k++){
      const bound=k===0?ox+x*dx:oy+y*dy,size=k===0?dx:dy,delta=b[k]-a[k];
      if(Math.abs(delta)<EPS){if(a[k]<bound-EPS||a[k]>=bound+size-EPS){low=1;high=0;}continue;}
      const l=(bound-a[k])/delta,r=(bound+size-a[k])/delta;
      low=Math.max(low,Math.min(l,r));high=Math.min(high,Math.max(l,r));
    }
    if(low>=high-EPS)continue;
    const id=x*ny+y,label=g.semantic[id],z=groundZ(g,id);
    if(!g.covered[id]||!(allowWalk?ground(label):label===6))return false;
    if(Math.max(Math.abs(a[2]+(b[2]-a[2])*low-z),Math.abs(a[2]+(b[2]-a[2])*high-z))>dz*g.config.maxStepCells+EPS)return false;
  }
  return true;
}

export function safeSegment(g,a,b,allowWalk=false){
  const count=Math.max(1,Math.ceil(Math.hypot(b[0]-a[0],b[1]-a[1],b[2]-a[2])/g.config.sweepStep-EPS));
  const part=b.map((v,i)=>(v-a[i])/count);
  const radius=g.config.bodyRadius+g.config.margin+Math.hypot(part[0],part[1])/2;
  let previous=a;
  for(let j=1;j<=count;j++){
    const p=a.map((v,i)=>v+part[i]*j);
    if(!supported(g,previous,p,allowWalk)||!body(g,(previous[0]+p[0])/2,(previous[1]+p[1])/2,
      Math.min(previous[2],p[2]),Math.max(previous[2],p[2]),radius))return false;
    previous=p;
  }
  return true;
}

export function obstacleClearance(g,p,radius=1.2,vehicleOnly=false){
  const nz=g.meta.shape[2],[lo,tlo,hi]=interval(g,p[2],p[2]);
  const mask=bitSpan(lo,hi,nz),rise=bitSpan(tlo,hi,nz);
  let min=radius;
  visitDisc(g,p[0],p[1],radius,(i,d2)=>{
    if((vehicleOnly?(g.vehicles[i]&mask):((g.obstacles[i]&mask)||(g.terrain[i]&rise)))&&d2<min*min)min=Math.sqrt(d2);
    return true;
  },true);
  return min;
}

export function makeRoadGraph(g){
  const [nx,ny]=g.meta.shape,n=nx*ny;
  const walk=new Uint8Array(n),links=new Uint8Array(n);
  const components=new Int32Array(n).fill(-1),sizes=[];
  const t0=performance.now();
  for(let i=0;i<n;i++){
    const label=g.semantic[i];
    if(ground(label)&&safePoint(g,cellCenter(g.meta,i,g.top[i]),true))walk[i]=label===6?2:1;
  }
  const builtNodes=performance.now();
  for(let i=0;i<n;i++){
    if(walk[i]!==2)continue;
    const a=cellCenter(g.meta,i,g.top[i]);
    for(const [j,edge,back] of [[i+ny,1,2],[i+1,4,8]]){
      if(edge===4&&i%ny===ny-1)continue;
      if(walk[j]!==2||Math.abs(g.top[i]-g.top[j])>g.config.maxStepCells)continue;
      if(safeSegment(g,a,cellCenter(g.meta,j,g.top[j]))){links[i]|=edge;links[j]|=back;}
    }
  }
  const builtLinks=performance.now();
  const queue=new Int32Array(n);
  const offsets=[ny,-ny,1,-1];
  for(let i=0;i<n;i++){
    if(walk[i]!==2||components[i]>=0)continue;
    let r=0,w=1;queue[0]=i;components[i]=sizes.length;
    while(r<w){
      const q=queue[r++];
      for(let k=0;k<4;k++){
        if(!(links[q]&(1<<k)))continue;
        const j=q+offsets[k];
        if(components[j]>=0)continue;
        components[j]=sizes.length;queue[w++]=j;
      }
    }
    sizes.push(w);
  }
  return {walk,links,components,sizes,buildMs:{nodes:builtNodes-t0,edges:builtLinks-builtNodes,components:performance.now()-builtLinks}};
}
