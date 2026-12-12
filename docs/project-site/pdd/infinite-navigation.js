/** The display keeps the native grid. Every query uses its half-open physical bounds. */
export function voxelAt(raw, {origin_xyz:o,voxel_size_xyz:s,shape:n}, point) {
  const i=point.map((x,k)=>Math.floor((x-o[k])/s[k]));
  if(i.some((x,k)=>x<0||x>=n[k]))return 0;
  return raw[(i[0]*n[1]+i[1])*n[2]+i[2]];
}

export function intersectVoxel(raw, {origin_xyz:o,voxel_size_xyz:s,shape:n}, eye, ray) {
  let enter=0,leave=Infinity;
  for(let k=0;k<3;k++){
    const low=o[k],high=low+s[k]*n[k];
    if(Math.abs(ray[k])<1e-10){if(eye[k]<low||eye[k]>=high)return null;continue;}
    const a=(low-eye[k])/ray[k],b=(high-eye[k])/ray[k];
    enter=Math.max(enter,Math.min(a,b));leave=Math.min(leave,Math.max(a,b));
  }
  if(enter>=leave)return null;
  const step=ray.map(Math.sign);
  const i=eye.map((x,k)=>Math.floor((x+(enter+1e-7)*ray[k]-o[k])/s[k]));
  const next=i.map((x,k)=>step[k]?(o[k]+(x+(step[k]>0?1:0))*s[k]-eye[k])/ray[k]:Infinity);
  const delta=s.map((x,k)=>step[k]?x/Math.abs(ray[k]):Infinity);
  let t=enter;
  while(t<leave&&i.every((x,k)=>x>=0&&x<n[k])){
    const label=raw[(i[0]*n[1]+i[1])*n[2]+i[2]];
    if(label)return {label,voxel:i.slice(),point:eye.map((x,k)=>x+ray[k]*t)};
    t=Math.min(...next);
    for(let k=0;k<3;k++)if(next[k]<=t+1e-9){i[k]+=step[k];next[k]+=delta[k];}
  }
  return null;
}

/** Ground support and usable headroom from the full S3 label volume. */
export function analyzeSurface(raw,meta) {
  const [nx,ny,nz]=meta.shape;
  const count=nx*ny, top=new Int16Array(count).fill(-1), semantic=new Uint8Array(count);
  for(let i=0;i<count;i++)for(let z=nz-1;z>=0;z--){
    const label=raw[i*nz+z];
    if(label){top[i]=z;semantic[i]=label;break;}
  }
  const walk=new Uint8Array(count);
  for(let x=1;x<nx-1;x++)for(let y=1;y<ny-1;y++){
    const i=x*ny+y,label=semantic[i];
    if(label!==6&&label!==8&&label!==7)continue;
    const z=top[i];
    // One neighboring-cell radius and one stair step of relief. This bounds
    // body clearance throughout links between adjacent cell centers.
    let clear=true;
    for(let dx=-1;dx<=1&&clear;dx++)for(let dy=-1;dy<=1;dy++){
      if(top[i+dx*ny+dy]>z+1){clear=false;break;}
    }
    if(clear)walk[i]=label===6?2:1;
  }
  return {top,semantic,walk};
}

export function cellAt(meta,x,y) {
  const [nx,ny]=meta.shape,[dx,dy]=meta.voxel_size_xyz,[ox,oy]=meta.origin_xyz;
  const u=Math.floor((x-ox)/dx),v=Math.floor((y-oy)/dy);
  return u>=0&&v>=0&&u<nx&&v<ny?u*ny+v:-1;
}

export function cellCenter(meta,i,z) {
  const [,ny]=meta.shape,[dx,dy,dz]=meta.voxel_size_xyz,[ox,oy,oz]=meta.origin_xyz;
  return [ox+(Math.floor(i/ny)+.5)*dx,oy+(i%ny+.5)*dy,oz+(z+1)*dz];
}

export function nearestGround(meta,walk,world,radius,roadOnly=false){
  const [nx,ny]=meta.shape,[dx,dy]=meta.voxel_size_xyz,[ox,oy]=meta.origin_xyz;
  const [x,y]=world;
  const lowX=Math.max(0,Math.floor((x-ox-radius)/dx)),highX=Math.min(nx-1,Math.floor((x-ox+radius)/dx));
  const lowY=Math.max(0,Math.floor((y-oy-radius)/dy)),highY=Math.min(ny-1,Math.floor((y-oy+radius)/dy));
  let best=-1,dist=radius*radius;
  for(let u=lowX;u<=highX;u++)for(let v=lowY;v<=highY;v++){
    const i=u*ny+v;
    if(walk[i]<(roadOnly?2:1))continue;
    const d=(ox+(u+.5)*dx-x)**2+(oy+(v+.5)*dy-y)**2;
    if(d<dist){best=i;dist=d;}
  }
  return best;
}

/** Four XY neighbors, with native support Z and step checks. BFS minimizes cell steps. */
export function planRoad(meta,top,walk,start,end){
  const [nx,ny]=meta.shape;
  if(walk[start]!==2||walk[end]!==2)return null;
  const via=new Int32Array(nx*ny).fill(-1);
  const queue=new Int32Array(nx*ny);
  let read=0,write=1;
  queue[0]=start;via[start]=start;
  while(read<write&&via[end]===-1){
    const from=queue[read++],x=Math.floor(from/ny),y=from%ny;
    for(const to of [x>0?from-ny:-1,x<nx-1?from+ny:-1,y>0?from-1:-1,y<ny-1?from+1:-1]){
      if(walk[to]!==2||via[to]!==-1||Math.abs(top[from]-top[to])>1)continue;
      via[to]=from;queue[write++]=to;
    }
  }
  if(via[end]===-1)return null;
  const path=[];
  for(let i=end;i!==start;i=via[i])path.push(i);
  path.push(start);
  return path.reverse();
}
