import {hasChange} from './render.js';

// Frozen Town10 Light 000204 F11 road-axis poses from audit_refinement.py.
// Each eye is 1.65 m above its occupied road surface.
export const streetPoses={
  along:{eye:[-24.1,-4.1,.025],aim:[-12.10004,-4.13193,-.425]},
  back:{eye:[11.9,-5.5,.025],aim:[-.09996,-5.46807,-.425]},
};

export function restorationRegion(delta,path,meta) {
  if(!path?.length)return null;
  const [nx,ny,nz]=meta.shape;
  const step=meta.voxel_size_xyz,origin=meta.origin_xyz;
  // 1.6 m around the frozen shortest path in the actual fine grid.
  const radius=Math.round(1.6/step[0]);
  const near=new Uint8Array(nx*ny);
  const lo=[nx,ny],hi=[0,0];
  for(const [x,y] of path){
    lo[0]=Math.min(lo[0],x);lo[1]=Math.min(lo[1],y);
    hi[0]=Math.max(hi[0],x);hi[1]=Math.max(hi[1],y);
    for(let i=Math.max(0,x-radius);i<=Math.min(nx-1,x+radius);i++){
      for(let j=Math.max(0,y-radius);j<=Math.min(ny-1,y+radius);j++){
        if((i-x)**2+(j-y)**2<=radius**2)near[i*ny+j]=1;
      }
    }
  }
  let tp=0,fp=0;
  const highlighted=new Uint8Array(delta.length);
  for(let column=0;column<near.length;column++){
    if(!near[column])continue;
    for(let z=0;z<nz;z++){
      const index=column*nz+z;
      const change=delta[index];
      highlighted[index]=change;
      tp+=Number(hasChange(change,21));
      fp+=Number(hasChange(change,22));
    }
  }
  const dimensions=[nx,ny];
  const pad=12;
  const bounds=[
    [...lo.map((g,i)=>origin[i]+Math.max(0,g-pad)*step[i]),origin[2]],
    [...hi.map((g,i)=>origin[i]+Math.min(dimensions[i],g+pad+1)*step[i]),origin[2]+nz*step[2]],
  ];
  return {bounds,tp,fp,radius_m:radius*step[0],highlighted};
}
