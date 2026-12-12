import {Renderer, viewMatrix} from '../../../methods/pdd/preview/renderer.js';
import {packed} from './render.js';
import {FeaturedRenderer,featuredMatrix} from './featured-renderer.js';

const angle={azimuth:-.94,elevation:.49};
const featuredAngle={azimuth:-.94,elevation:.34};
const clamp=(x,lo,hi)=>Math.min(hi,Math.max(lo,x));
const boundsOrigin=[-25.6,-25.6,-2], step=[.2,.2,.1875];
const corners=([lo,hi])=>[lo[0],hi[0]].flatMap(x=>[lo[1],hi[1]].flatMap(y=>[lo[2],hi[2]].map(z=>[x,y,z])));

export function gridBounds(raw,meta) {
  const {origin_xyz:origin,voxel_size_xyz:size,shape:[nx,ny,nz]}=meta;
  const lo=[nx,ny,nz], hi=[-1,-1,-1];
  for(let x=0,i=0;x<nx;x++)for(let y=0;y<ny;y++)for(let z=0;z<nz;z++,i++)if(raw[i]){
    lo[0]=Math.min(lo[0],x);lo[1]=Math.min(lo[1],y);lo[2]=Math.min(lo[2],z);
    hi[0]=Math.max(hi[0],x);hi[1]=Math.max(hi[1],y);hi[2]=Math.max(hi[2],z);
  }
  return hi[0]<0 ? [origin,origin.map((n,d)=>n+meta.shape[d]*size[d])] : [
    lo.map((n,d)=>origin[d]+n*size[d]), hi.map((n,d)=>origin[d]+(n+1)*size[d]),
  ];
}

function ndc(matrix,[x,y,z]){
  return [matrix[0]*x+matrix[4]*y+matrix[8]*z+matrix[12],matrix[1]*x+matrix[5]*y+matrix[9]*z+matrix[13]];
}

export class SharedCamera {
  constructor(){this.setBounds([[boundsOrigin,[25.6,25.6,1]]]);}

  setBounds(items, featured=false) {
    if (this.featured!==featured) this.vertical=1;
    this.featured=featured;
    this.bounds=[0,1].map(i=>boundsOrigin.map((_,d)=>Math[i?'max':'min'](...items.map(b=>b[i][d]))));
    this.reset();
  }

  reset() {
    const [lo,hi]=this.bounds;
    this.target=lo.map((v,i)=>(v+hi[i])/2);
    Object.assign(this,this.featured?featuredAngle:angle,{top:false,street:false,streetPose:null,zoom:1,userMoved:false,focusBounds:null});
  }

  focus(bounds) {
    this.reset();
    this.focusBounds=bounds;
    this.target=bounds[0].map((v,i)=>(v+bounds[1][i])/2);
  }

  view(aspect,paired=false) {
    const defaultAngle=this.featured?featuredAngle:angle;
    const bounds=this.focusBounds??this.bounds;
    const provisional={...defaultAngle,top:this.top,target:bounds[0].map((v,i)=>(v+bounds[1][i])/2),distance:1};
    const m=viewMatrix(provisional,aspect);
    const range=Math.max(...corners(bounds).flatMap(p=>ndc(m,p).map(Math.abs)));
    const padding=this.featured?1.08:paired?1.12:1.23;
    const radius=Math.hypot(...this.bounds[0].map((n,i)=>(this.bounds[1][i]-n)/2));
    const distance=clamp(range*padding,12,Math.max(205,range*padding))*this.zoom;
    return {target:this.target,azimuth:this.azimuth,elevation:this.elevation,top:this.top,street:this.street,
      ...(radius>80?{clipRadius:radius}:{}),
      ...(this.street&&this.streetPose?{streetPose:this.streetPose}:{}),distance,zoom:this.zoom};
  }

  pan(dx,dy,pane) {
    const width=pane.clientWidth,height=pane.clientHeight;
    if(!width||!height)return;
    const matrix=viewMatrix(this.view(width/height,pane.closest('.pdd-paired')!=null),width/height);
    const right=[matrix[0],matrix[4],matrix[8]],up=[matrix[1],matrix[5],matrix[9]];
    const r=right.reduce((s,n)=>s+n*n,0),u=up.reduce((s,n)=>s+n*n,0);
    this.target=this.target.map((v,i)=>v-2*dx/width*right[i]/r+2*dy/height*up[i]/u);
    this.userMoved=true;
  }
}

export function ownerSeams(raw){
  const edges=[];
  for(let axis=0;axis<2;axis++)for(let line=1;line<256;line++){
    let start=-1;
    const add=end=>{
      const a=axis?[start,line]:[line,start], b=axis?[end,line]:[line,end];
      edges.push([a,b].map(([x,y])=>[boundsOrigin[0]+x*step[0],boundsOrigin[1]+y*step[1],1.05]));
    };
    for(let n=0;n<=256;n++){
      const i=axis?n*256+line:line*256+n;
      const edge=n<256&&raw[i]&&raw[i-(axis?1:256)]&&raw[i]!==raw[i-(axis?1:256)];
      if(edge&&start<0)start=n;
      if(!edge&&start>=0){add(n);start=-1;}
    }
  }
  return edges;
}

function routePoints(points,data){
  if(!points)return [];
  return points.map(([x,y])=>{
    let z=0;
    for(let k=15;k>=0;k--)if(data.raw[(x*256+y)*16+k]===6){z=k;break;}
    return [boundsOrigin[0]+(x+.5)*step[0],boundsOrigin[1]+(y+.5)*step[1],boundsOrigin[2]+(z+1)*step[2]+.09];
  });
}

export class Scene {
  constructor(root,camera,redraw,{bindInput=true}={}){
    this.root=root;this.gl=root.querySelector('.pdd-gl');this.overlay=root.querySelector('.pdd-overlay');
    this.camera=camera;this.redraw=redraw;this.renderer=null;
    if(!bindInput)return;
    let drag=null;
    this.gl.addEventListener('contextmenu',e=>e.preventDefault());
    this.gl.addEventListener('pointerdown',e=>{
      if(e.button>2)return;
      drag={x:e.clientX,y:e.clientY,pan:e.button!==0||e.shiftKey};
      this.gl.setPointerCapture(e.pointerId);
    });
    this.gl.addEventListener('pointermove',e=>{
      if(!drag)return;
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
      camera.street=false;
      if(drag.pan||e.shiftKey)this.camera.pan(dx,dy,this.gl);
      else {
        camera.top=false;
        camera.azimuth-=dx*.008;
        camera.elevation=clamp(camera.elevation+dy*.007,.10,1.48);
        camera.userMoved=true;
      }
      drag.x=e.clientX;drag.y=e.clientY;redraw();
    });
    for(const ev of ['pointerup','pointercancel','lostpointercapture'])this.gl.addEventListener(ev,()=>{drag=null;});
    this.gl.addEventListener('wheel',e=>{
      e.preventDefault();camera.zoom=clamp(camera.zoom*Math.exp(e.deltaY*.0012),.24,2.8);camera.userMoved=true;redraw();
    },{passive:false});
    this.gl.addEventListener('keydown',e=>{
      if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','Home'].includes(e.key))return;
      e.preventDefault();
      if(e.key==='Home') {
        if(camera.focusBounds)camera.focus(camera.focusBounds);
        else camera.reset();
      }
      if(e.key==='+'||e.key==='-'){camera.zoom=clamp(camera.zoom*(e.key==='+'?.88:1.14),.24,2.8);camera.userMoved=true;}
      if(e.key.startsWith('Arrow')){
        camera.street=false;
        const sx=e.key==='ArrowLeft'?-1:e.key==='ArrowRight'?1:0,sy=e.key==='ArrowUp'?-1:e.key==='ArrowDown'?1:0;
        if(e.shiftKey)camera.pan(sx*24,sy*24,this.gl);
        else {camera.top=false;camera.azimuth-=sx*.14;camera.elevation=clamp(camera.elevation+sy*.14,.10,1.48);camera.userMoved=true;}
      }
      redraw();
    });
  }

  upload(data,title,colors,visible,delta=null,active=new Set(),featured=false){
    this.data=data;
    const model=packed(data.raw,data.meta,colors,visible,delta,active);
    if(featured){
      this.featuredRenderer??=new FeaturedRenderer(this.gl);
      this.featuredRenderer.setData(model,data.meta);
      this.renderer=this.featuredRenderer;
      this.root.dataset.exposedFaces=String(this.featuredRenderer.totalFaces);
      this.root.dataset.surfaceQuads=String(this.featuredRenderer.quadCount);
    }else{
      this.teamRenderer??=new Renderer(this.gl,{shaded:true,background:[.945,.963,.973]});
      this.renderer=this.teamRenderer;
      this.renderer.setData(model);
      delete this.root.dataset.exposedFaces;
      delete this.root.dataset.surfaceQuads;
    }
    this.root.dataset.state=data.meta.id;
    this.root.dataset.instances=String(model.count);
    this.root.querySelector('figcaption').textContent=title;
  }

  draw(){
    const width=this.gl.clientWidth,height=this.gl.clientHeight;
    if(!this.renderer||this.root.hidden||!width||!height)return;
    const cam=this.camera.view(width/height,this.root.parentElement.classList.contains('pdd-paired'));
    const featured=this.renderer===this.featuredRenderer||this.renderer===this.partitionedRenderer;
    if (!featured) this.renderer.gl.clearColor(.945,.963,.973,1);
    this.renderer.draw(cam,featured?this.camera.vertical:false);
    this.root.dataset.vertical=String(featured?this.camera.vertical:1);
    this.root.dataset.camera=JSON.stringify(cam);
    if(this.overlay.width!==width||this.overlay.height!==height){this.overlay.width=width;this.overlay.height=height;}
    const ctx=this.overlay.getContext('2d');
    ctx.clearRect(0,0,width,height);
    if(!this.lines&&!this.pair)return;
    const matrix=cam.perspective?featuredMatrix(cam,width/height):viewMatrix(cam,width/height);
    const project=point=>{
      const [x,y]=ndc(matrix,point);
      const w=matrix[3]*point[0]+matrix[7]*point[1]+matrix[11]*point[2]+matrix[15];
      return w>0?[(x/w+1)*width/2,(1-y/w)*height/2]:null;
    };
    const strokePath=points=>{
      let visible=false;
      for(const point of points){
        const coords=project(point);
        if(coords)ctx[visible?'lineTo':'moveTo'](...coords);
        visible=Boolean(coords);
      }
    };
    const trace=(points,color,dashed=false)=>{
      if(points.length<2)return;
      ctx.beginPath();strokePath(points);
      ctx.lineJoin='round';ctx.setLineDash(dashed?[5,4]:[]);ctx.strokeStyle='#fff';ctx.lineWidth=4.5;ctx.stroke();
      ctx.strokeStyle=color;ctx.lineWidth=2.1;ctx.stroke();ctx.setLineDash([]);
    };
    if(this.lines){
      const group=(paths,color,dashed)=>{
        ctx.beginPath();for(const ps of paths)strokePath(ps);
        ctx.strokeStyle=color;ctx.lineWidth=dashed?1.1:1.6;ctx.setLineDash(dashed?[5,4]:[]);ctx.stroke();ctx.setLineDash([]);
      };
      group(this.lines.tiles,'#243e58bd',true);group(this.lines.seams,'#ad214a',false);
      if(this.lines.gaps?.length){
        ctx.fillStyle='#f59c6577';
        for(const rectangle of this.lines.gaps){
          ctx.beginPath();
          if(rectangle.every(project))strokePath(rectangle);
          ctx.closePath();
          ctx.fill();
        }
      }
      if(this.lines.warnings?.length)group(this.lines.warnings,'#d6680c',false);
    }
    if(this.pair){
      const p=this.pair;
      trace(routePoints(p.reference_path_xy,this.data),'#16669c',true);
      trace(routePoints(p.path_xy,this.data),'#841f2f');
      const dot=(xyz,color,r)=>{
        const where=project(xyz);if(!where)return;
        ctx.beginPath();ctx.arc(...where,r,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=1.2;ctx.stroke();
      };
      p.endpoints_xy_m?.forEach(([x,y])=>dot([x,y,-1.49],'#16669c',5));
      routePoints(p.matched_indices_xy?.filter(Boolean),this.data).forEach(x=>dot(x,'#841f2f',3.2));
    }
  }
}
