import { Renderer } from '../../../methods/pdd/preview/renderer.js';

export const changes = [
  [21, '恢复真值道路', '#007d63'], [22, '新增道路误报', '#e37416'], [23, '道路漏检', '#a02a78'],
  [24, '丢失车辆真阳性', '#e83a49'], [25, '丢失建筑真阳性', '#8160d0'], [26, '其他细粒度变化', '#1678c1'],
  [27, '种子间类别变化', '#a02a78'],
];
const changeColors = Object.fromEntries(changes.map(([id,,color]) => [id,color]));
const bit = id => 1 << (id-21);
export const hasChange = (value,id) => Boolean(value & bit(id));
export const cameraDefaults = {azimuth:-1.17,elevation:.6,distance:78,top:false,target:[0,0,-1]};
export const cloneCamera = () => ({...cameraDefaults,target:[...cameraDefaults.target]});

export function diffGrid(a,b,t,v,seed=false) {
  if (![b,t,v].every(x=>x.length===a.length)) throw new Error('差异输入网格不匹配');
  const out=new Uint8Array(a.length), counts=Object.fromEntries(changes.map(([id])=>[id,0]));
  for (let j=0;j<a.length;j++) {
    if (!v[j]) continue;
    const l=a[j], r=b[j], truth=t[j];
    const add=id=>{out[j]|=bit(id);counts[id]++;};
    if (seed) {if(l!==r)add(27);continue;}
    if (truth===10 && l===10 && r!==10) add(24);
    if (truth===1 && l===1 && r!==1) add(25);
    if (r===6 && l!==6) add(truth===6 ? 21 : 22);
    if (truth===6 && r!==6) add(23);
    if (l!==r && !hasChange(out[j],24) && ([2,3,4,5,8,10].includes(truth) || [2,3,4,5,8,10].includes(l) || [2,3,4,5,8,10].includes(r))) add(26);
  }
  return {out, counts};
}

function rgb(hex) { return hex.match(/[0-9a-f]{2}/ig).map(x=>parseInt(x,16)); }

const overlayLabel=(value,active)=>{
  if(!value)return 0;
  for(const id of [24,25,21,22,23,26,27])if(active.has(id)&&hasChange(value,id))return id;
  return 0;
};

export function packed(raw,meta,colors,visible,delta,active) {
  const [nx,ny,nz]=meta.shape, [ox,oy,oz]=meta.origin_xyz, [dx,dy,dz]=meta.voxel_size_xyz;
  const rgbTable=Object.fromEntries(Object.entries({...colors,...changeColors}).map(([key,color])=>[key,rgb(color).map(v=>v/255)]));
  const values=[];
  let p=0;
  for (let i=0;i<nx;i++) for(let j=0;j<ny;j++) for(let k=0;k<nz;k++,p++) {
    const label=overlayLabel(delta?.[p],active) || (visible.has(raw[p]) ? raw[p] : 0);
    if(label && rgbTable[label]) values.push(ox+(i+.5)*dx,oy+(j+.5)*dy,oz+(k+.5)*dz,...rgbTable[label],label);
  }
  return {packed:new Float32Array(values), count:values.length/7,size:meta.voxel_size_xyz};
}

function paintMap(canvas, data, colors, visible, enabled, delta, deltaVisible, pair) {
  const {raw,meta,map}=data;
  const ctx=canvas.getContext('2d');
  const width=Math.max(canvas.clientWidth,1), height=Math.max(canvas.clientHeight,1);
  if(canvas.width!==width || canvas.height!==height) { canvas.width=width;canvas.height=height; }
  const side=Math.max(1,Math.min(width,height)-26), ox=(width-side)/2, oy=(height-side)/2;
  const [nx,ny,nz]=meta.shape, step=side/nx;
  const img=document.createElement('canvas'); img.width=nx;img.height=ny;
  const ix=img.getContext('2d'); const pixels=ix.createImageData(nx,ny);
  const palette=Object.fromEntries(Object.entries({...colors,...changeColors}).map(([k,v])=>[k,rgb(v)]));
  const cover=[[39,49,62],[227,239,247],[169,208,224],[113,179,196],[68,146,169],[39,113,140],[28,94,120],[23,77,103],[19,61,86]];
  const blend=(a,b,t)=>a.map((x,i)=>Math.round(x+(b[i]-x)*t));
  for(let x=0;x<nx;x++) for(let y=0;y<ny;y++) {
    const k=x*ny+y, n=(ny-1-y)*nx+x;
    let base=[239,245,249], label=0, diff=0;
    for(let z=0;z<nz;z++) {
      const i=k*nz+z;
      if(raw[i] && visible.has(raw[i])) label=raw[i];
      diff=overlayLabel(delta?.[i],deltaVisible)||diff;
    }
    if(label && palette[label]) base=palette[label];
    if(map) {
      if(enabled.has('coverage')) base=cover[Math.min(map.coverage[k],cover.length-1)];
      if(enabled.has('owner') && map.owner[k]) base=blend(base,palette[1+(map.owner[k]%10)]??[230,180,130],.47);
      if(enabled.has('road') && map.road[k]) base=blend(base,[215,139,53],.65);
      if(enabled.has('conflict') && map.conflict[k]) base=blend(base,[175,47,75],Math.min(.90,.32+map.conflict[k]*.055));
      if(enabled.has('seams') && map.owner[k] && ((x+1<nx && map.owner[k+ny] && map.owner[k+ny]!==map.owner[k]) || (y+1<ny && map.owner[k+1] && map.owner[k+1]!==map.owner[k]))) base=[104,49,93];
    }
    if(diff) base=palette[diff];
    pixels.data.set([...base,255],n*4);
  }
  ix.putImageData(pixels,0,0);
  ctx.fillStyle='#e9f0f5';ctx.fillRect(0,0,width,height);
  ctx.imageSmoothingEnabled=false;ctx.drawImage(img,ox,oy,side,side);
  ctx.strokeStyle='#bacbd7';ctx.strokeRect(ox,oy,side,side);
  const X=x=>ox+x*step, Y=y=>oy+side-y*step;
  if(map && enabled.has('bounds')) {
    ctx.save();ctx.beginPath();ctx.rect(ox,oy,side,side);ctx.clip();ctx.strokeStyle='#673345';ctx.lineWidth=1.25;ctx.setLineDash([5,4]);
    for(const t of map.tiles) ctx.strokeRect(X(t.origin_xy[0]),Y(t.origin_xy[1]+t.shape[1]),t.shape[0]*step,t.shape[1]*step);
    ctx.restore();
  }
  if(pair) {
    const line=(coords,color,dashed)=>{
      if(!coords?.length) return;
      ctx.beginPath();coords.forEach(([x,y],i)=>ctx[i?'lineTo':'moveTo'](X(x+.5),Y(y+.5)));
      ctx.strokeStyle=color;ctx.lineWidth=dashed?1.6:2.6;ctx.setLineDash(dashed?[4,4]:[]);ctx.stroke();ctx.setLineDash([]);
    };
    const point=(x,y,c,r)=>{ctx.beginPath();ctx.arc(X(x),Y(y),r,0,Math.PI*2);ctx.fillStyle=c;ctx.fill();ctx.lineWidth=1.5;ctx.strokeStyle='#fff';ctx.stroke();};
    line(pair.reference_path_xy,'#005396',true);line(pair.path_xy,'#a51549',false);
    pair.endpoints_xy_m?.forEach(([x,y])=>point((x-meta.origin_xyz[0])/meta.voxel_size_xyz[0],(y-meta.origin_xyz[1])/meta.voxel_size_xyz[1],'#005396',5.5));
    pair.matched_indices_xy?.filter(Boolean).forEach(([x,y])=>point(x+.5,y+.5,'#a51549',3.8));
  }
  return {ox,oy,side,nx,ny};
}

export class Viewport {
  constructor(root, camera, redraw) {
    this.root=root; this.canvas=root.querySelector('.webgl'); this.map=root.querySelector('.map'); this.camera=camera;
    this.hint=root.querySelector('.view-hint'); this.redraw=redraw; this.renderer=null;
    try {
      if(new URLSearchParams(location.search).has('no-webgl')) throw new Error('静态预览模式');
      this.renderer=new Renderer(this.canvas,{shaded:true,background:[.925,.950,.970]});
    } catch { root.dataset.fallback='true'; }
    this.canvas.addEventListener('webglcontextlost',e=>{ e.preventDefault();this.renderer=null;root.dataset.fallback='true';
      if(this.data)this.show(this.data,this.options);redraw(); });
    let last=null;
    this.canvas.addEventListener('pointerdown',e=>{ if(e.button!==0)return; last=[e.clientX,e.clientY]; this.canvas.setPointerCapture(e.pointerId); });
    this.canvas.addEventListener('pointermove',e=>{
      if(!last) return;
      camera.top=false;camera.azimuth+=(e.clientX-last[0])*.009;
      camera.elevation=Math.max(.09,Math.min(1.48,camera.elevation+(e.clientY-last[1])*.009));
      last=[e.clientX,e.clientY];redraw();
    });
    for(const event of ['pointerup','pointercancel','lostpointercapture']) this.canvas.addEventListener(event,()=>{last=null;});
    this.canvas.addEventListener('wheel',e=>{ e.preventDefault();camera.distance=Math.min(170,Math.max(18,camera.distance*Math.exp(e.deltaY*.001)));redraw(); },{passive:false});
    this.canvas.addEventListener('keydown',e=>{
      if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-'].includes(e.key))return;
      e.preventDefault();camera.top=false;
      if(e.key==='ArrowLeft'||e.key==='ArrowRight') camera.azimuth+=e.key==='ArrowLeft'?-.17:.17;
      if(e.key==='ArrowUp'||e.key==='ArrowDown') camera.elevation=Math.min(1.48,Math.max(.09,camera.elevation+(e.key==='ArrowUp'?.12:-.12)));
      if(e.key==='+'||e.key==='-') camera.distance=Math.min(170,Math.max(18,camera.distance*(e.key==='+'?.9:1.1)));
      redraw();
    });
    const loc=e=>{
      if(!this.bounds) return;
      const r=this.map.getBoundingClientRect(), b=this.bounds, dx=e.clientX-r.left-b.ox,dy=e.clientY-r.top-b.oy;
      if(dx<0||dy<0||dx>=b.side||dy>=b.side)return;
      return [Math.floor(dx/b.side*b.nx),b.ny-1-Math.floor(dy/b.side*b.ny)];
    };
    this.map.addEventListener('pointermove',e=>{const p=loc(e); if(p)this.onPoint?.(...p,false);});
    this.map.addEventListener('click',e=>{const p=loc(e); if(p)this.onPoint?.(...p,true);});
  }

  show(data, options) {
    this.data=data;this.options=options;
    this.root.dataset.state=data.meta.id;
    this.root.dataset.sourceSha=data.meta.source.sha256;
    this.root.querySelector('figcaption strong').textContent=options.title;
    this.root.querySelector('figcaption span').textContent=options.label??`${data.meta.shape.join(' × ')} · ${data.meta.occupied_xyz.toLocaleString()} 个占据体素`;
    this.mapMode=options.forceMap||!this.renderer;
    this.canvas.hidden=this.mapMode;this.map.hidden=!this.mapMode;
    if(!this.mapMode) {
      const p=packed(data.raw,data.meta,options.colors,options.visible,options.delta,options.deltaVisible);
      this.renderer.setData(p);this.root.dataset.instances=p.count;
    }
    this.hint.textContent=this.mapMode ? (this.renderer ? '上方为 +Y · 右侧为 +X' : 'WebGL 不可用 · 真实俯视预览') : '拖动旋转 · 滚轮缩放';
  }

  draw() {
    if(this.root.hidden||!this.data) return;
    if(this.mapMode) {
      const o=this.options;
      this.bounds=paintMap(this.map,this.data,o.colors,o.visible,o.mapLayers,o.delta,o.deltaVisible,o.pair);
    } else {
      const aspect=this.canvas.clientWidth/Math.max(1,this.canvas.clientHeight);
      const fit=Math.max(1,1/aspect);
      this.renderer.draw({...this.camera,distance:this.camera.distance*fit},false);
    }
    this.root.dataset.camera=JSON.stringify(this.camera);
  }
}
